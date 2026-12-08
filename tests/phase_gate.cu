#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kvarn/kvarn_codec.h"
#include "ops/kvarn/kvarn_tile_cuda.h"
#include "artifact/reader.h"
#include "kvarn_decode_cpu_ref.h"
#include "phase_gate_artifacts.h"

using namespace starlight::ops::kvarn;
using phasegate::Sha256;
using phasegate::PhaseArtifact;

namespace {

constexpr int D = 256;
constexpr int G = 64;
constexpr int kKBits = 4;
constexpr int kVBits = 2;
constexpr int kDraftHiddenDim = 5120;
constexpr int kDraftNumRows = 131072;

__global__ void draft_head_q4_gemv_kernel(
    const __nv_bfloat16* __restrict__ hidden,
    const std::uint8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales,
    float* __restrict__ logits,
    int num_rows,
    bool mutate_d3)
{
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    const int lane = threadIdx.x & 31;
    if (warp_id >= num_rows) return;

    const int row = warp_id;
    const std::uint8_t* row_codes = codes + static_cast<std::size_t>(row) * 2560;
    const std::uint16_t* row_scales = scales + static_cast<std::size_t>(row) * 80;

    float row_sum = 0.0f;
    for (int g = 0; g < 80; ++g) {
        const float scale = __half2float(__ushort_as_half(row_scales[g]));
        const std::uint8_t* grp_codes = row_codes + g * 32;
        const __nv_bfloat16* grp_h = hidden + g * 64;

        const std::uint8_t byte = grp_codes[lane];
        const int q0 = (static_cast<int>(byte & 0x0fu) ^ 0x08) - 0x08;
        const int q1 = (static_cast<int>(byte >> 4) ^ 0x08) - 0x08;

        const float h0 = __bfloat162float(grp_h[2 * lane]);
        const float h1 = __bfloat162float(grp_h[2 * lane + 1]);

        float dot = (static_cast<float>(q0) * h0 + static_cast<float>(q1) * h1) * scale;

        for (int offset = 16; offset > 0; offset >>= 1) {
            dot += __shfl_down_sync(0xffffffff, dot, offset);
        }
        if (lane == 0) {
            row_sum += dot;
        }
    }

    if (lane == 0) {
        if (mutate_d3 && row == 0) row_sum += 1e5f;
        logits[row] = row_sum;
    }
}

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(_err));                  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

struct PinnedInput {
    std::vector<float> k_f;
    std::vector<float> v_f;
    std::vector<float> q_f;
    std::vector<float> h_f;
    std::vector<__nv_bfloat16> k_bf;
    std::vector<__nv_bfloat16> v_bf;
    std::vector<__nv_bfloat16> q_bf;
    std::vector<__nv_bfloat16> h_bf;
    std::uint64_t sha_hi = 0;
    std::string sha_hex;

    static PinnedInput make(std::uint32_t seed, int ntiles_k, int ntiles_v) {
        PinnedInput p;
        p.k_f.resize((std::size_t)ntiles_k * D * G);
        p.v_f.resize((std::size_t)ntiles_v * G * D);
        p.q_f.resize((std::size_t)D);
        p.h_f.resize((std::size_t)kDraftHiddenDim);

        std::uint64_t s = seed ? seed : 1u;
        auto next = [&s]() -> float {
            s = s * 6364136223846793005ULL + 1442695040888963407ULL;
            return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) *
                                      (2.0 / 16777216.0) - 1.0);
        };
        for (auto& x : p.k_f) x = next();
        for (auto& x : p.v_f) x = next();
        for (auto& x : p.q_f) x = next();
        for (auto& x : p.h_f) x = next();

        for (std::size_t i = 0; i < p.k_f.size(); i += (std::size_t)D * 7) p.k_f[i] *= 6.0f;
        for (std::size_t i = 0; i < p.v_f.size(); i += (std::size_t)D * 11) p.v_f[i] *= 5.0f;
        for (std::size_t i = 0; i < p.q_f.size(); i += 32) p.q_f[i] *= 3.0f;
        for (std::size_t i = 0; i < p.h_f.size(); i += 128) p.h_f[i] *= 4.0f;

        p.k_bf.resize(p.k_f.size());
        p.v_bf.resize(p.v_f.size());
        p.q_bf.resize(p.q_f.size());
        p.h_bf.resize(p.h_f.size());
        for (std::size_t i = 0; i < p.k_f.size(); ++i) {
            p.k_bf[i] = __float2bfloat16(p.k_f[i]);
            p.k_f[i] = __bfloat162float(p.k_bf[i]);
        }
        for (std::size_t i = 0; i < p.v_f.size(); ++i) {
            p.v_bf[i] = __float2bfloat16(p.v_f[i]);
            p.v_f[i] = __bfloat162float(p.v_bf[i]);
        }
        for (std::size_t i = 0; i < p.q_f.size(); ++i) {
            p.q_bf[i] = __float2bfloat16(p.q_f[i]);
            p.q_f[i] = __bfloat162float(p.q_bf[i]);
        }
        for (std::size_t i = 0; i < p.h_f.size(); ++i) {
            p.h_bf[i] = __float2bfloat16(p.h_f[i]);
            p.h_f[i] = __bfloat162float(p.h_bf[i]);
        }

        auto d = Sha256::hash2(p.k_bf.data(), p.k_bf.size() * sizeof(__nv_bfloat16),
                               p.v_bf.data(), p.v_bf.size() * sizeof(__nv_bfloat16));
        p.sha_hex = Sha256::hex(d);
        p.sha_hi = (static_cast<std::uint64_t>(d[0]) << 56) | (static_cast<std::uint64_t>(d[1]) << 48) |
                   (static_cast<std::uint64_t>(d[2]) << 40) | (static_cast<std::uint64_t>(d[3]) << 32) |
                   (static_cast<std::uint64_t>(d[4]) << 24) | (static_cast<std::uint64_t>(d[5]) << 16) |
                   (static_cast<std::uint64_t>(d[6]) << 8) | d[7];
        return p;
    }
};

struct DevBuf {
    void* p = nullptr;
    DevBuf() = default;
    explicit DevBuf(std::size_t bytes) {
        if (bytes) cudaMalloc(&p, bytes);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (p) cudaFree(p);
    }
    void* data() const { return p; }
};

struct KTileGpu {
    std::vector<std::uint8_t> codes;
    std::vector<float> s_col, zp, s_row;
};
struct VTileGpu {
    std::vector<std::uint8_t> codes;
    std::vector<float> s_row, zp, s_col;
};

constexpr long kTolD7Ulp = 8;

struct PhaseResult {
    bool pass = false;
    bool cascade = false;
    long byte_diff = 0;
    long max_ulp = 0;
    double max_rel = 0.0;
    std::string gpu_sha;
    std::string status;
    std::string reason;
};

std::string first16(const std::string& h) { return h.substr(0, 16); }

void push_bytes(std::vector<std::uint8_t>& out, const void* d, std::size_t n) {
    const auto* b = static_cast<const std::uint8_t*>(d);
    out.insert(out.end(), b, b + n);
}

std::vector<std::uint8_t> d1_payload(const std::vector<KTileGpu>& k, const std::vector<VTileGpu>& v) {
    std::vector<std::uint8_t> p;
    for (auto& t : k) push_bytes(p, t.codes.data(), t.codes.size());
    for (auto& t : k) push_bytes(p, t.s_col.data(), t.s_col.size() * 4);
    for (auto& t : k) push_bytes(p, t.zp.data(), t.zp.size() * 4);
    for (auto& t : k) push_bytes(p, t.s_row.data(), t.s_row.size() * 4);
    for (auto& t : v) push_bytes(p, t.codes.data(), t.codes.size());
    for (auto& t : v) push_bytes(p, t.s_row.data(), t.s_row.size() * 4);
    for (auto& t : v) push_bytes(p, t.zp.data(), t.zp.size() * 4);
    for (auto& t : v) push_bytes(p, t.s_col.data(), t.s_col.size() * 4);
    return p;
}

__global__ void phase_gate_decode_kernel(
    const __nv_bfloat16* q, const std::int32_t* positions, float scale,
    const std::uint8_t* k_codes, const std::uint8_t* v_codes, const float* scales,
    const std::int32_t* block_table,
    float* dump_scores, float* dump_probs, float* dump_acc, __nv_bfloat16* out,
    int packed_pages, int layer, int n_layers, int n_heads_scale, int n_pages_scale,
    int physical_pages,
    bool mutate_d4, bool mutate_d5, bool mutate_d6, bool mutate_d7) {

    extern __shared__ char raw[];
    auto& sm = *reinterpret_cast<starlight::ops::KvarnAttnShared*>(raw);

    const int d = static_cast<int>(threadIdx.x);
    float qv = __bfloat162float(q[d]);
    if (mutate_d4) qv *= 1.001f;

    const int pos = positions[0];

    float m_i = -CUDART_INF_F;
    float l_i = 0.0f;
    float acc = 0.0f;

    for (int lp = 0; lp < packed_pages; ++lp) {
        const int phys = block_table[lp];
        if (phys < 0 || phys >= physical_pages) continue;

        const std::uint8_t* qk =
            k_codes + static_cast<std::size_t>(phys) * starlight::ops::kKvarnKCodeBytes;
        starlight::ops::kvarn_dequant_k(qk, scales, layer, 0, phys, n_layers, n_heads_scale, n_pages_scale, sm.X);

        const int key_base = lp * starlight::ops::kKvarnAttnG;
        for (int j = 0; j < starlight::ops::kKvarnAttnG; ++j) {
            starlight::ops::kvarn_score_col(sm, qv, scale, j, key_base + j, pos,
                                         [&](int ch, int col) { return sm.X[ch * starlight::ops::kKvarnAttnG + col]; });
            if (dump_scores != nullptr && d == 0) {
                dump_scores[key_base + j] = sm.scores[j];
            }
        }

        starlight::ops::kvarn_softmax_tile(sm, starlight::ops::kKvarnAttnG, key_base, pos, m_i, l_i, acc);
        const float beta = sm.tile_max;

        const std::uint8_t* qv_codes =
            v_codes + static_cast<std::size_t>(phys) * starlight::ops::kKvarnVCodeBytes;
        starlight::ops::kvarn_dequant_v(qv_codes, scales, layer, 0, phys, n_layers, n_heads_scale, n_pages_scale, sm.X);

        float pv = 0.0f;
        for (int j = 0; j < starlight::ops::kKvarnAttnG; ++j) {
            float p_j = sm.scores[j];
            if (mutate_d5) p_j *= 1.05f;
            pv += p_j * sm.X[d * starlight::ops::kKvarnAttnG + j];
        }
        if (mutate_d6) pv *= 1.05f;
        acc += pv * beta;
        __syncthreads();
    }

    if (dump_acc != nullptr) {
        dump_acc[d] = acc;
    }

    const float norm_inv = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
    float inv_out = norm_inv;
    if (mutate_d7) inv_out *= 1.5f;
    out[d] = __float2bfloat16(acc * inv_out);

    if (dump_probs != nullptr && dump_scores != nullptr) {
        for (int k = d; k < packed_pages * starlight::ops::kKvarnAttnG; k += 256) {
            if (k <= pos && dump_scores[k] > -1e30f && l_i > 0.0f) {
                float p = expf(dump_scores[k] - m_i) * norm_inv;
                if (mutate_d5) p *= 1.05f;
                dump_probs[k] = p;
            } else {
                dump_probs[k] = 0.0f;
            }
        }
    }
}

}

int run_phase_gate(int ntiles_k, int ntiles_v, std::uint32_t seed,
                   const std::string& artifact_path,
                   bool mutate_d2, bool mutate_d3, bool mutate_d4, bool mutate_d5, bool mutate_d6, bool mutate_d7,
                   const std::string& dump_dir, bool json_out, const std::string& compare_file) {
    if (Sha256::self_test() != 0) return 90;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("starlight_phase_gate: SKIP (no CUDA device)\n");
        return 77;
    }
    const auto in = PinnedInput::make(seed, ntiles_k, ntiles_v);

    const std::size_t k_codes_bytes = (std::size_t)ntiles_k * D * (G / 2);
    const std::size_t v_codes_bytes = (std::size_t)ntiles_v * G * (D / 4);

    std::vector<KTileGpu> k_gpu(ntiles_k);
    std::vector<VTileGpu> v_gpu(ntiles_v);
    {
        DevBuf k_in((std::size_t)ntiles_k * D * G * sizeof(__nv_bfloat16));
        DevBuf v_in((std::size_t)ntiles_v * G * D * sizeof(__nv_bfloat16));
        DevBuf k_codes(k_codes_bytes), v_codes(v_codes_bytes);
        DevBuf k_sc((std::size_t)ntiles_k * D * 4), k_zp((std::size_t)ntiles_k * D * 4),
            k_sr((std::size_t)ntiles_k * G * 4);
        DevBuf v_sr((std::size_t)ntiles_v * G * 4), v_zp((std::size_t)ntiles_v * G * 4),
            v_sc((std::size_t)ntiles_v * D * 4);
        cudaMemcpy(k_in.data(), in.k_bf.data(), in.k_bf.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(v_in.data(), in.v_bf.data(), in.v_bf.size() * 2, cudaMemcpyHostToDevice);
        for (int t = 0; t < ntiles_k; ++t) {
            quantize_k_tile_gpu(static_cast<const __nv_bfloat16*>(k_in.data()) + t * D * G,
                                static_cast<std::uint8_t*>(k_codes.data()) + t * D * (G / 2),
                                static_cast<float*>(k_sc.data()) + t * D,
                                static_cast<float*>(k_zp.data()) + t * D,
                                static_cast<float*>(k_sr.data()) + t * G, 0, kKBits);
        }
        for (int t = 0; t < ntiles_v; ++t) {
            quantize_v_tile_gpu(static_cast<const __nv_bfloat16*>(v_in.data()) + t * G * D,
                                static_cast<std::uint8_t*>(v_codes.data()) + t * G * (D / 4),
                                static_cast<float*>(v_sr.data()) + t * G,
                                static_cast<float*>(v_zp.data()) + t * G,
                                static_cast<float*>(v_sc.data()) + t * D, 0, kVBits);
        }
        cudaDeviceSynchronize();
        auto* kc = (std::uint8_t*)std::malloc(k_codes_bytes);
        auto* vc = (std::uint8_t*)std::malloc(v_codes_bytes);
        auto* ksc = (float*)std::malloc((std::size_t)ntiles_k * D * 4);
        auto* kzp = (float*)std::malloc((std::size_t)ntiles_k * D * 4);
        auto* ksr = (float*)std::malloc((std::size_t)ntiles_k * G * 4);
        auto* vsr = (float*)std::malloc((std::size_t)ntiles_v * G * 4);
        auto* vzp = (float*)std::malloc((std::size_t)ntiles_v * G * 4);
        auto* vsc = (float*)std::malloc((std::size_t)ntiles_v * D * 4);
        cudaMemcpy(kc, k_codes.data(), k_codes_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(vc, v_codes.data(), v_codes_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(ksc, k_sc.data(), (std::size_t)ntiles_k * D * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(kzp, k_zp.data(), (std::size_t)ntiles_k * D * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ksr, k_sr.data(), (std::size_t)ntiles_k * G * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(vsr, v_sr.data(), (std::size_t)ntiles_v * G * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(vzp, v_zp.data(), (std::size_t)ntiles_v * G * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(vsc, v_sc.data(), (std::size_t)ntiles_v * D * 4, cudaMemcpyDeviceToHost);
        for (int t = 0; t < ntiles_k; ++t) {
            k_gpu[t].codes.assign(kc + t * D * (G / 2), kc + (t + 1) * D * (G / 2));
            k_gpu[t].s_col.assign(ksc + t * D, ksc + (t + 1) * D);
            k_gpu[t].zp.assign(kzp + t * D, kzp + (t + 1) * D);
            k_gpu[t].s_row.assign(ksr + t * G, ksr + (t + 1) * G);
        }
        for (int t = 0; t < ntiles_v; ++t) {
            v_gpu[t].codes.assign(vc + t * G * (D / 4), vc + (t + 1) * G * (D / 4));
            v_gpu[t].s_row.assign(vsr + t * G, vsr + (t + 1) * G);
            v_gpu[t].zp.assign(vzp + t * G, vzp + (t + 1) * G);
            v_gpu[t].s_col.assign(vsc + t * D, vsc + (t + 1) * D);
        }
        std::free(kc); std::free(vc); std::free(ksc); std::free(kzp);
        std::free(ksr); std::free(vsr); std::free(vzp); std::free(vsc);
    }

    std::vector<KvarnKTile> k_cpu(ntiles_k);
    std::vector<KvarnVTile> v_cpu(ntiles_v);
    PhaseResult d1;
    for (int t = 0; t < ntiles_k; ++t) {
        k_cpu[t] = quantize_k_tile(in.k_f.data() + t * D * G, D, G);
        for (std::size_t i = 0; i < k_gpu[t].codes.size(); ++i)
            if (k_gpu[t].codes[i] != k_cpu[t].q_packed[i]) d1.byte_diff++;
        for (int i = 0; i < D; ++i) {
            d1.max_ulp = std::max(d1.max_ulp, phasegate::fp32_ulp_distance(k_gpu[t].s_col[i], k_cpu[t].s_col_K[i]));
            d1.max_ulp = std::max(d1.max_ulp, phasegate::fp32_ulp_distance(k_gpu[t].zp[i], k_cpu[t].zp_K[i]));
        }
        for (int j = 0; j < G; ++j)
            d1.max_ulp = std::max(d1.max_ulp, phasegate::fp32_ulp_distance(k_gpu[t].s_row[j], k_cpu[t].s_row_K[j]));
    }
    for (int t = 0; t < ntiles_v; ++t) {
        v_cpu[t] = quantize_v_tile(in.v_f.data() + t * G * D, G, D);
        for (std::size_t i = 0; i < v_gpu[t].codes.size(); ++i)
            if (v_gpu[t].codes[i] != v_cpu[t].q_packed[i]) d1.byte_diff++;
        for (int j = 0; j < G; ++j) {
            d1.max_ulp = std::max(d1.max_ulp, phasegate::fp32_ulp_distance(v_gpu[t].s_row[j], v_cpu[t].s_row_V[j]));
            d1.max_ulp = std::max(d1.max_ulp, phasegate::fp32_ulp_distance(v_gpu[t].zp[j], v_cpu[t].zp_V[j]));
        }
        for (int i = 0; i < D; ++i)
            d1.max_ulp = std::max(d1.max_ulp, phasegate::fp32_ulp_distance(v_gpu[t].s_col[i], v_cpu[t].s_col_V[i]));
    }
    std::vector<std::uint8_t> d1p = d1_payload(k_gpu, v_gpu);
    d1.gpu_sha = Sha256::hex(Sha256::hash(d1p.data(), d1p.size()));
    constexpr std::size_t kTolCodeByteDiff = 64;
    constexpr long kTolScalesUlp = 128;
    d1.pass = (d1.byte_diff <= kTolCodeByteDiff) && (d1.max_ulp <= kTolScalesUlp);

    std::vector<__nv_bfloat16> k_out_h((std::size_t)ntiles_k * D * G);
    std::vector<__nv_bfloat16> v_out_h((std::size_t)ntiles_v * G * D);
    std::vector<float> k_ref((std::size_t)ntiles_k * D * G);
    std::vector<float> v_ref((std::size_t)ntiles_v * G * D);
    PhaseResult d2;
    {
        const float scale_mut = mutate_d2 ? 1.0f + 1e-3f : 1.0f;
        DevBuf k_codes2(k_codes_bytes), v_codes2(v_codes_bytes);
        DevBuf k_sc2((std::size_t)ntiles_k * D * 4), k_zp2((std::size_t)ntiles_k * D * 4),
            k_sr2((std::size_t)ntiles_k * G * 4);
        DevBuf v_sr2((std::size_t)ntiles_v * G * 4), v_zp2((std::size_t)ntiles_v * G * 4),
            v_sc2((std::size_t)ntiles_v * D * 4);
        DevBuf k_out((std::size_t)ntiles_k * D * G * 2), v_out((std::size_t)ntiles_v * G * D * 2);
        std::vector<float> ksc(ntiles_k * D), kzp(ntiles_k * D), ksr(ntiles_k * G);
        std::vector<float> vsr(ntiles_v * G), vzp(ntiles_v * G), vsc(ntiles_v * D);
        for (int t = 0; t < ntiles_k; ++t) {
            for (int i = 0; i < D; ++i) {
                ksc[t * D + i] = k_gpu[t].s_col[i] * scale_mut;
                kzp[t * D + i] = k_gpu[t].zp[i];
            }
            for (int j = 0; j < G; ++j) ksr[t * G + j] = k_gpu[t].s_row[j];
        }
        for (int t = 0; t < ntiles_v; ++t) {
            for (int j = 0; j < G; ++j) {
                vsr[t * G + j] = v_gpu[t].s_row[j];
                vzp[t * G + j] = v_gpu[t].zp[j];
            }
            for (int i = 0; i < D; ++i) vsc[t * D + i] = v_gpu[t].s_col[i];
        }
        for (int t = 0; t < ntiles_k; ++t)
            cudaMemcpy((std::uint8_t*)k_codes2.data() + t * D * (G / 2), k_gpu[t].codes.data(),
                       D * (G / 2), cudaMemcpyHostToDevice);
        for (int t = 0; t < ntiles_v; ++t)
            cudaMemcpy((std::uint8_t*)v_codes2.data() + t * G * (D / 4), v_gpu[t].codes.data(),
                       G * (D / 4), cudaMemcpyHostToDevice);
        cudaMemcpy(k_sc2.data(), ksc.data(), (std::size_t)ntiles_k * D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(k_zp2.data(), kzp.data(), (std::size_t)ntiles_k * D * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(k_sr2.data(), ksr.data(), (std::size_t)ntiles_k * G * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(v_sr2.data(), vsr.data(), (std::size_t)ntiles_v * G * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(v_zp2.data(), vzp.data(), (std::size_t)ntiles_v * G * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(v_sc2.data(), vsc.data(), (std::size_t)ntiles_v * D * 4, cudaMemcpyHostToDevice);
        for (int t = 0; t < ntiles_k; ++t) {
            dequantize_k_tile_gpu(static_cast<const std::uint8_t*>(k_codes2.data()) + t * D * (G / 2),
                                  static_cast<const float*>(k_sc2.data()) + t * D,
                                  static_cast<const float*>(k_zp2.data()) + t * D,
                                  static_cast<const float*>(k_sr2.data()) + t * G,
                                  static_cast<__nv_bfloat16*>(k_out.data()) + t * D * G, 0, kKBits);
        }
        for (int t = 0; t < ntiles_v; ++t) {
            dequantize_v_tile_gpu(static_cast<const std::uint8_t*>(v_codes2.data()) + t * G * (D / 4),
                                  static_cast<const float*>(v_sr2.data()) + t * G,
                                  static_cast<const float*>(v_zp2.data()) + t * G,
                                  static_cast<const float*>(v_sc2.data()) + t * D,
                                  static_cast<__nv_bfloat16*>(v_out.data()) + t * G * D, 0, kVBits);
        }
        cudaDeviceSynchronize();
        cudaMemcpy(k_out_h.data(), k_out.data(), (std::size_t)ntiles_k * D * G * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(v_out_h.data(), v_out.data(), (std::size_t)ntiles_v * G * D * 2, cudaMemcpyDeviceToHost);
    }
    {
        for (int t = 0; t < ntiles_k; ++t) {
            KvarnKTile kt;
            kt.D = D; kt.G = G;
            kt.q_packed = k_gpu[t].codes;
            kt.s_col_K = k_gpu[t].s_col;
            kt.zp_K = k_gpu[t].zp;
            kt.s_row_K = k_gpu[t].s_row;
            dequantize_k_tile(kt, k_ref.data() + t * D * G);
        }
        for (int t = 0; t < ntiles_v; ++t) {
            KvarnVTile vt;
            vt.G = G; vt.D = D;
            vt.q_packed = v_gpu[t].codes;
            vt.s_row_V = v_gpu[t].s_row;
            vt.zp_V = v_gpu[t].zp;
            vt.s_col_V = v_gpu[t].s_col;
            dequantize_v_tile(vt, v_ref.data() + t * G * D);
        }
    }
    for (std::size_t i = 0; i < k_out_h.size(); ++i)
        d2.max_ulp = std::max(d2.max_ulp, phasegate::bf16_ulp_distance(phasegate::bf16_bits(__bfloat162float(k_out_h[i])),
                                                                       phasegate::bf16_bits(k_ref[i])));
    for (std::size_t i = 0; i < v_out_h.size(); ++i)
        d2.max_ulp = std::max(d2.max_ulp, phasegate::bf16_ulp_distance(phasegate::bf16_bits(__bfloat162float(v_out_h[i])),
                                                                       phasegate::bf16_bits(v_ref[i])));
    std::vector<std::uint8_t> d2p2;
    push_bytes(d2p2, k_out_h.data(), k_out_h.size() * 2);
    push_bytes(d2p2, v_out_h.data(), v_out_h.size() * 2);
    d2.gpu_sha = Sha256::hex(Sha256::hash(d2p2.data(), d2p2.size()));
    constexpr long kTolTilesUlp = 64;
    d2.pass = (d2.max_ulp <= kTolTilesUlp);
    if (!d1.pass) d2.cascade = true;

    PhaseResult d3;
    std::vector<int> draft_tokens;
    try {
        if (!artifact_path.empty() && std::filesystem::exists(artifact_path)) {
            starlight::artifact::Reader reader(artifact_path);
            const auto* obj_head = reader.find("text/draft_head");
            const auto* obj_vocab = reader.find("text/draft_head_token_ids");
            if (obj_head && obj_vocab) {
                const auto* t_head = std::get_if<starlight::artifact::TensorDescriptor>(obj_head);
                const auto* t_vocab = std::get_if<starlight::artifact::TensorDescriptor>(obj_vocab);
                if (t_head && t_vocab && t_head->shape.size() == 2 &&
                    t_head->shape[0] == kDraftNumRows && t_head->shape[1] == kDraftHiddenDim) {
                    auto head_payload = reader.payload(*obj_head);
                    auto vocab_payload = reader.payload(*obj_vocab);

                    const auto* vocab_ids = reinterpret_cast<const std::int32_t*>(vocab_payload.data.data());

                    const std::size_t code_plane_bytes = (std::size_t)kDraftNumRows * 80 * 32;
                    const std::size_t scale_plane_bytes = (std::size_t)kDraftNumRows * 80 * 2;
                    const auto* codes_ptr = reinterpret_cast<const std::uint8_t*>(head_payload.data.data());
                    const auto* scales_ptr = reinterpret_cast<const std::uint16_t*>(head_payload.data.data() + code_plane_bytes);

                    DevBuf dev_h(kDraftHiddenDim * sizeof(__nv_bfloat16));
                    DevBuf dev_codes(code_plane_bytes);
                    DevBuf dev_scales(scale_plane_bytes);
                    DevBuf dev_logits(kDraftNumRows * sizeof(float));

                    cudaMemcpy(dev_h.data(), in.h_bf.data(), kDraftHiddenDim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
                    cudaMemcpy(dev_codes.data(), codes_ptr, code_plane_bytes, cudaMemcpyHostToDevice);
                    cudaMemcpy(dev_scales.data(), scales_ptr, scale_plane_bytes, cudaMemcpyHostToDevice);

                    const int threads_per_block = 256;
                    const int warps_per_block = threads_per_block / 32;
                    const int num_blocks = (kDraftNumRows + warps_per_block - 1) / warps_per_block;

                    draft_head_q4_gemv_kernel<<<num_blocks, threads_per_block>>>(
                        static_cast<const __nv_bfloat16*>(dev_h.data()),
                        static_cast<const std::uint8_t*>(dev_codes.data()),
                        static_cast<const std::uint16_t*>(dev_scales.data()),
                        static_cast<float*>(dev_logits.data()),
                        kDraftNumRows,
                        mutate_d3);
                    cudaDeviceSynchronize();

                    std::vector<float> gpu_logits(kDraftNumRows);
                    cudaMemcpy(gpu_logits.data(), dev_logits.data(), kDraftNumRows * sizeof(float), cudaMemcpyDeviceToHost);

                    std::vector<int> all_idx(kDraftNumRows);
                    for (int i = 0; i < kDraftNumRows; ++i) all_idx[i] = i;
                    std::partial_sort(all_idx.begin(), all_idx.begin() + 3, all_idx.end(),
                                     [&](int a, int b) { return gpu_logits[a] > gpu_logits[b]; });

                    for (int i = 0; i < 3; ++i) {
                        const int row = all_idx[i];
                        const int tok_id = (row < (int)t_vocab->shape[0]) ? vocab_ids[row] : row;
                        draft_tokens.push_back(tok_id);
                    }

                    float cpu_top_logit = 0.0f;
                    {
                        const int top_row = all_idx[0];
                        const std::uint8_t* row_c = codes_ptr + (std::size_t)top_row * 2560;
                        const std::uint16_t* row_s = scales_ptr + (std::size_t)top_row * 80;
                        for (int g = 0; g < 80; ++g) {
                            const float sc = __half2float(__ushort_as_half(row_s[g]));
                            const std::uint8_t* gc = row_c + g * 32;
                            const float* gh = in.h_f.data() + g * 64;
                            float gsum = 0.0f;
                            for (int b = 0; b < 32; ++b) {
                                const std::uint8_t byte = gc[b];
                                const int q0 = (static_cast<int>(byte & 0x0fu) ^ 0x08) - 0x08;
                                const int q1 = (static_cast<int>(byte >> 4) ^ 0x08) - 0x08;
                                gsum += static_cast<float>(q0) * gh[2 * b] + static_cast<float>(q1) * gh[2 * b + 1];
                            }
                            cpu_top_logit += gsum * sc;
                        }
                    }

                    double diff = std::abs(gpu_logits[all_idx[0]] - cpu_top_logit);
                    d3.max_ulp = phasegate::fp32_ulp_distance(gpu_logits[all_idx[0]], cpu_top_logit);
                    d3.max_rel = diff / (std::abs(cpu_top_logit) + 1e-12);
                    d3.gpu_sha = Sha256::hex(Sha256::hash(draft_tokens.data(), draft_tokens.size() * sizeof(int)));
                    d3.pass = (d3.max_rel <= 1e-4) && !mutate_d3;
                    if (!d1.pass || !d2.pass) d3.cascade = true;
                } else {
                    d3.status = "BLOCKED";
                    d3.reason = "model artifact tensor mismatch";
                }
            } else {
                d3.status = "BLOCKED";
                d3.reason = "model artifact missing (text/draft_head)";
            }
        } else {
            d3.status = "BLOCKED";
            d3.reason = "model artifact missing (W8G32/Q4 draft head)";
        }
    } catch (const std::exception& e) {
        d3.status = "BLOCKED";
        d3.reason = std::string("artifact read error: ") + e.what();
    }

    const int total_keys = ntiles_k * G;
    const int pos = total_keys - 1;
    constexpr float attn_scale = 1.0f / 16.0f;

    std::vector<float> scale_table((std::size_t)ntiles_k * kFieldsPerPage, 0.0f);
    for (int p = 0; p < ntiles_k; ++p) {
        float* T = scale_table.data() + (std::size_t)p * kFieldsPerPage;
        for (int d = 0; d < D; ++d) T[d] = k_gpu[p].s_col[d];
        for (int d = 0; d < D; ++d) T[256 + d] = k_gpu[p].zp[d];
        for (int j = 0; j < G; ++j) T[512 + j] = k_gpu[p].s_row[j];
        for (int d = 0; d < D; ++d) T[576 + d] = v_gpu[p].s_col[d];
        for (int j = 0; j < G; ++j) T[832 + j] = v_gpu[p].zp[j];
        for (int j = 0; j < G; ++j) T[1088 + j] = v_gpu[p].s_row[j];
    }

    for (auto& v : scale_table) { v = __half2float(__float2half(v)); }

    std::vector<std::uint8_t> all_k_codes(k_codes_bytes);
    std::vector<std::uint8_t> all_v_codes(v_codes_bytes);
    for (int p = 0; p < ntiles_k; ++p) {
        std::memcpy(all_k_codes.data() + (std::size_t)p * D * (G / 2), k_gpu[p].codes.data(), D * (G / 2));
        std::memcpy(all_v_codes.data() + (std::size_t)p * G * (D / 4), v_gpu[p].codes.data(), G * (D / 4));
    }

    std::vector<std::int32_t> block_table(ntiles_k);
    for (int p = 0; p < ntiles_k; ++p) block_table[p] = p;

    const auto cpu_art = compute_decode_cpu_reference(
        in.q_f.data(), all_k_codes.data(), all_v_codes.data(), scale_table.data(),
        block_table.data(), ntiles_k, pos, attn_scale);

    std::vector<float> gpu_scores(total_keys);
    std::vector<float> gpu_probs(total_keys);
    std::vector<float> gpu_acc(D);
    std::vector<__nv_bfloat16> gpu_out(D);

    {
        DevBuf dev_q(D * sizeof(__nv_bfloat16));
        DevBuf dev_pos(sizeof(std::int32_t));
        DevBuf dev_k_codes(k_codes_bytes);
        DevBuf dev_v_codes(v_codes_bytes);
        DevBuf dev_scales(scale_table.size() * sizeof(__half));
        DevBuf dev_bt(block_table.size() * sizeof(std::int32_t));
        DevBuf dev_scores(total_keys * sizeof(float));
        DevBuf dev_probs(total_keys * sizeof(float));
        DevBuf dev_acc(D * sizeof(float));
        DevBuf dev_out(D * sizeof(__nv_bfloat16));

        cudaMemcpy(dev_q.data(), in.q_bf.data(), D * 2, cudaMemcpyHostToDevice);
        std::int32_t h_pos = pos;
        cudaMemcpy(dev_pos.data(), &h_pos, sizeof(std::int32_t), cudaMemcpyHostToDevice);
        cudaMemcpy(dev_k_codes.data(), all_k_codes.data(), k_codes_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(dev_v_codes.data(), all_v_codes.data(), v_codes_bytes, cudaMemcpyHostToDevice);
        {
            std::vector<__half> scale_table_h(scale_table.size());
            for (std::size_t i = 0; i < scale_table.size(); ++i) {
                scale_table_h[i] = __float2half(scale_table[i]);
            }
            cudaMemcpy(dev_scales.data(), scale_table_h.data(),
                       scale_table_h.size() * sizeof(__half), cudaMemcpyHostToDevice);
        }
        cudaMemcpy(dev_bt.data(), block_table.data(), block_table.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice);

        const int smem_bytes = static_cast<int>(sizeof(starlight::ops::KvarnAttnShared));
        cudaFuncSetAttribute(phase_gate_decode_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             smem_bytes);
        phase_gate_decode_kernel<<<1, 256, smem_bytes>>>(
            static_cast<const __nv_bfloat16*>(dev_q.data()),
            static_cast<const std::int32_t*>(dev_pos.data()),
            attn_scale,
            static_cast<const std::uint8_t*>(dev_k_codes.data()),
            static_cast<const std::uint8_t*>(dev_v_codes.data()),
            static_cast<const float*>(dev_scales.data()),
            static_cast<const std::int32_t*>(dev_bt.data()),
            static_cast<float*>(dev_scores.data()),
            static_cast<float*>(dev_probs.data()),
            static_cast<float*>(dev_acc.data()),
            static_cast<__nv_bfloat16*>(dev_out.data()),
            ntiles_k, 0, 1, 1, ntiles_k, ntiles_k,
            mutate_d4, mutate_d5, mutate_d6, mutate_d7);

        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            std::printf("CUDA ERROR in phase_gate_decode_kernel: %s\n", cudaGetErrorString(err));
        }
        cudaMemcpy(gpu_scores.data(), dev_scores.data(), total_keys * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(gpu_probs.data(), dev_probs.data(), total_keys * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(gpu_acc.data(), dev_acc.data(), D * sizeof(float), cudaMemcpyDeviceToHost);
        cudaMemcpy(gpu_out.data(), dev_out.data(), D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    }

    PhaseResult d4;
    {
        double err2 = 0.0, ref2 = 0.0;
        for (int k = 0; k < total_keys; ++k) {
            d4.max_ulp = std::max(d4.max_ulp, phasegate::fp32_ulp_distance(gpu_scores[k], cpu_art.scores[k]));
            double e = static_cast<double>(gpu_scores[k]) - static_cast<double>(cpu_art.scores[k]);
            err2 += e * e;
            ref2 += static_cast<double>(cpu_art.scores[k]) * static_cast<double>(cpu_art.scores[k]);
        }
        d4.max_rel = std::sqrt(err2 / (ref2 + 1e-12));
        d4.gpu_sha = Sha256::hex(Sha256::hash(gpu_scores.data(), gpu_scores.size() * sizeof(float)));
        constexpr double kTolD4Rel = 1e-4;
        d4.pass = (d4.max_rel <= kTolD4Rel);
        if (!d1.pass || !d2.pass) d4.cascade = true;
    }

    PhaseResult d5;
    {
        double err2 = 0.0, ref2 = 0.0;
        for (int k = 0; k < total_keys; ++k) {
            d5.max_ulp = std::max(d5.max_ulp, phasegate::fp32_ulp_distance(gpu_probs[k], cpu_art.probs[k]));
            double e = static_cast<double>(gpu_probs[k]) - static_cast<double>(cpu_art.probs[k]);
            err2 += e * e;
            ref2 += static_cast<double>(cpu_art.probs[k]) * static_cast<double>(cpu_art.probs[k]);
        }
        d5.max_rel = std::sqrt(err2 / (ref2 + 1e-12));
        d5.gpu_sha = Sha256::hex(Sha256::hash(gpu_probs.data(), gpu_probs.size() * sizeof(float)));
        constexpr double kTolD5Rel = 1e-4;
        d5.pass = (d5.max_rel <= kTolD5Rel);
        if (!d1.pass || !d2.pass || !d4.pass) d5.cascade = true;
    }

    PhaseResult d6;
    {
        double err2 = 0.0, ref2 = 0.0;
        for (int d = 0; d < D; ++d) {
            d6.max_ulp = std::max(d6.max_ulp, phasegate::fp32_ulp_distance(gpu_acc[d], cpu_art.acc[d]));
            double e = static_cast<double>(gpu_acc[d]) - static_cast<double>(cpu_art.acc[d]);
            err2 += e * e;
            ref2 += static_cast<double>(cpu_art.acc[d]) * static_cast<double>(cpu_art.acc[d]);
        }
        d6.max_rel = std::sqrt(err2 / (ref2 + 1e-12));
        d6.gpu_sha = Sha256::hex(Sha256::hash(gpu_acc.data(), gpu_acc.size() * sizeof(float)));
        constexpr double kTolD6Rel = 1e-4;
        d6.pass = (d6.max_rel <= kTolD6Rel);
        if (!d1.pass || !d2.pass || !d4.pass || !d5.pass) d6.cascade = true;
    }

    PhaseResult d7;
    {
        for (int d = 0; d < D; ++d) {
            const std::uint16_t gpu_bits = phasegate::bf16_bits(__bfloat162float(gpu_out[d]));
            d7.max_ulp = std::max(d7.max_ulp, phasegate::bf16_ulp_distance(gpu_bits, cpu_art.out_bf[d]));
        }
        d7.gpu_sha = Sha256::hex(Sha256::hash(gpu_out.data(), gpu_out.size() * sizeof(__nv_bfloat16)));
        constexpr long kTolD7Ulp = 8;
        d7.pass = (d7.max_ulp <= kTolD7Ulp);
        if (!d1.pass || !d2.pass || !d4.pass || !d5.pass || !d6.pass) d7.cascade = true;
    }

    FILE* H = json_out ? stderr : stdout;
    std::fprintf(H, "starlight_phase_gate  (M1: full decode chain D1–D7 + D3 draft)\n");
    std::fprintf(H, "prompt_sha256 %s\n", in.sha_hex.c_str());
    std::fprintf(H, "ntiles K=%d V=%d  seed=0x%x\n", ntiles_k, ntiles_v, seed);
    std::fprintf(H, "%-6s %-9s %-18s  %s\n", "Phase", "Status", "sha256(first16)", "detail");

    {
        std::string d1st = d1.pass ? "PASS" : "FAIL";
        std::string d1det = "codes byte-diff=" + std::to_string(d1.byte_diff) +
                            ", scales max|D|=" + std::to_string(d1.max_ulp) + " ULP (tol " +
                            std::to_string(kTolScalesUlp) + ")";
        std::fprintf(H, "%-6s %-9s %-18s  %s\n", "D1", d1st.c_str(), first16(d1.gpu_sha).c_str(), d1det.c_str());

        std::string d2st = d2.cascade ? "CASCADE" : (d2.pass ? "PASS" : "FAIL");
        std::string d2det = "K/V bf16 max|D|=" + std::to_string(d2.max_ulp) + " ULP (tol " +
                            std::to_string(kTolTilesUlp) + ")" + (d2.cascade ? " (upstream D1 broken)" : "");
        std::fprintf(H, "%-6s %-9s %-18s  %s\n", "D2", d2st.c_str(), first16(d2.gpu_sha).c_str(), d2det.c_str());

        std::string d3st = (d3.status == "BLOCKED") ? "BLOCKED" : (d3.cascade ? "CASCADE" : (d3.pass ? "PASS" : "FAIL"));
        std::string d3sha = (d3.status == "BLOCKED") ? "----------------" : first16(d3.gpu_sha);
        std::string d3det;
        if (d3.status == "BLOCKED") {
            d3det = d3.reason;
        } else {
            std::string draft_str = "[";
            for (std::size_t i = 0; i < draft_tokens.size(); ++i) {
                draft_str += std::to_string(draft_tokens[i]);
                if (i + 1 < draft_tokens.size()) draft_str += ",";
            }
            draft_str += "]";
            char d3buf[128];
            std::snprintf(d3buf, sizeof(d3buf), "draft=%s, top max_rel=%.2e (tol 1e-4)%s",
                          draft_str.c_str(), d3.max_rel, d3.cascade ? " (upstream broken)" : "");
            d3det = d3buf;
        }
        std::fprintf(H, "%-6s %-9s %-18s  %s\n", "D3", d3st.c_str(), d3sha.c_str(), d3det.c_str());

        std::string d4st = d4.cascade ? "CASCADE" : (d4.pass ? "PASS" : "FAIL");
        char d4buf[128];
        std::snprintf(d4buf, sizeof(d4buf), "scores max|D|=%ld ULP, max_rel=%.2e (tol 1e-4)%s",
                      d4.max_ulp, d4.max_rel, d4.cascade ? " (upstream broken)" : "");
        std::fprintf(H, "%-6s %-9s %-18s  %s\n", "D4", d4st.c_str(), first16(d4.gpu_sha).c_str(), d4buf);

        std::string d5st = d5.cascade ? "CASCADE" : (d5.pass ? "PASS" : "FAIL");
        char d5buf[128];
        std::snprintf(d5buf, sizeof(d5buf), "probs max|D|=%ld ULP, max_rel=%.2e (tol 1e-4)%s",
                      d5.max_ulp, d5.max_rel, d5.cascade ? " (upstream broken)" : "");
        std::fprintf(H, "%-6s %-9s %-18s  %s\n", "D5", d5st.c_str(), first16(d5.gpu_sha).c_str(), d5buf);

        std::string d6st = d6.cascade ? "CASCADE" : (d6.pass ? "PASS" : "FAIL");
        char d6buf[128];
        std::snprintf(d6buf, sizeof(d6buf), "acc max|D|=%ld ULP, max_rel=%.2e (tol 1e-4)%s",
                      d6.max_ulp, d6.max_rel, d6.cascade ? " (upstream broken)" : "");
        std::fprintf(H, "%-6s %-9s %-18s  %s\n", "D6", d6st.c_str(), first16(d6.gpu_sha).c_str(), d6buf);

        std::string d7st = d7.cascade ? "CASCADE" : (d7.pass ? "PASS" : "FAIL");
        std::string d7det = "out bf16 max|D|=" + std::to_string(d7.max_ulp) + " ULP (tol " +
                            std::to_string(kTolD7Ulp) + ")" + (d7.cascade ? " (upstream broken)" : "");
        std::fprintf(H, "%-6s %-9s %-18s  %s\n", "D7", d7st.c_str(), first16(d7.gpu_sha).c_str(), d7det.c_str());

        std::fprintf(H, "%-6s %-9s %-18s  %s\n", "D8", "BLOCKED", "----------------", "requires multi-layer dual-GPU TP2 runtime");
        std::fprintf(H, "%-6s %-9s %-18s  %s\n", "D9", "BLOCKED", "----------------", "requires multi-layer dual-GPU TP2 runtime");
        std::fprintf(H, "%-6s %-9s %-18s  %s\n", "D10", "BLOCKED", "----------------", "requires multi-layer dual-GPU TP2 runtime");
    }

    if (!dump_dir.empty()) {
        auto write_phase = [&](const std::string& id, phasegate::DTypeCode dt,
                               const void* data_ptr, std::size_t nbytes) {
            PhaseArtifact a;
            a.dtype = dt;
            a.prompt_sha256_hi = in.sha_hi;
            a.data.assign(static_cast<const std::uint8_t*>(data_ptr),
                          static_cast<const std::uint8_t*>(data_ptr) + nbytes);
            const std::string path = dump_dir + "/phase_" + id + ".bin";
            if (!a.write(path)) std::fprintf(stderr, "warn: failed to write %s\n", path.c_str());
            else std::fprintf(H, "artifact %s\n", path.c_str());
        };
        write_phase("D1", phasegate::DTypeCode::u8, d1p.data(), d1p.size());
        write_phase("D2", phasegate::DTypeCode::bf16, d2p2.data(), d2p2.size());
        if (!draft_tokens.empty()) {
            write_phase("D3", phasegate::DTypeCode::u32codes, draft_tokens.data(), draft_tokens.size() * sizeof(int));
        }
        write_phase("D4", phasegate::DTypeCode::fp32, gpu_scores.data(), gpu_scores.size() * sizeof(float));
        write_phase("D5", phasegate::DTypeCode::fp32, gpu_probs.data(), gpu_probs.size() * sizeof(float));
        write_phase("D6", phasegate::DTypeCode::fp32, gpu_acc.data(), gpu_acc.size() * sizeof(float));
        write_phase("D7", phasegate::DTypeCode::bf16, gpu_out.data(), gpu_out.size() * sizeof(__nv_bfloat16));
    }

    if (json_out) {
        std::string d3_json;
        if (d3.status == "BLOCKED") {
            d3_json = "\"D3\":{\"status\":\"BLOCKED\",\"reason\":\"" + d3.reason + "\"}";
        } else {
            std::string dlist = "[";
            for (std::size_t i = 0; i < draft_tokens.size(); ++i) {
                dlist += std::to_string(draft_tokens[i]);
                if (i + 1 < draft_tokens.size()) dlist += ",";
            }
            dlist += "]";
            char buf[256];
            std::snprintf(buf, sizeof(buf), "\"D3\":{\"status\":\"%s\",\"gpu_sha256\":\"%s\",\"draft_tokens\":%s,\"max_rel\":%.3e}",
                          (d3.cascade ? "CASCADE" : (d3.pass ? "PASS" : "FAIL")),
                          d3.gpu_sha.c_str(), dlist.c_str(), d3.max_rel);
            d3_json = buf;
        }

        std::printf("{\"prompt_sha256\":\"%s\",\"ntiles_k\":%d,\"ntiles_v\":%d,\"seed\":\"0x%x\","
                    "\"D1\":{\"status\":\"%s\",\"gpu_sha256\":\"%s\",\"codes_byte_diff\":%ld,\"scales_max_ulp\":%ld},"
                    "\"D2\":{\"status\":\"%s\",\"gpu_sha256\":\"%s\",\"max_ulp\":%ld},"
                    "%s,"
                    "\"D4\":{\"status\":\"%s\",\"gpu_sha256\":\"%s\",\"max_ulp\":%ld,\"max_rel\":%.3e},"
                    "\"D5\":{\"status\":\"%s\",\"gpu_sha256\":\"%s\",\"max_ulp\":%ld,\"max_rel\":%.3e},"
                    "\"D6\":{\"status\":\"%s\",\"gpu_sha256\":\"%s\",\"max_ulp\":%ld,\"max_rel\":%.3e},"
                    "\"D7\":{\"status\":\"%s\",\"gpu_sha256\":\"%s\",\"max_ulp\":%ld},"
                    "\"D8\":{\"status\":\"BLOCKED\",\"reason\":\"requires multi-layer dual-GPU TP2 runtime\"},"
                    "\"D9\":{\"status\":\"BLOCKED\",\"reason\":\"requires multi-layer dual-GPU TP2 runtime\"},"
                    "\"D10\":{\"status\":\"BLOCKED\",\"reason\":\"requires multi-layer dual-GPU TP2 runtime\"}}\n",
                    in.sha_hex.c_str(), ntiles_k, ntiles_v, seed,
                    d1.pass ? "PASS" : "FAIL", d1.gpu_sha.c_str(), d1.byte_diff, d1.max_ulp,
                    d2.cascade ? "CASCADE" : (d2.pass ? "PASS" : "FAIL"), d2.gpu_sha.c_str(), d2.max_ulp,
                    d3_json.c_str(),
                    d4.cascade ? "CASCADE" : (d4.pass ? "PASS" : "FAIL"), d4.gpu_sha.c_str(), d4.max_ulp, d4.max_rel,
                    d5.cascade ? "CASCADE" : (d5.pass ? "PASS" : "FAIL"), d5.gpu_sha.c_str(), d5.max_ulp, d5.max_rel,
                    d6.cascade ? "CASCADE" : (d6.pass ? "PASS" : "FAIL"), d6.gpu_sha.c_str(), d6.max_ulp, d6.max_rel,
                    d7.cascade ? "CASCADE" : (d7.pass ? "PASS" : "FAIL"), d7.gpu_sha.c_str(), d7.max_ulp);
    }

    int rc = 0;
    bool d1_fail = !d1.pass;
    bool d2_fail = !d2.cascade && !d2.pass;
    bool d3_fail = (d3.status != "BLOCKED") && !d3.cascade && !d3.pass;
    bool d4_fail = !d4.cascade && !d4.pass;
    bool d5_fail = !d5.cascade && !d5.pass;
    bool d6_fail = !d6.cascade && !d6.pass;
    bool d7_fail = !d7.cascade && !d7.pass;

    if (!compare_file.empty()) {
        std::ifstream f(compare_file);
        std::string content((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        auto find_sha = [&](const std::string& section) -> std::string {
            auto s = content.find("\"" + section + "\"");
            if (s == std::string::npos) return "";
            const std::string key = "\"gpu_sha256\":\"";
            auto g = content.find(key, s);
            if (g == std::string::npos) return "";
            g += key.size();
            auto e = content.find('"', g);
            return content.substr(g, e - g);
        };
        auto check_baseline = [&](const std::string& name, const std::string& cur_sha, bool& fail_flag) {
            const std::string b = find_sha(name);
            if (!b.empty() && b != cur_sha) {
                std::fprintf(H, "DIVERGENCE %s: baseline=%s current=%s\n", name.c_str(), first16(b).c_str(), first16(cur_sha).c_str());
                fail_flag = true;
            }
        };
        check_baseline("D1", d1.gpu_sha, d1_fail);
        check_baseline("D2", d2.gpu_sha, d2_fail);
        if (d3.status != "BLOCKED") check_baseline("D3", d3.gpu_sha, d3_fail);
        check_baseline("D4", d4.gpu_sha, d4_fail);
        check_baseline("D5", d5.gpu_sha, d5_fail);
        check_baseline("D6", d6.gpu_sha, d6_fail);
        check_baseline("D7", d7.gpu_sha, d7_fail);

        if (!d1_fail && !d2_fail && !d3_fail && !d4_fail && !d5_fail && !d6_fail && !d7_fail) {
            std::fprintf(H, "baseline: OK (match %s)\n", compare_file.c_str());
        }
    }

    if (d1_fail) rc = 1;
    else if (d2_fail) rc = 2;
    else if (d3_fail) rc = 3;
    else if (d4_fail) rc = 4;
    else if (d5_fail) rc = 5;
    else if (d6_fail) rc = 6;
    else if (d7_fail) rc = 7;

    return rc;
}

int main(int argc, char** argv) {
    int ntiles_k = 16, ntiles_v = 16;
    std::uint32_t seed = 0x5eed;
    std::string artifact_path = "/media/alice/models/Qwen3.8-27B/Ninfer-original_b7e293b0.starlight";
    bool mutate_d2 = false, mutate_d3 = false, mutate_d4 = false, mutate_d5 = false, mutate_d6 = false, mutate_d7 = false;
    bool json_out = false;
    std::string dump_dir, compare_file;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--tiles") { ntiles_k = ntiles_v = std::atoi(next()); }
        else if (a == "--seed") { seed = (std::uint32_t)std::strtoul(next(), nullptr, 0); }
        else if (a == "--artifact") { artifact_path = next(); }
        else if (a == "--no-artifact") { artifact_path = ""; }
        else if (a == "--mutate-d2") { mutate_d2 = true; }
        else if (a == "--mutate-d3") { mutate_d3 = true; }
        else if (a == "--mutate-d4") { mutate_d4 = true; }
        else if (a == "--mutate-d5") { mutate_d5 = true; }
        else if (a == "--mutate-d6") { mutate_d6 = true; }
        else if (a == "--mutate-d7") { mutate_d7 = true; }
        else if (a == "--json") { json_out = true; }
        else if (a == "--dump-dir") { dump_dir = next(); }
        else if (a == "--compare") { compare_file = next(); }
        else if (a == "-h" || a == "--help") {
            std::printf("usage: starlight_phase_gate [--artifact PATH] [--tiles N] [--seed HEX] [--mutate-d2..d7] [--json] "
                        "[--dump-dir DIR] [--compare FILE]\n"
                        "  exit: 0=clean, 1=D1 fail, 2=D2 fail, 3=D3 fail, 4=D4 fail, 5=D5 fail, 6=D6 fail, 7=D7 fail\n");
            return 0;
        }
    }
    return run_phase_gate(ntiles_k, ntiles_v, seed, artifact_path,
                          mutate_d2, mutate_d3, mutate_d4, mutate_d5, mutate_d6, mutate_d7,
                          dump_dir, json_out, compare_file);
}
