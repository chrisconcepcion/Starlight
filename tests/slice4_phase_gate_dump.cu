#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_decode_slice4_kvarn.cuh"
#include "phase_gate_artifacts.h"

using namespace starlight::ops;
using phasegate::PhaseArtifact;
using phasegate::DTypeCode;
using phasegate::Sha256;
using G = Gqa27Geometry;

#define CUDA_CHECK(call) do { \
    cudaError_t _err = (call); \
    if (_err != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_err)); \
        std::exit(1); \
    } \
} while (0)

namespace {

constexpr int D        = 256;
constexpr int KVHeads  = 4;
constexpr int QHeads   = 24;
constexpr int Group    = 6;
constexpr int PageKeys = 64;
constexpr int KC       = 8192;
constexpr int VC       = 4096;
constexpr int SFields  = 1152;
constexpr int TokenTile = 4;
constexpr int WarpsPerCta = 4;
constexpr int Rows     = TokenTile * Group;
constexpr float kScale = 0.0625f;

struct PinnedSlice4 {
    std::vector<__nv_bfloat16> q_bf;
    std::vector<std::uint8_t> k_codes;
    std::vector<std::uint8_t> v_codes;
    std::vector<float> scales;
    std::vector<__nv_bfloat16> tail_k;
    std::vector<__nv_bfloat16> tail_v;
    std::vector<__nv_bfloat16> tail_k_norm;
    std::vector<__nv_bfloat16> tail_v_norm;
    std::vector<std::int32_t> block_table;
    std::vector<std::int32_t> pos;
    std::uint64_t sha_hi = 0;
    std::string sha_hex;
};

PinnedSlice4 make_pinned(std::uint32_t seed, int npages, int tail_count, bool perm73, bool pos_mtp) {
    PinnedSlice4 p;
    p.q_bf.resize((std::size_t)TokenTile * QHeads * D);
    p.k_codes.resize((std::size_t)npages * KVHeads * KC);
    p.v_codes.resize((std::size_t)npages * KVHeads * VC);
    p.scales.resize((std::size_t)npages * KVHeads * SFields);
    p.tail_k.resize((std::size_t)PageKeys * D * KVHeads);
    p.tail_v.resize((std::size_t)PageKeys * D * KVHeads);
    p.tail_k_norm.resize((std::size_t)PageKeys * D);
    p.tail_v_norm.resize((std::size_t)PageKeys * D);
    p.block_table.resize((std::size_t)npages);
    p.pos.resize((std::size_t)TokenTile);

    std::uint64_t s = seed ? seed : 0x5eedULL;
    auto next_f = [&s]() -> float {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) * (2.0 / 16777216.0) - 1.0);
    };
    auto next_u8 = [&s]() -> std::uint8_t {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint8_t>((s >> 33) & 0xFF);
    };

    for (auto& x : p.q_bf) x = __float2bfloat16(next_f());
    for (auto& x : p.k_codes) x = next_u8();
    for (auto& x : p.v_codes) x = next_u8();
    for (int p_idx = 0; p_idx < npages; ++p_idx) {
        for (int h = 0; h < KVHeads; ++h) {
            float* sp = p.scales.data() + (p_idx * KVHeads + h) * SFields;
            for (int d = 0; d < 256; ++d) sp[d] = std::abs(next_f()) * 0.5f + 0.01f;
            for (int d = 0; d < 256; ++d) sp[256 + d] = next_f() * 0.4f;
            for (int j = 0; j < 64; ++j) sp[512 + j] = std::abs(next_f()) * 0.4f + 0.05f;
            for (int d = 0; d < 256; ++d) sp[576 + d] = std::abs(next_f()) * 0.5f + 0.01f;
            for (int d = 0; d < 256; ++d) sp[832 + d] = next_f() * 0.4f;
            for (int j = 0; j < 64; ++j) sp[1088 + j] = std::abs(next_f()) * 0.4f + 0.05f;
        }
    }
    for (auto& x : p.tail_k_norm) x = __float2bfloat16(next_f());
    for (auto& x : p.tail_v_norm) x = __float2bfloat16(next_f());

    for (int h = 0; h < KVHeads; ++h) {
        for (int ti = 0; ti < PageKeys; ++ti) {
            for (int d = 0; d < D; ++d) {
                const auto k_val = (h == 0) ? p.tail_k_norm[ti * D + d] : __float2bfloat16(next_f());
                const auto v_val = (h == 0) ? p.tail_v_norm[ti * D + d] : __float2bfloat16(next_f());
                p.tail_k[ti + PageKeys * (d + D * h)] = k_val;
                p.tail_v[d + D * (ti + PageKeys * h)] = v_val;
            }
        }
    }

    for (int i = 0; i < npages; ++i) {
        p.block_table[i] = perm73 ? static_cast<std::int32_t>((i * 7 + 3) % npages) : i;
    }
    const int total_keys = npages * PageKeys + tail_count;
    for (int t = 0; t < TokenTile; ++t) {
        p.pos[t] = pos_mtp ? (total_keys - TokenTile + t) : (total_keys - 1);
    }

    auto d = Sha256::hash(p.k_codes.data(), p.k_codes.size());
    p.sha_hex = Sha256::hex(d);
    p.sha_hi = (static_cast<std::uint64_t>(d[0]) << 56) | (static_cast<std::uint64_t>(d[1]) << 48) |
               (static_cast<std::uint64_t>(d[2]) << 40) | (static_cast<std::uint64_t>(d[3]) << 32) |
               (static_cast<std::uint64_t>(d[4]) << 24) | (static_cast<std::uint64_t>(d[5]) << 16) |
               (static_cast<std::uint64_t>(d[6]) << 8)  | d[7];
    return p;
}

struct DevPtr {
    void* ptr = nullptr;
    explicit DevPtr(std::size_t bytes) { if (bytes) CUDA_CHECK(cudaMalloc(&ptr, bytes)); }
    ~DevPtr() { if (ptr) cudaFree(ptr); }
    template<typename T> T* as() { return static_cast<T*>(ptr); }
};

}

int main(int argc, char** argv) {
    std::string dump_dir = "phase_dump";
    int npages = 16;
    int tail_count = 0;
    std::uint32_t seed = 0x5eed;
    bool mutate_t = false;
    bool mutate_q = false;
    bool mutate_d1 = false;
    bool mutate_d4 = false;
    bool mutate_d5 = false;
    bool mutate_d6 = false;
    bool mutate_d7 = false;
    bool perm73 = false;
    bool pos_mtp = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dump-dir" && i + 1 < argc) dump_dir = argv[++i];
        else if (arg == "--pages" && i + 1 < argc) npages = std::stoi(argv[++i]);
        else if (arg == "--tail" && i + 1 < argc) tail_count = std::stoi(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoul(argv[++i]);
        else if (arg == "--mutate-t") mutate_t = true;
        else if (arg == "--mutate-q") mutate_q = true;
        else if (arg == "--mutate-d1") mutate_d1 = true;
        else if (arg == "--mutate-d4") mutate_d4 = true;
        else if (arg == "--mutate-d5") mutate_d5 = true;
        else if (arg == "--mutate-d6") mutate_d6 = true;
        else if (arg == "--mutate-d7") mutate_d7 = true;
        else if (arg == "--block-table-perm73") perm73 = true;
        else if (arg == "--pos-mode-mtp") pos_mtp = true;
    }

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("[slice4_dump] SKIP: no CUDA device present (exit 77)\n");
        return 77;
    }

    std::filesystem::create_directories(dump_dir);
    auto pinned = make_pinned(seed, npages, tail_count, perm73, pos_mtp);
    const int total_keys = npages * PageKeys + tail_count;

    {
        PhaseArtifact art;
        art.dtype = DTypeCode::fp32;
        art.prompt_sha256_hi = pinned.sha_hi;
        std::vector<float> t_data((std::size_t)npages * SFields);
        for (int p = 0; p < npages; ++p) {
            for (int f = 0; f < SFields; ++f) {
                t_data[p * SFields + f] = pinned.scales[p * KVHeads * SFields + f];
            }
        }
        if (mutate_t && !t_data.empty()) t_data[0] += 5.0f;
        const auto* ptr = reinterpret_cast<const std::uint8_t*>(t_data.data());
        art.data.assign(ptr, ptr + t_data.size() * sizeof(float));
        art.write(dump_dir + "/phase_T.bin");
    }

    {
        PhaseArtifact art;
        art.dtype = DTypeCode::bf16;
        art.prompt_sha256_hi = pinned.sha_hi;
        std::vector<__nv_bfloat16> tail_data;
        if (tail_count > 0) {
            tail_data.resize((std::size_t)tail_count * D * 2);
            for (int i = 0; i < tail_count * D; ++i) {
                tail_data[i] = pinned.tail_k_norm[i];
                tail_data[tail_count * D + i] = pinned.tail_v_norm[i];
            }
        }
        const auto* ptr = reinterpret_cast<const std::uint8_t*>(tail_data.data());
        art.data.assign(ptr, ptr + tail_data.size() * sizeof(__nv_bfloat16));
        art.write(dump_dir + "/phase_tail.bin");
    }

    {
        PhaseArtifact art;
        art.dtype = DTypeCode::u8;
        art.prompt_sha256_hi = pinned.sha_hi;
        std::vector<std::uint8_t> d1_codes;
        d1_codes.reserve((std::size_t)npages * (KC + VC));
        for (int p = 0; p < npages; ++p) {
            const auto* k_ptr = pinned.k_codes.data() + p * KVHeads * KC;
            const auto* v_ptr = pinned.v_codes.data() + p * KVHeads * VC;
            d1_codes.insert(d1_codes.end(), k_ptr, k_ptr + KC);
            d1_codes.insert(d1_codes.end(), v_ptr, v_ptr + VC);
        }
        if (mutate_d1 && !d1_codes.empty()) d1_codes[0] ^= 0xFF;
        art.data = std::move(d1_codes);
        art.write(dump_dir + "/phase_D1.bin");
    }

    const int splits = 1;
    const std::size_t acc_n = (std::size_t)D * QHeads * TokenTile * splits;
    const std::size_t stat_n = (std::size_t)QHeads * TokenTile * splits;
    const std::size_t score_n = (std::size_t)Rows * total_keys;

    DevPtr dq(pinned.q_bf.size() * sizeof(__nv_bfloat16));
    DevPtr dpos(pinned.pos.size() * sizeof(std::int32_t));
    DevPtr dkc(pinned.k_codes.size());
    DevPtr dvc(pinned.v_codes.size());
    DevPtr ds(pinned.scales.size() * sizeof(float));
    DevPtr dbt(pinned.block_table.size() * sizeof(std::int32_t));
    DevPtr dtk(pinned.tail_k.size() * sizeof(__nv_bfloat16));
    DevPtr dtv(pinned.tail_v.size() * sizeof(__nv_bfloat16));
    DevPtr dacc(acc_n * sizeof(__nv_bfloat16));
    DevPtr dm(stat_n * sizeof(float));
    DevPtr dl(stat_n * sizeof(float));
    DevPtr dout((std::size_t)QHeads * TokenTile * D * sizeof(__nv_bfloat16));

    DevPtr d_dump_q((std::size_t)Rows * D * sizeof(__nv_bfloat16));
    DevPtr d_dump_scores(score_n * sizeof(float));
    DevPtr d_dump_probs(score_n * sizeof(float));

    CUDA_CHECK(cudaMemcpy(dq.ptr, pinned.q_bf.data(), pinned.q_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dpos.ptr, pinned.pos.data(), pinned.pos.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dkc.ptr, pinned.k_codes.data(), pinned.k_codes.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dvc.ptr, pinned.v_codes.data(), pinned.v_codes.size(), cudaMemcpyHostToDevice));
    {
        std::vector<__half> sc_h(pinned.scales.size());
        for (std::size_t i = 0; i < sc_h.size(); ++i) sc_h[i] = __float2half(pinned.scales[i]);
        CUDA_CHECK(cudaMemcpy(ds.ptr, sc_h.data(), sc_h.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }
    CUDA_CHECK(cudaMemcpy(dbt.ptr, pinned.block_table.data(), pinned.block_table.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtk.ptr, pinned.tail_k.data(), pinned.tail_k.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dtv.ptr, pinned.tail_v.data(), pinned.tail_v.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    auto* kern = gqa_decode_slice4_kvarn_kernel<G, TokenTile, WarpsPerCta, false, false>;
    constexpr int kDynBytes = 32 * D * (int)sizeof(float);
    CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynBytes));

    dim3 grid(KVHeads, splits, 1);
    kern<<<grid, WarpsPerCta * 32, kDynBytes, 0>>>(
        dq.as<const __nv_bfloat16>(),
        dpos.as<const std::int32_t>(),
        dkc.as<const std::uint8_t>(),
        dvc.as<const std::uint8_t>(),
        ds.as<const float>(),
        SFields, npages,
        dbt.as<const std::int32_t>(),
        nullptr, nullptr,
        npages, TokenTile, TokenTile, 0, total_keys, kScale,
        dtk.as<const __nv_bfloat16>(),
        dtv.as<const __nv_bfloat16>(),
        npages, tail_count,
        nullptr, nullptr, 0,
        dacc.as<__nv_bfloat16>(),
        dm.as<float>(),
        dl.as<float>(),
        d_dump_scores.as<float>(),
        d_dump_probs.as<float>(),
        d_dump_q.as<__nv_bfloat16>(),
        static_cast<std::uint8_t*>(nullptr), static_cast<__nv_bfloat16*>(nullptr), 0, false);
    CUDA_CHECK(cudaDeviceSynchronize());

    {
        PhaseArtifact art;
        art.dtype = DTypeCode::bf16;
        art.prompt_sha256_hi = pinned.sha_hi;
        std::vector<__nv_bfloat16> q_staged((std::size_t)Rows * D);
        CUDA_CHECK(cudaMemcpy(q_staged.data(), d_dump_q.ptr, q_staged.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        if (mutate_q && !q_staged.empty()) {
            q_staged[0] = __float2bfloat16(__bfloat162float(q_staged[0]) + 5.0f);
        }
        const auto* ptr = reinterpret_cast<const std::uint8_t*>(q_staged.data());
        art.data.assign(ptr, ptr + q_staged.size() * sizeof(__nv_bfloat16));
        art.write(dump_dir + "/phase_Q.bin");
    }

    {
        PhaseArtifact art;
        art.dtype = DTypeCode::fp32;
        art.prompt_sha256_hi = pinned.sha_hi;
        std::vector<float> d4_scores(score_n);
        CUDA_CHECK(cudaMemcpy(d4_scores.data(), d_dump_scores.ptr, score_n * sizeof(float), cudaMemcpyDeviceToHost));
        if (mutate_d4 && !d4_scores.empty()) d4_scores[0] += 10.0f;
        const auto* ptr = reinterpret_cast<const std::uint8_t*>(d4_scores.data());
        art.data.assign(ptr, ptr + d4_scores.size() * sizeof(float));
        art.write(dump_dir + "/phase_D4.bin");
    }

    {
        PhaseArtifact art;
        art.dtype = DTypeCode::fp32;
        art.prompt_sha256_hi = pinned.sha_hi;
        std::vector<float> d5_probs(score_n);
        CUDA_CHECK(cudaMemcpy(d5_probs.data(), d_dump_probs.ptr, score_n * sizeof(float), cudaMemcpyDeviceToHost));
        if (mutate_d5 && !d5_probs.empty()) d5_probs[0] += 0.5f;
        const auto* ptr = reinterpret_cast<const std::uint8_t*>(d5_probs.data());
        art.data.assign(ptr, ptr + d5_probs.size() * sizeof(float));
        art.write(dump_dir + "/phase_D5.bin");
    }

    {
        PhaseArtifact art;
        art.dtype = DTypeCode::fp32;
        art.prompt_sha256_hi = pinned.sha_hi;
        std::vector<__nv_bfloat16> gpu_acc(acc_n);
        CUDA_CHECK(cudaMemcpy(gpu_acc.data(), dacc.ptr, acc_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        std::vector<float> d6_acc((std::size_t)Rows * D);
        for (int r = 0; r < Rows; ++r) {
            int tok = r / Group;
            int qh = r % Group;
            for (int d = 0; d < D; ++d) {
                const std::size_t idx = (std::size_t)d + (std::size_t)D * (qh + QHeads * tok);
                d6_acc[r * D + d] = __bfloat162float(gpu_acc[idx]);
            }
        }
        if (mutate_d6 && !d6_acc.empty()) d6_acc[0] += 5.0f;
        const auto* ptr = reinterpret_cast<const std::uint8_t*>(d6_acc.data());
        art.data.assign(ptr, ptr + d6_acc.size() * sizeof(float));
        art.write(dump_dir + "/phase_D6.bin");
    }

    constexpr int kDChunk = 64;
    dim3 rgrid(QHeads, (D + kDChunk - 1) / kDChunk, TokenTile * 1);
    gqa_attention_small_t_reduce_output_kernel<G, kDChunk, false, false, false, false>
        <<<rgrid, 256, 0, 0>>>(
            dacc.as<const __nv_bfloat16>(),
            dm.as<const float>(),
            dl.as<const float>(),
            dpos.as<const std::int32_t>(),
            nullptr,
            TokenTile, TokenTile, 0, 1, splits,
            dout.as<__nv_bfloat16>());
    CUDA_CHECK(cudaDeviceSynchronize());

    {
        PhaseArtifact art;
        art.dtype = DTypeCode::bf16;
        art.prompt_sha256_hi = pinned.sha_hi;
        std::vector<__nv_bfloat16> gpu_out((std::size_t)QHeads * TokenTile * D);
        CUDA_CHECK(cudaMemcpy(gpu_out.data(), dout.ptr, gpu_out.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        std::vector<__nv_bfloat16> d7_out((std::size_t)Rows * D);
        for (int r = 0; r < Rows; ++r) {
            int tok = r / Group;
            int qh = r % Group;
            for (int d = 0; d < D; ++d) {
                d7_out[r * D + d] = gpu_out[tok * QHeads * D + qh * D + d];
            }
        }
        if (mutate_d7 && !d7_out.empty()) {
            d7_out[0] = __float2bfloat16(__bfloat162float(d7_out[0]) + 1.0f);
        }
        const auto* ptr = reinterpret_cast<const std::uint8_t*>(d7_out.data());
        art.data.assign(ptr, ptr + d7_out.size() * sizeof(__nv_bfloat16));
        art.write(dump_dir + "/phase_D7.bin");
    }

    std::printf("[slice4_dump] successfully emitted ALL 8 artifacts from GPU kernel into %s\n", dump_dir.c_str());
    return 0;
}
