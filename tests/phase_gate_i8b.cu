#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_decode_bf16.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"
#include "ops/kernel/gqa_decode_slice3_i8_v2.cuh"
#include "ops/kernel/gqa_decode_slice5_i4.cuh"
#include "phase_gate_artifacts.h"
#include "phase_gate_pinned_input.h"
#include "phase_gate_prefill.cuh"

using namespace starlight::ops;
using phasegate::Sha256;
using phasegate::PhaseArtifact;
using phasegate::DTypeCode;
using phasegate::PinnedInputCpu;
using G = Gqa27Geometry;

namespace {

constexpr int D        = kGqaHeadDim;
constexpr int KVHeads  = G::KVHeads;
constexpr int QHeads   = G::QHeads;
constexpr int PageKeys = (1 << kPagedKVPageShift);
constexpr int Groups   = kGqaKvQuantGroups;
constexpr int GroupDim = kGqaKvQuantGroup;

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t _err = (call);                                             \
        if (_err != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(_err));                  \
            std::exit(1);                                                      \
        }                                                                      \
    } while (0)

struct DevBuf {
    void* p = nullptr;
    std::size_t sz = 0;
    explicit DevBuf(std::size_t bytes) : sz(bytes) {
        if (bytes) CUDA_CHECK(cudaMalloc(&p, bytes));
    }
    ~DevBuf() { if (p) cudaFree(p); }
    void* data() { return p; }
    void fill_zero() { if (p && sz) CUDA_CHECK(cudaMemset(p, 0, sz)); }
};

enum class I8Route { kUnified, kShipped };
inline I8Route i8_decode_route() {
    static const I8Route route = [] {
        const char* e = std::getenv("STARLIGHT_I8_DECODE");
        const I8Route r =
            (e != nullptr && std::string(e) == "shipped") ? I8Route::kShipped
                                                         : I8Route::kUnified;
        std::fprintf(stderr, "[i8-decode-route] %s (STARLIGHT_I8_DECODE=%s)\n",
                     r == I8Route::kShipped ? "shipped" : "unified",
                     e ? e : "<unset>");
        return r;
    }();
    return route;
}

std::int64_t code_off(int page, int kv_head, int d, int off) {
    return 256 * PageKeys * (kv_head + KVHeads * page) + 256 * off + d;
}
std::int64_t scale_off(int page, int kv_head, int grp, int off) {
    return 4 * PageKeys * (kv_head + KVHeads * page) + 4 * off + grp;
}

constexpr int CodeRow = D / 2;

std::int64_t i4_code_byte_off(int page, int kv_head, int byte_idx, int off) {
    return static_cast<std::int64_t>(CodeRow) * PageKeys * (kv_head + KVHeads * page) +
           static_cast<std::int64_t>(CodeRow) * off + byte_idx;
}

std::int8_t quant_code(float x, float inv_scale) {
    if (inv_scale == 0.0f) return 0;
    int q = static_cast<int>(std::rint(x * inv_scale));
    return static_cast<std::int8_t>(q > 127 ? 127 : (q < -127 ? -127 : q));
}

std::int8_t quant_code_i4(float x, float inv_scale) {
    if (inv_scale == 0.0f) return 0;
    int q = static_cast<int>(std::rint(x * inv_scale));
    return static_cast<std::int8_t>(q > 7 ? 7 : (q < -7 ? -7 : q));
}

std::uint8_t pack_i4_pair(std::int8_t lo, std::int8_t hi) {
    return static_cast<std::uint8_t>(((static_cast<unsigned>(hi) & 0xFu) << 4) |
                                     (static_cast<unsigned>(lo) & 0xFu));
}

int nib_i4(std::uint8_t byte, int idx) {
    int n = (idx == 0) ? static_cast<int>(byte & 0xFu) : static_cast<int>(byte >> 4);
    return (n ^ 8) - 8;
}

std::string first16(const std::string& s) {
    return s.size() >= 16 ? s.substr(0, 16) : s;
}

std::int32_t i8_split_count(int window, int tokens) {
    if (tokens == 5 && window > 128 && window <= 512) {
        return div_up(window, 32 / G::DecodeSplitScale);
    }
    if (tokens == 6 && window > 128 && window <= 160) {
        return div_up(window, 24 / G::DecodeSplitScale);
    }
    if (tokens == 6 && window > 5000 && window <= 8198) {
        const std::int32_t splits   = div_up(window, 192 / G::DecodeSplitScale);
        constexpr std::int32_t kMin = 4 * G::DecodeSplitScale;
        constexpr std::int32_t kMax = 42 * G::DecodeSplitScale;
        const std::int32_t clamped  = (splits > kMin) ? splits : kMin;
        return (clamped < kMax) ? clamped : kMax;
    }
    if (window <= 0) return G::DecodeSplits;
    constexpr std::int32_t kMinSplits = 4 * G::DecodeSplitScale;
    std::int32_t splits = kMinSplits;
    const auto include_tier = [&](std::int32_t window_limit, std::int32_t target_keys_per_split) {
        const std::int32_t tier_window = (window < window_limit) ? window : window_limit;
        if (tier_window > 0) {
            const std::int32_t tier_splits = div_up(tier_window, target_keys_per_split);
            splits = (splits > tier_splits) ? splits : tier_splits;
        }
    };
    include_tier(4096, 64 / G::DecodeSplitScale);
    if (window > 4096) include_tier(8198, 128 / G::DecodeSplitScale);
    if (window > 8198) include_tier(16390, 256 / G::DecodeSplitScale);
    if (window > 16390) {
        const std::int32_t tier_splits = div_up(window, 480 / G::DecodeSplitScale);
        splits = (splits > tier_splits) ? splits : tier_splits;
    }
    return splits < G::DecodeSplits ? splits : G::DecodeSplits;
}

std::int32_t bf16_split_count(int window, int ) {
    return i8_split_count(window, 1);
}

}

int main(int argc, char** argv) {
    int ntiles = 16;
    std::uint32_t seed = 0x5eed;
    std::string kv_dtype = "i8";
    std::string mode = "decode";
    bool mutate_1 = false, mutate_2 = false, mutate_3 = false;
    bool mutate_4 = false, mutate_5 = false, mutate_6 = false, mutate_7 = false;
    bool mutate_mask = false;
    bool json_out = false;
    std::string dump_dir;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--kv-dtype") { kv_dtype = next(); }
        else if (a == "--mode") { mode = next(); }
        else if (a == "--tiles") { ntiles = std::atoi(next()); }
        else if (a == "--seed") { seed = static_cast<std::uint32_t>(std::strtoul(next(), nullptr, 0)); }
        else if (a == "--mutate-i1" || a == "--mutate-b1" || a == "--mutate-c1" || a == "--mutate-p1" || a == "--mutate-1") { mutate_1 = true; }
        else if (a == "--mutate-i2" || a == "--mutate-b2" || a == "--mutate-c2" || a == "--mutate-p2" || a == "--mutate-2") { mutate_2 = true; }
        else if (a == "--mutate-i3" || a == "--mutate-b3" || a == "--mutate-c3" || a == "--mutate-p3" || a == "--mutate-3") { mutate_3 = true; }
        else if (a == "--mutate-i4" || a == "--mutate-b4" || a == "--mutate-c4" || a == "--mutate-p4" || a == "--mutate-4") { mutate_4 = true; }
        else if (a == "--mutate-i5" || a == "--mutate-b5" || a == "--mutate-c5" || a == "--mutate-p5" || a == "--mutate-5") { mutate_5 = true; }
        else if (a == "--mutate-i6" || a == "--mutate-b6" || a == "--mutate-c6" || a == "--mutate-p6" || a == "--mutate-6") { mutate_6 = true; }
        else if (a == "--mutate-i7" || a == "--mutate-b7" || a == "--mutate-c7" || a == "--mutate-p7" || a == "--mutate-7") { mutate_7 = true; }
        else if (a == "--mutate-mask" || a == "--mutate-verify-mask") { mutate_mask = true; }
        else if (a == "--json") { json_out = true; }
        else if (a == "--dump-dir") { dump_dir = next(); }
        else if (a == "-h" || a == "--help" || a == "--contract") {
            std::printf("Usage: starlight_phase_gate_i8b [options]\n"
                        "  --kv-dtype <i8|bf16|i4|q4_0|kvarn> KV cache dtype (default: i8)\n"
                        "  --mode <decode|prefill>    Gate mode (default: decode)\n"
                        "  --tiles <N>                Tile count (default: 16)\n"
                        "  --seed <S>                 Input seed (default: 0x5eed)\n"
                        "  --mutate-i1..i7            Inject mutation into phase I1..I7 / B1..B7 / C1..C7\n"
                        "  --mutate-c1..c7            Inject mutation into phase C1..C7\n"
                        "  --mutate-p1..p7            Inject mutation into prefill phase P1..P7\n"
                        "  --mutate-mask              Inject mutation into MTP verify causal mask\n"
                        "  --dump-dir <dir>           Directory to save PHS1 artifacts\n"
                        "  --json                     Output machine-readable JSON\n"
                        "EXIT-CONTRACT: 0=PASS; 1=FAIL_P1; 2=FAIL_P2; 3=FAIL_P3; 4=FAIL_P4; 5=FAIL_P5; 6=FAIL_P6; 7=FAIL_P7\n"
                        "PASS-SET: 0\n");
            return 0;
        }
    }

    const bool is_i8 = (kv_dtype == "i8");
    const bool is_bf16 = (kv_dtype == "bf16");
    const bool is_i4 = (kv_dtype == "i4" || kv_dtype == "q4_0");
    const bool is_kvarn = (kv_dtype == "kvarn");
    if (!is_i8 && !is_bf16 && !is_i4 && !is_kvarn) {
        std::fprintf(stderr, "Unknown --kv-dtype '%s' (expected i8, bf16, i4, q4_0, or kvarn)\n", kv_dtype.c_str());
        return 1;
    }

    if (mode == "prefill") {
        int mut_p = 0;
        if (mutate_1) mut_p = 1;
        else if (mutate_2) mut_p = 2;
        else if (mutate_3) mut_p = 3;
        else if (mutate_4) mut_p = 4;
        else if (mutate_5) mut_p = 5;
        else if (mutate_6) mut_p = 6;
        else if (mutate_7) mut_p = 7;
        return starlight::ops::prefill_gate::run_prefill_gate(kv_dtype, mut_p, dump_dir);
    }

    if (is_i8) {
        std::fprintf(stderr, "[i8-mtp-verify-route] small_t_tc_partial (production, TokenTile=5, Masked=true)\n");
    } else if (is_i4) {
        std::fprintf(stderr, "[i4-mtp-verify-route] small_t_tc_partial (production, TokenTile=5, Masked=true)\n");
    } else {
        std::fprintf(stderr, "[bf16-mtp-verify-route] small_t_tc_partial (production, TokenTile=5, Masked=true)\n");
    }

    const auto start_wall = std::chrono::steady_clock::now();

    const int tokens = ntiles * PageKeys;
    const int num_pages = ntiles;
    const int capacity = tokens;
    const float scale = 0.1f;

    const auto in = PinnedInputCpu::make(seed, ntiles, ntiles);

    std::vector<__nv_bfloat16> h_in_k(static_cast<std::size_t>(tokens) * KVHeads * D);
    std::vector<__nv_bfloat16> h_in_v(static_cast<std::size_t>(tokens) * KVHeads * D);

    for (int t = 0; t < tokens; ++t) {
        int tile_k = t / PageKeys, key_in_tile = t % PageKeys;
        for (int h = 0; h < KVHeads; ++h) {
            for (int d = 0; d < D; ++d) {
                std::size_t k_src = static_cast<std::size_t>(tile_k) * D * PageKeys + d * PageKeys + key_in_tile;
                std::size_t v_src = static_cast<std::size_t>(tile_k) * PageKeys * D + key_in_tile * D + d;

                std::uint16_t k_val = in.k_bf[k_src % in.k_bf.size()];
                std::uint16_t v_val = in.v_bf[v_src % in.v_bf.size()];

                h_in_k[d + D * (h + KVHeads * t)] = *reinterpret_cast<const __nv_bfloat16*>(&k_val);
                h_in_v[d + D * (h + KVHeads * t)] = *reinterpret_cast<const __nv_bfloat16*>(&v_val);
            }
        }
    }

    constexpr int kVerifyTokens = 5;
    std::vector<__nv_bfloat16> h_q(static_cast<std::size_t>(kVerifyTokens) * QHeads * D);
    for (std::size_t i = 0; i < h_q.size(); ++i) {
        std::uint16_t qv = in.q_bf[i % in.q_bf.size()];
        h_q[i] = *reinterpret_cast<const __nv_bfloat16*>(&qv);
    }

    DevBuf d_in_k(h_in_k.size() * sizeof(__nv_bfloat16));
    DevBuf d_in_v(h_in_v.size() * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_in_k.data(), h_in_k.data(), d_in_k.sz, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_in_v.data(), h_in_v.data(), d_in_v.sz, cudaMemcpyHostToDevice));

    DevBuf d_q(h_q.size() * sizeof(__nv_bfloat16));
    CUDA_CHECK(cudaMemcpy(d_q.data(), h_q.data(), d_q.sz, cudaMemcpyHostToDevice));

    std::vector<std::int32_t> h_bt(num_pages);
    for (int p = 0; p < num_pages; ++p) h_bt[p] = p;
    DevBuf d_bt(h_bt.size() * sizeof(std::int32_t));
    CUDA_CHECK(cudaMemcpy(d_bt.data(), h_bt.data(), d_bt.sz, cudaMemcpyHostToDevice));

    std::int32_t zero = 0;
    DevBuf d_row(sizeof(std::int32_t));
    CUDA_CHECK(cudaMemcpy(d_row.data(), &zero, sizeof(std::int32_t), cudaMemcpyHostToDevice));

    constexpr int splits = 1;
    DevBuf d_acc(static_cast<std::size_t>(QHeads) * kVerifyTokens * D * splits * sizeof(__nv_bfloat16));
    DevBuf d_m(static_cast<std::size_t>(QHeads) * kVerifyTokens * splits * sizeof(float));
    DevBuf d_l(static_cast<std::size_t>(QHeads) * kVerifyTokens * splits * sizeof(float));
    DevBuf d_out(static_cast<std::size_t>(QHeads) * kVerifyTokens * D * sizeof(__nv_bfloat16));
    d_acc.fill_zero(); d_m.fill_zero(); d_l.fill_zero(); d_out.fill_zero();

    DevBuf d_dump_v_dequant(static_cast<std::size_t>(tokens) * D * sizeof(__nv_bfloat16));
    DevBuf d_dump_scores(static_cast<std::size_t>(tokens) * sizeof(float));
    DevBuf d_dump_probs(static_cast<std::size_t>(tokens) * sizeof(float));
    d_dump_v_dequant.fill_zero();
    d_dump_scores.fill_zero();
    d_dump_probs.fill_zero();

    const std::size_t cache_codes_bytes = static_cast<std::size_t>(num_pages) * KVHeads * PageKeys * D;
    const std::size_t cache_i4_codes_bytes = static_cast<std::size_t>(num_pages) * KVHeads * PageKeys * CodeRow;
    const std::size_t cache_scales_bytes = static_cast<std::size_t>(num_pages) * KVHeads * Groups * PageKeys * sizeof(__half);
    const std::size_t cache_bf16_bytes = static_cast<std::size_t>(num_pages) * KVHeads * PageKeys * D * sizeof(__nv_bfloat16);

    DevBuf d_ck(is_i4 ? cache_i4_codes_bytes : cache_codes_bytes); d_ck.fill_zero();
    DevBuf d_cv(is_i4 ? cache_i4_codes_bytes : cache_codes_bytes); d_cv.fill_zero();
    DevBuf d_ks(cache_scales_bytes); d_ks.fill_zero();
    DevBuf d_vs(cache_scales_bytes); d_vs.fill_zero();

    DevBuf d_bf16_k(cache_bf16_bytes); d_bf16_k.fill_zero();
    DevBuf d_bf16_v(cache_bf16_bytes); d_bf16_v.fill_zero();

    bool p1_pass = false, p2_pass = false, p3_pass = false, p4_pass = false, p5_pass = false, p6_pass = false, p7_pass = false;
    std::string p1_sha, p2_sha;
    std::size_t p1_byte_diff = 0, p2_byte_diff = 0;
    double p3_rms = 0.0, p3_max_diff = 0.0;
    double p4_rms = 0.0, p4_max_diff = 0.0;
    double p5_rms = 0.0, p5_max_diff = 0.0;
    double p6_rms = 0.0, p6_max_diff = 0.0;
    int p7_mismatches = 0;
    int p7_total_cases = 0;

    std::vector<uint8_t> p1_gpu_bytes;
    std::vector<uint8_t> p2_gpu_bytes;
    std::vector<float> gpu_scores(tokens);
    std::vector<float> gpu_probs(tokens);
    std::vector<__nv_bfloat16> gpu_acc(D);
    std::vector<__nv_bfloat16> gpu_out(static_cast<std::size_t>(kVerifyTokens) * D);

    if (is_i8) {
        for (int t = 0; t < tokens; ++t) {
            std::int32_t pos_val = t;
            DevBuf d_pos(sizeof(std::int32_t));
            CUDA_CHECK(cudaMemcpy(d_pos.data(), &pos_val, sizeof(std::int32_t), cudaMemcpyHostToDevice));

            GqaAppendInput append_input{
                static_cast<const __nv_bfloat16*>(d_in_k.data()) + static_cast<std::size_t>(t) * KVHeads * D,
                static_cast<const __nv_bfloat16*>(d_in_v.data()) + static_cast<std::size_t>(t) * KVHeads * D
            };

            constexpr int TokenTile = 1;
            constexpr int WarpsPerCta = 8;
            constexpr int smem_bytes = kI8V2SmemBytes<G, TokenTile, 32, 64>;
            cudaFuncSetAttribute(
                &gqa_decode_slice3_i8_v2_kernel<G, TokenTile, WarpsPerCta, false, false, GqaAppendInput>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

            dim3 grid(KVHeads, 1, 1);
            gqa_decode_slice3_i8_v2_kernel<G, TokenTile, WarpsPerCta, false, false, GqaAppendInput>
                <<<grid, WarpsPerCta * 32, smem_bytes>>>(
                    static_cast<const __nv_bfloat16*>(d_q.data()),
                    append_input,
                    static_cast<const std::int32_t*>(d_pos.data()),
                    static_cast<std::int8_t*>(d_ck.data()),
                    static_cast<std::int8_t*>(d_cv.data()),
                    static_cast<__half*>(d_ks.data()),
                    static_cast<__half*>(d_vs.data()),
                    static_cast<const std::int32_t*>(d_bt.data()),
                    nullptr,
                    static_cast<const std::int32_t*>(d_row.data()),
                    num_pages,
                    1, 1, 0,
                    capacity,
                    scale,
                    static_cast<__nv_bfloat16*>(d_acc.data()),
                    static_cast<float*>(d_m.data()),
                    static_cast<float*>(d_l.data())
                );
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        if (mutate_1) {
            std::vector<__half> mut_ks(cache_scales_bytes / sizeof(__half));
            CUDA_CHECK(cudaMemcpy(mut_ks.data(), d_ks.data(), cache_scales_bytes, cudaMemcpyDeviceToHost));
            for (auto& s : mut_ks) {
                float f = __half2float(s) * (1.0f + 1e-3f);
                s = __float2half_rn(f);
            }
            CUDA_CHECK(cudaMemcpy(d_ks.data(), mut_ks.data(), cache_scales_bytes, cudaMemcpyHostToDevice));
        }

        std::vector<std::int8_t> gpu_ck(cache_codes_bytes), gpu_cv(cache_codes_bytes);
        std::vector<__half> gpu_ks(cache_scales_bytes / sizeof(__half)), gpu_vs(cache_scales_bytes / sizeof(__half));
        CUDA_CHECK(cudaMemcpy(gpu_ck.data(), d_ck.data(), cache_codes_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_cv.data(), d_cv.data(), cache_codes_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_ks.data(), d_ks.data(), cache_scales_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_vs.data(), d_vs.data(), cache_scales_bytes, cudaMemcpyDeviceToHost));

        std::vector<std::int8_t> ref_ck(cache_codes_bytes, 0), ref_cv(cache_codes_bytes, 0);
        std::vector<__half> ref_ks(cache_scales_bytes / sizeof(__half), __float2half(0.0f));
        std::vector<__half> ref_vs(cache_scales_bytes / sizeof(__half), __float2half(0.0f));

        for (int t = 0; t < tokens; ++t) {
            int page = t >> kPagedKVPageShift, off = t & kPagedKVPageMask, phys = h_bt[page];
            for (int h = 0; h < KVHeads; ++h) {
                for (int g = 0; g < Groups; ++g) {
                    float kamax = 0.0f, vamax = 0.0f;
                    for (int d = g * GroupDim; d < (g + 1) * GroupDim; ++d) {
                        kamax = std::max(kamax, std::fabs(__bfloat162float(h_in_k[d + D * (h + KVHeads * t)])));
                        vamax = std::max(vamax, std::fabs(__bfloat162float(h_in_v[d + D * (h + KVHeads * t)])));
                    }
                    __half ksh = __float2half_rn(kamax > 0.0f ? kamax / 127.0f : 0.0f);
                    __half vsh = __float2half_rn(vamax > 0.0f ? vamax / 127.0f : 0.0f);
                    float ksf = __half2float(ksh), vsf = __half2float(vsh);
                    float kinv = ksf > 0.0f ? 1.0f / ksf : 0.0f;
                    float vinv = vsf > 0.0f ? 1.0f / vsf : 0.0f;

                    ref_ks[scale_off(phys, h, g, off)] = ksh;
                    ref_vs[scale_off(phys, h, g, off)] = vsh;

                    for (int d = g * GroupDim; d < (g + 1) * GroupDim; ++d) {
                        ref_ck[code_off(phys, h, d, off)] = quant_code(__bfloat162float(h_in_k[d + D * (h + KVHeads * t)]), kinv);
                        ref_cv[code_off(phys, h, d, off)] = quant_code(__bfloat162float(h_in_v[d + D * (h + KVHeads * t)]), vinv);
                    }
                }
            }
        }

        auto build_i1 = [](const std::vector<std::int8_t>& ck, const std::vector<std::int8_t>& cv,
                           const std::vector<__half>& ks, const std::vector<__half>& vs) {
            std::vector<std::uint8_t> p;
            p.reserve(ck.size() + cv.size() + ks.size() * 2 + vs.size() * 2);
            p.insert(p.end(), reinterpret_cast<const std::uint8_t*>(ck.data()), reinterpret_cast<const std::uint8_t*>(ck.data() + ck.size()));
            p.insert(p.end(), reinterpret_cast<const std::uint8_t*>(cv.data()), reinterpret_cast<const std::uint8_t*>(cv.data() + cv.size()));
            p.insert(p.end(), reinterpret_cast<const std::uint8_t*>(ks.data()), reinterpret_cast<const std::uint8_t*>(ks.data() + ks.size()));
            p.insert(p.end(), reinterpret_cast<const std::uint8_t*>(vs.data()), reinterpret_cast<const std::uint8_t*>(vs.data() + vs.size()));
            return p;
        };

        p1_gpu_bytes = build_i1(gpu_ck, gpu_cv, gpu_ks, gpu_vs);
        auto i1_ref_p = build_i1(ref_ck, ref_cv, ref_ks, ref_vs);
        p1_sha = Sha256::hex(Sha256::hash(p1_gpu_bytes.data(), p1_gpu_bytes.size()));
        std::string i1_ref_sha = Sha256::hex(Sha256::hash(i1_ref_p.data(), i1_ref_p.size()));

        for (std::size_t i = 0; i < p1_gpu_bytes.size(); ++i) {
            if (p1_gpu_bytes[i] != i1_ref_p[i]) p1_byte_diff++;
        }
        p1_pass = (p1_byte_diff == 0) && (p1_sha == i1_ref_sha);

        if (mutate_2) {
            std::vector<__half> mut_vs = gpu_vs;
            for (auto& s : mut_vs) {
                float f = __half2float(s) * (1.0f + 1e-3f);
                s = __float2half_rn(f);
            }
            CUDA_CHECK(cudaMemcpy(d_vs.data(), mut_vs.data(), cache_scales_bytes, cudaMemcpyHostToDevice));
        }

        constexpr int TokenTile = kVerifyTokens;
        const int base_pos = tokens - TokenTile;
        std::vector<std::int32_t> h_decode_pos(TokenTile);
        for (int t = 0; t < TokenTile; ++t) {
            h_decode_pos[t] = base_pos + t;
        }
        if (mutate_mask) {
            h_decode_pos[0] = tokens - 1;
        }
        DevBuf d_decode_pos(h_decode_pos.size() * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpy(d_decode_pos.data(), h_decode_pos.data(), d_decode_pos.sz, cudaMemcpyHostToDevice));

        std::vector<std::int32_t> h_vcol = {TokenTile};
        DevBuf d_vcol(h_vcol.size() * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpy(d_vcol.data(), h_vcol.data(), d_vcol.sz, cudaMemcpyHostToDevice));

        {
            constexpr int WarpsPerCta = 8;
            constexpr int Bc = 32;
            constexpr int smem_bytes = kI8V2SmemBytes<G, TokenTile, Bc, 64>;
            cudaFuncSetAttribute(
                &gqa_decode_slice3_i8_v2_kernel<G, TokenTile, WarpsPerCta, false, true, GqaCachedInput>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

            dim3 grid(KVHeads, splits, 1);
            gqa_decode_slice3_i8_v2_kernel<G, TokenTile, WarpsPerCta, false, true, GqaCachedInput>
                <<<grid, WarpsPerCta * 32, smem_bytes>>>(
                    static_cast<const __nv_bfloat16*>(d_q.data()),
                    GqaCachedInput{},
                    static_cast<const std::int32_t*>(d_decode_pos.data()),
                    static_cast<std::int8_t*>(d_ck.data()),
                    static_cast<std::int8_t*>(d_cv.data()),
                    static_cast<__half*>(d_ks.data()),
                    static_cast<__half*>(d_vs.data()),
                    static_cast<const std::int32_t*>(d_bt.data()),
                    static_cast<const std::int32_t*>(d_vcol.data()),
                    static_cast<const std::int32_t*>(d_row.data()),
                    num_pages,
                    TokenTile, TokenTile, 0,
                    capacity,
                    scale,
                    static_cast<__nv_bfloat16*>(d_acc.data()),
                    static_cast<float*>(d_m.data()),
                    static_cast<float*>(d_l.data()),
                    static_cast<__nv_bfloat16*>(d_dump_v_dequant.data()),
                    static_cast<float*>(d_dump_scores.data()),
                    static_cast<float*>(d_dump_probs.data())
                );
            CUDA_CHECK(cudaDeviceSynchronize());

            dim3 rgrid(QHeads, div_up(D, 64), TokenTile);
            gqa_attention_small_t_reduce_output_kernel<G, 64, true, false, true, false>
                <<<rgrid, 256>>>(
                    static_cast<const __nv_bfloat16*>(d_acc.data()),
                    static_cast<const float*>(d_m.data()),
                    static_cast<const float*>(d_l.data()),
                    static_cast<const std::int32_t*>(d_decode_pos.data()),
                    static_cast<const std::int32_t*>(d_vcol.data()),
                    TokenTile, TokenTile, 0, 1, splits,
                    static_cast<__nv_bfloat16*>(d_out.data())
                );
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        const std::size_t i2_elems = static_cast<std::size_t>(tokens) * D;
        std::vector<__nv_bfloat16> gpu_v_dequant(i2_elems);
        CUDA_CHECK(cudaMemcpy(gpu_v_dequant.data(), d_dump_v_dequant.data(), i2_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        std::vector<__nv_bfloat16> ref_v_dequant(i2_elems);
        for (int t = 0; t < tokens; ++t) {
            int page = t >> kPagedKVPageShift, off = t & kPagedKVPageMask, phys = h_bt[page];
            for (int d = 0; d < D; ++d) {
                int grp = d >> 6;
                std::int8_t code = gpu_cv[code_off(phys, 0, d, off)];
                __half sc = gpu_vs[scale_off(phys, 0, grp, off)];
                float val = static_cast<float>(code) * __half2float(sc);
                ref_v_dequant[t * D + d] = __float2bfloat16_rn(val);
            }
        }

        p2_sha = Sha256::hex(Sha256::hash(gpu_v_dequant.data(), i2_elems * sizeof(__nv_bfloat16)));
        std::string i2_ref_sha = Sha256::hex(Sha256::hash(ref_v_dequant.data(), i2_elems * sizeof(__nv_bfloat16)));
        const auto* g_ptr2 = reinterpret_cast<const std::uint8_t*>(gpu_v_dequant.data());
        const auto* r_ptr2 = reinterpret_cast<const std::uint8_t*>(ref_v_dequant.data());
        for (std::size_t i = 0; i < i2_elems * sizeof(__nv_bfloat16); ++i) {
            if (g_ptr2[i] != r_ptr2[i]) p2_byte_diff++;
        }
        p2_pass = (p2_byte_diff == 0) && (p2_sha == i2_ref_sha);
        p2_gpu_bytes.assign(g_ptr2, g_ptr2 + i2_elems * sizeof(__nv_bfloat16));

        CUDA_CHECK(cudaMemcpy(gpu_scores.data(), d_dump_scores.data(), tokens * sizeof(float), cudaMemcpyDeviceToHost));
        if (mutate_3) { for (auto& s : gpu_scores) s *= 1.05f; }

        int qabs = base_pos;
        std::vector<float> ref_scores(tokens, -1e30f);
        for (int j = 0; j <= qabs; ++j) {
            int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
            double s = 0.0;
            for (int dd = 0; dd < D; ++dd) {
                int grp = dd >> 6;
                std::int8_t code = gpu_ck[code_off(phys, 0, dd, off)];
                __half sc = gpu_ks[scale_off(phys, 0, grp, off)];
                float k_val = static_cast<float>(code) * __half2float(sc);
                s += static_cast<double>(__bfloat162float(h_q[dd])) * static_cast<double>(k_val);
            }
            ref_scores[j] = static_cast<float>(s * scale);
        }

        double i3_sum_sq = 0.0;
        for (int j = 0; j <= qabs; ++j) {
            double diff = std::fabs(static_cast<double>(gpu_scores[j]) - static_cast<double>(ref_scores[j]));
            p3_max_diff = std::max(p3_max_diff, diff);
            i3_sum_sq += diff * diff;
        }
        p3_rms = std::sqrt(i3_sum_sq / (qabs + 1));
        p3_pass = (p3_rms < 0.01) && (p3_max_diff < 0.025);

        CUDA_CHECK(cudaMemcpy(gpu_probs.data(), d_dump_probs.data(), tokens * sizeof(float), cudaMemcpyDeviceToHost));
        if (mutate_4) { for (auto& p : gpu_probs) p *= 1.05f; }

        std::vector<float> ref_probs(tokens, 0.0f);
        double mx = -1e300;
        for (int j = 0; j <= qabs; ++j) mx = std::max(mx, static_cast<double>(ref_scores[j]));
        double l_sum = 0.0;
        for (int j = 0; j <= qabs; ++j) l_sum += std::exp(static_cast<double>(ref_scores[j]) - mx);
        for (int j = 0; j <= qabs; ++j) {
            ref_probs[j] = static_cast<float>(std::exp(static_cast<double>(ref_scores[j]) - mx) / l_sum);
        }

        double i4_sum_sq = 0.0;
        for (int j = 0; j <= qabs; ++j) {
            double diff = std::fabs(static_cast<double>(gpu_probs[j]) - static_cast<double>(ref_probs[j]));
            p4_max_diff = std::max(p4_max_diff, diff);
            i4_sum_sq += diff * diff;
        }
        p4_rms = std::sqrt(i4_sum_sq / (qabs + 1));
        p4_pass = (p4_rms < 4e-5) && (p4_max_diff < 1e-3);

        std::vector<float> gpu_l_stat(TokenTile);
        CUDA_CHECK(cudaMemcpy(gpu_l_stat.data(), d_l.data(), TokenTile * sizeof(float), cudaMemcpyDeviceToHost));
        float head_l = gpu_l_stat[0];

        CUDA_CHECK(cudaMemcpy(gpu_acc.data(), d_acc.data(), D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        if (mutate_5) { for (auto& a : gpu_acc) a = __float2bfloat16_rn(__bfloat162float(a) * 1.05f); }

        std::vector<__nv_bfloat16> ref_acc_unnorm(D);
        for (int dd = 0; dd < D; ++dd) {
            double pv = 0.0;
            for (int j = 0; j <= qabs; ++j) {
                int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
                int grp = dd >> 6;
                std::int8_t code = gpu_cv[code_off(phys, 0, dd, off)];
                __half sc = gpu_vs[scale_off(phys, 0, grp, off)];
                double v_val = static_cast<double>(code) * __half2float(sc);
                pv += static_cast<double>(ref_probs[j]) * v_val;
            }
            ref_acc_unnorm[dd] = __float2bfloat16_rn(static_cast<float>(pv * head_l));
        }

        double i5_sum_sq = 0.0;
        for (int dd = 0; dd < D; ++dd) {
            double diff = std::fabs(static_cast<double>(__bfloat162float(gpu_acc[dd])) - static_cast<double>(__bfloat162float(ref_acc_unnorm[dd])));
            p5_max_diff = std::max(p5_max_diff, diff);
            i5_sum_sq += diff * diff;
        }
        p5_rms = std::sqrt(i5_sum_sq / D);
        p5_pass = (p5_rms < 0.03) && (p5_max_diff < 0.08);

        for (int t = 0; t < TokenTile; ++t) {
            CUDA_CHECK(cudaMemcpy(gpu_out.data() + t * D,
                                  static_cast<const __nv_bfloat16*>(d_out.data()) + (static_cast<std::size_t>(t) * QHeads * D),
                                  D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        }
        if (mutate_6) { for (auto& o : gpu_out) o = __float2bfloat16_rn(__bfloat162float(o) * 1.05f); }

        std::vector<__nv_bfloat16> ref_out(static_cast<std::size_t>(TokenTile) * D);
        for (int t = 0; t < TokenTile; ++t) {
            int qabs_t = base_pos + t;
            std::vector<double> t_scores(qabs_t + 1);
            double mx_t = -1e300;
            for (int j = 0; j <= qabs_t; ++j) {
                int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
                double s = 0.0;
                for (int dd = 0; dd < D; ++dd) {
                    int grp = dd >> 6;
                    std::int8_t code = gpu_ck[code_off(phys, 0, dd, off)];
                    __half sc = gpu_ks[scale_off(phys, 0, grp, off)];
                    float k_val = static_cast<float>(code) * __half2float(sc);
                    float q_val = __bfloat162float(h_q[dd + D * (0 + QHeads * t)]);
                    s += static_cast<double>(q_val) * static_cast<double>(k_val);
                }
                double score_val = s * scale;
                t_scores[j] = score_val;
                mx_t = std::max(mx_t, score_val);
            }
            double l_sum_t = 0.0;
            for (int j = 0; j <= qabs_t; ++j) {
                l_sum_t += std::exp(t_scores[j] - mx_t);
            }
            for (int dd = 0; dd < D; ++dd) {
                double pv = 0.0;
                for (int j = 0; j <= qabs_t; ++j) {
                    int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
                    int grp = dd >> 6;
                    std::int8_t code = gpu_cv[code_off(phys, 0, dd, off)];
                    __half sc = gpu_vs[scale_off(phys, 0, grp, off)];
                    double v_val = static_cast<double>(code) * __half2float(sc);
                    double p_val = std::exp(t_scores[j] - mx_t) / l_sum_t;
                    pv += p_val * v_val;
                }
                ref_out[t * D + dd] = __float2bfloat16_rn(static_cast<float>(pv));
            }
        }

        double i6_sum_sq = 0.0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(TokenTile) * D; ++i) {
            double diff = std::fabs(static_cast<double>(__bfloat162float(gpu_out[i])) -
                                    static_cast<double>(__bfloat162float(ref_out[i])));
            p6_max_diff = std::max(p6_max_diff, diff);
            i6_sum_sq += diff * diff;
        }
        p6_rms = std::sqrt(i6_sum_sq / (TokenTile * D));
        p6_pass = (p6_rms < 1e-3) && (p6_max_diff < 0.01);

        struct SplitTestCase { int tokens; int window; int expected; };
        const std::vector<SplitTestCase> split_cases = {
            {1, 64, 4},
            {1, 1024, 16},
            {5, 256, 8},
            {5, 512, 16},
            {6, 144, 6},
            {6, 160, 7},
            {6, 6000, 32},
            {6, 8198, 42}
        };
        p7_total_cases = static_cast<int>(split_cases.size());
        for (const auto& c : split_cases) {
            int actual = i8_split_count(c.window, c.tokens);
            if (mutate_7 && c.tokens == 5 && c.window == 256) actual = 99;
            if (actual != c.expected) { p7_mismatches++; }
        }
        p7_pass = (p7_mismatches == 0);

    } else if (is_i4) {
        for (int t = 0; t < tokens; ++t) {
            std::int32_t pos_val = t;
            DevBuf d_pos(sizeof(std::int32_t));
            CUDA_CHECK(cudaMemcpy(d_pos.data(), &pos_val, sizeof(std::int32_t), cudaMemcpyHostToDevice));

            GqaAppendInput append_input{
                static_cast<const __nv_bfloat16*>(d_in_k.data()) + static_cast<std::size_t>(t) * KVHeads * D,
                static_cast<const __nv_bfloat16*>(d_in_v.data()) + static_cast<std::size_t>(t) * KVHeads * D
            };

            constexpr int TokenTile = 1;
            constexpr int WarpsPerCta = 2;
            constexpr int smem_bytes = kI4SmemBytes<G, TokenTile, WarpsPerCta>;
            cudaFuncSetAttribute(
                &gqa_decode_slice5_i4_kernel<G, TokenTile, WarpsPerCta, false, false, GqaAppendInput>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

            dim3 grid(KVHeads, 1, 1);
            gqa_decode_slice5_i4_kernel<G, TokenTile, WarpsPerCta, false, false, GqaAppendInput>
                <<<grid, WarpsPerCta * 32, smem_bytes>>>(
                    static_cast<const __nv_bfloat16*>(d_q.data()),
                    append_input,
                    static_cast<const std::int32_t*>(d_pos.data()),
                    static_cast<std::uint8_t*>(d_ck.data()),
                    static_cast<std::uint8_t*>(d_cv.data()),
                    static_cast<__half*>(d_ks.data()),
                    static_cast<__half*>(d_vs.data()),
                    static_cast<const std::int32_t*>(d_bt.data()),
                    nullptr,
                    static_cast<const std::int32_t*>(d_row.data()),
                    num_pages,
                    1, 1, 0,
                    capacity,
                    scale,
                    static_cast<__nv_bfloat16*>(d_acc.data()),
                    static_cast<float*>(d_m.data()),
                    static_cast<float*>(d_l.data())
                );
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        if (mutate_1) {
            std::vector<__half> mut_ks(cache_scales_bytes / sizeof(__half));
            CUDA_CHECK(cudaMemcpy(mut_ks.data(), d_ks.data(), cache_scales_bytes, cudaMemcpyDeviceToHost));
            for (auto& s : mut_ks) {
                float f = __half2float(s) * (1.0f + 1e-3f);
                s = __float2half_rn(f);
            }
            CUDA_CHECK(cudaMemcpy(d_ks.data(), mut_ks.data(), cache_scales_bytes, cudaMemcpyHostToDevice));
        }

        std::vector<std::uint8_t> gpu_ck(cache_i4_codes_bytes), gpu_cv(cache_i4_codes_bytes);
        std::vector<__half> gpu_ks(cache_scales_bytes / sizeof(__half)), gpu_vs(cache_scales_bytes / sizeof(__half));
        CUDA_CHECK(cudaMemcpy(gpu_ck.data(), d_ck.data(), cache_i4_codes_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_cv.data(), d_cv.data(), cache_i4_codes_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_ks.data(), d_ks.data(), cache_scales_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_vs.data(), d_vs.data(), cache_scales_bytes, cudaMemcpyDeviceToHost));

        std::vector<std::uint8_t> ref_ck(cache_i4_codes_bytes, 0), ref_cv(cache_i4_codes_bytes, 0);
        std::vector<__half> ref_ks(cache_scales_bytes / sizeof(__half), __float2half(0.0f));
        std::vector<__half> ref_vs(cache_scales_bytes / sizeof(__half), __float2half(0.0f));

        for (int t = 0; t < tokens; ++t) {
            int page = t >> kPagedKVPageShift, off = t & kPagedKVPageMask, phys = h_bt[page];
            for (int h = 0; h < KVHeads; ++h) {
                for (int g = 0; g < Groups; ++g) {
                    float kamax = 0.0f, vamax = 0.0f;
                    for (int d = g * GroupDim; d < (g + 1) * GroupDim; ++d) {
                        kamax = std::max(kamax, std::fabs(__bfloat162float(h_in_k[d + D * (h + KVHeads * t)])));
                        vamax = std::max(vamax, std::fabs(__bfloat162float(h_in_v[d + D * (h + KVHeads * t)])));
                    }
                    __half ksh = __float2half_rn(kamax > 0.0f ? kamax / 7.0f : 0.0f);
                    __half vsh = __float2half_rn(vamax > 0.0f ? vamax / 7.0f : 0.0f);
                    float ksf = __half2float(ksh), vsf = __half2float(vsh);
                    float kinv = ksf > 0.0f ? 1.0f / ksf : 0.0f;
                    float vinv = vsf > 0.0f ? 1.0f / vsf : 0.0f;

                    ref_ks[scale_off(phys, h, g, off)] = ksh;
                    ref_vs[scale_off(phys, h, g, off)] = vsh;

                    for (int d = g * GroupDim; d < (g + 1) * GroupDim; d += 2) {
                        std::int8_t klo = quant_code_i4(__bfloat162float(h_in_k[d + D * (h + KVHeads * t)]), kinv);
                        std::int8_t khi = quant_code_i4(__bfloat162float(h_in_k[d + 1 + D * (h + KVHeads * t)]), kinv);
                        ref_ck[i4_code_byte_off(phys, h, d / 2, off)] = pack_i4_pair(klo, khi);

                        std::int8_t vlo = quant_code_i4(__bfloat162float(h_in_v[d + D * (h + KVHeads * t)]), vinv);
                        std::int8_t vhi = quant_code_i4(__bfloat162float(h_in_v[d + 1 + D * (h + KVHeads * t)]), vinv);
                        ref_cv[i4_code_byte_off(phys, h, d / 2, off)] = pack_i4_pair(vlo, vhi);
                    }
                }
            }
        }

        auto build_c1 = [](const std::vector<std::uint8_t>& ck, const std::vector<std::uint8_t>& cv,
                           const std::vector<__half>& ks, const std::vector<__half>& vs) {
            std::vector<std::uint8_t> p;
            p.reserve(ck.size() + cv.size() + ks.size() * 2 + vs.size() * 2);
            p.insert(p.end(), ck.begin(), ck.end());
            p.insert(p.end(), cv.begin(), cv.end());
            p.insert(p.end(), reinterpret_cast<const std::uint8_t*>(ks.data()), reinterpret_cast<const std::uint8_t*>(ks.data() + ks.size()));
            p.insert(p.end(), reinterpret_cast<const std::uint8_t*>(vs.data()), reinterpret_cast<const std::uint8_t*>(vs.data() + vs.size()));
            return p;
        };

        p1_gpu_bytes = build_c1(gpu_ck, gpu_cv, gpu_ks, gpu_vs);
        auto c1_ref_p = build_c1(ref_ck, ref_cv, ref_ks, ref_vs);
        p1_sha = Sha256::hex(Sha256::hash(p1_gpu_bytes.data(), p1_gpu_bytes.size()));
        std::string c1_ref_sha = Sha256::hex(Sha256::hash(c1_ref_p.data(), c1_ref_p.size()));

        for (std::size_t i = 0; i < p1_gpu_bytes.size(); ++i) {
            if (p1_gpu_bytes[i] != c1_ref_p[i]) p1_byte_diff++;
        }
        p1_pass = (p1_byte_diff == 0) && (p1_sha == c1_ref_sha);

        if (mutate_2) {
            std::vector<__half> mut_vs = gpu_vs;
            for (auto& s : mut_vs) {
                float f = __half2float(s) * (1.0f + 1e-3f);
                s = __float2half_rn(f);
            }
            CUDA_CHECK(cudaMemcpy(d_vs.data(), mut_vs.data(), cache_scales_bytes, cudaMemcpyHostToDevice));
        }

        constexpr int TokenTile = kVerifyTokens;
        const int base_pos = tokens - TokenTile;
        std::vector<std::int32_t> h_decode_pos(TokenTile);
        for (int t = 0; t < TokenTile; ++t) {
            h_decode_pos[t] = base_pos + t;
        }
        if (mutate_mask) {
            h_decode_pos[0] = tokens - 1;
        }
        DevBuf d_decode_pos(h_decode_pos.size() * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpy(d_decode_pos.data(), h_decode_pos.data(), d_decode_pos.sz, cudaMemcpyHostToDevice));

        std::vector<std::int32_t> h_vcol = {TokenTile};
        DevBuf d_vcol(h_vcol.size() * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpy(d_vcol.data(), h_vcol.data(), d_vcol.sz, cudaMemcpyHostToDevice));

        {
            constexpr int WarpsPerCta = kI4Warps<G, TokenTile>;
            constexpr int smem_bytes = kI4SmemBytes<G, TokenTile, WarpsPerCta>;
            cudaFuncSetAttribute(
                &gqa_decode_slice5_i4_kernel<G, TokenTile, WarpsPerCta, false, true, GqaCachedInput>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes);

            dim3 grid(KVHeads, splits, 1);
            gqa_decode_slice5_i4_kernel<G, TokenTile, WarpsPerCta, false, true, GqaCachedInput>
                <<<grid, WarpsPerCta * 32, smem_bytes>>>(
                    static_cast<const __nv_bfloat16*>(d_q.data()),
                    GqaCachedInput{},
                    static_cast<const std::int32_t*>(d_decode_pos.data()),
                    static_cast<std::uint8_t*>(d_ck.data()),
                    static_cast<std::uint8_t*>(d_cv.data()),
                    static_cast<__half*>(d_ks.data()),
                    static_cast<__half*>(d_vs.data()),
                    static_cast<const std::int32_t*>(d_bt.data()),
                    static_cast<const std::int32_t*>(d_vcol.data()),
                    static_cast<const std::int32_t*>(d_row.data()),
                    num_pages,
                    TokenTile, TokenTile, 0,
                    capacity,
                    scale,
                    static_cast<__nv_bfloat16*>(d_acc.data()),
                    static_cast<float*>(d_m.data()),
                    static_cast<float*>(d_l.data()),
                    static_cast<__nv_bfloat16*>(d_dump_v_dequant.data()),
                    static_cast<float*>(d_dump_scores.data()),
                    static_cast<float*>(d_dump_probs.data())
                );
            CUDA_CHECK(cudaDeviceSynchronize());

            dim3 rgrid(QHeads, div_up(D, 64), TokenTile);
            gqa_attention_small_t_reduce_output_kernel<G, 64, false, false, true, false>
                <<<rgrid, 256>>>(
                    static_cast<const __nv_bfloat16*>(d_acc.data()),
                    static_cast<const float*>(d_m.data()),
                    static_cast<const float*>(d_l.data()),
                    static_cast<const std::int32_t*>(d_decode_pos.data()),
                    static_cast<const std::int32_t*>(d_vcol.data()),
                    TokenTile, TokenTile, 0, 1, splits,
                    static_cast<__nv_bfloat16*>(d_out.data())
                );
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        const std::size_t c2_elems = static_cast<std::size_t>(tokens) * D;
        std::vector<__nv_bfloat16> gpu_v_dequant(c2_elems);
        CUDA_CHECK(cudaMemcpy(gpu_v_dequant.data(), d_dump_v_dequant.data(), c2_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        std::vector<__nv_bfloat16> ref_v_dequant(c2_elems);
        for (int t = 0; t < tokens; ++t) {
            int page = t >> kPagedKVPageShift, off = t & kPagedKVPageMask, phys = h_bt[page];
            for (int d = 0; d < D; ++d) {
                int grp = d >> 6;
                std::uint8_t byte = gpu_cv[i4_code_byte_off(phys, 0, d / 2, off)];
                int code = nib_i4(byte, d & 1);
                __half sc = gpu_vs[scale_off(phys, 0, grp, off)];
                float val = static_cast<float>(code) * __half2float(sc);
                ref_v_dequant[t * D + d] = __float2bfloat16_rn(val);
            }
        }

        p2_sha = Sha256::hex(Sha256::hash(gpu_v_dequant.data(), c2_elems * sizeof(__nv_bfloat16)));
        std::string c2_ref_sha = Sha256::hex(Sha256::hash(ref_v_dequant.data(), c2_elems * sizeof(__nv_bfloat16)));
        const auto* g_ptr2 = reinterpret_cast<const std::uint8_t*>(gpu_v_dequant.data());
        const auto* r_ptr2 = reinterpret_cast<const std::uint8_t*>(ref_v_dequant.data());
        for (std::size_t i = 0; i < c2_elems * sizeof(__nv_bfloat16); ++i) {
            if (g_ptr2[i] != r_ptr2[i]) p2_byte_diff++;
        }
        p2_pass = (p2_byte_diff == 0) && (p2_sha == c2_ref_sha);
        p2_gpu_bytes.assign(g_ptr2, g_ptr2 + c2_elems * sizeof(__nv_bfloat16));

        CUDA_CHECK(cudaMemcpy(gpu_scores.data(), d_dump_scores.data(), tokens * sizeof(float), cudaMemcpyDeviceToHost));
        if (mutate_3) { for (auto& s : gpu_scores) s *= 1.05f; }

        int qabs = base_pos;
        std::vector<float> ref_scores(tokens, -1e30f);
        for (int j = 0; j <= qabs; ++j) {
            int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
            double s = 0.0;
            for (int dd = 0; dd < D; ++dd) {
                int grp = dd >> 6;
                std::uint8_t byte = gpu_ck[i4_code_byte_off(phys, 0, dd / 2, off)];
                int code = nib_i4(byte, dd & 1);
                __half sc = gpu_ks[scale_off(phys, 0, grp, off)];
                float k_val = __bfloat162float(__float2bfloat16_rn(static_cast<float>(code) * __half2float(sc)));
                s += static_cast<double>(__bfloat162float(h_q[dd])) * static_cast<double>(k_val);
            }
            ref_scores[j] = static_cast<float>(s * scale);
        }

        double c3_sum_sq = 0.0;
        for (int j = 0; j <= qabs; ++j) {
            double diff = std::fabs(static_cast<double>(gpu_scores[j]) - static_cast<double>(ref_scores[j]));
            p3_max_diff = std::max(p3_max_diff, diff);
            c3_sum_sq += diff * diff;
        }
        p3_rms = std::sqrt(c3_sum_sq / (qabs + 1));
        p3_pass = (p3_rms < 1e-3) && (p3_max_diff < 0.01);

        CUDA_CHECK(cudaMemcpy(gpu_probs.data(), d_dump_probs.data(), tokens * sizeof(float), cudaMemcpyDeviceToHost));
        if (mutate_4) { for (auto& p : gpu_probs) p *= 1.05f; }

        std::vector<float> ref_probs(tokens, 0.0f);
        double mx = -1e300;
        for (int j = 0; j <= qabs; ++j) mx = std::max(mx, static_cast<double>(ref_scores[j]));
        double l_sum = 0.0;
        for (int j = 0; j <= qabs; ++j) l_sum += std::exp(static_cast<double>(ref_scores[j]) - mx);
        for (int j = 0; j <= qabs; ++j) {
            ref_probs[j] = static_cast<float>(std::exp(static_cast<double>(ref_scores[j]) - mx) / l_sum);
        }

        double c4_sum_sq = 0.0;
        for (int j = 0; j <= qabs; ++j) {
            double diff = std::fabs(static_cast<double>(gpu_probs[j]) - static_cast<double>(ref_probs[j]));
            p4_max_diff = std::max(p4_max_diff, diff);
            c4_sum_sq += diff * diff;
        }
        p4_rms = std::sqrt(c4_sum_sq / (qabs + 1));
        p4_pass = (p4_rms < 4e-5) && (p4_max_diff < 1e-3);

        std::vector<float> gpu_l_stat(TokenTile);
        CUDA_CHECK(cudaMemcpy(gpu_l_stat.data(), d_l.data(), TokenTile * sizeof(float), cudaMemcpyDeviceToHost));
        float head_l = gpu_l_stat[0];

        CUDA_CHECK(cudaMemcpy(gpu_acc.data(), d_acc.data(), D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        if (mutate_5) { for (auto& a : gpu_acc) a = __float2bfloat16_rn(__bfloat162float(a) * 1.05f); }

        std::vector<__nv_bfloat16> ref_acc_unnorm(D);
        for (int dd = 0; dd < D; ++dd) {
            double pv = 0.0;
            for (int j = 0; j <= qabs; ++j) {
                int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
                int grp = dd >> 6;
                std::uint8_t byte = gpu_cv[i4_code_byte_off(phys, 0, dd / 2, off)];
                int code = nib_i4(byte, dd & 1);
                __half sc = gpu_vs[scale_off(phys, 0, grp, off)];
                double v_val = static_cast<double>(__bfloat162float(__float2bfloat16_rn(static_cast<float>(code) * __half2float(sc))));
                pv += static_cast<double>(ref_probs[j]) * v_val;
            }
            ref_acc_unnorm[dd] = __float2bfloat16_rn(static_cast<float>(pv * head_l));
        }

        double c5_sum_sq = 0.0;
        for (int dd = 0; dd < D; ++dd) {
            double diff = std::fabs(static_cast<double>(__bfloat162float(gpu_acc[dd])) - static_cast<double>(__bfloat162float(ref_acc_unnorm[dd])));
            p5_max_diff = std::max(p5_max_diff, diff);
            c5_sum_sq += diff * diff;
        }
        p5_rms = std::sqrt(c5_sum_sq / D);
        p5_pass = (p5_rms < 0.02) && (p5_max_diff < 0.08);

        for (int t = 0; t < TokenTile; ++t) {
            CUDA_CHECK(cudaMemcpy(gpu_out.data() + t * D,
                                  static_cast<const __nv_bfloat16*>(d_out.data()) + (static_cast<std::size_t>(t) * QHeads * D),
                                  D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        }
        if (mutate_6) { for (auto& o : gpu_out) o = __float2bfloat16_rn(__bfloat162float(o) * 1.05f); }

        std::vector<__nv_bfloat16> ref_out(static_cast<std::size_t>(TokenTile) * D);
        for (int t = 0; t < TokenTile; ++t) {
            int qabs_t = base_pos + t;
            std::vector<double> t_scores(qabs_t + 1);
            double mx_t = -1e300;
            for (int j = 0; j <= qabs_t; ++j) {
                int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
                double s = 0.0;
                for (int dd = 0; dd < D; ++dd) {
                    int grp = dd >> 6;
                    std::uint8_t byte = gpu_ck[i4_code_byte_off(phys, 0, dd / 2, off)];
                    int code = nib_i4(byte, dd & 1);
                    __half sc = gpu_ks[scale_off(phys, 0, grp, off)];
                    float k_val = __bfloat162float(__float2bfloat16_rn(static_cast<float>(code) * __half2float(sc)));
                    float q_val = __bfloat162float(h_q[dd + D * (0 + QHeads * t)]);
                    s += static_cast<double>(q_val) * static_cast<double>(k_val);
                }
                double score_val = s * scale;
                t_scores[j] = score_val;
                mx_t = std::max(mx_t, score_val);
            }
            double l_sum_t = 0.0;
            for (int j = 0; j <= qabs_t; ++j) {
                l_sum_t += std::exp(t_scores[j] - mx_t);
            }
            for (int dd = 0; dd < D; ++dd) {
                double pv = 0.0;
                for (int j = 0; j <= qabs_t; ++j) {
                    int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
                    int grp = dd >> 6;
                    std::uint8_t byte = gpu_cv[i4_code_byte_off(phys, 0, dd / 2, off)];
                    int code = nib_i4(byte, dd & 1);
                    __half sc = gpu_vs[scale_off(phys, 0, grp, off)];
                    double v_val = static_cast<double>(__bfloat162float(__float2bfloat16_rn(static_cast<float>(code) * __half2float(sc))));
                    double p_val = std::exp(t_scores[j] - mx_t) / l_sum_t;
                    pv += p_val * v_val;
                }
                ref_out[t * D + dd] = __float2bfloat16_rn(static_cast<float>(pv));
            }
        }

        double c6_sum_sq = 0.0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(TokenTile) * D; ++i) {
            double diff = std::fabs(static_cast<double>(__bfloat162float(gpu_out[i])) -
                                    static_cast<double>(__bfloat162float(ref_out[i])));
            p6_max_diff = std::max(p6_max_diff, diff);
            c6_sum_sq += diff * diff;
        }
        p6_rms = std::sqrt(c6_sum_sq / (TokenTile * D));
        p6_pass = (p6_rms < 1e-3) && (p6_max_diff < 0.01);

        struct I4SplitTestCase { int window; int expected; };
        const std::vector<I4SplitTestCase> i4_cases = {
            {64, 4},
            {1024, 16},
            {4096, 64},
            {8192, 64},
            {16384, 65}
        };
        p7_total_cases = static_cast<int>(i4_cases.size());
        for (const auto& c : i4_cases) {
            int actual = bf16_split_count(c.window, 1);
            if (mutate_7 && c.window == 1024) actual = 99;
            if (actual != c.expected) { p7_mismatches++; }
        }
        p7_pass = (p7_mismatches == 0);

    } else {
        for (int t = 0; t < tokens; ++t) {
            std::int32_t pos_val = t;
            DevBuf d_pos(sizeof(std::int32_t));
            CUDA_CHECK(cudaMemcpy(d_pos.data(), &pos_val, sizeof(std::int32_t), cudaMemcpyHostToDevice));

            GqaAppendInput append_input{
                static_cast<const __nv_bfloat16*>(d_in_k.data()) + static_cast<std::size_t>(t) * KVHeads * D,
                static_cast<const __nv_bfloat16*>(d_in_v.data()) + static_cast<std::size_t>(t) * KVHeads * D
            };

            constexpr int TokenTile = 1;
            constexpr int WarpsPerCta = 2;
            dim3 grid(KVHeads, 1, 1);
            gqa_attention_small_t_tc_partial_bf16_kernel<G, TokenTile, WarpsPerCta, false, false, GqaAppendInput>
                <<<grid, WarpsPerCta * 32, 0>>>(
                    static_cast<const __nv_bfloat16*>(d_q.data()),
                    append_input,
                    static_cast<const std::int32_t*>(d_pos.data()),
                    static_cast<__nv_bfloat16*>(d_bf16_k.data()),
                    static_cast<__nv_bfloat16*>(d_bf16_v.data()),
                    static_cast<const std::int32_t*>(d_bt.data()),
                    nullptr,
                    static_cast<const std::int32_t*>(d_row.data()),
                    num_pages,
                    1, 1, 0,
                    capacity,
                    scale,
                    static_cast<__nv_bfloat16*>(d_acc.data()),
                    static_cast<float*>(d_m.data()),
                    static_cast<float*>(d_l.data())
                );
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        if (mutate_1) {
            std::vector<__nv_bfloat16> mut_k(cache_bf16_bytes / sizeof(__nv_bfloat16));
            CUDA_CHECK(cudaMemcpy(mut_k.data(), d_bf16_k.data(), cache_bf16_bytes, cudaMemcpyDeviceToHost));
            mut_k[0] = __float2bfloat16_rn(__bfloat162float(mut_k[0]) + 1.0f);
            CUDA_CHECK(cudaMemcpy(d_bf16_k.data(), mut_k.data(), cache_bf16_bytes, cudaMemcpyHostToDevice));
        }

        std::vector<__nv_bfloat16> gpu_bk(cache_bf16_bytes / sizeof(__nv_bfloat16));
        std::vector<__nv_bfloat16> gpu_bv(cache_bf16_bytes / sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(gpu_bk.data(), d_bf16_k.data(), cache_bf16_bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(gpu_bv.data(), d_bf16_v.data(), cache_bf16_bytes, cudaMemcpyDeviceToHost));

        std::vector<__nv_bfloat16> ref_bk(cache_bf16_bytes / sizeof(__nv_bfloat16), __float2bfloat16(0.0f));
        std::vector<__nv_bfloat16> ref_bv(cache_bf16_bytes / sizeof(__nv_bfloat16), __float2bfloat16(0.0f));

        for (int t = 0; t < tokens; ++t) {
            int page = t >> kPagedKVPageShift, off = t & kPagedKVPageMask, phys = h_bt[page];
            for (int h = 0; h < KVHeads; ++h) {
                for (int d = 0; d < D; ++d) {
                    std::int64_t c_off = paged_kv_element_offset<D, KVHeads>(phys, h, off, d);
                    ref_bk[c_off] = h_in_k[d + D * (h + KVHeads * t)];
                    ref_bv[c_off] = h_in_v[d + D * (h + KVHeads * t)];
                }
            }
        }

        auto build_b1 = [](const std::vector<__nv_bfloat16>& bk, const std::vector<__nv_bfloat16>& bv) {
            std::vector<std::uint8_t> p;
            p.reserve(bk.size() * 2 + bv.size() * 2);
            p.insert(p.end(), reinterpret_cast<const std::uint8_t*>(bk.data()), reinterpret_cast<const std::uint8_t*>(bk.data() + bk.size()));
            p.insert(p.end(), reinterpret_cast<const std::uint8_t*>(bv.data()), reinterpret_cast<const std::uint8_t*>(bv.data() + bv.size()));
            return p;
        };

        p1_gpu_bytes = build_b1(gpu_bk, gpu_bv);
        auto b1_ref_p = build_b1(ref_bk, ref_bv);
        p1_sha = Sha256::hex(Sha256::hash(p1_gpu_bytes.data(), p1_gpu_bytes.size()));
        std::string b1_ref_sha = Sha256::hex(Sha256::hash(b1_ref_p.data(), b1_ref_p.size()));

        for (std::size_t i = 0; i < p1_gpu_bytes.size(); ++i) {
            if (p1_gpu_bytes[i] != b1_ref_p[i]) p1_byte_diff++;
        }
        p1_pass = (p1_byte_diff == 0) && (p1_sha == b1_ref_sha);

        p2_pass = true;
        p2_sha = p1_sha;

        constexpr int TokenTile = kVerifyTokens;
        const int base_pos = tokens - TokenTile;
        std::vector<std::int32_t> h_decode_pos(TokenTile);
        for (int t = 0; t < TokenTile; ++t) {
            h_decode_pos[t] = base_pos + t;
        }
        if (mutate_mask) {
            h_decode_pos[0] = tokens - 1;
        }
        DevBuf d_decode_pos(h_decode_pos.size() * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpy(d_decode_pos.data(), h_decode_pos.data(), d_decode_pos.sz, cudaMemcpyHostToDevice));

        std::vector<std::int32_t> h_vcol = {TokenTile};
        DevBuf d_vcol(h_vcol.size() * sizeof(std::int32_t));
        CUDA_CHECK(cudaMemcpy(d_vcol.data(), h_vcol.data(), d_vcol.sz, cudaMemcpyHostToDevice));

        {
            constexpr int WarpsPerCta = 4;
            dim3 grid(KVHeads, splits, 1);
            gqa_attention_small_t_tc_partial_bf16_kernel<G, TokenTile, WarpsPerCta, false, true, GqaCachedInput>
                <<<grid, WarpsPerCta * 32, 0>>>(
                    static_cast<const __nv_bfloat16*>(d_q.data()),
                    GqaCachedInput{},
                    static_cast<const std::int32_t*>(d_decode_pos.data()),
                    static_cast<__nv_bfloat16*>(d_bf16_k.data()),
                    static_cast<__nv_bfloat16*>(d_bf16_v.data()),
                    static_cast<const std::int32_t*>(d_bt.data()),
                    static_cast<const std::int32_t*>(d_vcol.data()),
                    static_cast<const std::int32_t*>(d_row.data()),
                    num_pages,
                    TokenTile, TokenTile, 0,
                    capacity,
                    scale,
                    static_cast<__nv_bfloat16*>(d_acc.data()),
                    static_cast<float*>(d_m.data()),
                    static_cast<float*>(d_l.data()),
                    static_cast<float*>(d_dump_scores.data()),
                    static_cast<float*>(d_dump_probs.data())
                );
            CUDA_CHECK(cudaDeviceSynchronize());

            dim3 rgrid(QHeads, div_up(D, 64), TokenTile);
            gqa_attention_small_t_reduce_output_kernel<G, 64, false, false, true, false>
                <<<rgrid, 256>>>(
                    static_cast<const __nv_bfloat16*>(d_acc.data()),
                    static_cast<const float*>(d_m.data()),
                    static_cast<const float*>(d_l.data()),
                    static_cast<const std::int32_t*>(d_decode_pos.data()),
                    static_cast<const std::int32_t*>(d_vcol.data()),
                    TokenTile, TokenTile, 0, 1, splits,
                    static_cast<__nv_bfloat16*>(d_out.data())
                );
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        CUDA_CHECK(cudaMemcpy(gpu_scores.data(), d_dump_scores.data(), tokens * sizeof(float), cudaMemcpyDeviceToHost));
        if (mutate_3) { for (auto& s : gpu_scores) s *= 1.05f; }

        int qabs = base_pos;
        std::vector<float> ref_scores(tokens, -1e30f);
        for (int j = 0; j <= qabs; ++j) {
            int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
            double s = 0.0;
            for (int dd = 0; dd < D; ++dd) {
                std::int64_t c_off = paged_kv_element_offset<D, KVHeads>(phys, 0, off, dd);
                float k_val = __bfloat162float(gpu_bk[c_off]);
                s += static_cast<double>(__bfloat162float(h_q[dd])) * static_cast<double>(k_val);
            }
            ref_scores[j] = static_cast<float>(s * scale);
        }

        double b3_sum_sq = 0.0;
        for (int j = 0; j <= qabs; ++j) {
            double diff = std::fabs(static_cast<double>(gpu_scores[j]) - static_cast<double>(ref_scores[j]));
            p3_max_diff = std::max(p3_max_diff, diff);
            b3_sum_sq += diff * diff;
        }
        p3_rms = std::sqrt(b3_sum_sq / (qabs + 1));
        p3_pass = (p3_rms < 1e-3) && (p3_max_diff < 0.01);

        CUDA_CHECK(cudaMemcpy(gpu_probs.data(), d_dump_probs.data(), tokens * sizeof(float), cudaMemcpyDeviceToHost));
        if (mutate_4) { for (auto& p : gpu_probs) p *= 1.05f; }

        std::vector<float> ref_probs(tokens, 0.0f);
        double mx = -1e300;
        for (int j = 0; j <= qabs; ++j) mx = std::max(mx, static_cast<double>(ref_scores[j]));
        double l_sum = 0.0;
        for (int j = 0; j <= qabs; ++j) l_sum += std::exp(static_cast<double>(ref_scores[j]) - mx);
        for (int j = 0; j <= qabs; ++j) {
            ref_probs[j] = static_cast<float>(std::exp(static_cast<double>(ref_scores[j]) - mx) / l_sum);
        }

        double b4_sum_sq = 0.0;
        for (int j = 0; j <= qabs; ++j) {
            double diff = std::fabs(static_cast<double>(gpu_probs[j]) - static_cast<double>(ref_probs[j]));
            p4_max_diff = std::max(p4_max_diff, diff);
            b4_sum_sq += diff * diff;
        }
        p4_rms = std::sqrt(b4_sum_sq / (qabs + 1));
        p4_pass = (p4_rms < 4e-5) && (p4_max_diff < 1e-3);

        std::vector<float> gpu_l_stat(TokenTile);
        CUDA_CHECK(cudaMemcpy(gpu_l_stat.data(), d_l.data(), TokenTile * sizeof(float), cudaMemcpyDeviceToHost));
        float head_l = gpu_l_stat[0];

        CUDA_CHECK(cudaMemcpy(gpu_acc.data(), d_acc.data(), D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        if (mutate_5) { for (auto& a : gpu_acc) a = __float2bfloat16_rn(__bfloat162float(a) * 1.05f); }

        std::vector<__nv_bfloat16> ref_acc_unnorm(D);
        for (int dd = 0; dd < D; ++dd) {
            double pv = 0.0;
            for (int j = 0; j <= qabs; ++j) {
                int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
                std::int64_t c_off = paged_kv_element_offset<D, KVHeads>(phys, 0, off, dd);
                double v_val = static_cast<double>(__bfloat162float(gpu_bv[c_off]));
                pv += static_cast<double>(ref_probs[j]) * v_val;
            }
            ref_acc_unnorm[dd] = __float2bfloat16_rn(static_cast<float>(pv * head_l));
        }

        double b5_sum_sq = 0.0;
        for (int dd = 0; dd < D; ++dd) {
            double diff = std::fabs(static_cast<double>(__bfloat162float(gpu_acc[dd])) - static_cast<double>(__bfloat162float(ref_acc_unnorm[dd])));
            p5_max_diff = std::max(p5_max_diff, diff);
            b5_sum_sq += diff * diff;
        }
        p5_rms = std::sqrt(b5_sum_sq / D);
        p5_pass = (p5_rms < 0.02) && (p5_max_diff < 0.08);

        for (int t = 0; t < TokenTile; ++t) {
            CUDA_CHECK(cudaMemcpy(gpu_out.data() + t * D,
                                  static_cast<const __nv_bfloat16*>(d_out.data()) + (static_cast<std::size_t>(t) * QHeads * D),
                                  D * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        }
        if (mutate_6) { for (auto& o : gpu_out) o = __float2bfloat16_rn(__bfloat162float(o) * 1.05f); }

        std::vector<__nv_bfloat16> ref_out(static_cast<std::size_t>(TokenTile) * D);
        for (int t = 0; t < TokenTile; ++t) {
            int qabs_t = base_pos + t;
            std::vector<double> t_scores(qabs_t + 1);
            double mx_t = -1e300;
            for (int j = 0; j <= qabs_t; ++j) {
                int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
                double s = 0.0;
                for (int dd = 0; dd < D; ++dd) {
                    std::int64_t c_off = paged_kv_element_offset<D, KVHeads>(phys, 0, off, dd);
                    float k_val = __bfloat162float(gpu_bk[c_off]);
                    float q_val = __bfloat162float(h_q[dd + D * (0 + QHeads * t)]);
                    s += static_cast<double>(q_val) * static_cast<double>(k_val);
                }
                double score_val = s * scale;
                t_scores[j] = score_val;
                mx_t = std::max(mx_t, score_val);
            }
            double l_sum_t = 0.0;
            for (int j = 0; j <= qabs_t; ++j) {
                l_sum_t += std::exp(t_scores[j] - mx_t);
            }
            for (int dd = 0; dd < D; ++dd) {
                double pv = 0.0;
                for (int j = 0; j <= qabs_t; ++j) {
                    int page = j >> kPagedKVPageShift, off = j & kPagedKVPageMask, phys = h_bt[page];
                    std::int64_t c_off = paged_kv_element_offset<D, KVHeads>(phys, 0, off, dd);
                    double v_val = static_cast<double>(__bfloat162float(gpu_bv[c_off]));
                    double p_val = std::exp(t_scores[j] - mx_t) / l_sum_t;
                    pv += p_val * v_val;
                }
                ref_out[t * D + dd] = __float2bfloat16_rn(static_cast<float>(pv));
            }
        }

        double b6_sum_sq = 0.0;
        for (std::size_t i = 0; i < static_cast<std::size_t>(TokenTile) * D; ++i) {
            double diff = std::fabs(static_cast<double>(__bfloat162float(gpu_out[i])) -
                                    static_cast<double>(__bfloat162float(ref_out[i])));
            p6_max_diff = std::max(p6_max_diff, diff);
            b6_sum_sq += diff * diff;
        }
        p6_rms = std::sqrt(b6_sum_sq / (TokenTile * D));
        p6_pass = (p6_rms < 1e-3) && (p6_max_diff < 0.01);

        struct Bf16SplitTestCase { int window; int expected; };
        const std::vector<Bf16SplitTestCase> bf16_cases = {
            {64, 4},
            {1024, 16},
            {4096, 64},
            {8192, 64},
            {16384, 65}
        };
        p7_total_cases = static_cast<int>(bf16_cases.size());
        for (const auto& c : bf16_cases) {
            int actual = bf16_split_count(c.window, 1);
            if (mutate_7 && c.window == 1024) actual = 99;
            if (actual != c.expected) { p7_mismatches++; }
        }
        p7_pass = (p7_mismatches == 0);
    }

    const auto end_wall = std::chrono::steady_clock::now();
    const double wall_sec = std::chrono::duration<double>(end_wall - start_wall).count();

    if (!dump_dir.empty()) {
        const std::string prefix = is_i8 ? "I" : (is_i4 ? "C" : "B");
        PhaseArtifact p1_art;
        p1_art.dtype = (is_i8 || is_i4) ? DTypeCode::u8 : DTypeCode::bf16;
        p1_art.prompt_sha256_hi = in.sha_hi;
        p1_art.data = p1_gpu_bytes;
        p1_art.write(dump_dir + "/" + prefix + "1.phs1");

        if (is_i8 || is_i4) {
            PhaseArtifact p2_art;
            p2_art.dtype = DTypeCode::bf16;
            p2_art.prompt_sha256_hi = in.sha_hi;
            p2_art.data = p2_gpu_bytes;
            p2_art.write(dump_dir + "/" + prefix + "2.phs1");
        }

        PhaseArtifact p3_art;
        p3_art.dtype = DTypeCode::fp32;
        p3_art.prompt_sha256_hi = in.sha_hi;
        const auto* s_ptr = reinterpret_cast<const std::uint8_t*>(gpu_scores.data());
        p3_art.data.assign(s_ptr, s_ptr + tokens * sizeof(float));
        p3_art.write(dump_dir + "/" + prefix + "3.phs1");

        PhaseArtifact p4_art;
        p4_art.dtype = DTypeCode::fp32;
        p4_art.prompt_sha256_hi = in.sha_hi;
        const auto* pr_ptr = reinterpret_cast<const std::uint8_t*>(gpu_probs.data());
        p4_art.data.assign(pr_ptr, pr_ptr + tokens * sizeof(float));
        p4_art.write(dump_dir + "/" + prefix + "4.phs1");

        PhaseArtifact p5_art;
        p5_art.dtype = DTypeCode::bf16;
        p5_art.prompt_sha256_hi = in.sha_hi;
        const auto* a_ptr = reinterpret_cast<const std::uint8_t*>(gpu_acc.data());
        p5_art.data.assign(a_ptr, a_ptr + D * sizeof(__nv_bfloat16));
        p5_art.write(dump_dir + "/" + prefix + "5.phs1");

        PhaseArtifact p6_art;
        p6_art.dtype = DTypeCode::bf16;
        p6_art.prompt_sha256_hi = in.sha_hi;
        const auto* o_ptr = reinterpret_cast<const std::uint8_t*>(gpu_out.data());
        p6_art.data.assign(o_ptr, o_ptr + gpu_out.size() * sizeof(__nv_bfloat16));
        p6_art.write(dump_dir + "/" + prefix + "6.phs1");
    }

    const std::string p_pre = is_i8 ? "I" : (is_i4 ? "C" : "B");
    std::printf("starlight_phase_gate_i8b (M1: %s %s1–%s7 phase gate [MTP verify T=5 masked])\n",
                kv_dtype.c_str(), p_pre.c_str(), p_pre.c_str());
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("%-6s %-9s %-18s  %s\n", "Phase", "Status", "Metric/SHA", "Details");
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("%s1     %-9s %-18s  %s\n", p_pre.c_str(),
                p1_pass ? "PASS" : "FAIL",
                first16(p1_sha).c_str(),
                p1_pass ? (is_i8 ? "codes+scales byte identity (4 planes)"
                                 : (is_i4 ? "packed codes+scales byte identity (4 planes)"
                                          : "paged cache byte identity"))
                        : ("FAIL: " + std::to_string(p1_byte_diff) + " bytes differ").c_str());
    std::printf("%s2     %-9s %-18s  %s\n", p_pre.c_str(),
                p2_pass ? "PASS" : "FAIL",
                first16(p2_sha).c_str(),
                (is_i8 || is_i4) ? (p2_pass ? "v_dequant byte identity (bf16 tiles)" : ("FAIL: " + std::to_string(p2_byte_diff) + " bytes differ").c_str())
                                 : "identity / NA (no quantize in BF16)");
    std::printf("%s3     %-9s rms=%-14.2e  %s\n", p_pre.c_str(),
                p3_pass ? "PASS" : "FAIL",
                p3_rms,
                p3_pass ? "QK scores vs FP64 ref (MTP verify masked)" : ("FAIL: max_diff=" + std::to_string(p3_max_diff)).c_str());
    std::printf("%s4     %-9s rms=%-14.2e  %s\n", p_pre.c_str(),
                p4_pass ? "PASS" : "FAIL",
                p4_rms,
                p4_pass ? "softmax probs vs FP64 ref (MTP verify masked)" : ("FAIL: max_diff=" + std::to_string(p4_max_diff)).c_str());
    std::printf("%s5     %-9s rms=%-14.2e  %s\n", p_pre.c_str(),
                p5_pass ? "PASS" : "FAIL",
                p5_rms,
                p5_pass ? "PV accum vs FP64 ref (MTP verify T=5)" : ("FAIL: max_diff=" + std::to_string(p5_max_diff)).c_str());
    std::printf("%s6     %-9s rms=%-14.2e  %s\n", p_pre.c_str(),
                p6_pass ? "PASS" : "FAIL",
                p6_rms,
                p6_pass ? "finals post-reduce vs FP64 ref (MTP verify T=5)" : ("FAIL: max_diff=" + std::to_string(p6_max_diff)).c_str());
    std::printf("%s7     %-9s %-18s  %s\n", p_pre.c_str(),
                p7_pass ? "PASS" : "FAIL",
                (std::to_string(p7_total_cases - p7_mismatches) + "/" + std::to_string(p7_total_cases) + " tiers").c_str(),
                p7_pass ? (is_i8 ? "split policy table validation (I8 tiers)" : "launch config / envelope validation")
                        : ("FAIL: " + std::to_string(p7_mismatches) + " tiers mismatch").c_str());
    std::printf("--------------------------------------------------------------------------------\n");

    if (json_out) {
        std::printf("{\"dtype\":\"%s\",\"wall_sec\":%.4f,"
                    "\"%s1\":{\"status\":\"%s\",\"gpu_sha256\":\"%s\",\"byte_diff\":%zu},"
                    "\"%s2\":{\"status\":\"%s\",\"gpu_sha256\":\"%s\",\"byte_diff\":%zu},"
                    "\"%s3\":{\"status\":\"%s\",\"rms\":%.2e,\"max_diff\":%.2e},"
                    "\"%s4\":{\"status\":\"%s\",\"rms\":%.2e,\"max_diff\":%.2e},"
                    "\"%s5\":{\"status\":\"%s\",\"rms\":%.2e,\"max_diff\":%.2e},"
                    "\"%s6\":{\"status\":\"%s\",\"rms\":%.2e,\"max_diff\":%.2e},"
                    "\"%s7\":{\"status\":\"%s\",\"mismatches\":%d}}\n",
                    kv_dtype.c_str(), wall_sec,
                    p_pre.c_str(), p1_pass ? "PASS" : "FAIL", p1_sha.c_str(), p1_byte_diff,
                    p_pre.c_str(), p2_pass ? "PASS" : "FAIL", p2_sha.c_str(), p2_byte_diff,
                    p_pre.c_str(), p3_pass ? "PASS" : "FAIL", p3_rms, p3_max_diff,
                    p_pre.c_str(), p4_pass ? "PASS" : "FAIL", p4_rms, p4_max_diff,
                    p_pre.c_str(), p5_pass ? "PASS" : "FAIL", p5_rms, p5_max_diff,
                    p_pre.c_str(), p6_pass ? "PASS" : "FAIL", p6_rms, p6_max_diff,
                    p_pre.c_str(), p7_pass ? "PASS" : "FAIL", p7_mismatches);
    }

    if (!p1_pass) { std::printf("[gate] FAIL at phase %s1 (exit 1)\n", p_pre.c_str()); return 1; }
    if (!p2_pass) { std::printf("[gate] FAIL at phase %s2 (exit 2)\n", p_pre.c_str()); return 2; }
    if (!p3_pass) { std::printf("[gate] FAIL at phase %s3 (exit 3)\n", p_pre.c_str()); return 3; }
    if (!p4_pass) { std::printf("[gate] FAIL at phase %s4 (exit 4)\n", p_pre.c_str()); return 4; }
    if (!p5_pass) { std::printf("[gate] FAIL at phase %s5 (exit 5)\n", p_pre.c_str()); return 5; }
    if (!p6_pass) { std::printf("[gate] FAIL at phase %s6 (exit 6)\n", p_pre.c_str()); return 6; }
    if (!p7_pass) { std::printf("[gate] FAIL at phase %s7 (exit 7)\n", p_pre.c_str()); return 7; }

    std::printf("All active phases PASS in %.3fs.\n", wall_sec);
    return 0;
}
