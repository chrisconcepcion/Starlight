#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/device.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_decode_slice6_kvarn_k3v3_pair.cuh"
#include "ops/kernel/gqa_decode_slice6_kvarn_k5v4.cuh"
#include "ops/launcher/gqa_attention.h"

using namespace starlight;
using namespace starlight::ops;
using G = Gqa27Geometry;

namespace {

constexpr int D        = kGqaHeadDim;
constexpr int KVHeads  = G::KVHeads;
constexpr int QHeads   = G::QHeads;
constexpr int PageKeys = (1 << kPagedKVPageShift);
constexpr int KC       = kKvarnAttnD * kKvarnAttnG * 3 / 8;
constexpr int VC       = kKvarnAttnD * kKvarnAttnG * 3 / 8;
constexpr int SFields  = 1152;
constexpr int NLayers  = 1;
constexpr int Layer    = 0;
constexpr double kBytesPerKey = KVHeads * (double)(KC + VC + SFields * 2) / PageKeys;

#define BENCH_CUDA(call)                                                                       \
    do {                                                                                       \
        const cudaError_t e_ = (call);                                                         \
        if (e_ != cudaSuccess) {                                                               \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, \
                         __LINE__);                                                            \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

cudaStream_t g_stream = nullptr;
int g_active_sms      = 0;

void setup_green_stream(int want_sms) {
    cudaDevResource sm_all{};
    BENCH_CUDA(cudaDeviceGetDevResource(0, &sm_all, cudaDevResourceTypeSm));
    unsigned nb = 1;
    cudaDevResource group{}, remain{};
    BENCH_CUDA(cudaDevSmResourceSplitByCount(&group, &nb, &sm_all, &remain,
                                             cudaDevSmResourceSplitIgnoreSmCoscheduling, want_sms));
    cudaDevResourceDesc_t desc;
    BENCH_CUDA(cudaDevResourceGenerateDesc(&desc, &group, 1));
    cudaExecutionContext_t ctx;
    BENCH_CUDA(cudaGreenCtxCreate(&ctx, desc, 0, 0));
    BENCH_CUDA(cudaExecutionCtxStreamCreate(&g_stream, ctx, cudaStreamNonBlocking, 0));
    g_active_sms = static_cast<int>(group.sm.smCount);
}

std::vector<int> parse_list(const char* env, const char* fallback) {
    std::vector<int> out;
    std::string s = env != nullptr ? env : fallback;
    std::size_t at = 0;
    while (at < s.size()) {
        std::size_t comma = s.find(',', at);
        if (comma == std::string::npos) { comma = s.size(); }
        out.push_back(std::atoi(s.substr(at, comma - at).c_str()));
        at = comma + 1;
    }
    return out;
}

struct Buf {
    void* p = nullptr;
    explicit Buf(std::size_t bytes) { BENCH_CUDA(cudaMalloc(&p, std::max<std::size_t>(bytes, 16))); }
    ~Buf() { cudaFree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
};

double median(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed ? seed : 1) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) * (2.0 / 16777216.0) - 1.0);
    }
    std::uint8_t byte() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint8_t>((s >> 33) & 0xFF);
    }
};

struct K3Cache {
    int window = 0, pages = 0, packed_pages = 0, tail_count = 0;
    Buf kc, vc, scales, bt, tail_k, tail_v;
    static std::size_t page_count(int window) { return (window + PageKeys - 1) / PageKeys + 1; }
    explicit K3Cache(int w)
        : window(w), pages(static_cast<int>(page_count(w))), packed_pages(w / PageKeys), tail_count(w % PageKeys),
          kc((std::size_t)pages * KVHeads * KC), vc((std::size_t)pages * KVHeads * VC),
          scales((std::size_t)SFields * NLayers * KVHeads * pages * 2), bt(pages * 4),
          tail_k((std::size_t)KVHeads * PageKeys * D * 2), tail_v((std::size_t)KVHeads * PageKeys * D * 2) {
        Rng rng(0x5eed1eu + w);
        std::vector<std::uint8_t> kb((std::size_t)pages * KVHeads * KC), vb((std::size_t)pages * KVHeads * VC);
        for (auto& b : kb) { b = rng.byte(); }
        for (auto& b : vb) { b = rng.byte(); }
        BENCH_CUDA(cudaMemcpy(kc.p, kb.data(), kb.size(), cudaMemcpyHostToDevice));
        BENCH_CUDA(cudaMemcpy(vc.p, vb.data(), vb.size(), cudaMemcpyHostToDevice));
        std::vector<__half> sc((std::size_t)SFields * NLayers * KVHeads * pages, __float2half(0.0f));
        for (int h = 0; h < KVHeads; ++h) {
            for (int pg = 0; pg < pages; ++pg) {
                __half* T = sc.data() + (std::size_t)SFields * (Layer + NLayers * (h + KVHeads * pg));
                for (int d2 = 0; d2 < D; ++d2) {
                    T[d2]       = __float2half(0.03f + 0.02f * rng.next());
                    T[256 + d2] = __float2half(0.6f * rng.next());
                    T[576 + d2] = __float2half(1.0f + 0.5f * rng.next());
                }
                for (int g = 0; g < PageKeys; ++g) {
                    T[512 + g]  = __float2half(1.0f + 0.5f * rng.next());
                    T[832 + g]  = __float2half(0.6f * rng.next());
                    T[1088 + g] = __float2half(0.05f + 0.03f * rng.next());
                }
            }
        }
        BENCH_CUDA(cudaMemcpy(scales.p, sc.data(), sc.size() * 2, cudaMemcpyHostToDevice));
        std::vector<std::int32_t> table(pages);
        for (int i = 0; i < pages; ++i) { table[i] = i; }
        BENCH_CUDA(cudaMemcpy(bt.p, table.data(), pages * 4, cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> tail((std::size_t)KVHeads * PageKeys * D);
        for (auto& x : tail) { x = __float2bfloat16(rng.next() * 0.5f); }
        BENCH_CUDA(cudaMemcpy(tail_k.p, tail.data(), tail.size() * 2, cudaMemcpyHostToDevice));
        for (auto& x : tail) { x = __float2bfloat16(rng.next() * 0.5f); }
        BENCH_CUDA(cudaMemcpy(tail_v.p, tail.data(), tail.size() * 2, cudaMemcpyHostToDevice));
    }
    PagedKVLayerView view() {
        PagedKVLayerView v;
        v.k_pages           = Tensor(kc.p, DType::U8, {KC / PageKeys, PageKeys, KVHeads, pages});
        v.v_pages           = Tensor(vc.p, DType::U8, {VC / PageKeys, PageKeys, KVHeads, pages});
        v.kvarn_scale_pages = Tensor(scales.p, DType::FP16, {NLayers, KVHeads, pages, SFields});
        v.block_table       = Tensor(bt.p, DType::I32, {pages});
        v.head_dim          = D;
        v.num_kv_heads      = KVHeads;
        v.dtype             = DType::KVARN_K4V2;
        v.quant_group       = 64;
        v.kvarn_layer       = Layer;
        v.kvarn_k_bits      = 3;
        v.kvarn_v_bits      = 3;
        return v;
    }
    GqaKvarnTail tail() {
        GqaKvarnTail t;
        t.k_tile       = tail_k.p;
        t.v_tile       = tail_v.p;
        t.tail_count   = tail_count;
        t.packed_pages = packed_pages;
        return t;
    }
};

double run_cell(K3Cache& cache, int T, int reps, int last_pos = -1, std::vector<float>* out_host = nullptr,
                int q_col = 0) {
    const int window = cache.window;
    Buf dq((std::size_t)D * QHeads * T * 2), dout((std::size_t)D * QHeads * T * 2), dpos(T * 4);
    constexpr int kMaxCols = 8;
    std::vector<__nv_bfloat16> stream((std::size_t)D * QHeads * kMaxCols);
    Rng rng(0xabcdefu);
    for (auto& x : stream) { x = __float2bfloat16(rng.next() * 0.5f); }
    std::vector<__nv_bfloat16> act(stream.begin() + (std::size_t)D * QHeads * q_col,
                                   stream.begin() + (std::size_t)D * QHeads * (q_col + T));
    BENCH_CUDA(cudaMemcpy(dq.p, act.data(), act.size() * 2, cudaMemcpyHostToDevice));
    const int newest = last_pos < 0 ? window - 1 : last_pos;
    std::vector<std::int32_t> pos(T);
    for (int t = 0; t < T; ++t) { pos[t] = newest - (T - 1) + t; }
    BENCH_CUDA(cudaMemcpy(dpos.p, pos.data(), T * 4, cudaMemcpyHostToDevice));
    PagedKVLayerView view = cache.view();
    Tensor tq(dq.p, DType::BF16, {D, QHeads, T});
    Tensor tp(dpos.p, DType::I32, {T});
    Tensor tout(dout.p, DType::BF16, {D, QHeads, T});
    const GqaExecutionEnvelope env{1, static_cast<std::uint32_t>(window + 8)};
    std::size_t ws_bytes = 0;
    try {
        ws_bytes = gqa_attention_workspace_capacity_bytes(QHeads, DType::KVARN_K4V2, env, 1, T, T);
    } catch (const std::exception& e) {
        std::printf("  T=%d window=%d refused: %s\n", T, window, e.what());
        return 0.0;
    }
    WorkspaceArena work(ws_bytes);
    auto once = [&] {
        gqa_attention_cached(tq, tp, 0.0625f, view, env, work, tout, g_stream, cache.tail());
    };
    try {
        for (int i = 0; i < 5; ++i) { once(); }
    } catch (const std::exception& e) {
        std::printf("  T=%d window=%d refused: %s\n", T, window, e.what());
        return 0.0;
    }
    BENCH_CUDA(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    BENCH_CUDA(cudaEventCreate(&e0));
    BENCH_CUDA(cudaEventCreate(&e1));
    Buf flush(160u << 20);
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        BENCH_CUDA(cudaMemsetAsync(flush.p, r & 0xff, 160u << 20, g_stream));
        BENCH_CUDA(cudaEventRecord(e0, g_stream));
        once();
        BENCH_CUDA(cudaEventRecord(e1, g_stream));
        BENCH_CUDA(cudaEventSynchronize(e1));
        float t = 0.f;
        BENCH_CUDA(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
    }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    if (out_host != nullptr) {
        std::vector<__nv_bfloat16> raw((std::size_t)D * QHeads * T);
        BENCH_CUDA(cudaMemcpy(raw.data(), dout.p, raw.size() * 2, cudaMemcpyDeviceToHost));
        out_host->resize(raw.size());
        for (std::size_t i = 0; i < raw.size(); ++i) { (*out_host)[i] = __bfloat162float(raw[i]); }
    }
    return median(ms) * 1000.0;
}

template <int T, int Skip = 0, int Pair = 0>
void time_direct_splits(K3Cache& cache, int reps, int S) {
    using Geo = GqaGeometry<24, 4, 4>;
    constexpr int kOpt = Pair == 3 ? (kK3FastDequant | kK3FourTiles) : (Pair == 2 ? kK3FastDequant : 0);
    constexpr int Wc = Pair ? kK3WarpsOf<Geo, T, kOpt> : 4;
    static_assert(Pair || Wc * 16 >= T * Geo::GroupSize, "row tile");
    static_assert(!Pair || Skip == 0, "the paired kernel has no phase-skip switches");
    constexpr int kDyn = Pair ? kK3PairSmemBytes<Geo, T, Wc, kOpt> : kKvarnK3V3StageSmemBytes;
    auto kern = [] {
        if constexpr (Pair != 0) {
            return &gqa_decode_slice6_kvarn_k3v3_pair_kernel<Geo, T, Wc, false, false, kOpt>;
        } else {
            return &gqa_decode_slice6_kvarn_k5v4_kernel<Geo, T, Wc, false, false, Skip, 3, 3>;
        }
    }();
    BENCH_CUDA(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kDyn));
    int blocks_per_sm = 0;
    BENCH_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kern, Wc * 32, kDyn));
    cudaDeviceProp prop{};
    BENCH_CUDA(cudaGetDeviceProperties(&prop, 0));
    const int window = cache.window;
    Buf dq((std::size_t)D * QHeads * T * 2), dout((std::size_t)D * QHeads * T * 2), dpos(T * 4);
    Buf acc((std::size_t)D * QHeads * T * 340 * 2), dm((std::size_t)QHeads * T * 340 * 4),
        dl((std::size_t)QHeads * T * 340 * 4);
    std::vector<__nv_bfloat16> act((std::size_t)D * QHeads * T, __float2bfloat16(0.05f));
    BENCH_CUDA(cudaMemcpy(dq.p, act.data(), act.size() * 2, cudaMemcpyHostToDevice));
    std::vector<std::int32_t> pos(T);
    for (int t = 0; t < T; ++t) { pos[t] = window - T + t; }
    BENCH_CUDA(cudaMemcpy(dpos.p, pos.data(), T * 4, cudaMemcpyHostToDevice));
    const float* scales_layer = reinterpret_cast<const float*>(static_cast<const __half*>(cache.scales.p) +
                                                               (std::size_t)Layer * SFields);
    const dim3 grid(KVHeads, S, 1);
    const dim3 rgrid(QHeads, 4, T);
    auto once = [&] {
        kern<<<grid, Wc * 32, kDyn, g_stream>>>(
            static_cast<const __nv_bfloat16*>(dq.p), static_cast<const std::int32_t*>(dpos.p),
            static_cast<const std::uint8_t*>(cache.kc.p), static_cast<const std::uint8_t*>(cache.vc.p),
            scales_layer, SFields * NLayers, cache.pages, static_cast<const std::int32_t*>(cache.bt.p),
            static_cast<const std::int32_t*>(nullptr), static_cast<const std::int32_t*>(nullptr), cache.pages, T, T,
            0, window + 8, 0.25f, static_cast<const __nv_bfloat16*>(cache.tail_k.p),
            static_cast<const __nv_bfloat16*>(cache.tail_v.p), cache.packed_pages, cache.tail_count,
            static_cast<const std::int32_t*>(nullptr), static_cast<const std::int32_t*>(nullptr), 0,
            static_cast<__nv_bfloat16*>(acc.p), static_cast<float*>(dm.p), static_cast<float*>(dl.p),
            static_cast<float*>(nullptr), static_cast<float*>(nullptr), static_cast<__nv_bfloat16*>(nullptr),
            static_cast<std::uint8_t*>(nullptr), static_cast<__nv_bfloat16*>(nullptr), 0, false );
        gqa_attention_small_t_reduce_output_kernel<Geo, 64, false, false, false, false>
            <<<rgrid, 256, 0, g_stream>>>(static_cast<const __nv_bfloat16*>(acc.p),
                                          static_cast<const float*>(dm.p), static_cast<const float*>(dl.p),
                                          static_cast<const std::int32_t*>(dpos.p), nullptr, T, T, 0, 1, S,
                                          static_cast<__nv_bfloat16*>(dout.p));
    };
    for (int i = 0; i < 5; ++i) { once(); }
    BENCH_CUDA(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    BENCH_CUDA(cudaEventCreate(&e0));
    BENCH_CUDA(cudaEventCreate(&e1));
    Buf flush(160u << 20);
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        BENCH_CUDA(cudaMemsetAsync(flush.p, r & 0xff, 160u << 20, g_stream));
        BENCH_CUDA(cudaEventRecord(e0, g_stream));
        once();
        BENCH_CUDA(cudaEventRecord(e1, g_stream));
        BENCH_CUDA(cudaEventSynchronize(e1));
        float t = 0.f;
        BENCH_CUDA(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
    }
    { const cudaError_t le = cudaGetLastError(); if (le != cudaSuccess && le != cudaErrorNotReady) { std::fprintf(stderr, "CUDA error %s\n", cudaGetErrorString(le)); std::exit(1); } }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    const int slots = blocks_per_sm * (g_active_sms != 0 ? g_active_sms : prop.multiProcessorCount);
    const int ctas  = S * KVHeads;
    std::printf("%7d %2d  S=%3d CTAs=%4d slots=%3d waves=%.2f keys/split=%5d  %9.1f us%s", window, T, S, ctas, slots,
                (double)ctas / slots, (window + S - 1) / S, median(ms) * 1000.0, Pair == 3 ? "  [4tile+fast]" : (Pair == 2 ? "  [pair+fast]" : (Pair == 1 ? "  [pair]" : "")));
    if (Skip != 0) { std::printf("  [phases skipped: DbgSkip=%d%s%s%s%s%s%s%s%s]", Skip, (Skip & 1) ? " Kdequant" : "", (Skip & 2) ? " Vdequant" : "", (Skip & 4) ? " QK-mma" : "",
                                 (Skip & 8) ? " softmax" : "", (Skip & 16) ? " PV-mma" : "", (Skip & 32) ? " cp.async" : "", (Skip & 64) ? " acc-fwht" : "", (Skip & 128) ? " writeback" : ""); }
    std::printf("\n");
}

template <int T>
void time_ablation_rows(K3Cache& cache, int reps, int S) {
    time_direct_splits<T, 0>(cache, reps, S);
    time_direct_splits<T, 3>(cache, reps, S);
    time_direct_splits<T, 20>(cache, reps, S);
    time_direct_splits<T, 23>(cache, reps, S);
    time_direct_splits<T, 32>(cache, reps, S);
    time_direct_splits<T, 55>(cache, reps, S);
    time_direct_splits<T, 63>(cache, reps, S);
    time_direct_splits<T, 192>(cache, reps, S);
}

template <int T>
void time_pair_rows(K3Cache& cache, int reps, int S) {
    time_direct_splits<T, 0, 1>(cache, reps, S);
    if constexpr (kK3Warps<GqaGeometry<24, 4, 4>, T> == 4) time_direct_splits<T, 0, 2>(cache, reps, S);
    time_direct_splits<T, 0, 3>(cache, reps, S);
}

void run_split_sweep(const std::vector<int>& windows, const std::vector<int>& tokens, const std::vector<int>& splits,
                     int reps) {
    for (int window : windows) {
        K3Cache cache(window);
        for (int t : tokens) {
            for (int S : splits) {
                const bool ablate = std::getenv("BENCH_K3V3_ABLATE") != nullptr;
                switch (t) {
                case 1: if (ablate) time_ablation_rows<1>(cache, reps, S); else time_direct_splits<1>(cache, reps, S); break;
                case 2: time_direct_splits<2>(cache, reps, S); break;
                case 3: time_direct_splits<3>(cache, reps, S); break;
                case 4: if (ablate) time_ablation_rows<4>(cache, reps, S); else time_direct_splits<4>(cache, reps, S); break;
                case 5: time_direct_splits<5>(cache, reps, S); break;
                case 6: if (ablate) time_ablation_rows<6>(cache, reps, S); else time_direct_splits<6>(cache, reps, S); break;
                case 7: time_direct_splits<7>(cache, reps, S); break;
                case 8: time_direct_splits<8>(cache, reps, S); break;
                default: break;
                }
                if (std::getenv("BENCH_K3V3_PAIR") != nullptr) {
                    switch (t) {
                    case 1: time_pair_rows<1>(cache, reps, S); break;
                    case 2: time_pair_rows<2>(cache, reps, S); break;
                    case 3: time_pair_rows<3>(cache, reps, S); break;
                    case 4: time_pair_rows<4>(cache, reps, S); break;
                    case 5: time_pair_rows<5>(cache, reps, S); break;
                    case 6: time_pair_rows<6>(cache, reps, S); break;
                    case 7: time_pair_rows<7>(cache, reps, S); break;
                    case 8: time_pair_rows<8>(cache, reps, S); break;
                    default: break;
                    }
                }
            }
        }
    }
}

int run_determinism(K3Cache& cache, int window) {
    int rc = 0;
    for (int T : {1, 4, 8}) {
        std::vector<float> a, b;
        if (run_cell(cache, T, 3, window - 1, &a) <= 0.0 || run_cell(cache, T, 3, window - 1, &b) <= 0.0) {
            std::printf("FAIL: T=%d determinism cell refused\n", T);
            return 1;
        }
        std::size_t flips = 0;
        double worst = 0.0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (a[i] != b[i]) { ++flips; worst = std::max(worst, (double)std::fabs(a[i] - b[i])); }
        }
        std::printf("  determinism T=%d window %d: %zu differing elements of %zu (max %.3e)  %s\n", T, window, flips,
                    a.size(), worst, flips == 0 ? "ok" : "FAIL");
        if (flips != 0) { rc = 1; }
    }
    return rc;
}

int run_width_consistency(K3Cache& cache, int window) {
    constexpr int W = 8;
    std::vector<float> wide;
    if (run_cell(cache, W, 3, window - 1, &wide) <= 0.0) {
        std::printf("FAIL: T=8 cell refused\n");
        return 1;
    }
    double worst = 0.0;
    for (int t = 0; t < W; ++t) {
        std::vector<float> one;
        if (run_cell(cache, 1, 3, window - W + t, &one, t) <= 0.0) {
            std::printf("FAIL: T=1 cell refused\n");
            return 1;
        }
        const std::size_t col = (std::size_t)D * QHeads;
        double colworst = 0.0;
        for (std::size_t i = 0; i < col; ++i) {
            colworst = std::max(colworst, (double)std::fabs(wide[(std::size_t)t * col + i] - one[i]));
        }
        worst = std::max(worst, colworst);
        if (std::getenv("BENCH_K3V3_DIAG") != nullptr) {
            std::printf("    column %d (T=1 window %d): max|diff| %.3e  differing q-heads:", t, window - W + t + 1,
                        colworst);
            for (int qh = 0; qh < QHeads; ++qh) {
                std::size_t nd = 0;
                for (int d2 = 0; d2 < D; ++d2) {
                    const std::size_t i = (std::size_t)qh * D + d2;
                    if (wide[(std::size_t)t * col + i] != one[i]) { ++nd; }
                }
                if (nd != 0) { std::printf(" %d(%zu)", qh, nd); }
            }
            std::printf("\n");
        }
    }
    const bool ok = worst <= 2.0e-2;
    std::printf("  consistency T=8 vs 8xT=1 at window %d: max|diff| %.3e (limit 2e-2)  %s\n", window, worst,
                ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

int run_wave_capacity_guard() {
    using Geo = Gqa27Geometry;
    constexpr int Wc = 4;
    constexpr int kDyn = kKvarnK3V3StageSmemBytes;
    auto kernel = &gqa_decode_slice6_kvarn_k5v4_kernel<Geo, 8, Wc, false, false, 0, 3, 3>;
    BENCH_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kDyn));
    int blocks_per_sm = 0;
    BENCH_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, Wc * 32, kDyn));
    int sms = 0;
    BENCH_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    if (const char* emu = std::getenv("STARLIGHT_EMULATE_SMS")) { sms = std::atoi(emu); }
    const int slots = blocks_per_sm * sms;
    std::printf("wave-capacity guard (K3V3): %d SMs x %d CTAs/SM = %d resident slots (= %d splits x %d kv-heads)\n",
                sms, blocks_per_sm, slots, slots / Geo::KVHeads, Geo::KVHeads);
    int rc = 0;
    for (int window : {512, 2048, 5000, 10008, 20000, 40008, 100008, 160000}) {
        for (int T : {1, 4, 8}) {
            const GqaExecutionEnvelope env{1, static_cast<std::uint32_t>(window)};
            const int cap  = detail::gqa_attention_kvarn_split_capacity(Geo::QHeads, Geo::KVHeads, T, 3, 3, env);
            const int ctas = cap * Geo::KVHeads;
            const int want = std::min(slots, Geo::KVHeads * ((window + kGqaWaveKeysPerSplit - 1) / kGqaWaveKeysPerSplit));
            const bool over  = ctas > slots;
            const bool under = ctas < want - Geo::KVHeads;
            if (over || under) {
                std::printf("  FAIL window %6d T=%d: capacity %3d splits = %4d CTAs, slots %d, expected ~%d (%s)\n",
                            window, T, cap, ctas, slots, want, over ? "OVERSUBSCRIBED: tail wave" : "UNDER-FILLED");
                rc = 1;
            }
        }
    }
    if (rc == 0) { std::printf("  ok: every window's grid fits one resident wave and fills it when the keys allow\n"); }
    return rc;
}

int run_wide_width_guard() {
    constexpr double kWideRatioLimit = 3.0;
    constexpr int kWindow = 10000;
    constexpr int kGuardReps = 11;
    K3Cache cache(kWindow);
    const double t6 = run_cell(cache, 6, kGuardReps);
    std::printf("wide-width guard (K3V3, window %d, A3 cached): T=6 %.1f us\n", kWindow, t6);
    if (t6 <= 0.0) {
        std::printf("FAIL: T=6 reference cell refused\n");
        return 1;
    }
    int rc = 0;
    for (int T : {7, 8}) {
        const double t = run_cell(cache, T, kGuardReps);
        const double ratio = t > 0.0 ? t / t6 : 1e9;
        const bool ok = t > 0.0 && ratio <= kWideRatioLimit;
        std::printf("  T=%d  %.1f us  ratio-to-T6 %.2fx  limit %.1fx  %s\n", T, t, ratio, kWideRatioLimit,
                    ok ? "ok" : "FAIL (materialize-route cliff)");
        if (!ok) { rc = 1; }
    }
    if (run_determinism(cache, kWindow) != 0) { rc = 1; }
    if (run_width_consistency(cache, kWindow) != 0) { rc = 1; }
    return rc;
}

}

int main() {
    if (std::getenv("BENCH_SMS") != nullptr) {
        setup_green_stream(std::atoi(std::getenv("BENCH_SMS")));
    } else if (std::getenv("STARLIGHT_EMULATE_SMS") != nullptr) {
        setup_green_stream(std::atoi(std::getenv("STARLIGHT_EMULATE_SMS")));
    }
    cudaDeviceProp prop{};
    BENCH_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s  SMs=%d%s  (kv bytes/key = %.0f)\n", prop.name,
                g_active_sms != 0 ? g_active_sms : prop.multiProcessorCount,
                g_active_sms != 0 ? " (green-context partition)" : "", kBytesPerKey);
    const bool full = std::getenv("BENCH_K3V3_WINDOWS") != nullptr;
    if (!full) {
        int rc = run_wave_capacity_guard();
        if (run_wide_width_guard() != 0) { rc = 1; }
        return rc;
    }
    const std::vector<int> windows = parse_list(std::getenv("BENCH_K3V3_WINDOWS"), "10000");
    const std::vector<int> tokens  = parse_list(std::getenv("BENCH_K3V3_TOKENS"), "1,4,8");
    const int reps = std::getenv("BENCH_K3V3_REPS") != nullptr ? std::atoi(std::getenv("BENCH_K3V3_REPS")) : 40;
    if (std::getenv("BENCH_K3V3_SPLITS") != nullptr) {
        run_split_sweep(windows, tokens, parse_list(std::getenv("BENCH_K3V3_SPLITS"), "35"), reps);
        return 0;
    }
    std::printf("%8s %3s %10s %10s %9s\n", "window", "T", "us/call", "KV MB", "GB/s");
    for (int window : windows) {
        K3Cache cache(window);
        for (int T : tokens) {
            const double us = run_cell(cache, T, reps);
            if (us <= 0.0) { continue; }
            const double mb = window * kBytesPerKey / 1e6;
            std::printf("%8d %3d %10.1f %10.2f %9.1f\n", window, T, us, mb, mb * 1e6 / (us * 1e-6) / 1e9);
        }
    }
    return 0;
}
