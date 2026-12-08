#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/arena.h"
#include "core/device.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_decode_slice5_i4.cuh"
#include "ops/launcher/gqa_attention.h"

using namespace starlight;
using namespace starlight::ops;
using G = Gqa27Geometry;

namespace {

constexpr int D        = kGqaHeadDim;
constexpr int KVHeads  = G::KVHeads;
constexpr int QHeads   = G::QHeads;
constexpr int PageKeys = (1 << kPagedKVPageShift);
constexpr int CodeRow  = D / 2;
constexpr double kBytesPerKey = KVHeads * 2.0 * (CodeRow + 4 * sizeof(__half));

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
int g_active_sms = 0;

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

double run_cell(int window, int T, bool append, int reps, bool masked, int last_pos = -1,
                std::vector<float>* out_host = nullptr) {
    const int pages = (window + 16 + PageKeys - 1) / PageKeys;
    const std::size_t code_bytes  = (std::size_t)CodeRow * PageKeys * KVHeads * pages;
    const std::size_t scale_count = (std::size_t)4 * PageKeys * KVHeads * pages;

    Buf dck(code_bytes), dcv(code_bytes), dks(scale_count * 2), dvs(scale_count * 2);
    Buf dbt(pages * sizeof(std::int32_t)), dtr(sizeof(std::int32_t)), dvalid(sizeof(std::int32_t));
    Buf dq((std::size_t)D * QHeads * T * 2), dkn((std::size_t)D * KVHeads * T * 2),
        dvn((std::size_t)D * KVHeads * T * 2), dout((std::size_t)D * QHeads * T * 2),
        dpos(T * sizeof(std::int32_t));

    std::vector<std::uint8_t> codes(code_bytes);
    for (std::size_t i = 0; i < codes.size(); ++i) { codes[i] = static_cast<std::uint8_t>((i * 2654435761u) >> 24); }
    BENCH_CUDA(cudaMemcpy(dck.p, codes.data(), code_bytes, cudaMemcpyHostToDevice));
    BENCH_CUDA(cudaMemcpy(dcv.p, codes.data(), code_bytes, cudaMemcpyHostToDevice));
    std::vector<__half> scales(scale_count, __float2half(0.1f));
    BENCH_CUDA(cudaMemcpy(dks.p, scales.data(), scale_count * 2, cudaMemcpyHostToDevice));
    BENCH_CUDA(cudaMemcpy(dvs.p, scales.data(), scale_count * 2, cudaMemcpyHostToDevice));
    std::vector<__nv_bfloat16> act((std::size_t)D * std::max(QHeads, 2 * KVHeads) * T, __float2bfloat16(0.05f));
    BENCH_CUDA(cudaMemcpy(dq.p, act.data(), (std::size_t)D * QHeads * T * 2, cudaMemcpyHostToDevice));
    BENCH_CUDA(cudaMemcpy(dkn.p, act.data(), (std::size_t)D * KVHeads * T * 2, cudaMemcpyHostToDevice));
    BENCH_CUDA(cudaMemcpy(dvn.p, act.data(), (std::size_t)D * KVHeads * T * 2, cudaMemcpyHostToDevice));
    std::vector<std::int32_t> table(pages);
    for (int i = 0; i < pages; ++i) { table[i] = (i * 7 + 1) % pages; }
    {
        std::vector<char> seen(pages, 0);
        bool bijective = true;
        for (int v : table) { if (seen[v]) { bijective = false; } seen[v] = 1; }
        if (!bijective) { for (int i = 0; i < pages; ++i) { table[i] = i; } }
    }
    BENCH_CUDA(cudaMemcpy(dbt.p, table.data(), pages * sizeof(std::int32_t), cudaMemcpyHostToDevice));
    const std::int32_t row0 = 0, valid_cols = T;
    BENCH_CUDA(cudaMemcpy(dtr.p, &row0, 4, cudaMemcpyHostToDevice));
    BENCH_CUDA(cudaMemcpy(dvalid.p, &valid_cols, 4, cudaMemcpyHostToDevice));
    std::vector<std::int32_t> pos(T);
    const int newest = last_pos < 0 ? window - 1 : last_pos;
    for (int t = 0; t < T; ++t) { pos[t] = newest - (T - 1) + t; }
    BENCH_CUDA(cudaMemcpy(dpos.p, pos.data(), T * sizeof(std::int32_t), cudaMemcpyHostToDevice));

    PagedKVLayerView view;
    view.k_pages       = Tensor(dck.p, DType::U8, {CodeRow, PageKeys, KVHeads, pages});
    view.v_pages       = Tensor(dcv.p, DType::U8, {CodeRow, PageKeys, KVHeads, pages});
    view.k_scale_pages = Tensor(dks.p, DType::FP16, {4, PageKeys, KVHeads, pages});
    view.v_scale_pages = Tensor(dvs.p, DType::FP16, {4, PageKeys, KVHeads, pages});
    view.block_table   = Tensor(dbt.p, DType::I32, {pages});
    view.num_kv_heads  = KVHeads;
    view.head_dim      = D;
    view.dtype         = DType::I4;
    view.quant_group   = 64;
    PagedKVBatchLayerView bview;
    bview.k_pages       = view.k_pages;
    bview.v_pages       = view.v_pages;
    bview.k_scale_pages = view.k_scale_pages;
    bview.v_scale_pages = view.v_scale_pages;
    bview.block_tables  = Tensor(dbt.p, DType::I32, {pages, 1});
    bview.head_dim      = D;
    bview.num_kv_heads  = KVHeads;
    bview.dtype         = DType::I4;
    bview.quant_group   = 64;

    Tensor tq(dq.p, DType::BF16, {D, QHeads, T});
    Tensor tk(dkn.p, DType::BF16, {D, KVHeads, T});
    Tensor tv(dvn.p, DType::BF16, {D, KVHeads, T});
    Tensor tp(dpos.p, DType::I32, {T});
    Tensor trow(dtr.p, DType::I32, {1});
    Tensor tvalid(dvalid.p, DType::I32, {1});
    Tensor tout(dout.p, DType::BF16, {D, QHeads, T});
    const GqaExecutionEnvelope env{1, static_cast<std::uint32_t>(window + 8)};
    std::size_t ws_bytes = 0;
    try {
        ws_bytes = gqa_attention_workspace_capacity_bytes(QHeads, DType::I4, env, 1, T, T);
    } catch (const std::exception& e) {
        std::printf("  T=%d window=%d refused: %s\n", T, window, e.what());
        return 0.0;
    }
    Buf wbuf(std::max<std::size_t>(ws_bytes, 256));
    WorkspaceArena work(DeviceSpan{wbuf.p, std::max<std::size_t>(ws_bytes, 256)});

    cudaEvent_t e0, e1;
    BENCH_CUDA(cudaEventCreate(&e0));
    BENCH_CUDA(cudaEventCreate(&e1));
    auto once = [&] {
        if (append) {
            gqa_attention(tq, tk, tv, tp, masked ? tvalid : Tensor{}, trow, 0.0625f, bview, env, work, tout, g_stream);
        } else {
            gqa_attention_cached(tq, tp, 0.0625f, view, env, work, tout, g_stream);
        }
    };
    try {
        for (int i = 0; i < 5; ++i) { once(); }
    } catch (const std::exception& e) {
        std::printf("  T=%d window=%d refused: %s\n", T, window, e.what());
        cudaEventDestroy(e0);
        cudaEventDestroy(e1);
        return 0.0;
    }
    BENCH_CUDA(cudaDeviceSynchronize());
    std::vector<float> ms;
    Buf flush(160u << 20);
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


struct DirectBuffers {
    int window = 0;
    int pages  = 0;
    Buf* ck = nullptr; Buf* cv = nullptr; Buf* ks = nullptr; Buf* vs = nullptr;
    Buf* bt = nullptr; Buf* row = nullptr; Buf* valid = nullptr; Buf* pos = nullptr;
    Buf* q = nullptr; Buf* kn = nullptr; Buf* vn = nullptr; Buf* out = nullptr;
    Buf* pacc = nullptr; Buf* pm = nullptr; Buf* pl = nullptr; Buf* flush = nullptr;
};

template <int K>
int host_policy_splits(int window) {
    constexpr int Scale = K;
    int target = 480 / Scale;
    if (window <= 4096) { target = 64 / Scale; }
    else if (window <= 8198) { target = 128 / Scale; }
    else if (window <= 16390) { target = 256 / Scale; }
    int splits = (window + target - 1) / target;
    splits = splits > 4 * Scale ? splits : 4 * Scale;
    return splits < 85 * Scale ? splits : 85 * Scale;
}

template <int K, int T, int WcFixed = 0>
void time_direct(const DirectBuffers& b, int window, int reps) {
    using Geo = GqaGeometry<24, 4, K>;
    constexpr int CapRows = T * Geo::GroupSize;
    constexpr int Wc = WcFixed != 0 ? WcFixed : kI4Warps<Geo, T>;
    static_assert(kI4RowTiles<Geo, T> * 16 >= CapRows, "row tile");
    static_assert(Wc % kI4RowTiles<Geo, T> == 0, "CTA warps must be a whole number of warps per row tile");
    constexpr int Smem = kI4SmemBytes<Geo, T, Wc>;
    using Kernel = decltype(&gqa_decode_slice5_i4_kernel<Geo, T, Wc, false, true, GqaAppendInput>);
    Kernel kernel = &gqa_decode_slice5_i4_kernel<Geo, T, Wc, false, true, GqaAppendInput>;
    BENCH_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
    int blocks_per_sm = 0;
    BENCH_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, Wc * 32, Smem));
    cudaFuncAttributes fa{};
    BENCH_CUDA(cudaFuncGetAttributes(&fa, kernel));
    cudaDeviceProp prop{};
    BENCH_CUDA(cudaGetDeviceProperties(&prop, 0));
    const int capacity = std::max(host_policy_splits<K>(window), host_policy_splits<K>(window + 8));
    const int active   = host_policy_splits<K>(window);
    const dim3 grid(Geo::KVHeads, capacity, 1);
    const dim3 rgrid(Geo::QHeads, 4, T);
    GqaAppendInput input{static_cast<const __nv_bfloat16*>(b.kn->p), static_cast<const __nv_bfloat16*>(b.vn->p)};
    auto once = [&] {
        kernel<<<grid, Wc * 32, Smem, g_stream>>>(
            static_cast<const __nv_bfloat16*>(b.q->p), input, static_cast<const std::int32_t*>(b.pos->p),
            static_cast<std::uint8_t*>(b.ck->p), static_cast<std::uint8_t*>(b.cv->p),
            static_cast<__half*>(b.ks->p), static_cast<__half*>(b.vs->p),
            static_cast<const std::int32_t*>(b.bt->p), static_cast<const std::int32_t*>(b.valid->p),
            static_cast<const std::int32_t*>(b.row->p), b.pages, T, T, 0, window + 8, 0.0625f,
            static_cast<__nv_bfloat16*>(b.pacc->p), static_cast<float*>(b.pm->p), static_cast<float*>(b.pl->p),
            nullptr, nullptr, nullptr);
        gqa_attention_small_t_reduce_output_kernel<Geo, 64, false, false, true, false, kGqaI4SplitPolicy<Geo>>
            <<<rgrid, 256, 0, g_stream>>>(
            static_cast<const __nv_bfloat16*>(b.pacc->p), static_cast<const float*>(b.pm->p),
            static_cast<const float*>(b.pl->p), static_cast<const std::int32_t*>(b.pos->p),
            static_cast<const std::int32_t*>(b.valid->p), T, T, 0, 1, capacity,
            static_cast<__nv_bfloat16*>(b.out->p));
    };
    for (int i = 0; i < 5; ++i) { once(); }
    BENCH_CUDA(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    BENCH_CUDA(cudaEventCreate(&e0));
    BENCH_CUDA(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        BENCH_CUDA(cudaMemsetAsync(b.flush->p, r & 0xff, 160u << 20, g_stream));
        BENCH_CUDA(cudaEventRecord(e0, g_stream));
        once();
        BENCH_CUDA(cudaEventRecord(e1, g_stream));
        BENCH_CUDA(cudaEventSynchronize(e1));
        float t = 0.f;
        BENCH_CUDA(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
    }
    { const cudaError_t le_ = cudaGetLastError(); if (le_ != cudaSuccess && le_ != cudaErrorNotReady) { std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(le_), __FILE__, __LINE__); std::exit(1); } }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    const double us = median(ms) * 1000.0;
    const double mb = window * kBytesPerKey / 1e6;
    std::printf("%7d %2d %2d %2d %5d %6d %6d %5d %4d %9.1f %8.1f\n", window, T, K, Wc, active, active * Geo::KVHeads,
                capacity * Geo::KVHeads, blocks_per_sm * (g_active_sms != 0 ? g_active_sms : prop.multiProcessorCount), fa.numRegs, us,
                mb * 1e6 / (us * 1e-6) / 1e9);
}

template <int K>
void sweep_tokens(const DirectBuffers& b, int window, int reps, const std::vector<int>& tokens) {
    for (int t : tokens) {
        switch (t) {
        case 1: time_direct<K, 1>(b, window, reps); time_direct<K, 1, 4>(b, window, reps); break;
        case 2: time_direct<K, 2>(b, window, reps); time_direct<K, 2, 4>(b, window, reps); break;
        case 3: time_direct<K, 3>(b, window, reps); time_direct<K, 3, 4>(b, window, reps); break;
        case 4: time_direct<K, 4>(b, window, reps); time_direct<K, 4, 4>(b, window, reps); break;
        case 5: time_direct<K, 5>(b, window, reps); time_direct<K, 5, 4>(b, window, reps); break;
        case 6: time_direct<K, 6>(b, window, reps); break;
        case 7: time_direct<K, 7>(b, window, reps); break;
        case 8: time_direct<K, 8>(b, window, reps); break;
        default: break;
        }
    }
}


template <int T>
void time_direct_splits(const DirectBuffers& b, int window, int reps, int S) {
    using Geo = GqaGeometry<24, 4, 4>;
    constexpr int CapRows = T * Geo::GroupSize;
    constexpr int Wc = kI4Warps<Geo, T>;
    static_assert(kI4RowTiles<Geo, T> * 16 >= CapRows, "row tile");
    constexpr int Smem = kI4SmemBytes<Geo, T, Wc>;
    auto kernel = &gqa_decode_slice5_i4_kernel<Geo, T, Wc, false, true, GqaAppendInput>;
    BENCH_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
    int blocks_per_sm = 0;
    BENCH_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, Wc * 32, Smem));
    cudaDeviceProp prop{};
    BENCH_CUDA(cudaGetDeviceProperties(&prop, 0));
    const dim3 grid(Geo::KVHeads, S, 1);
    const dim3 rgrid(Geo::QHeads, 4, T);
    GqaAppendInput input{static_cast<const __nv_bfloat16*>(b.kn->p), static_cast<const __nv_bfloat16*>(b.vn->p)};
    auto once = [&] {
        kernel<<<grid, Wc * 32, Smem, g_stream>>>(
            static_cast<const __nv_bfloat16*>(b.q->p), input, static_cast<const std::int32_t*>(b.pos->p),
            static_cast<std::uint8_t*>(b.ck->p), static_cast<std::uint8_t*>(b.cv->p),
            static_cast<__half*>(b.ks->p), static_cast<__half*>(b.vs->p),
            static_cast<const std::int32_t*>(b.bt->p), static_cast<const std::int32_t*>(b.valid->p),
            static_cast<const std::int32_t*>(b.row->p), b.pages, T, T, 0, window + 8, 0.0625f,
            static_cast<__nv_bfloat16*>(b.pacc->p), static_cast<float*>(b.pm->p), static_cast<float*>(b.pl->p),
            nullptr, nullptr, nullptr);
        gqa_attention_small_t_reduce_output_kernel<Geo, 64, false, false, true, false, kGqaI4SplitPolicy<Geo>>
            <<<rgrid, 256, 0, g_stream>>>(
            static_cast<const __nv_bfloat16*>(b.pacc->p), static_cast<const float*>(b.pm->p),
            static_cast<const float*>(b.pl->p), static_cast<const std::int32_t*>(b.pos->p),
            static_cast<const std::int32_t*>(b.valid->p), T, T, 0, 1, S, static_cast<__nv_bfloat16*>(b.out->p));
    };
    for (int i = 0; i < 5; ++i) { once(); }
    BENCH_CUDA(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    BENCH_CUDA(cudaEventCreate(&e0));
    BENCH_CUDA(cudaEventCreate(&e1));
    std::vector<float> ms;
    for (int r = 0; r < reps; ++r) {
        BENCH_CUDA(cudaMemsetAsync(b.flush->p, r & 0xff, 160u << 20, g_stream));
        BENCH_CUDA(cudaEventRecord(e0, g_stream));
        once();
        BENCH_CUDA(cudaEventRecord(e1, g_stream));
        BENCH_CUDA(cudaEventSynchronize(e1));
        float t = 0.f;
        BENCH_CUDA(cudaEventElapsedTime(&t, e0, e1));
        ms.push_back(t);
    }
    { const cudaError_t le_ = cudaGetLastError(); if (le_ != cudaSuccess && le_ != cudaErrorNotReady) { std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(le_), __FILE__, __LINE__); std::exit(1); } }
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    const double us = median(ms) * 1000.0;
    const int slots = blocks_per_sm * (g_active_sms != 0 ? g_active_sms : prop.multiProcessorCount);
    const int ctas  = S * Geo::KVHeads;
    std::printf("%7d %2d  S=%3d CTAs=%4d slots=%3d waves=%.2f keys/split=%5d  %9.1f us\n", window, T, S, ctas, slots,
                (double)ctas / slots, (window + S - 1) / S, us);
}

template <int T>
void sweep_splits_for(const DirectBuffers& b, int window, int reps, const std::vector<int>& splits) {
    for (int S : splits) { time_direct_splits<T>(b, window, reps, S); }
}

void run_density_sweep(const std::vector<int>& windows, const std::vector<int>& tokens,
                       const std::vector<int>& densities, int reps) {
    std::printf("\n%7s %2s %2s %2s %5s %6s %6s %5s %4s %9s %8s\n", "window", "T", "K", "Wc", "act.sp", "CTAs", "grid", "slots",
                "regs", "us", "GB/s");
    for (int window : windows) {
        DirectBuffers b;
        b.window = window;
        b.pages  = (window + 16 + PageKeys - 1) / PageKeys;
        const std::size_t code_bytes  = (std::size_t)CodeRow * PageKeys * KVHeads * b.pages;
        const std::size_t scale_count = (std::size_t)4 * PageKeys * KVHeads * b.pages;
        Buf ck(code_bytes), cv(code_bytes), ks(scale_count * 2), vs(scale_count * 2), bt(b.pages * 4), row(4),
            valid(4), pos(8 * 4), q((std::size_t)D * QHeads * 8 * 2), kn((std::size_t)D * KVHeads * 8 * 2),
            vn((std::size_t)D * KVHeads * 8 * 2), out((std::size_t)D * QHeads * 8 * 2),
            pacc((std::size_t)D * QHeads * 8 * 340 * 2), pm((std::size_t)QHeads * 8 * 340 * 4),
            pl((std::size_t)QHeads * 8 * 340 * 4), flush(160u << 20);
        b.ck = &ck; b.cv = &cv; b.ks = &ks; b.vs = &vs; b.bt = &bt; b.row = &row; b.valid = &valid; b.pos = &pos;
        b.q = &q; b.kn = &kn; b.vn = &vn; b.out = &out; b.pacc = &pacc; b.pm = &pm; b.pl = &pl; b.flush = &flush;
        std::vector<std::uint8_t> codes(code_bytes);
        for (std::size_t i = 0; i < codes.size(); ++i) { codes[i] = static_cast<std::uint8_t>((i * 2654435761u) >> 24); }
        BENCH_CUDA(cudaMemcpy(ck.p, codes.data(), code_bytes, cudaMemcpyHostToDevice));
        BENCH_CUDA(cudaMemcpy(cv.p, codes.data(), code_bytes, cudaMemcpyHostToDevice));
        std::vector<__half> scales(scale_count, __float2half(0.1f));
        BENCH_CUDA(cudaMemcpy(ks.p, scales.data(), scale_count * 2, cudaMemcpyHostToDevice));
        BENCH_CUDA(cudaMemcpy(vs.p, scales.data(), scale_count * 2, cudaMemcpyHostToDevice));
        std::vector<__nv_bfloat16> act((std::size_t)D * QHeads * 8, __float2bfloat16(0.05f));
        BENCH_CUDA(cudaMemcpy(q.p, act.data(), (std::size_t)D * QHeads * 8 * 2, cudaMemcpyHostToDevice));
        BENCH_CUDA(cudaMemcpy(kn.p, act.data(), (std::size_t)D * KVHeads * 8 * 2, cudaMemcpyHostToDevice));
        BENCH_CUDA(cudaMemcpy(vn.p, act.data(), (std::size_t)D * KVHeads * 8 * 2, cudaMemcpyHostToDevice));
        std::vector<std::int32_t> table(b.pages);
        for (int i = 0; i < b.pages; ++i) { table[i] = i; }
        BENCH_CUDA(cudaMemcpy(bt.p, table.data(), b.pages * 4, cudaMemcpyHostToDevice));
        for (int t : tokens) {
            const std::int32_t row0 = 0, valid_cols = t;
            std::vector<std::int32_t> p(8);
            for (int i = 0; i < t; ++i) { p[i] = window - t + i; }
            BENCH_CUDA(cudaMemcpy(row.p, &row0, 4, cudaMemcpyHostToDevice));
            BENCH_CUDA(cudaMemcpy(valid.p, &valid_cols, 4, cudaMemcpyHostToDevice));
            BENCH_CUDA(cudaMemcpy(pos.p, p.data(), 8 * 4, cudaMemcpyHostToDevice));
            if (std::getenv("BENCH_I4_SPLITS") != nullptr) {
                const std::vector<int> sp = parse_list(std::getenv("BENCH_I4_SPLITS"), "35");
                switch (t) {
                case 1: sweep_splits_for<1>(b, window, reps, sp); break;
                case 2: sweep_splits_for<2>(b, window, reps, sp); break;
                case 4: sweep_splits_for<4>(b, window, reps, sp); break;
                case 6: sweep_splits_for<6>(b, window, reps, sp); break;
                case 8: sweep_splits_for<8>(b, window, reps, sp); break;
                default: break;
                }
                continue;
            }
            for (int k : densities) {
                switch (k) {
                case 1: sweep_tokens<1>(b, window, reps, {t}); break;
                case 2: sweep_tokens<2>(b, window, reps, {t}); break;
                case 3: sweep_tokens<3>(b, window, reps, {t}); break;
                case 4: sweep_tokens<4>(b, window, reps, {t}); break;
                default: break;
                }
            }
        }
    }
}

}

int run_width_consistency(int window) {
    constexpr int W = 8;
    std::vector<float> wide;
    const double t8 = run_cell(window, W, false, 3, false, window - 1, &wide);
    if (t8 <= 0.0) {
        std::printf("FAIL: T=8 A3 cell refused\n");
        return 1;
    }
    double worst = 0.0;
    for (int t = 0; t < W; ++t) {
        std::vector<float> one;
        const int pos = window - W + t;
        if (run_cell(window, 1, false, 3, false, pos, &one) <= 0.0) {
            std::printf("FAIL: T=1 A3 cell refused\n");
            return 1;
        }
        const std::size_t col = (std::size_t)D * QHeads;
        for (std::size_t i = 0; i < col; ++i) {
            worst = std::max(worst, (double)std::fabs(wide[(std::size_t)t * col + i] - one[i]));
        }
    }
    const bool ok = worst <= 1.0e-2;
    std::printf("  consistency T=8 vs 8xT=1 at window %d: max|diff| %.3e (limit 1e-2)  %s\n", window, worst,
                ok ? "ok" : "FAIL");
    return ok ? 0 : 1;
}

int run_wave_capacity_guard() {
    using Geo = Gqa27Geometry;
    constexpr int Wc = kI4Warps<Geo, 8>;
    constexpr int Smem = kI4SmemBytes<Geo, 8, Wc>;
    auto kernel = &gqa_decode_slice5_i4_kernel<Geo, 8, Wc, false, true, GqaAppendInput>;
    BENCH_CUDA(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Smem));
    int blocks_per_sm = 0;
    BENCH_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, kernel, Wc * 32, Smem));
    int sms = 0;
    BENCH_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    if (const char* emu = std::getenv("STARLIGHT_EMULATE_SMS")) { sms = std::atoi(emu); }
    const int slots = blocks_per_sm * sms;
    int rc = 0;
    std::printf("wave-capacity guard: %d SMs x %d CTAs/SM = %d resident slots (= %d splits x %d kv-heads)\n", sms,
                blocks_per_sm, slots, slots / Geo::KVHeads, Geo::KVHeads);
    for (int window : {512, 2048, 5000, 10008, 20000, 40008, 100008, 160000}) {
        for (int T : {1, 4, 8}) {
            const GqaExecutionEnvelope env{1, static_cast<std::uint32_t>(window)};
            const int cap  = detail::gqa_attention_split_capacity(Geo::QHeads, T, DType::I4, env);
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
    const double t6 = run_cell(kWindow, 6, true, kGuardReps, true);
    int rc = 0;
    std::printf("wide-width guard (window %d, A1 append+mask, A3 skipped): T=6 %.1f us\n", kWindow, t6);
    if (t6 <= 0.0) {
        std::printf("FAIL: T=6 reference cell refused\n");
        return 1;
    }
    for (int T : {7, 8}) {
        const double t = run_cell(kWindow, T, true, kGuardReps, true);
        const double ratio = t > 0.0 ? t / t6 : 1e9;
        const bool ok = t > 0.0 && ratio <= kWideRatioLimit;
        std::printf("  T=%d  %.1f us  ratio-to-T6 %.2fx  limit %.1fx  %s\n", T, t, ratio, kWideRatioLimit,
                    ok ? "ok" : "FAIL (prompt-route cliff)");
        if (!ok) { rc = 1; }
    }
    if (run_width_consistency(kWindow) != 0) { rc = 1; }
    return rc;
}

int main() {
    if (std::getenv("BENCH_SMS") != nullptr) {
        setup_green_stream(std::atoi(std::getenv("BENCH_SMS")));
    } else if (std::getenv("STARLIGHT_EMULATE_SMS") != nullptr) {
        setup_green_stream(std::atoi(std::getenv("STARLIGHT_EMULATE_SMS")));
    }
    const bool full = std::getenv("BENCH_I4_WINDOWS") != nullptr;
    if (!full && std::getenv("BENCH_I4_DENSITY") == nullptr) {
        cudaDeviceProp p0{};
        BENCH_CUDA(cudaGetDeviceProperties(&p0, 0));
        std::printf("device %s  SMs=%d\n", p0.name, p0.multiProcessorCount);
        int rc = run_wave_capacity_guard();
        if (run_wide_width_guard() != 0) { rc = 1; }
        return rc;
    }
    const std::vector<int> windows = parse_list(std::getenv("BENCH_I4_WINDOWS"), "2048");
    const std::vector<int> tokens  = parse_list(std::getenv("BENCH_I4_TOKENS"), "1,4,8");
    const int reps = std::getenv("BENCH_I4_REPS") != nullptr ? std::atoi(std::getenv("BENCH_I4_REPS")) : (full ? 40 : 5);

    cudaDeviceProp prop{};
    BENCH_CUDA(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s  SMs=%d%s  (kv bytes/key = %.0f)\n", prop.name,
                g_active_sms != 0 ? g_active_sms : prop.multiProcessorCount,
                g_active_sms != 0 ? " (green-context partition)" : "", kBytesPerKey);
    std::printf("%8s %3s %-14s %10s %10s %9s\n", "window", "T", "route", "us/call", "KV MB", "GB/s");
    const bool run_op = std::getenv("BENCH_I4_OP") == nullptr || std::getenv("BENCH_I4_OP")[0] != '0';
    for (int window : run_op ? windows : std::vector<int>{}) {
        for (int T : tokens) {
            for (int mode = 0; mode < 2; ++mode) {
                const bool append = mode == 0;
                const double us = run_cell(window, T, append, reps, append);
                if (us <= 0.0) { continue; }
                const double mb = window * kBytesPerKey / 1e6;
                std::printf("%8d %3d %-14s %10.1f %10.2f %9.1f\n", window, T, append ? "A1 append+mask" : "A3 cached", us,
                            mb, mb * 1e6 / (us * 1e-6) / 1e9);
            }
        }
    }
    if (std::getenv("BENCH_I4_DENSITY") != nullptr) {
        run_density_sweep(windows, tokens, parse_list(std::getenv("BENCH_I4_DENSITY"), "1,2,3,4"), reps);
    }
    return 0;
}
