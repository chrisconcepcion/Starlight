#include "core/arena.h"
#include "core/device.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_attention_kvarn_flash.cuh"
#include "ops/kernel/gqa_attention_kvarn_mma.cuh"
#include "ops/kernel/gqa_attention_kvarn_decode_packed.inc"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>

using namespace starlight;
using namespace starlight::ops;

namespace {
constexpr int kD       = kKvarnAttnD;
constexpr int kG       = kKvarnAttnG;
constexpr int kQHeads  = 12;
constexpr int kKVHeads = 2;
constexpr int kScalesPerTileLocal = 1152;

const int kPages = [] { const char* e = std::getenv("BENCH_PAGES"); return e ? std::atoi(e) : 625; }();
const int kT     = [] { const char* e = std::getenv("BENCH_T");     return e ? std::atoi(e) : 1; }();
const int kReps  = [] { const char* e = std::getenv("BENCH_REPS");  return e ? std::atoi(e) : 3; }();

#define BENCH_CHECK(x)                                                    \
    do {                                                                  \
        auto e_ = (x);                                                    \
        if (e_ != cudaSuccess) {                                          \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), \
                        __FILE__, __LINE__);                              \
            std::exit(1);                                                 \
        }                                                                 \
    } while (0)

double time_ms(int iters, const std::function<void(cudaStream_t)>& fn) {
    BENCH_CHECK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    BENCH_CHECK(cudaEventCreate(&t0));
    BENCH_CHECK(cudaEventCreate(&t1));
    for (int i = 0; i < 3; ++i) { fn(nullptr); }
    BENCH_CHECK(cudaDeviceSynchronize());
    for (int i = 0; i < iters; ++i) { fn(nullptr); }
    BENCH_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i) { fn(nullptr); }
    BENCH_CHECK(cudaEventRecord(t1));
    BENCH_CHECK(cudaEventSynchronize(t1));
    float ms = 0;
    BENCH_CHECK(cudaEventElapsedTime(&ms, t0, t1));
    BENCH_CHECK(cudaEventDestroy(t0));
    BENCH_CHECK(cudaEventDestroy(t1));
    return ms / iters;
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const std::size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

struct Ctx {
    DeviceBuffer k_codes, v_codes, scales, block_table, q_in, pos, out;
    DeviceBuffer tail_k, tail_v;
    Tensor kvarn_view[4];
};

Ctx make_ctx(std::mt19937& rng) {
    Ctx c;
    c.k_codes = DeviceBuffer(static_cast<std::size_t>(kKvarnKCodeBytes) * kKVHeads * kPages);
    c.v_codes = DeviceBuffer(static_cast<std::size_t>(kKvarnVCodeBytes) * kKVHeads * kPages);
    c.scales  = DeviceBuffer(static_cast<std::size_t>(kScalesPerTileLocal) * kKVHeads * kPages *
                             sizeof(__half));
    c.block_table = DeviceBuffer(static_cast<std::size_t>(kPages) * sizeof(std::int32_t));
    c.q_in  = DeviceBuffer(static_cast<std::size_t>(kD) * kQHeads * kT * 2);
    c.pos   = DeviceBuffer(kT * sizeof(std::int32_t));
    c.out   = DeviceBuffer(static_cast<std::size_t>(kD) * kQHeads * kT * 2);

    std::vector<std::uint8_t> kb(c.k_codes.bytes);
    std::vector<std::uint8_t> vb(c.v_codes.bytes);
    for (auto& b : kb) b = static_cast<std::uint8_t>(rng() & 0xff);
    for (auto& b : vb) b = static_cast<std::uint8_t>(rng() & 0xff);
    c.k_codes.copy_from_host(kb.data(), kb.size());
    c.v_codes.copy_from_host(vb.data(), vb.size());

    std::vector<__half> s(static_cast<std::size_t>(kScalesPerTileLocal) * kKVHeads * kPages, __float2half(0.0f));
    for (std::size_t tile = 0; tile < static_cast<std::size_t>(kKVHeads) * kPages; ++tile) {
        __half* T = s.data() + tile * kScalesPerTileLocal;
        for (int d = 0; d < 256; ++d) { T[0 + d] = __float2half(1.0f); T[256 + d] = __float2half(-7.5f); }
        for (int j = 0; j < 64; ++j)   { T[512 + j] = __float2half(1.0f / 7.5f); }
        for (int c = 0; c < 256; ++c)  { T[576 + c] = __float2half(1.0f / 1.5f); }
        for (int j = 0; j < 64; ++j)   { T[832 + j] = __float2half(-1.5f); T[1088 + j] = __float2half(1.0f); }
    }
    c.scales.copy_from_host(s.data(), s.size() * sizeof(__half));

    std::vector<std::int32_t> table(kPages);
    for (int i = 0; i < kPages; ++i) table[i] = i;
    c.block_table.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));

    std::vector<__nv_bfloat16> qb(c.q_in.bytes / 2);
    for (auto& b : qb) b = __float2bfloat16(static_cast<float>(rng() % 2000u) / 1000.0f - 1.0f);
    c.q_in.copy_from_host(qb.data(), c.q_in.bytes);

    std::vector<std::int32_t> pos(kT);
    const int keys = kPages * kG;
    for (int i = 0; i < kT; ++i) pos[i] = keys - 1;
    c.pos.copy_from_host(pos.data(), pos.size() * sizeof(std::int32_t));
    c.out.fill(0);

    const std::size_t tail_elems = static_cast<std::size_t>(kKVHeads) * kD * kG;
    c.tail_k = DeviceBuffer(tail_elems * 2);
    c.tail_v = DeviceBuffer(tail_elems * 2);
    {
        std::vector<__nv_bfloat16> tk(tail_elems), tv(tail_elems);
        for (std::size_t i = 0; i < tail_elems; ++i) {
            tk[i] = __float2bfloat16(static_cast<float>(rng() % 2000u) / 1000.0f - 1.0f);
            tv[i] = __float2bfloat16(static_cast<float>(rng() % 2000u) / 1000.0f - 1.0f);
        }
        c.tail_k.copy_from_host(tk.data(), tk.size() * 2);
        c.tail_v.copy_from_host(tv.data(), tv.size() * 2);
    }

    auto& kv = c.kvarn_view;
    kv[0] = Tensor(c.k_codes.p, DType::U8, {kD / 2, kG, kKVHeads, kPages});
    kv[1] = Tensor(c.v_codes.p, DType::U8, {kD / 4, kG, kKVHeads, kPages});
    kv[2] = Tensor(c.scales.p, DType::FP16, {1, kKVHeads, kPages, kScalesPerTileLocal});
    kv[3] = Tensor(c.block_table.p, DType::I32, {kPages});
    return c;
}

void time_decode(const Ctx& ctx, cudaStream_t stream, double* pass1_ms, double* pass2_ms) {
    const int q_heads = kQHeads, kv_heads = kKVHeads, tokens = kT;
    const int group = q_heads / kv_heads;
    if (group > kKvarnDecodeGroupMax || group * tokens > kKvarnTileRows) {
        std::printf("WARN: shape rows=%d exceeds kernel cap (%d) -> skip split/merge timing\n",
                    group * tokens, kKvarnTileRows);
        *pass1_ms = *pass2_ms = 0.0;
        return;
    }
    WorkspaceArena work(96ULL * 1024 * 1024);
    const std::int64_t slots =
        static_cast<std::int64_t>(kKvarnDecodeSplits) * kv_heads * tokens * kKvarnQBlockGroup;
    Tensor pm = work.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
    Tensor pl = work.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
    Tensor pa = work.alloc(DType::FP32,
                           {static_cast<std::int32_t>(slots * kKvarnAttnD)});

    Tensor q(ctx.q_in.p, DType::BF16, {kD, q_heads, tokens});
    Tensor p(ctx.pos.p, DType::I32, {tokens});
    Tensor o(ctx.out.p, DType::BF16, {kD, q_heads, tokens});

    const float scale = 1.0f / 16.0f;
    const bool use_packed = [] {
        const char* e = std::getenv("STARLIGHT_KVARN_DECODE");
        return !(e != nullptr && std::string(e) == "split");
    }();
    const int group_ = q_heads / kv_heads;
    const int tpb = group_ > 0 ? std::max(1, 16 / group_) : 1;
    const int token_blocks = (tokens + tpb - 1) / tpb;
    const int smem = use_packed
                         ? (16 * kGqaPrefillHeadDim + 2 * kGqaPrefillBc * kGqaPrefillHeadDim) *
                               static_cast<int>(sizeof(__nv_bfloat16)) + 2 * 256 * 36 + 2 * 1152 * 4
                         : static_cast<int>(sizeof(KvarnDecodeShared));
    const int threads = use_packed ? kKvarnPackedThreads : kKvarnAttnThreads;
    if (use_packed)
        BENCH_CHECK(cudaFuncSetAttribute(gqa_attention_kvarn_decode_packed_kernel<false>,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    else
        BENCH_CHECK(cudaFuncSetAttribute(gqa_attention_kvarn_decode_split_kernel,
                                         cudaFuncAttributeMaxDynamicSharedMemorySize, smem));

    const std::uint8_t* kc = static_cast<const std::uint8_t*>(ctx.k_codes.p);
    const std::uint8_t* vc = static_cast<const std::uint8_t*>(ctx.v_codes.p);
    const float* sc = static_cast<const float*>(ctx.scales.p);
    const std::int32_t* bt = static_cast<const std::int32_t*>(ctx.block_table.p);
    const __nv_bfloat16* qp = static_cast<const __nv_bfloat16*>(ctx.q_in.p);
    const std::int32_t* pp = static_cast<const std::int32_t*>(ctx.pos.p);
    __nv_bfloat16* op = static_cast<__nv_bfloat16*>(ctx.out.p);

    const dim3 grid(static_cast<unsigned>(kv_heads),
                    static_cast<unsigned>(use_packed ? token_blocks : 1),
                    static_cast<unsigned>(kKvarnDecodeSplits));
    auto run_split = [&](cudaStream_t st) {
        if (use_packed) {
            gqa_attention_kvarn_decode_packed_kernel<false><<<grid, threads, smem, st>>>(
                qp, pp, scale, kc, vc, sc, bt, nullptr, nullptr,
                static_cast<float*>(pm.data), static_cast<float*>(pl.data),
                static_cast<float*>(pa.data), q_heads, kv_heads, tokens, kPages,
                0, 0, 1, kv_heads,
                kPages, kPages, tpb);
        } else {
            gqa_attention_kvarn_decode_split_kernel<<<grid, threads, smem, st>>>(
                qp, pp, scale, kc, vc, sc, bt, nullptr, nullptr,
                static_cast<float*>(pm.data), static_cast<float*>(pl.data),
                static_cast<float*>(pa.data), q_heads, kv_heads, tokens, kPages,
                0, 0, 1, kv_heads,
                kPages, kPages);
        }
        BENCH_CHECK(cudaGetLastError());
    };
    const dim3 mgrid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(tokens), 1u);
    auto run_merge = [&](cudaStream_t st) {
        gqa_attention_kvarn_decode_merge_kernel<<<mgrid, kKvarnAttnThreads, 0, st>>>(
            static_cast<const float*>(pm.data), static_cast<const float*>(pl.data),
            static_cast<const float*>(pa.data), op, q_heads, kv_heads, tokens);
        BENCH_CHECK(cudaGetLastError());
    };
    auto run_both = [&](cudaStream_t st) { run_split(st); run_merge(st); };

    std::vector<double> s1, s2, sc_;
    for (int r = 0; r < kReps; ++r) {
        s1.push_back(time_ms(1, run_split));
        s2.push_back(time_ms(1, run_merge));
        sc_.push_back(time_ms(1, run_both));
    }
    *pass1_ms = median(s1);
    *pass2_ms = median(s2);
    std::printf("  split ms r[%zu]=[", s1.size());
    for (auto v : s1) std::printf(" %.3f", v);
    std::printf(" ]  merge ms r[%zu]=[", s2.size());
    for (auto v : s2) std::printf(" %.3f", v);
    std::printf(" ]  both ms=[");
    for (auto v : sc_) std::printf(" %.3f", v);
    std::printf(" ]\n");
}

void time_combined(const Ctx& ctx, cudaStream_t stream) {
    Tensor q(ctx.q_in.p, DType::BF16, {kD, kQHeads, kT});
    Tensor p(ctx.pos.p, DType::I32, {kT});
    Tensor o(ctx.out.p, DType::BF16, {kD, kQHeads, kT});
    PagedKVLayerView view;
    view.k_pages = ctx.kvarn_view[0];
    view.v_pages = ctx.kvarn_view[1];
    view.kvarn_scale_pages = ctx.kvarn_view[2];
    view.block_table = ctx.kvarn_view[3];
    view.head_dim = kD;
    view.num_kv_heads = kKVHeads;
    view.dtype = DType::KVARN_K4V2;
    view.quant_group = kG;
    view.kvarn_layer = 0;

    GqaKvarnTail tail;
    tail.packed_pages = kPages;
    tail.tail_count = 0;

    const std::uint32_t keys = static_cast<std::uint32_t>(kPages) * kG;
    GqaExecutionEnvelope env{keys, keys};
    WorkspaceArena work(512ULL * 1024 * 1024);
    const float scale = 1.0f / 16.0f;

    double m = time_ms(3, [&](cudaStream_t st) {
        gqa_attention_cached(q, p, scale, view, env, work, o, st, tail);
    });
    std::printf("  combined gqa_attention_cached (T=%d): %8.3f ms\n", kT, m);
}

std::size_t compare_split_vs_packed(const Ctx& ctx, cudaStream_t stream, int tail_count) {
    Tensor q(ctx.q_in.p, DType::BF16, {kD, kQHeads, kT});
    Tensor o_base(ctx.out.p, DType::BF16, {kD, kQHeads, kT});
    DeviceBuffer pack_buf(static_cast<std::size_t>(kD) * kQHeads * kT * 2);
    Tensor o_pack(pack_buf.p, DType::BF16, {kD, kQHeads, kT});
    pack_buf.fill(0);
    std::printf("    [compare] buffers ready\n");

    const float scale = 1.0f / 16.0f;
    const std::uint8_t* kc = static_cast<const std::uint8_t*>(ctx.k_codes.p);
    const std::uint8_t* vc = static_cast<const std::uint8_t*>(ctx.v_codes.p);
    const float* sc = static_cast<const float*>(ctx.scales.p);
    const std::int32_t* bt = static_cast<const std::int32_t*>(ctx.block_table.p);
    const __nv_bfloat16* qp = static_cast<const __nv_bfloat16*>(ctx.q_in.p);
    const __nv_bfloat16* tk = static_cast<const __nv_bfloat16*>(ctx.tail_k.p);
    const __nv_bfloat16* tv = static_cast<const __nv_bfloat16*>(ctx.tail_v.p);
    const int sweep_pages = kPages < 8 ? kPages : 8;
    DeviceBuffer pos_buf(kT * sizeof(std::int32_t));
    {
        std::vector<std::int32_t> pv(kT,
            static_cast<std::int32_t>(sweep_pages) * kG + tail_count - 1);
        pos_buf.copy_from_host(pv.data(), pv.size() * sizeof(std::int32_t));
    }
    const std::int32_t* pp = static_cast<const std::int32_t*>(pos_buf.p);
    const int kv_heads = kKVHeads;
    const int q_heads = kQHeads;
    const int tokens = kT;

    WorkspaceArena work(512ULL * 1024 * 1024);
    auto scope = work.scope();
    const std::int64_t slots =
        static_cast<std::int64_t>(kKvarnDecodeSplits) * kv_heads * tokens * kKvarnQBlockGroup;
    Tensor pm = work.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
    Tensor pl = work.alloc(DType::FP32, {static_cast<std::int32_t>(slots)});
    Tensor pa = work.alloc(DType::FP32, {static_cast<std::int32_t>(slots * kKvarnAttnD)});

    const dim3 grid(static_cast<unsigned>(kv_heads), 1u,
                    static_cast<unsigned>(kKvarnDecodeSplits));
    std::printf("    [compare] grid ready, launching baseline\n");

    {
        auto* k = gqa_attention_kvarn_decode_split_kernel;
        const int smem = static_cast<int>(sizeof(KvarnDecodeShared));
        BENCH_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        k<<<grid, kKvarnAttnThreads, smem, stream>>>(
            qp, pp, scale, kc, vc, sc, bt, tk, tv,
            static_cast<float*>(pm.data), static_cast<float*>(pl.data),
            static_cast<float*>(pa.data), q_heads, kv_heads, tokens, sweep_pages,
            tail_count, 0, 1, kv_heads,
            kPages, kPages);
        BENCH_CHECK(cudaGetLastError());
        gqa_attention_kvarn_decode_merge_kernel<<<dim3(kv_heads, tokens, 1u), kKvarnAttnThreads,
                                                  0, stream>>>(
            static_cast<const float*>(pm.data), static_cast<const float*>(pl.data),
            static_cast<const float*>(pa.data), static_cast<__nv_bfloat16*>(o_base.data),
            q_heads, kv_heads, tokens);
        BENCH_CHECK(cudaGetLastError());
        std::printf("    [compare] baseline done\n");
    }
    std::printf("    [compare] launching baseline + packed\n");
    {
        auto* k = gqa_attention_kvarn_decode_packed_kernel<false>;
        const int grp = q_heads / kv_heads;
        const int tpb = grp > 0 ? std::max(1, 16 / grp) : 1;
        const int tblocks = (tokens + tpb - 1) / tpb;
        const dim3 pgrid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(tblocks),
                         static_cast<unsigned>(kKvarnDecodeSplits));
        const int smem = (16 * kGqaPrefillHeadDim + 2 * kGqaPrefillBc * kGqaPrefillHeadDim) *
                         static_cast<int>(sizeof(__nv_bfloat16)) + 2 * 256 * 36 + 2 * 1152 * 4;
        BENCH_CHECK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        k<<<pgrid, kKvarnPackedThreads, smem, stream>>>(
            qp, pp, scale, kc, vc, sc, bt, tk, tv,
            static_cast<float*>(pm.data), static_cast<float*>(pl.data),
            static_cast<float*>(pa.data), q_heads, kv_heads, tokens, sweep_pages,
            tail_count, 0, 1, kv_heads,
            kPages, kPages, tpb);
        BENCH_CHECK(cudaGetLastError());
        gqa_attention_kvarn_decode_merge_kernel<<<dim3(kv_heads, tokens, 1u), kKvarnAttnThreads,
                                                  0, stream>>>(
            static_cast<const float*>(pm.data), static_cast<const float*>(pl.data),
            static_cast<const float*>(pa.data), static_cast<__nv_bfloat16*>(o_pack.data),
            q_heads, kv_heads, tokens);
        BENCH_CHECK(cudaGetLastError());
        std::printf("    [compare] packed done\n");
    }
    BENCH_CHECK(cudaStreamSynchronize(stream));
    std::printf("    [compare] sync done, copying to host\n");

    const std::size_t bytes = static_cast<std::size_t>(kD) * q_heads * tokens * 2;
    std::vector<std::uint8_t> host_a(bytes), host_b(bytes);
    BENCH_CHECK(cudaMemcpy(host_a.data(), o_base.data, bytes, cudaMemcpyDeviceToHost));
    BENCH_CHECK(cudaMemcpy(host_b.data(), o_pack.data, bytes, cudaMemcpyDeviceToHost));
    std::size_t mism = 0;
    double max_abs_diff = 0.0, max_rel_diff = 0.0;
    for (std::size_t i = 0; i < bytes / 2; ++i) {
        const __nv_bfloat16 ba = *reinterpret_cast<const __nv_bfloat16*>(host_a.data() + 2 * i);
        const __nv_bfloat16 bb = *reinterpret_cast<const __nv_bfloat16*>(host_b.data() + 2 * i);
        if (ba != bb) { ++mism; }
        const float fa = __bfloat162float(ba);
        const float fb = __bfloat162float(bb);
        const float d = std::fabs(fa - fb);
        max_abs_diff = std::max(max_abs_diff, static_cast<double>(d));
        const float den = std::max(std::fabs(fa), std::fabs(fb));
        if (den > 1e-30f) {
            max_rel_diff = std::max(max_rel_diff, static_cast<double>(d / den));
        }
    }
    double rms_rel = 0.0;
    std::size_t nvalid = 0;
    double num_l2 = 0.0, den_l2 = 0.0;
    for (std::size_t i = 0; i < bytes / 2; ++i) {
        const float fa = __bfloat162float(
            *reinterpret_cast<const __nv_bfloat16*>(host_a.data() + 2 * i));
        const float fb = __bfloat162float(
            *reinterpret_cast<const __nv_bfloat16*>(host_b.data() + 2 * i));
        const float den = std::max(std::fabs(fa), std::fabs(fb));
        if (den > 1e-6f) {
            const float rel = (fa - fb) / den;
            rms_rel += static_cast<double>(rel) * rel;
            ++nvalid;
        }
        num_l2 += static_cast<double>(fa - fb) * (fa - fb);
        den_l2 += static_cast<double>(fa) * fa;
    }
    if (nvalid) rms_rel = std::sqrt(rms_rel / static_cast<double>(nvalid));
    const double rel_l2 = den_l2 > 0.0 ? std::sqrt(num_l2 / den_l2) : 0.0;
    const bool pass = rel_l2 < 1e-2;
    std::printf("  A/B packed-vs-split tail=%2d: %zu/%zu bytes differ, rel_l2=%.3e max_abs=%.3e (rms_rel=%.3e max_rel=%.3e)  [%s]\n",
                tail_count, mism, bytes, rel_l2, max_abs_diff, rms_rel, max_rel_diff, pass ? "PASS" : "FAIL");
    for (int h = 0; h < 3 && h < q_heads; ++h) {
        std::printf("    head %d: base=[", h);
        for (int d2 = 0; d2 < 6; ++d2) {
            const __nv_bfloat16 ba = *reinterpret_cast<const __nv_bfloat16*>(
                host_a.data() + 2 * (d2 + kD * h));
            std::printf("%.4f ", __bfloat162float(ba));
        }
        std::printf("] pack=[");
        for (int d2 = 0; d2 < 6; ++d2) {
            const __nv_bfloat16 bb = *reinterpret_cast<const __nv_bfloat16*>(
                host_b.data() + 2 * (d2 + kD * h));
            std::printf("%.4f ", __bfloat162float(bb));
        }
        std::printf("]\n");
    }
    (void)mism;
    return pass ? 0 : 1u;
}
}

int main() {
    int n = 0;
    BENCH_CHECK(cudaGetDeviceCount(&n));
    if (n == 0) { std::printf("no GPU\n"); return 1; }
    BENCH_CHECK(cudaSetDevice(0));

    std::mt19937 rng(42);
    Ctx ctx = make_ctx(rng);

    const int keys = kPages * kG;
    const std::size_t total_code_bytes =
        static_cast<std::size_t>(kPages) * kKVHeads *
        (kKvarnKCodeBytes + kKvarnVCodeBytes + kScalesPerTileLocal * sizeof(float));

    std::printf("=== step 0 decode attribution (no code change) ===\n");
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    int clock_khz = 0; cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, 0);
    std::printf("GPU: %s  SM clock=%u MHz\n", prop.name, clock_khz / 1000);
    std::printf("shape: pages=%d (N=%d kv tok, %d pages), T=%d, kv_heads=%d, q_heads=%d, group=%d\n",
                kPages, keys, kPages, kT, kKVHeads, kQHeads, kQHeads / kKVHeads);
    std::printf("code read per split call: %.2f MB (K %zu + V %zu + scales %zu bytes/page/head)\n",
                total_code_bytes / (1024.0 * 1024.0),
                static_cast<std::size_t>(kKvarnKCodeBytes),
                static_cast<std::size_t>(kKvarnVCodeBytes),
                static_cast<std::size_t>(kScalesPerTileLocal) * sizeof(float));

    double p1 = 0, p2 = 0;
    time_decode(ctx, nullptr, &p1, &p2);
    time_combined(ctx, nullptr);

    if (p1 > 0.0) {
        const double bw = total_code_bytes / (p1 / 1000.0) / 1e9;
        const double p1_l2 = p1 + p2;
        const double tok_per_s = (p1_l2 > 0.0) ? 1000.0 / p1_l2 : 0.0;
        std::printf("RESULTS (3-run median):\n");
        std::printf("  pass-1 decode_split : %8.3f ms\n", p1);
        std::printf("  pass-2 decode_merge : %8.3f ms\n", p2);
        std::printf("  pass-1+pass-2       : %8.3f ms\n", p1_l2);
        std::printf("  effective code read : %8.2f GB/s (G1 target >=150)\n", bw);
        std::printf("  per-step tok rate   : %8.2f tok/s (raw split+merge, no MTP)\n", tok_per_s);
    }
    std::printf("done\n");

    std::printf("\n=== A/B packed-vs-split: tail sweep (C3) ===\n");
    int ab_rc = 0;
    for (int tc : {0, 1, 8, 63}) ab_rc |= static_cast<int>(compare_split_vs_packed(ctx, nullptr, tc));
    std::printf("done\n");
    return ab_rc;
}
