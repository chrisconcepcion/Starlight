#include "core/arena.h"
#include "core/device.h"
#include "starlight/ops/gqa_attention.h"
#include "ops/launcher/gqa_attention.h"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_attention_kvarn_flash.cuh"
#include "ops/kernel/gqa_attention_kvarn_direct.cuh"
#include "ops/kernel/gqa_attention_geometry.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

using namespace starlight;
using namespace starlight::ops;

namespace {
constexpr int kD       = 256;
constexpr int kG       = 64;
constexpr int kQHeads  = 12;
constexpr int kKVHeads = 2;
const int kPages   = [] { const char* e = std::getenv("BENCH_PAGES"); return e ? std::atoi(e) : 940; }();
const int kQ       = [] { const char* e = std::getenv("BENCH_QROWS"); return e ? std::atoi(e) : 2048; }();
constexpr int kLayer   = 0;
constexpr int kScalesPerTileLocal = 1152;
constexpr int kKvarnKCodeBytes_ = kKvarnKCodeBytes;


#define BENCH_CHECK(x)                                              \
    do {                                                            \
        auto e = (x);                                               \
        if (e != cudaSuccess) {                                     \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), \
                        __FILE__, __LINE__);                        \
            std::exit(1);                                           \
        }                                                           \
    } while (0)

struct Ctx {
    DeviceBuffer k_codes, v_codes, scales, block_table, q_in, pos, out;
    DeviceBuffer staged_k, staged_v;
    Tensor kvarn_view[6];
};

Ctx make_ctx(std::mt19937& rng) {
    Ctx c;
    c.k_codes = DeviceBuffer(static_cast<std::size_t>(kKvarnKCodeBytes) * kKVHeads * kPages);
    c.v_codes = DeviceBuffer(static_cast<std::size_t>(kKvarnVCodeBytes) * kKVHeads * kPages);
    c.scales  = DeviceBuffer(static_cast<std::size_t>(kScalesPerTileLocal) * kKVHeads * kPages *
                             sizeof(__half));
    c.block_table = DeviceBuffer(static_cast<std::size_t>(kPages) * sizeof(std::int32_t));
    c.q_in  = DeviceBuffer(static_cast<std::size_t>(kD) * kQHeads * kQ * 2);
    c.pos   = DeviceBuffer(kQ * sizeof(std::int32_t));
    c.out   = DeviceBuffer(static_cast<std::size_t>(kD) * kQHeads * kQ * 2);
    c.staged_k = DeviceBuffer(static_cast<std::size_t>(kD) * kG * kKVHeads * kPages * 2);
    c.staged_v = DeviceBuffer(static_cast<std::size_t>(kD) * kG * kKVHeads * kPages * 2);

    std::vector<std::uint8_t> kb(c.k_codes.bytes);
    std::vector<std::uint8_t> vb(c.v_codes.bytes);
    for (auto& b : kb) b = static_cast<std::uint8_t>(rng() & 0xff);
    for (auto& b : vb) b = static_cast<std::uint8_t>(rng() & 0xff);
    c.k_codes.copy_from_host(kb.data(), kb.size());
    c.v_codes.copy_from_host(vb.data(), vb.size());

    std::vector<__half> s(kScalesPerTileLocal * kKVHeads * kPages);
    for (auto& f : s) f = __float2half(0.25f + static_cast<float>(rng() % 1000u) / 500.0f);
    c.scales.copy_from_host(s.data(), s.size() * sizeof(__half));

    std::vector<std::int32_t> table(kPages);
    for (int i = 0; i < kPages; ++i) table[i] = i;
    c.block_table.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));

    std::vector<std::uint8_t> qb(c.q_in.bytes);
    for (auto& b : qb) b = static_cast<std::uint8_t>(rng() & 0x7f);
    c.q_in.copy_from_host(qb.data(), qb.size());

    std::vector<std::int32_t> pos(kQ);
    for (int i = 0; i < kQ; ++i) pos[i] = static_cast<std::int32_t>(kPages * kG - kQ + i);
    c.pos.copy_from_host(pos.data(), pos.size() * sizeof(std::int32_t));
    c.out.fill(0);

    std::vector<__nv_bfloat16> sk(c.staged_k.bytes / 2);
    std::vector<__nv_bfloat16> sv(sk.size());
    for (std::size_t i = 0; i < sk.size(); ++i) {
        sk[i] = __float2bfloat16(0.25f + static_cast<float>(rng() % 1000u) / 1000.0f);
        sv[i] = __float2bfloat16(0.25f + static_cast<float>(rng() % 1000u) / 1000.0f);
    }
    c.staged_k.copy_from_host(sk.data(), c.staged_k.bytes);
    c.staged_v.copy_from_host(sv.data(), c.staged_v.bytes);

    auto& kv = c.kvarn_view;
    kv[0] = Tensor(c.k_codes.p, DType::U8, {kD / 2, kG, kKVHeads, kPages});
    kv[1] = Tensor(c.v_codes.p, DType::U8, {kD / 4, kG, kKVHeads, kPages});
    kv[2] = Tensor(c.scales.p, DType::FP16, {1, kKVHeads, kPages, kScalesPerTileLocal});
    kv[3] = Tensor(c.block_table.p, DType::I32, {kPages});
    return c;
}

double time_ms(int iters, const std::function<void(cudaStream_t)>& fn) {
    BENCH_CHECK(cudaDeviceSynchronize());
    cudaEvent_t t0, t1;
    BENCH_CHECK(cudaEventCreate(&t0));
    BENCH_CHECK(cudaEventCreate(&t1));
    for (int i = 0; i < 3; ++i) { fn(nullptr); }
    BENCH_CHECK(cudaDeviceSynchronize());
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
}

int main() {
    int n = 0;
    BENCH_CHECK(cudaGetDeviceCount(&n));
    if (n == 0) { std::printf("no GPU\n"); return 1; }
    BENCH_CHECK(cudaSetDevice(0));

    std::mt19937 rng(42);
    Ctx ctx = make_ctx(rng);
    Tensor q(ctx.q_in.p, DType::BF16, {kD, kQHeads, kQ});
    Tensor p(ctx.pos.p, DType::I32, {kQ});
    Tensor o(ctx.out.p, DType::BF16, {kD, kQHeads, kQ});

    PagedKVLayerView view;
    view.k_pages           = ctx.kvarn_view[0];
    view.v_pages           = ctx.kvarn_view[1];
    view.kvarn_scale_pages = ctx.kvarn_view[2];
    view.block_table       = ctx.kvarn_view[3];
    view.head_dim          = kD;
    view.num_kv_heads      = kKVHeads;
    view.dtype             = DType::KVARN_K4V2;
    view.quant_group       = kG;
    view.kvarn_layer       = kLayer;

    const int staged_pages = std::min(481, kPages - 1);
    GqaKvarnTail tail;
    tail.staged_k      = ctx.staged_k.p;
    tail.staged_v      = ctx.staged_v.p;
    tail.staged_pages  = 0;
    tail.packed_pages  = kPages;
    tail.tail_count    = 0;

    const std::uint32_t keys = static_cast<std::uint32_t>(kPages) * kG;
    GqaExecutionEnvelope env{keys, keys};
    WorkspaceArena work(512ULL * 1024 * 1024);

    const float scale = 1.0f / 16.0f;
    constexpr int kIters = 2;

    Tensor kt2, vt2, bt2;
    {
        kt2 = work.alloc(DType::BF16, {kKvarnAttnD, kKvarnAttnG, kKVHeads, kPages});
        vt2 = work.alloc(DType::BF16, {kKvarnAttnD, kKvarnAttnG, kKVHeads, kPages});
        bt2 = work.alloc(DType::I32, {kPages});
    }
    {
        std::vector<std::int32_t> ident(kPages);
        for (int i = 0; i < kPages; ++i) ident[i] = i;
        cudaMemcpy(bt2.data, ident.data(), kPages * sizeof(std::int32_t), cudaMemcpyHostToDevice);
    }
    PagedKVLayerView temp_view;
    temp_view.k_pages      = kt2;
    temp_view.v_pages      = vt2;
    temp_view.block_table  = bt2;
    temp_view.head_dim     = kKvarnAttnD;
    temp_view.num_kv_heads = kKVHeads;
    temp_view.dtype        = DType::BF16;
    double ms_p2 = time_ms(kIters, [&](cudaStream_t st) {
        detail::gqa_attention_prompt_attention_launch(q, p, scale, temp_view, o, st);
    });

    double ms_all = time_ms(kIters, [&](cudaStream_t st) {
        gqa_attention_cached(q, p, scale, view, env, work, o, st, tail);
    });

    const double tok = static_cast<double>(kPages) * kG;
    std::printf("kvarn 2-pass attribution: %d pages (%.0f kv tok, %d staged) x %d q rows\n",
                kPages, tok, staged_pages, kQ);
    const double ms_p1 = ms_all - ms_p2;
    std::printf("  pass1 materialize : %8.3f ms (derived)\n", ms_p1);
    std::printf("  pass2 bf16 flash  : %8.3f ms\n", ms_p2);
    std::printf("  combined cached   : %8.3f ms  (p1+p2=%.3f)\n", ms_all, ms_p1 + ms_p2);
    std::printf("  pass1 share of sum: %6.1f%%\n", 100.0 * ms_p1 / (ms_p1 + ms_p2));

    Tensor scales_direct;
    scales_direct = work.alloc(DType::FP16, {1152 * 940 + 2048});
    {
        std::vector<__half> hs(scales_direct.numel());
        std::uniform_real_distribution<float> dist(0.25f, 1.5f);
        for (auto& v : hs) v = __float2half(dist(rng));
        cudaMemcpy(scales_direct.data, hs.data(), hs.size() * sizeof(__half), cudaMemcpyHostToDevice);
    }

    if (std::getenv("BENCH_SKIP_M1") == nullptr) {
        Tensor q_dr = work.alloc(DType::BF16,
                                 {256, kQHeads, kQ});
        Tensor o_dr = work.alloc(DType::BF16,
                                 {256, kQHeads, kQ});
        Tensor pos_dr = work.alloc(DType::I32, {kQ});
        {
            std::vector<__nv_bfloat16> hq(static_cast<std::size_t>(kD) * kQHeads * kQ);
            std::uniform_real_distribution<float> dist(-1.f, 1.f);
            for (auto& v : hq) v = __float2bfloat16(dist(rng));
            cudaMemcpy(q_dr.data, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            std::vector<std::int32_t> hp(kQ);
            for (int i = 0; i < kQ; ++i) hp[i] = keys - kQ + i;
            cudaMemcpy(pos_dr.data, hp.data(), kQ * 4, cudaMemcpyHostToDevice);
        }
        constexpr int kBr = 64;
        const dim3 grid(kKVHeads, static_cast<unsigned>((kQ + kBr - 1) / kBr));
        const int smem = static_cast<int>(sizeof(KvarnQBlockShared));
        cudaFuncSetAttribute(gqa_attention_kvarn_qblock_kernel,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        double ms_dr = time_ms(kIters, [&](cudaStream_t st) {
            gqa_attention_kvarn_qblock_kernel<<<grid, 256, smem, st>>>(
                reinterpret_cast<const __nv_bfloat16*>(q_dr.data),
                reinterpret_cast<const std::int32_t*>(pos_dr.data), scale,
                reinterpret_cast<const std::uint8_t*>(ctx.k_codes.p),
                reinterpret_cast<const std::uint8_t*>(ctx.v_codes.p),
                reinterpret_cast<const float*>(scales_direct.data),
                reinterpret_cast<const std::int32_t*>(ctx.block_table.p),
                nullptr, nullptr,
                reinterpret_cast<__nv_bfloat16*>(o_dr.data),
                kQHeads, kKVHeads, kQ, kPages, 0, kLayer,
                1 , 1 , kPages, kPages);
        });
        std::printf("  direct-read qblock: %8.3f ms  (%.2fx vs combined cached)\n",
                    ms_dr, ms_dr / (ms_p1 + ms_p2));
    }

    {
        using Geo = GqaGeometry<12, 2, 2>;
        using Meta = GqaPrefillBatchMetadata<false>;
        Tensor q_dr = work.alloc(DType::BF16,
                                 {256, kQHeads, kQ});
        Tensor pos_dr = work.alloc(DType::I32, {kQ});
        {
            std::vector<__nv_bfloat16> hq(static_cast<std::size_t>(256) * kQHeads * kQ);
            std::uniform_real_distribution<float> dist(-1.f, 1.f);
            for (auto& v : hq) v = __float2bfloat16(dist(rng));
            cudaMemcpy(q_dr.data, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            const std::uint32_t keys_ = static_cast<std::uint32_t>(kPages) * kG;
            std::vector<std::int32_t> hp(kQ);
            const bool one_tile = std::getenv("BENCH_1TILE") != nullptr;
            for (int i = 0; i < kQ; ++i)
                hp[i] = one_tile ? (i % 64) : static_cast<std::int32_t>(keys_) - kQ + i;
            cudaMemcpy(pos_dr.data, hp.data(), kQ * 4, cudaMemcpyHostToDevice);
        }
        Tensor o_ref = work.alloc(DType::BF16,
                                  {256, kQHeads, kQ});
        Tensor o_dir = work.alloc(DType::BF16,
                                  {256, kQHeads, kQ});
        Tensor p_clean = work.alloc(DType::I32, {kQ});
        CUDA_CHECK(cudaMemsetAsync(p_clean.data, 0, kQ * 4));
        {
            std::vector<std::int32_t> hp(kQ);
            const std::uint32_t keys_ = static_cast<std::uint32_t>(kPages) * kG;
            const bool one_tile2 = std::getenv("BENCH_1TILE") != nullptr;
            for (int i = 0; i < kQ; ++i)
                hp[i] = one_tile2 ? (i % 64) : static_cast<std::int32_t>(keys_) - kQ + i;
            cudaMemcpy(p_clean.data, hp.data(), kQ * 4, cudaMemcpyHostToDevice);
        }
        {
            const dim3 gm(static_cast<unsigned>(kPages), static_cast<unsigned>(kKVHeads));
            gqa_attention_kvarn_materialize_kernel<<<gm, kKvarnFlashMatThreads>>>(
                reinterpret_cast<const std::uint8_t*>(ctx.k_codes.p),
                reinterpret_cast<const std::uint8_t*>(ctx.v_codes.p),
                reinterpret_cast<const float*>(scales_direct.data),
                reinterpret_cast<const std::int32_t*>(bt2.data),
                nullptr, nullptr, nullptr, nullptr,
                reinterpret_cast<__nv_bfloat16*>(kt2.data),
                reinterpret_cast<__nv_bfloat16*>(vt2.data),
                reinterpret_cast<std::int32_t*>(bt2.data),
                0, kPages, 0,
                kKVHeads, 0, 1, 1,
                kPages);
            cudaError_t fe_ = cudaDeviceSynchronize();
            std::printf("[fill err=%s]\n", cudaGetErrorString(fe_)); fflush(stdout);
            std::vector<__nv_bfloat16> kvchk(64);
            cudaMemcpy(kvchk.data(), kt2.data, 128, cudaMemcpyDeviceToHost);
            double ke_ = 0; int knz_ = 0;
            for (auto v : kvchk) { float f = __bfloat162float(v); ke_ += f*f; if (f!=0.f) ++knz_; }
            std::printf("[kt2 chk] energy=%.4f nz=%d/64\n", ke_, knz_); fflush(stdout);
        }
        {
                    Tensor ab_dir = work.alloc(DType::BF16, {64 * 256});
        Tensor ab_dir_v = work.alloc(DType::BF16, {64 * 256});
            std::printf("[AB start]\n"); fflush(stdout);
            kvarn_ab_stage_kernel<<<1, 128>>>(
                reinterpret_cast<const std::uint8_t*>(ctx.k_codes.p),
                reinterpret_cast<const std::uint8_t*>(ctx.v_codes.p),
                reinterpret_cast<const float*>(scales_direct.data),
                0, 0, 0, 1, 1, kPages, 63,
                reinterpret_cast<__nv_bfloat16*>(ab_dir.data),
                reinterpret_cast<__nv_bfloat16*>(ab_dir_v.data));
            cudaError_t e_ = cudaDeviceSynchronize();
            std::printf("[AB err=%s]\n", cudaGetErrorString(e_)); fflush(stdout);
            std::vector<__nv_bfloat16> hm(static_cast<std::size_t>(256) * 64);
            cudaMemcpy(hm.data(), kt2.data, hm.size() * 2, cudaMemcpyDeviceToHost);
            std::vector<__nv_bfloat16> hd_(64 * 256);
            cudaMemcpy(hd_.data(), ab_dir.data, hd_.size() * 2, cudaMemcpyDeviceToHost);
            std::vector<__nv_bfloat16> hv_dir(64 * 256);
            cudaMemcpy(hv_dir.data(), ab_dir_v.data, hv_dir.size() * 2, cudaMemcpyDeviceToHost);
            double num_ = 0, den_ = 0;
            auto hswz = [](int row, int col) {
                return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
            };
            for (int g = 0; g < 64; ++g)
                for (int d = 0; d < 256; ++d) {
                    const int lin = d + 256 * g;
                    const int swz = g * 256 + hswz(g, d);
                    const float a = __bfloat162float(hm[lin]);
                    const float b = __bfloat162float(hd_[swz]);
                    num_ += (a - b) * (a - b); den_ += a * a;
                }
            std::printf("[AB K p0] rel_l2=%.6f\n", (den_ > 0) ? std::sqrt(num_/den_) : -1.0);
            std::vector<__nv_bfloat16> hv(256 * 64);
            cudaMemcpy(hv.data(), vt2.data, hv.size() * 2, cudaMemcpyDeviceToHost);
            double vn = 0, vd2 = 0;
            for (int g = 0; g < 64; ++g)
                for (int d = 0; d < 256; ++d) {
                    const int lin = d + 256 * g;
                    const int swz = g * 256 + hswz(g, d);
                    const float a = __bfloat162float(hv[lin]);
                    const float b = __bfloat162float(hv_dir[swz]);
                    vn += (a - b) * (a - b); vd2 += a * a;
                }
            std::printf("[AB V p0] rel_l2=%.6f  (ref energy=%.3f)\n",
                        (vd2 > 0) ? std::sqrt(vn/vd2) : -1.0, vd2);
            fflush(stdout);
        }
        std::printf("[m2 ref-launch]\n"); fflush(stdout);
        detail::gqa_attention_prompt_attention_launch(q_dr, p_clean, scale, temp_view, o_ref, 0);
        std::printf("[m2 ref-done]\n"); fflush(stdout);
        std::printf("[m2 sync]\n"); fflush(stdout);
        cudaError_t se_ = cudaDeviceSynchronize();
        std::printf("[m2 sync done: %s]\n", cudaGetErrorString(se_)); fflush(stdout);
        {
            std::vector<__nv_bfloat16> chk(4096);
            cudaMemcpy(chk.data(), o_ref.data, 8192, cudaMemcpyDeviceToHost);
            double cs_ = 0; int nz_ = 0;
            for (auto v : chk) { float f = __bfloat162float(v); cs_ += f*f; if (f!=0.f) ++nz_; }
            std::printf("[o_ref chk] energy=%.4f nonzero=%d/4096\n", cs_, nz_); fflush(stdout);
        }
        { cudaError_t e_ = se_;
          if (e_ != cudaSuccess) std::printf("ref launch err: %s\n", cudaGetErrorString(e_)); }

        Meta meta{reinterpret_cast<const std::int32_t*>(bt2.data), nullptr,
                  reinterpret_cast<const std::int32_t*>(bt2.data) , 0};
        static std::int32_t zero_row = 0;
        meta.table_rows = &zero_row;

        cudaFuncSetAttribute(gqa_attention_kvarn_direct_prefill_kernel<Geo, Meta>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes);
        const dim3 grid(static_cast<unsigned>((kQ + kGqaPrefillBr - 1) / kGqaPrefillBr),
                        static_cast<unsigned>(12u));
        {

        }
        std::printf("[ptr] scales=%p kt2=%p o_ref=%p o_dir=%p q_dr=%p p_clean=%p\n",
                    scales_direct.data, kt2.data, o_ref.data, o_dir.data, q_dr.data,
                    p_clean.data);
        fflush(stdout);
        std::printf("[m2 dir-launch]\n"); fflush(stdout);
        {
            const dim3 g1(1u, 1u);
            gqa_attention_kvarn_direct_prefill_kernel<Geo, Meta>
                <<<g1, kGqaPrefillThreads, kGqaPrefillSmemBytes, 0>>>(
                    reinterpret_cast<const __nv_bfloat16*>(q_dr.data),
                    reinterpret_cast<const std::uint8_t*>(ctx.k_codes.p),
                    reinterpret_cast<const std::uint8_t*>(ctx.v_codes.p),
                    reinterpret_cast<const float*>(scales_direct.data),
                    0, 1, 1, kPages, meta,
                    reinterpret_cast<const std::int32_t*>(pos_dr.data), scale,
                    reinterpret_cast<__nv_bfloat16*>(o_dir.data), kQ);
            cudaError_t e_ = cudaDeviceSynchronize();
            std::printf("[smoke 1CTA] %s\n", cudaGetErrorString(e_)); fflush(stdout);
            if (e_ != cudaSuccess) { return 1; }
        }
        double ms_dir = time_ms(kIters, [&](cudaStream_t st) {
            gqa_attention_kvarn_direct_prefill_kernel<Geo, Meta>
                <<<grid, kGqaPrefillThreads, kGqaPrefillSmemBytes, st>>>(
                    reinterpret_cast<const __nv_bfloat16*>(q_dr.data),
                    reinterpret_cast<const std::uint8_t*>(ctx.k_codes.p),
                    reinterpret_cast<const std::uint8_t*>(ctx.v_codes.p),
                    reinterpret_cast<const float*>(scales_direct.data),
                    0, 1, 1, kPages,
                    meta, reinterpret_cast<const std::int32_t*>(pos_dr.data), scale,
                    reinterpret_cast<__nv_bfloat16*>(o_dir.data), kQ);
        });
        std::vector<__nv_bfloat16> hr(o_ref.numel()), hd(o_dir.numel());
        cudaMemcpy(hr.data(), o_ref.data, hr.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(hd.data(), o_dir.data, hd.size() * 2, cudaMemcpyDeviceToHost);
        double num = 0.0, den = 0.0;
        for (std::size_t i = 0; i < hr.size(); ++i) {
            const double a = __bfloat162float(hr[i]);
            const double b = __bfloat162float(hd[i]);
            num += (a - b) * (a - b);
            den += a * a;
        }
        const double rel_l2 = (den > 0 && den == den) ? std::sqrt(num / den) : -1.0;
        {
            double e_ref = 0, e_dir = 0; int nan_r = 0, nan_d = 0;
            for (std::size_t i = 0; i < hr.size(); i += 997) {
                const double a = __bfloat162float(hr[i]), b = __bfloat162float(hd[i]);
                if (a != a) ++nan_r; if (b != b) ++nan_d;
                e_ref += a * a; e_dir += b * b;
            }
            std::printf("[cmp] e_ref=%.3f e_dir=%.3f nan_ref=%d nan_dir=%d\n",
                        e_ref, e_dir, nan_r, nan_d);
            std::printf("[vals] token0 head0 d0..7: ref=");
            for (int i = 0; i < 8; ++i)
                std::printf("%.3f ", __bfloat162float(hr[i]));
            std::printf("\n         dir=");
            for (int i = 0; i < 8; ++i)
                std::printf("%.3f ", __bfloat162float(hd[i]));
            std::printf("\n"); fflush(stdout);
            for (int blk = 0; blk < 8; ++blk) {
                double er = 0, ed = 0;
                const std::size_t b0 = static_cast<std::size_t>(blk) * 3072 * 64;
                for (std::size_t i = 0; i < 3072 * 64 && i + b0 < hr.size(); ++i) {
                    const double a = __bfloat162float(hr[b0 + i]);
                    const double b = __bfloat162float(hd[b0 + i]);
                    er += a * a; ed += b * b;
                }
                std::printf("[blk %d] e_ref=%.3f e_dir=%.3f\n", blk, er, ed);
            }
            fflush(stdout);
        }
        { cudaError_t e_ = cudaGetLastError();
          std::printf("[dir err=%s]\n", cudaGetErrorString(e_)); fflush(stdout); }
        std::printf("  direct TC prefill  : %8.3f ms  (%.2fx vs combined cached) rel_l2=%.5f\n",
                    ms_dir, ms_dir / (ms_p1 + ms_p2), rel_l2);
        if (!(rel_l2 >= 0 && rel_l2 < 5e-3)) {
            std::printf("FAIL: direct TC prefill rel_l2 out of tolerance\n");
            return 1;
        }
        std::printf("  [coverage] direct-vs-materialize compared PACKED region only: "
                    "tail_count=0, staged_pages=0. The direct kernel has NO tail parameters "
                    "(B2). Tail/staged correctness: "
                    "tests/kvarn_materialize_oracle_test.cu\n");
        fflush(stdout);
    }
    return 0;
}
