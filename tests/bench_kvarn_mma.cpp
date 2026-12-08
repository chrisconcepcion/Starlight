#include "core/arena.h"
#include "core/device.h"
#include "core/paged_kv_cache.h"
#include "starlight/ops/gqa_attention.h"
#include "starlight/ops/kvarn_workspace.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace starlight;
using namespace starlight::ops;

namespace {
constexpr int kD       = 256;
constexpr int kG       = 64;
constexpr int kQHeads  = 12;
constexpr int kKVHeads = 2;
constexpr int kLayer   = 0;
constexpr int kPages   = 1024;
constexpr int kQ       = 4096;

#define BENCH_CHECK(x)                                              \
    do {                                                            \
        auto e = (x);                                               \
        if (e != cudaSuccess) {                                     \
            std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, \
                        __LINE__);                                  \
            std::exit(1);                                           \
        }                                                           \
    } while (0)

struct Ctx {
    DeviceBuffer k_codes, v_codes, scales, block_table, q_in, pos, out;
    DeviceBuffer staged_k, staged_v;
    Tensor kvarn_view[6];
    std::uint64_t magic;
};

Ctx make_ctx(std::mt19937& rng) {
    Ctx c;
    c.k_codes = DeviceBuffer(static_cast<std::size_t>(kKvarnKCodeBytes) * kKVHeads * kPages);
    c.v_codes = DeviceBuffer(static_cast<std::size_t>(kKvarnVCodeBytes) * kKVHeads * kPages);
    c.scales  = DeviceBuffer(static_cast<std::size_t>(kKvarnScalesPerTile) * kKVHeads * kPages *
                             sizeof(__half));
    c.block_table = DeviceBuffer(static_cast<std::size_t>(kPages) * sizeof(std::int32_t));
    c.q_in  = DeviceBuffer(static_cast<std::size_t>(kD) * kQHeads * kQ * 2);
    c.pos   = DeviceBuffer(static_cast<std::size_t>(kQ) * sizeof(std::int32_t));
    c.out   = DeviceBuffer(static_cast<std::size_t>(kD) * kQHeads * kQ * 2);
    c.staged_k = DeviceBuffer(static_cast<std::size_t>(kD) * kG * kKVHeads * kPages * 2);
    c.staged_v = DeviceBuffer(static_cast<std::size_t>(kD) * kG * kKVHeads * kPages * 2);

    std::vector<std::uint8_t> kbyte(
        static_cast<std::size_t>(kKvarnKCodeBytes) * kKVHeads * kPages);
    std::vector<std::uint8_t> vbyte(
        static_cast<std::size_t>(kKvarnVCodeBytes) * kKVHeads * kPages);
    for (auto& b : kbyte) b = static_cast<std::uint8_t>(rng() & 0xff);
    for (auto& b : vbyte) b = static_cast<std::uint8_t>(rng() & 0xff);
    c.k_codes.copy_from_host(kbyte.data(), kbyte.size());
    c.v_codes.copy_from_host(vbyte.data(), vbyte.size());

    std::vector<__half> s(static_cast<std::size_t>(kKvarnScalesPerTile) * kKVHeads * kPages);
    for (auto& f : s) f = __float2half(0.25f + static_cast<float>(rng() % 1000u) / 500.0f);
    c.scales.copy_from_host(s.data(), s.size() * sizeof(__half));

    std::vector<std::int32_t> table(kPages);
    for (int i = 0; i < kPages; ++i) table[i] = i;
    c.block_table.copy_from_host(table.data(), table.size() * sizeof(std::int32_t));

    std::vector<std::uint8_t> qb(static_cast<std::size_t>(kD) * kQHeads * kQ * 2);
    for (auto& b : qb) b = static_cast<uint8_t>(rng() & 0x7f);
    c.q_in.copy_from_host(qb.data(), qb.size());

    std::vector<std::int32_t> pos(kQ);
    for (int i = 0; i < kQ; ++i) pos[i] = static_cast<std::int32_t>(kPages * kG - kQ + i);
    c.pos.copy_from_host(pos.data(), pos.size() * sizeof(std::int32_t));
    c.out.fill(0);

    std::vector<__nv_bfloat16> sk(static_cast<std::size_t>(kD) * kG * kKVHeads * kPages);
    std::vector<__nv_bfloat16> sv(sk.size());
    for (auto& b : sk) b = __float2bfloat16(0.25f + static_cast<float>(rng() % 1000u) / 1000.0f);
    for (auto& b : sv) b = __float2bfloat16(0.25f + static_cast<float>(rng() % 1000u) / 1000.0f);
    c.staged_k.copy_from_host(sk.data(), sk.size() * 2);
    c.staged_v.copy_from_host(sv.data(), sv.size() * 2);

    auto& kv = c.kvarn_view;
    kv[0] = Tensor(c.k_codes.p, DType::U8, {kD / 2, kG, kKVHeads, kPages});
    kv[1] = Tensor(c.v_codes.p, DType::U8, {kD / 4, kG, kKVHeads, kPages});
    kv[2] = Tensor(c.scales.p, DType::FP16, {1, kKVHeads, kPages, kKvarnScalesPerTile});
    kv[3] = Tensor(c.block_table.p, DType::I32, {kPages});
    c.magic = 0;
    return c;
}

double bench_one(bool shadow, int iters) {
    std::mt19937 rng(42);
    auto ctx = make_ctx(rng);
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

    GqaKvarnTail tail;
    if (shadow) {
        tail.staged_k      = ctx.staged_k.p;
        tail.staged_v      = ctx.staged_v.p;
        tail.staged_pages  = 0;
    }

    const std::uint32_t keys = static_cast<std::uint32_t>(kPages) * kG;
    GqaExecutionEnvelope env{keys, keys};
    WorkspaceArena work(256ULL * 1024 * 1024);

    for (int i = 0; i < 3; ++i) gqa_attention_cached(q, p, 1.0f / 16.0f, view, env, work, o, nullptr,
                                                    tail);
    BENCH_CHECK(cudaDeviceSynchronize());

    cudaEvent_t t0, t1;
    BENCH_CHECK(cudaEventCreate(&t0));
    BENCH_CHECK(cudaEventCreate(&t1));
    BENCH_CHECK(cudaEventRecord(t0));
    for (int i = 0; i < iters; ++i)
        gqa_attention_cached(q, p, 1.0f / 16.0f, view, env, work, o, nullptr, tail);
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
    if (n <= 0) {
        std::printf("no GPU\n");
        return 0;
    }
    const int iters = 20;
    const double tok = static_cast<double>(kPages * kG);
    double a = bench_one(false, iters);
    double b = bench_one(true, iters);
    std::printf("kvarn_mma bench: %d pages (%.0f kv tok) x %d q rows, %d iters\n", kPages, tok,
                kQ, iters);
    std::printf("  A dequant : %8.3f ms/call  ->  %7.0f kv-tok/s per q-block\n", a, tok / (a * 1e-3));
    std::printf("  B shadow  : %8.3f ms/call  ->  %7.0f kv-tok/s per q-block\n", b, tok / (b * 1e-3));
    std::printf("  dequant overhead vs shadow: %6.1f%%\n", (a / b - 1.0) * 100.0);
    return 0;
}
