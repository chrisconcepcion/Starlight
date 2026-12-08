#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kernel/gqa_attention_prefill_common.cuh"
#include "ops/kernel/gqa_attention_prefill_bf16.cuh"

using namespace starlight::ops;
using namespace starlight::test;

namespace {

constexpr int D  = kGqaPrefillHeadDim;
constexpr int Br = kGqaPrefillBr;
constexpr int Bc = kGqaPrefillBc;
constexpr int PageKeys = (1 << kPagedKVPageShift);
constexpr int NumPages = 8;
constexpr float kScale = 0.25f;

using G = Gqa27Geometry;
constexpr int QHeads = G::QHeads;
constexpr int KVHeads = G::KVHeads;
constexpr int Group    = G::GroupSize;

std::int64_t cache_off(int phys, int h, int key_in_page, int d) {
    return (std::int64_t)D * PageKeys * (h + KVHeads * phys) + (std::int64_t)D * key_in_page + d;
}
std::int64_t q_idx(int qh, int d, int t) {
    return (std::int64_t)d + (std::int64_t)D * (qh + QHeads * t);
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed ? seed : 1) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) *
                                  (2.0 / 16777216.0) - 1.0);
    }
};

int perm(int lp) { return (lp * 3 + 1) % NumPages; }

struct Cfg { const char* name; int tokens; int base_pos; };

int run_case(const Cfg& cfg) {
    const int seqlen_k = cfg.base_pos + cfg.tokens;
    if (seqlen_k > NumPages * PageKeys) {
        std::printf("[pre-oracle] BAD CONFIG %s (seqlen_k=%d)\n", cfg.name, seqlen_k);
        return 1;
    }
    Rng rng(0xfeedu + cfg.tokens * 131u + cfg.base_pos * 17u);

    std::vector<__nv_bfloat16> q((std::size_t)QHeads * cfg.tokens * D);
    for (auto& v : q) v = __float2bfloat16(rng.next() * 0.6f);
    std::vector<__nv_bfloat16> kc((std::size_t)NumPages * KVHeads * PageKeys * D);
    std::vector<__nv_bfloat16> vc((std::size_t)NumPages * KVHeads * PageKeys * D);
    for (auto& v : kc) v = __float2bfloat16(rng.next() * 0.6f);
    for (auto& v : vc) v = __float2bfloat16(rng.next() * 0.6f);
    std::vector<std::int32_t> bt(NumPages), pos(cfg.tokens);
    for (int i = 0; i < NumPages; ++i) bt[i] = perm(i);
    for (int t = 0; t < cfg.tokens; ++t) pos[t] = cfg.base_pos + t;

    std::vector<double> ref((std::size_t)QHeads * cfg.tokens * D, 0.0);
    for (int t = 0; t < cfg.tokens; ++t) {
        const int qabs = cfg.base_pos + t;
        for (int qh = 0; qh < QHeads; ++qh) {
            const int kvh = qh / Group;
            std::vector<double> sc(qabs + 1, 0.0);
            double mx = -1e300;
            for (int key = 0; key <= qabs; ++key) {
                const int lp = key >> kPagedKVPageShift;
                const int phys = bt[lp];
                const int kip = key & kPagedKVPageMask;
                double s = 0.0;
                for (int d = 0; d < D; ++d) {
                    s += (double)__bfloat162float(q[q_idx(qh, d, t)]) *
                         (double)__bfloat162float(kc[cache_off(phys, kvh, kip, d)]);
                }
                sc[key] = (double)kScale * s;
                mx = std::max(mx, sc[key]);
            }
            std::vector<double> p(qabs + 1, 0.0);
            double sum = 0.0;
            for (int key = 0; key <= qabs; ++key) { p[key] = std::exp(sc[key] - mx); sum += p[key]; }
            for (int d = 0; d < D; ++d) {
                double o = 0.0;
                for (int key = 0; key <= qabs; ++key) {
                    const int lp = key >> kPagedKVPageShift;
                    const int phys = bt[lp];
                    const int kip = key & kPagedKVPageMask;
                    o += p[key] * (double)__bfloat162float(vc[cache_off(phys, kvh, kip, d)]);
                }
                ref[q_idx(qh, d, t)] = o / sum;
            }
        }
    }

    const std::size_t kbytes = kc.size() * sizeof(__nv_bfloat16);
    GuardedDeviceBuffer dq(q.size() * sizeof(__nv_bfloat16)), dkc(kbytes), dvc(kbytes),
        dbt(bt.size() * sizeof(std::int32_t)), dpos(pos.size() * sizeof(std::int32_t)),
        dout(ref.size() * sizeof(__nv_bfloat16));
    dq.copy_from_host(q.data(), q.size() * sizeof(__nv_bfloat16));
    dkc.copy_from_host(kc.data(), kbytes);
    dvc.copy_from_host(vc.data(), kbytes);
    dbt.copy_from_host(bt.data(), bt.size() * sizeof(std::int32_t));
    dpos.copy_from_host(pos.data(), pos.size() * sizeof(std::int32_t));
    std::vector<__nv_bfloat16> poison(ref.size(), __float2bfloat16(-12345.0f));
    dout.copy_from_host(poison.data(), poison.size() * sizeof(__nv_bfloat16));

    auto* kern = gqa_attention_prefill_bf16_kernel<G, GqaPrefillDirectMetadata>;
    CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    kGqaPrefillSmemBytes));
    GqaPrefillDirectMetadata meta{static_cast<const std::int32_t*>(dbt.data())};
    const dim3 grid((cfg.tokens + Br - 1) / Br, QHeads, 1);
    kern<<<grid, kGqaPrefillThreads, kGqaPrefillSmemBytes, 0>>>(
        static_cast<const __nv_bfloat16*>(dq.data()),
        static_cast<const __nv_bfloat16*>(dkc.data()),
        static_cast<const __nv_bfloat16*>(dvc.data()), meta,
        static_cast<const std::int32_t*>(dpos.data()), kScale,
        static_cast<__nv_bfloat16*>(dout.data()), cfg.tokens);
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) { e = cudaGetLastError(); }
    if (e != cudaSuccess) {
        std::printf("[pre-oracle] %-24s launch/sync failed: %s\n", cfg.name, cudaGetErrorString(e));
        return (e == cudaErrorMemoryAllocation || e == cudaErrorNoDevice ||
                e == cudaErrorDevicesUnavailable || e == cudaErrorInsufficientDriver) ? 2 : 1;
    }

    std::vector<__nv_bfloat16> got(ref.size());
    dout.copy_to_host(got.data(), got.size() * sizeof(__nv_bfloat16));

    double ref_max = 0.0, max_err = 0.0;
    long unwritten = 0;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const float g = __bfloat162float(got[i]);
        if (g == -12345.0f) { ++unwritten; continue; }
        ref_max = std::max(ref_max, std::fabs(ref[i]));
        max_err = std::max(max_err, (double)std::fabs((double)g - ref[i]));
    }
    const double tol = 0.01 * ref_max;
    const bool ok = (max_err <= tol) && unwritten == 0;
    std::printf("[pre-oracle] %-24s tokens=%-4d base=%-4d : max_err=%.3e tol=%.3e unwritten=%ld %s\n",
                cfg.name, cfg.tokens, cfg.base_pos, max_err, tol, unwritten, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("prefill_attention_oracle_test: SKIP (no CUDA device)\n");
        return 77;
    }
    int fail = 0, blocked = 0;
    const auto check = [&](const Cfg& c) {
        const int rc = run_case(c);
        if (rc == 1) { ++fail; } else if (rc == 2) { ++blocked; }
    };
    check({"single tile", 64, 0});
    check({"cross query tile", 100, 0});
    check({"cross key page", 128, 0});
    check({"offset start (prefix continue)", 64, 37});
    check({"offset + multi tile", 130, 64});
    check({"two query tiles + tail partial", 200, 12});
    if (fail > 0) { std::printf("prefill_attention_oracle_test: FAIL (%d)\n", fail); return 1; }
    if (blocked > 0) { std::printf("prefill_attention_oracle_test: SKIP (%d env-blocked)\n", blocked); return 77; }
    std::printf("prefill_attention_oracle_test: PASS\n");
    return 0;
}
