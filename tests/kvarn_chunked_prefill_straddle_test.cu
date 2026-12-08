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
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_attention_kvarn_mma.cuh"
#include "ops/kernel/gqa_attention_kvarn_flash.cuh"

using namespace starlight::ops;
using namespace starlight::test;

namespace {

constexpr int D        = kGqaPrefillHeadDim;
constexpr int Br       = kGqaPrefillBr;
constexpr int PageKeys = (1 << kPagedKVPageShift);
constexpr float kScale = 0.25f;

using G = Gqa27TpGeometry;
constexpr int QHeads  = G::QHeads;
constexpr int KVHeads = G::KVHeads;
constexpr int Group   = G::GroupSize;

std::int64_t cache_off(int page, int h, int key_in_page, int d) {
    return (std::int64_t)D * PageKeys * (h + KVHeads * page) + (std::int64_t)D * key_in_page + d;
}
std::int64_t q_idx(int qh, int d, int t) { return (std::int64_t)d + (std::int64_t)D * (qh + QHeads * t); }

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed ? seed : 1) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) * (2.0 / 16777216.0) - 1.0);
    }
};

struct Cfg {
    const char* name;
    int base_pos;
    int tokens;
    int batch_tiles;
    bool must_straddle;
};

bool straddles(const Cfg& c, int n_tiles) {
    for (int first = c.batch_tiles; first < n_tiles; first += c.batch_tiles) {
        const int boundary = first * PageKeys;
        if (boundary > c.base_pos && boundary < c.base_pos + c.tokens && ((boundary - c.base_pos) % Br) != 0) {
            return true;
        }
    }
    return false;
}

int run_case(const Cfg& cfg) {
    const int n_keys  = cfg.base_pos + cfg.tokens;
    const int n_tiles = (n_keys + PageKeys - 1) / PageKeys;
    const bool strad  = straddles(cfg, n_tiles);
    if (cfg.must_straddle && !strad) {
        std::printf("[kvarn-straddle] BAD CONFIG %-40s does not straddle a batch boundary\n", cfg.name);
        return 1;
    }
    Rng rng(0xc0ffeeu + cfg.tokens * 131u + cfg.base_pos * 17u + cfg.batch_tiles * 7u);

    std::vector<__nv_bfloat16> q((std::size_t)QHeads * cfg.tokens * D);
    for (auto& v : q) v = __float2bfloat16(rng.next() * 0.6f);
    const std::size_t cache_elems = (std::size_t)n_tiles * KVHeads * PageKeys * D;
    std::vector<__nv_bfloat16> kc(cache_elems), vc(cache_elems);
    for (auto& v : kc) v = __float2bfloat16(rng.next() * 0.6f);
    for (auto& v : vc) v = __float2bfloat16(rng.next() * 0.6f);
    std::vector<std::int32_t> pos(cfg.tokens);
    for (int t = 0; t < cfg.tokens; ++t) pos[t] = cfg.base_pos + t;

    const std::vector<int> ref_heads = {0, Group - 1, Group, QHeads - 1};
    std::vector<float> kf(cache_elems), vf(cache_elems);
    for (std::size_t i = 0; i < cache_elems; ++i) {
        kf[i] = __bfloat162float(kc[i]);
        vf[i] = __bfloat162float(vc[i]);
    }
    std::vector<double> ref((std::size_t)QHeads * cfg.tokens * D, 0.0);
    std::vector<bool> ref_valid((std::size_t)QHeads * cfg.tokens * D, false);
    for (int qh : ref_heads) {
        const int kvh = qh / Group;
        for (int t = 0; t < cfg.tokens; ++t) {
            const int qabs = cfg.base_pos + t;
            std::vector<double> sc(qabs + 1, 0.0);
            double mx = -1e300;
            for (int key = 0; key <= qabs; ++key) {
                const int lp  = key >> kPagedKVPageShift;
                const int kip = key & kPagedKVPageMask;
                double s = 0.0;
                for (int d = 0; d < D; ++d) {
                    s += (double)__bfloat162float(q[q_idx(qh, d, t)]) * (double)kf[cache_off(lp, kvh, kip, d)];
                }
                sc[key] = (double)kScale * s;
                mx = std::max(mx, sc[key]);
            }
            double sum = 0.0;
            for (int key = 0; key <= qabs; ++key) { sc[key] = std::exp(sc[key] - mx); sum += sc[key]; }
            for (int d = 0; d < D; ++d) {
                double o = 0.0;
                for (int key = 0; key <= qabs; ++key) {
                    const int lp  = key >> kPagedKVPageShift;
                    const int kip = key & kPagedKVPageMask;
                    o += sc[key] * (double)vf[cache_off(lp, kvh, kip, d)];
                }
                ref[q_idx(qh, d, t)] = o / sum;
                ref_valid[q_idx(qh, d, t)] = true;
            }
        }
    }

    const std::size_t cbytes = cache_elems * sizeof(__nv_bfloat16);
    const std::size_t page_elems = (std::size_t)KVHeads * PageKeys * D;
    const int rows = QHeads * cfg.tokens;
    GuardedDeviceBuffer dq(q.size() * sizeof(__nv_bfloat16)), dkc(cbytes), dvc(cbytes),
        dbt(cfg.batch_tiles * sizeof(std::int32_t)), dpos(pos.size() * sizeof(std::int32_t)),
        dout((std::size_t)QHeads * cfg.tokens * D * sizeof(__nv_bfloat16)),
        run_acc((std::size_t)rows * D * 4), b_acc((std::size_t)rows * D * 4), run_m((std::size_t)rows * 4),
        run_l((std::size_t)rows * 4), b_m((std::size_t)rows * 4), b_l((std::size_t)rows * 4);
    dq.copy_from_host(q.data(), q.size() * sizeof(__nv_bfloat16));
    dkc.copy_from_host(kc.data(), cbytes);
    dvc.copy_from_host(vc.data(), cbytes);
    std::vector<std::int32_t> bt(cfg.batch_tiles);
    for (int i = 0; i < cfg.batch_tiles; ++i) bt[i] = i;
    dbt.copy_from_host(bt.data(), bt.size() * sizeof(std::int32_t));
    dpos.copy_from_host(pos.data(), pos.size() * sizeof(std::int32_t));
    std::vector<__nv_bfloat16> poison((std::size_t)QHeads * cfg.tokens * D, __float2bfloat16(-12345.0f));
    dout.copy_from_host(poison.data(), poison.size() * sizeof(__nv_bfloat16));
    for (GuardedDeviceBuffer* z : {&run_acc, &b_acc, &run_m, &run_l, &b_m, &b_l}) z->fill(0);

    auto* kern = gqa_attention_prefill_bf16_partial_kernel<G, GqaPrefillDirectMetadata>;
    CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes));
    GqaPrefillDirectMetadata meta{static_cast<const std::int32_t*>(dbt.data())};
    const dim3 grid((cfg.tokens + Br - 1) / Br, QHeads, 1);
    const float scale_l2 = kScale * 1.4426950408889634074f;
    constexpr int kMergeThreads = 256;
    const int elems = rows * D;
    for (int first = 0; first < n_tiles; first += cfg.batch_tiles) {
        const int count = std::min(cfg.batch_tiles, n_tiles - first);
        GqaPrefillPartial partial{static_cast<float*>(b_acc.data()), static_cast<float*>(b_m.data()),
                                  static_cast<float*>(b_l.data())};
        kern<<<grid, kGqaPrefillThreads, kGqaPrefillSmemBytes, 0>>>(
            static_cast<const __nv_bfloat16*>(dq.data()),
            static_cast<const __nv_bfloat16*>(dkc.data()) + (std::size_t)first * page_elems,
            static_cast<const __nv_bfloat16*>(dvc.data()) + (std::size_t)first * page_elems, meta,
            static_cast<const std::int32_t*>(dpos.data()), kScale, static_cast<__nv_bfloat16*>(dout.data()),
            cfg.tokens, first, first + count, partial);
        CUDA_CHECK(cudaGetLastError());
        const bool first_batch = (first == 0);
        const bool last_batch  = (first + count >= n_tiles);
        const int merge_mode   = first_batch ? (last_batch ? 3 : 0) : (last_batch ? 2 : 1);
        gqa_attention_kvarn_flash_merge_kernel<<<(elems + kMergeThreads - 1) / kMergeThreads, kMergeThreads, 0, 0>>>(
            static_cast<const float*>(b_acc.data()), static_cast<const float*>(b_m.data()),
            static_cast<const float*>(b_l.data()), static_cast<float*>(run_acc.data()),
            static_cast<float*>(run_m.data()), static_cast<float*>(run_l.data()), rows, D, scale_l2,
            merge_mode, cfg.tokens, QHeads, static_cast<__nv_bfloat16*>(dout.data()));
        CUDA_CHECK(cudaGetLastError());
    }
    cudaError_t e = cudaDeviceSynchronize();
    if (e == cudaSuccess) { e = cudaGetLastError(); }
    if (e != cudaSuccess) {
        std::printf("[kvarn-straddle] %-40s launch/sync failed: %s\n", cfg.name, cudaGetErrorString(e));
        return (e == cudaErrorMemoryAllocation || e == cudaErrorNoDevice || e == cudaErrorDevicesUnavailable ||
                e == cudaErrorInsufficientDriver) ? 2 : 1;
    }

    std::vector<__nv_bfloat16> got(ref.size());
    dout.copy_to_host(got.data(), got.size() * sizeof(__nv_bfloat16));

    double ref_max = 0.0, max_err = 0.0;
    long nonfinite = 0, unwritten = 0;
    int first_bad_row = -1;
    for (int t = 0; t < cfg.tokens; ++t) {
        for (int qh = 0; qh < QHeads; ++qh) {
            for (int d = 0; d < D; ++d) {
                const std::size_t i = (std::size_t)q_idx(qh, d, t);
                const float g = __bfloat162float(got[i]);
                if (g == -12345.0f) { ++unwritten; continue; }
                if (!std::isfinite(g)) {
                    ++nonfinite;
                    if (first_bad_row < 0) first_bad_row = t;
                    continue;
                }
                if (ref_valid[i]) {
                    ref_max = std::max(ref_max, std::fabs(ref[i]));
                    max_err = std::max(max_err, std::fabs((double)g - ref[i]));
                }
            }
        }
    }
    const double tol = 0.01 * ref_max;
    const bool ok = (max_err <= tol) && nonfinite == 0 && unwritten == 0;
    std::printf("[kvarn-straddle] %-40s base=%-4d tokens=%-4d batch=%-2d tiles=%-2d straddle=%-3s : "
                "max_err=%.3e tol=%.3e nonfinite=%ld (first row %d) unwritten=%ld %s\n",
                cfg.name, cfg.base_pos, cfg.tokens, cfg.batch_tiles, n_tiles, strad ? "yes" : "no", max_err,
                tol, nonfinite, first_bad_row, unwritten, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("kvarn_chunked_prefill_straddle_test: SKIP (no CUDA device)\n");
        return 77;
    }
    int fail = 0, blocked = 0;
    const auto check = [&](const Cfg& c) {
        const int rc = run_case(c);
        if (rc == 1) { ++fail; } else if (rc == 2) { ++blocked; }
    };
    check({"production: restore@803 + 512-token chunk", 803, 512, 16, true});
    check({"production: restore@803 + 300 tokens", 803, 300, 16, true});
    check({"production: chunk ends just past the boundary", 1000, 25, 16, true});
    check({"unaligned base, 1-tile batches", 37, 200, 1, true});
    check({"unaligned base, 2-tile batches", 37, 200, 2, true});
    check({"unaligned base, 3-tile batches", 101, 190, 3, true});
    check({"control: aligned base 128, 2-tile batches", 128, 200, 2, false});
    check({"control: base 0, 2-tile batches", 0, 256, 2, false});
    check({"control: unaligned base, ONE batch", 803, 300, 32, false});
    for (int base : {1, 31, 63, 64, 65, 100, 127}) {
        for (int tokens : {70, 129}) {
            for (int batch : {1, 2, 3}) {
                check({"sweep", base, tokens, batch, false});
            }
        }
    }
    if (fail > 0) { std::printf("kvarn_chunked_prefill_straddle_test: FAIL (%d)\n", fail); return 1; }
    if (blocked > 0) { std::printf("kvarn_chunked_prefill_straddle_test: SKIP (%d env-blocked)\n", blocked); return 77; }
    std::printf("kvarn_chunked_prefill_straddle_test: PASS\n");
    return 0;
}
