#include <cuda_bf16.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "core/device.h"
#include "ops/op_tester.h"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_attention_kvarn_mma.cuh"
#include "ops/kernel/gqa_attention_kvarn_flash.cuh"

using namespace starlight::ops;
using namespace starlight::test;

namespace {

constexpr int D = kKvarnAttnD;
constexpr int G = kKvarnAttnG;
constexpr int KC = kKvarnKCodeBytes;
constexpr int VC = kKvarnVCodeBytes;
constexpr int KVHeads = 2;
constexpr int NLayers = 3;
constexpr int Layer   = 1;
constexpr int NumPages = 8;

std::int64_t scale_idx(int h, int phys, int field) {
    return (std::int64_t)field + (std::int64_t)1152 * (Layer + NLayers * (h + KVHeads * phys));
}
std::int64_t temp_idx(int kb, int h, int g, int d) {
    return ((std::int64_t)kb * KVHeads + h) * G * D + (std::int64_t)g * D + d;
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed ? seed : 1) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) *
                                  (2.0 / 16777216.0) - 1.0);
    }
    std::uint8_t byte() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint8_t>((s >> 33) & 0xFF);
    }
};

void fwht_norm(std::vector<float>& x) {
    for (int len = 1; len < D; len <<= 1) {
        for (int i = 0; i < D; i += 2 * len) {
            for (int j = i; j < i + len; ++j) {
                const float u = x[j], v = x[j + len];
                x[j] = u + v;
                x[j + len] = u - v;
            }
        }
    }
    const float norm = 1.0f / std::sqrt((float)D);
    for (auto& e : x) e *= norm;
}

struct Cfg {
    const char* name;
    int staged_pages, packed_pages, tail_count;
};

int run_case(const Cfg& cfg) {
    const int n_tiles = cfg.packed_pages + (cfg.tail_count > 0 ? 1 : 0);
    if (n_tiles <= 0 || n_tiles > NumPages) {
        std::printf("[mat-oracle] BAD CONFIG %s (n_tiles=%d)\n", cfg.name, n_tiles);
        return 1;
    }

    Rng rng(0xbeefu + cfg.staged_pages * 131u + cfg.packed_pages * 17u + cfg.tail_count);
    std::vector<std::uint8_t> k_codes((std::size_t)NumPages * KVHeads * KC),
        v_codes((std::size_t)NumPages * KVHeads * VC);
    for (auto& b : k_codes) b = rng.byte();
    for (auto& b : v_codes) b = rng.byte();
    std::vector<float> scales((std::size_t)1152 * NLayers * KVHeads * NumPages);
    for (auto& f : scales) f = 0.02f + 0.01f * rng.next();
    std::vector<__nv_bfloat16> tail_k((std::size_t)KVHeads * G * D),
        tail_v((std::size_t)KVHeads * G * D), staged_k((std::size_t)KVHeads * NumPages * G * D),
        staged_v((std::size_t)KVHeads * NumPages * G * D);
    for (auto& x : tail_k) x = __float2bfloat16(rng.next() * 0.5f);
    for (auto& x : tail_v) x = __float2bfloat16(rng.next() * 0.5f);
    for (auto& x : staged_k) x = __float2bfloat16(rng.next() * 0.5f);
    for (auto& x : staged_v) x = __float2bfloat16(rng.next() * 0.5f);
    std::vector<std::int32_t> block_table(NumPages);
    for (int i = 0; i < NumPages; ++i) block_table[i] = (i * 3 + 1) % NumPages;

    std::vector<float> ref_k((std::size_t)n_tiles * KVHeads * G * D, 0.0f),
        ref_v((std::size_t)n_tiles * KVHeads * G * D, 0.0f);
    for (int kb = 0; kb < n_tiles; ++kb) {
        for (int h = 0; h < KVHeads; ++h) {
            if (kb < cfg.staged_pages) {
                for (int g = 0; g < G; ++g) {
                    for (int d = 0; d < D; ++d) {
                        const std::size_t src =
                            (std::size_t)d + (std::size_t)D * (g + G * (h + KVHeads * kb));
                        ref_k[temp_idx(kb, h, g, d)] = __bfloat162float(staged_k[src]);
                        ref_v[temp_idx(kb, h, g, d)] = __bfloat162float(staged_v[src]);
                    }
                }
                continue;
            }
            if (kb < cfg.packed_pages) {
                const int phys = block_table[kb];
                const std::size_t cb = (std::size_t)h + (std::size_t)phys * KVHeads;
                const std::uint8_t* qk = k_codes.data() + cb * KC;
                const std::uint8_t* qv = v_codes.data() + cb * VC;
                for (int g = 0; g < G; ++g) {
                    std::vector<float> xk(D), xv(D);
                    const float sr_k = scales[scale_idx(h, phys, 512 + g)];
                    for (int d = 0; d < D; ++d) {
                        const std::uint8_t b = qk[(std::size_t)d * (G / 2) + (g >> 1)];
                        const float code = (g & 1) ? (float)((b >> 4) & 0x0F) : (float)(b & 0x0F);
                        xk[d] = (code * scales[scale_idx(h, phys, d)] +
                                 scales[scale_idx(h, phys, 256 + d)]) * sr_k;
                    }
                    fwht_norm(xk);
                    const float sr_v = scales[scale_idx(h, phys, 1088 + g)];
                    const float zp_v = scales[scale_idx(h, phys, 832 + g)];
                    for (int d = 0; d < D; ++d) {
                        const std::uint8_t b = qv[(std::size_t)g * (D / 4) + (d >> 2)];
                        const float code = (float)((b >> (2 * (d & 3))) & 0x03);
                        xv[d] = (code * sr_v + zp_v) * scales[scale_idx(h, phys, 576 + d)];
                    }
                    fwht_norm(xv);
                    for (int d = 0; d < D; ++d) {
                        ref_k[temp_idx(kb, h, g, d)] =
                            __bfloat162float(__float2bfloat16(xk[d]));
                        ref_v[temp_idx(kb, h, g, d)] =
                            __bfloat162float(__float2bfloat16(xv[d]));
                    }
                }
                continue;
            }
            for (int g = 0; g < G; ++g) {
                for (int d = 0; d < D; ++d) {
                    if (g < cfg.tail_count) {
                        ref_k[temp_idx(kb, h, g, d)] =
                            __bfloat162float(tail_k[g + G * (d + D * h)]);
                        ref_v[temp_idx(kb, h, g, d)] =
                            __bfloat162float(tail_v[d + D * (g + G * h)]);
                    } else {
                        ref_k[temp_idx(kb, h, g, d)] = 0.0f;
                        ref_v[temp_idx(kb, h, g, d)] = 0.0f;
                    }
                }
            }
        }
    }

    const std::size_t temp_bytes = (std::size_t)n_tiles * KVHeads * G * D * sizeof(__nv_bfloat16);
    GuardedDeviceBuffer dkc(k_codes.size()), dvc(v_codes.size()),
        ds(scales.size() * sizeof(float)), dbt(block_table.size() * sizeof(std::int32_t)),
        dtk(tail_k.size() * sizeof(__nv_bfloat16)), dtv(tail_v.size() * sizeof(__nv_bfloat16)),
        dsk(staged_k.size() * sizeof(__nv_bfloat16)), dsv(staged_v.size() * sizeof(__nv_bfloat16)),
        dkt(temp_bytes), dvt(temp_bytes), dbtt((std::size_t)n_tiles * sizeof(std::int32_t));
    dkc.copy_from_host(k_codes.data(), k_codes.size());
    dvc.copy_from_host(v_codes.data(), v_codes.size());
    ds.copy_from_host(scales.data(), scales.size() * sizeof(float));
    dbt.copy_from_host(block_table.data(), block_table.size() * sizeof(std::int32_t));
    dtk.copy_from_host(tail_k.data(), tail_k.size() * sizeof(__nv_bfloat16));
    dtv.copy_from_host(tail_v.data(), tail_v.size() * sizeof(__nv_bfloat16));
    dsk.copy_from_host(staged_k.data(), staged_k.size() * sizeof(__nv_bfloat16));
    dsv.copy_from_host(staged_v.data(), staged_v.size() * sizeof(__nv_bfloat16));
    std::vector<__nv_bfloat16> poison(temp_bytes / sizeof(__nv_bfloat16),
                                      __float2bfloat16(-12345.0f));
    dkt.copy_from_host(poison.data(), temp_bytes);
    dvt.copy_from_host(poison.data(), temp_bytes);

    const dim3 grid(n_tiles, KVHeads, 1);
    gqa_attention_kvarn_materialize_kernel<<<grid, kKvarnFlashMatThreads, 0, 0>>>(
        static_cast<const std::uint8_t*>(dkc.data()), static_cast<const std::uint8_t*>(dvc.data()),
        static_cast<const float*>(ds.data()), static_cast<const std::int32_t*>(dbt.data()),
        static_cast<const __nv_bfloat16*>(dtk.data()), static_cast<const __nv_bfloat16*>(dtv.data()),
        static_cast<const __nv_bfloat16*>(dsk.data()), static_cast<const __nv_bfloat16*>(dsv.data()),
        static_cast<__nv_bfloat16*>(dkt.data()), static_cast<__nv_bfloat16*>(dvt.data()),
        static_cast<std::int32_t*>(dbtt.data()), cfg.staged_pages, cfg.packed_pages,
        cfg.tail_count, KVHeads, Layer, NLayers, KVHeads, NumPages);
    cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::printf("[mat-oracle] %-26s LAUNCH/SYNC FAILED: %s\n", cfg.name,
                    cudaGetErrorString(e));
        return 1;
    }

    std::vector<__nv_bfloat16> got_k(poison.size()), got_v(poison.size());
    std::vector<std::int32_t> got_bt(n_tiles, -1);
    dkt.copy_to_host(got_k.data(), temp_bytes);
    dvt.copy_to_host(got_v.data(), temp_bytes);
    dbtt.copy_to_host(got_bt.data(), got_bt.size() * sizeof(std::int32_t));

    auto ulp_dist = [](__nv_bfloat16 a, float b) -> long {
        const std::uint16_t ua = __bfloat16_as_ushort(a);
        const std::uint16_t ub = __bfloat16_as_ushort(__float2bfloat16(b));
        const auto sa = static_cast<std::int32_t>(ua & 0x8000u) ? -static_cast<std::int32_t>(ua & 0x7FFFu)
                                                                : static_cast<std::int32_t>(ua);
        const auto sb = static_cast<std::int32_t>(ub & 0x8000u) ? -static_cast<std::int32_t>(ub & 0x7FFFu)
                                                                : static_cast<std::int32_t>(ub);
        return std::labs(sa - sb);
    };
    double max_err = 0.0;
    long bad = 0, unwritten = 0, over_ulp = 0;
    long worst_dist = 0;
    for (std::size_t i = 0; i < got_k.size(); ++i) {
        if (__bfloat162float(got_k[i]) == -12345.0f) { ++unwritten; continue; }
        const double dk = std::fabs(__bfloat162float(got_k[i]) - (double)ref_k[i]);
        const double dv = std::fabs(__bfloat162float(got_v[i]) - (double)ref_v[i]);
        if (dk > max_err) max_err = dk;
        if (dv > max_err) max_err = dv;
        const long kk = std::max(ulp_dist(got_k[i], ref_k[i]), ulp_dist(got_v[i], ref_v[i]));
        if (kk > worst_dist) worst_dist = kk;
        if (kk > 1) ++over_ulp;
        if (kk > 0) ++bad;
    }
    bool bt_ok = true;
    for (int kb = 0; kb < n_tiles; ++kb) { if (got_bt[kb] != kb) bt_ok = false; }

    double ref_max = 0.0;
    for (double v : ref_k) ref_max = std::max(ref_max, std::fabs(v));
    for (double v : ref_v) ref_max = std::max(ref_max, std::fabs(v));
    const double tol = 2.0 * 0.00390625 * ref_max;
    const bool ok = (max_err <= tol) && unwritten == 0 && bt_ok;
    std::printf("[mat-oracle] %-24s staged=%d packed=%d tail=%2d tiles=%d : max_err=%.3e "
                "differing=%ld tol=%.2e worst=%ldULP unwritten=%ld bt=%s %s\n",
                cfg.name, cfg.staged_pages, cfg.packed_pages, cfg.tail_count, n_tiles, max_err,
                bad, tol, worst_dist, unwritten, bt_ok ? "ok" : "BAD", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

}

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("kvarn_materialize_oracle_test: SKIP (no CUDA device)\n");
        return 77;
    }
    int fail = 0;
    fail += run_case({"packed + tail", 0, 2, 10});
    fail += run_case({"all three regions", 1, 3, 40});
    fail += run_case({"tail only, full tile", 0, 0, 64});
    fail += run_case({"packed only, one page", 0, 1, 0});
    fail += run_case({"boundary tail_count=1", 0, 1, 1});
    fail += run_case({"staged + packed, no tail", 2, 4, 0});
    std::printf("kvarn_materialize_oracle_test: %s\n", fail == 0 ? "PASS" : "FAIL");
    return fail == 0 ? 0 : 1;
}
