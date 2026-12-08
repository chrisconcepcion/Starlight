#include "ops/quantized_weight.h"
#include "ops/op_check.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace starlight;
using namespace starlight::test;
namespace qw = starlight::test::quantized_weight;

constexpr ReductionCriterion kBandA16Tolerance{ 3.0e-3,
                                               4.0e-3,
                                               3.5e-3};

inline std::uint16_t f32_to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return std::uint16_t((u >> 16) | 0x0040u);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return std::uint16_t(u >> 16);
}
inline float bf16_rt(float f) { return qw::detail::bf16_to_f32(f32_to_bf16(f)); }

inline float f16_rt(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xffu) - 127 + 15;
    std::uint32_t mant = u & 0x7fffffu;
    std::uint16_t h;
    if (((u >> 23) & 0xffu) == 0xffu) {
        h = std::uint16_t(sign | 0x7c00u | (mant ? 0x200u : 0u));
    } else if (exp <= 0) {
        if (exp < -10) {
            h = std::uint16_t(sign);
        } else {
            mant |= 0x800000u;
            const std::uint32_t shift = std::uint32_t(14 - exp);
            std::uint32_t half_mant = mant >> shift;
            const std::uint32_t rem = mant & ((1u << shift) - 1u);
            const std::uint32_t halfway = 1u << (shift - 1);
            if (rem > halfway || (rem == halfway && (half_mant & 1u))) { ++half_mant; }
            h = std::uint16_t(sign | half_mant);
        }
    } else if (exp >= 31) {
        h = std::uint16_t(sign | 0x7c00u);
    } else {
        std::uint32_t half_mant = mant >> 13;
        const std::uint32_t rem = mant & 0x1fffu;
        if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) { ++half_mant; }
        if (half_mant > 0x3ffu) { ++exp; half_mant = 0; }
        h = std::uint16_t(sign | (std::uint32_t(exp) << 10) | (half_mant & 0x3ffu));
    }
    return qw::detail::f16_to_f32(h);
}

int failures = 0;
double g_min_nonid = 1.0;
long long g_flips_total = 0;

std::vector<float> make_unrounded_activation(std::int32_t k, std::int32_t tokens,
                                             std::uint32_t seed) {
    std::vector<float> v(std::size_t(k) * tokens);
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(-0.01F, 0.01F);
    for (auto& x : v) x = d(g);
    return v;
}

}

int main(int argc, char** argv) {
    std::string twin;
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::strcmp(argv[i], "--twin") == 0) { twin = argv[i + 1]; }
    }
    std::printf("263-Q4-XQ8 spec: results/263_A1_XQ8_AB_PREREGISTERED_SPEC_2026-09-15.md; recipe pinned upstream 9e71716247113b47bb831d1e0680cbf5f242f094 quantize.cu:54-99 (CUDA form, d stored HALF, q ties-away); bar gdn A16 CITED UNMOVED; density max(7,ceil(448/T)) UNMOVED; seeds 941.. DISJOINT; Q-arm rel_l2 GATED (E1/E4), flips + deltas REPORTED (E3)\n");
    int rows = 0;
    for (const int n : {2048, 3072, 6144}) {
        static const unsigned kSeed[3]{941u, 942u, 943u};
        const int k = 5120;
        const auto packed = qw::make_patterned_weight(
            QType::Q4G64_F16S, n, k, kSeed[n == 2048 ? 0 : n == 3072 ? 1 : 2],
            {qw::RowSplitScalePattern::Small, qw::RowSplitCodePattern::Hashed});
        const int T_max = 64;
        const auto x64 = make_unrounded_activation(k, T_max, 401u + unsigned(n));
        std::vector<float> xhat(std::size_t(k) * T_max);
        std::vector<std::int8_t> qel(std::size_t(k) * T_max);
        std::vector<float> d32(std::size_t(T_max) * (k / 32));
        long long nonid = 0, tot = 0;
        for (int t = 0; t < T_max; ++t) {
            const float* xt = x64.data() + std::size_t(t) * k;
            float* xh = xhat.data() + std::size_t(t) * k;
            for (int b = 0; b < k / 32; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(bf16_rt(xt[std::size_t(b) * 32 + j])));
                }
                const float d = amax / 127.0f;
                const float dh = f16_rt(d);
                d32[std::size_t(t) * (k / 32) + b] = d;
                for (int j = 0; j < 32; ++j) {
                    const float xr = bf16_rt(xt[std::size_t(b) * 32 + j]);
                    const std::int8_t q = (amax == 0.0f)
                                              ? std::int8_t(0)
                                              : static_cast<std::int8_t>(std::lround(xr / d));
                    qel[std::size_t(t) * k + b * 32 + j] = q;
                    xh[std::size_t(b) * 32 + j] = bf16_rt(dh * static_cast<float>(q));
                    ++tot;
                    if (xh[std::size_t(b) * 32 + j] != xr) { ++nonid; }
                }
            }
        }
        const double nonid_frac = double(nonid) / double(std::max(1LL, tot));
        g_min_nonid = std::min(g_min_nonid, nonid_frac);
        std::vector<double> wrow(std::size_t(n) * k);
        for (int r = 0; r < n; ++r) {
            for (int i = 0; i < k; ++i) {
                wrow[std::size_t(r) * k + i] = qw::logical_weight_fp64(packed, r, i);
            }
        }
        auto dot64 = [&](int r, const float* x) {
            double acc = 0.0;
            const double* w = wrow.data() + std::size_t(r) * k;
            for (int i = 0; i < k; ++i) { acc += w[i] * static_cast<double>(x[i]); }
            return acc;
        };
        std::vector<double> O(std::size_t(n) * T_max), F(std::size_t(n) * T_max),
                            Q(std::size_t(n) * T_max);
        std::vector<float> xb(k), xq(k);
        for (int t = 0; t < T_max; ++t) {
            const float* xe = x64.data() + std::size_t(t) * k;
            const float* xh = xhat.data() + std::size_t(t) * k;
            for (int i = 0; i < k; ++i) { xb[i] = bf16_rt(xe[i]); xq[i] = xh[i]; }
            for (int r = 0; r < n; ++r) {
                O[std::size_t(r) * T_max + t] = dot64(r, xe);
                F[std::size_t(r) * T_max + t] = dot64(r, xb.data());
                Q[std::size_t(r) * T_max + t] = dot64(r, xq.data());
            }
        }
        long long flips = 0;
        for (int t = 0; t < T_max; ++t) {
            int bf = 0, qf = 0;
            double bv = -1e300, qv = -1e300;
            for (int r = 0; r < n; ++r) {
                const double f = F[std::size_t(r) * T_max + t];
                const double q = Q[std::size_t(r) * T_max + t];
                if (f > bv) { bv = f; bf = r; }
                if (q > qv) { qv = q; qf = r; }
            }
            if (bf != qf) { ++flips; }
        }
        g_flips_total += flips;
        std::printf("263-Q4-XQ8 n=%5d k=%5d vacuity: xhat!=x on %.2f%% of elements; full-view top-1 flips F->Q: %lld/%d tokens%s\n",
                    n, k, nonid_frac * 100.0, flips, T_max,
                    flips ? "  -> REPORTED — E3: nonzero routes to bar-owners, boot HELD" : "");
        if (!twin.empty() && n == 2048) {
            std::ofstream tf(twin, std::ios::app);
            tf.precision(17);
            tf << "# shape n=" << n << " k=" << k << " (rows 0..2 x tokens 0..3 + element audit token 0, blocks 0..3)\n";
            for (int r = 0; r < 3; ++r) {
                for (int t = 0; t < 4; ++t) {
                    tf << "dot " << r << " " << t << " " << O[std::size_t(r) * T_max + t]
                       << " " << F[std::size_t(r) * T_max + t] << " "
                       << Q[std::size_t(r) * T_max + t] << "\n";
                }
            }
            for (int t = 0; t < 4; ++t) {
                for (int i = 0; i < k; ++i) {
                    tf << "el " << t << " " << i << " " << x64[std::size_t(t) * k + i] << " "
                       << xhat[std::size_t(t) * k + i] << " " << int(qel[std::size_t(t) * k + i])
                       << " " << d32[std::size_t(t) * (k / 32) + i / 32] << "\n";
                }
            }
            for (int r = 0; r < 3; ++r) {
                tf << "# row " << r << " logical fp64 weights (5120 values):";
                for (int i = 0; i < k; ++i) {
                    tf << " " << qw::logical_weight_fp64(packed, r, i);
                }
                tf << "\n";
            }
        }
        for (const int tokens : {1, 4, 6, 13, 47, 51, 64}) {
            const std::int32_t rows_per_view =
                std::max<std::int32_t>(7, (448 + tokens - 1) / tokens);
            std::vector<std::int32_t> sel;
            const std::int32_t chosen = std::min(n, rows_per_view);
            for (std::int32_t s = 0; s < chosen; ++s) {
                sel.push_back(chosen == 1 ? 0
                                          : int(std::int64_t(n - 1) * s / (chosen - 1)));
            }
            sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
            double arm_l2[2] = {0.0, 0.0};
            for (int arm = 0; arm < 2; ++arm) {
                std::vector<double> a, e;
                a.reserve(sel.size() * tokens);
                e.reserve(sel.size() * tokens);
                for (int r : sel) {
                    for (int t = 0; t < tokens; ++t) {
                        e.push_back(O[std::size_t(r) * T_max + t]);
                        a.push_back((arm ? Q : F)[std::size_t(r) * T_max + t]);
                    }
                }
                const ReductionStats st =
                    compute_reduction_stats(a.data(), e.data(), std::int64_t(a.size()));
                const bool pass = reduction_passes(st, std::int64_t(a.size()), kBandA16Tolerance);
                std::vector<double> ds(a.size());
                for (std::size_t i = 0; i < a.size(); ++i) {
                    ds[i] = std::fabs(a[i] - e[i]);
                }
                std::sort(ds.begin(), ds.end());
                arm_l2[arm] = st.relative_l2;
                if (arm) {
                    std::vector<double> qf(a.size());
                    for (std::size_t i = 0; i < a.size(); ++i) {
                        qf[i] = std::fabs(a[i] - F[std::size_t(sel[i / tokens]) * T_max + (i % tokens)]);
                    }
                    std::sort(qf.begin(), qf.end());
                    std::printf("263-Q4-XQ8 n=%5d T=%3d arm=Q-xq8 samples=%zu rel_l2=%.3e (bar 3.0e-3) p99|Q-O|=%.3e max|Q-O|=%.3e | Q-F: p99=%.3e max=%.3e -> %s\n",
                                n, tokens, a.size(), st.relative_l2, ds[ds.size() * 99 / 100],
                                ds.back(), qf[qf.size() * 99 / 100], qf.back(), pass ? "PASS" : "FAIL");
                    if (!pass) { ++failures; }
                } else {
                    std::printf("263-Q4-XQ8 n=%5d T=%3d arm=F-bf16 samples=%zu rel_l2=%.3e (baseline print, ungated)\n",
                                n, tokens, a.size(), st.relative_l2);
                }
                ++rows;
            }
            std::printf("263-Q4-XQ8 spine n=%5d T=%3d: Q %.3e vs F %.3e -> %s\n", n, tokens,
                        arm_l2[1], arm_l2[0],
                        arm_l2[1] > arm_l2[0] ? "ADDS (as modeled)"
                                              : "SPINE-MISSED (named modeling finding, non-fatal)");
        }
    }
    {
        std::vector<double> ref{1.0, 2.0, 3.0, 4.0, 5.0}, pert{1.05, 2.1, 3.15, 4.2, 5.25};
        const ReductionStats st = compute_reduction_stats(pert.data(), ref.data(), 5);
        const bool refuses = !reduction_passes(st, 5, kBandA16Tolerance);
        std::printf("263-Q4-XQ8 canary(+5%%): %s (expected REFUSED; a miss VOIDs every PASS above)\n",
                    refuses ? "REFUSED" : "MISSED");
        if (!refuses) { ++failures; }
    }
    std::printf("263-Q4-XQ8 vacuity floor: min non-identity fraction over shapes = %.4f (threshold > 0.50)\n",
                g_min_nonid);
    if (!(g_min_nonid > 0.5)) {
        ++failures;
        std::printf("263-Q4-XQ8 VACUOUS — quantizer identity-round-trips, cell proves NOTHING\n");
    }
    if (failures == 0) {
        std::printf("OK 263_Q4_XQ8_GOLDEN_DENSE (%d rows; Q-arm all PASS at the battery bar; flips REPORTED total: %lld)\n", rows, g_flips_total);
    } else {
        std::printf("FAIL 263_Q4_XQ8_GOLDEN_DENSE (%d failure rows/checks of %d rows; flips REPORTED total: %lld) — E4 STOP CLAUSE CHECKED before any further word\n", failures, rows, g_flips_total);
    }
    return failures == 0 ? 0 : 1;
}
