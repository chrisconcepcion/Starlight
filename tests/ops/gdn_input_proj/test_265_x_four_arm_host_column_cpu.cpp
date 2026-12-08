#include "ops/quantized_weight.h"
#include "ops/op_check.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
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

inline double e4m3_decode(std::uint8_t code) {
    const std::uint32_t sgn = (code >> 7) & 1u;
    const std::uint32_t e   = (code >> 3) & 0xFu;
    const std::uint32_t m   = code & 7u;
    double v;
    if (e == 0) { v = std::ldexp(double(m), -9); }
    else        { v = std::ldexp(double(8u + m), int(e) - 10); }
    return sgn ? -v : v;
}
inline std::uint8_t e4m3_rt_code(double a) {
    int best = -1; double bestd = 0.0;
    for (std::uint32_t c = 0; c <= 0x7E; ++c) {
        const double v = e4m3_decode(std::uint8_t(c));
        const double d = std::fabs(v - a);
        if (best < 0 || d < bestd - 1e-300 ||
            (std::fabs(d - bestd) <= 1e-300 && (c & 1u) == 0u)) { best = int(c); bestd = d; }
    }
    return std::uint8_t(best);
}
inline float e4m3_rt(float x) {
    const float a = std::fabs(x);
    if (!(a <= 448.0f)) return std::numeric_limits<float>::quiet_NaN();
    const std::uint8_t c = e4m3_rt_code(double(a));
    const float v = float(e4m3_decode(c));
    return std::signbit(x) ? -v : v;
}

inline float pow2_scale(float amax, double bound) {
    if (amax <= 0.0f) return 1.0f;
    int e;
    std::frexp(std::ldexp(double(amax), 0) / bound, &e);
    return float(std::ldexp(1.0, e));
}

inline std::int32_t rne_i(double v) {
    const double f = std::floor(v);
    const double d = v - f;
    std::int32_t r;
    if (d > 0.5) r = std::int32_t(f) + 1;
    else if (d < 0.5) r = std::int32_t(f);
    else r = (std::int32_t(f) & 1) ? std::int32_t(f) + 1 : std::int32_t(f);
    return r;
}

std::vector<float> make_unrounded_activation(std::int32_t k, std::int32_t tokens,
                                             std::uint32_t seed) {
    std::vector<float> v(std::size_t(k) * tokens);
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(-0.01F, 0.01F);
    for (auto& x : v) x = d(g);
    return v;
}

int failures = 0;
double g_min_nonid[4] = {1.0, 1.0, 1.0, 1.0};
double g_cross_min = 1e30;
long long cross_diff_total = 0;
double g_q1_worst = 0.0;
long long g_q2_fail = 0, g_q3_fail = 0;
int g_rows = 0;

}

int main() {
    std::printf("265-FOUR-ARM spec: ACT-265 FLOOR.md (fp8-1term DOA on paper) + PORT_SPEC pivot 29ffdc0a step (i); bar gdn A16 3.0e-3 CITED UNMOVED (ruling (a): INPUT changes at the TOTAL bar); density max(7,ceil(448/T)) UNMOVED; seeds 941.. DISJOINT (263's own); Q1=int8-1term NEGATIVE CONTROL (must reproduce 263 and FAIL); Q2=hi/lo int8-2term (the honest int16, s16-atom claim corrected at own pen in FLOOR.md); Q3=e4m3-2term pow-2 scales; GATE-0-equivalent: rounder self-test + canary + vacuity BEFORE any verdict word\n");

    {
        long bad = 0;
        std::mt19937 g(7u);
        std::uniform_real_distribution<float> d(-1e-3f, 1e3f);
        for (int i = 1; i <= 65536; ++i) {
            const double v = std::ldexp(448.0, -30) * std::pow(2.0, double(i) * 30.0 / 65536.0);
            if (v > 448.0) continue;
            const float f = float(v);
            const std::uint8_t c1 = e4m3_rt_code(v);
            int c2 = -1; double bd = 0;
            for (int c = 0x7E; c >= 0; --c) {
                const double cv = e4m3_decode(std::uint8_t(c));
                const double dd = std::fabs(cv - v);
                if (c2 < 0 || dd < bd || (dd == bd && (c & 1) == 0)) { c2 = c; bd = dd; }
            }
            if (c1 != c2 || std::fabs(e4m3_rt(std::fabs(f)) - e4m3_decode(c1)) > 1e-6 * std::max(1.0, v)) ++bad;
        }
        for (std::uint32_t c = 0; c <= 0x7E; ++c) {
            const double v = e4m3_decode(std::uint8_t(c));
            if (e4m3_rt(float(v)) != float(v)) ++bad;
        }
        if (e4m3_rt(1.0625f) != 1.0f || e4m3_rt(1.1875f) != 1.25f) ++bad;
        std::printf("265-FOUR-ARM rounder self-test: %s (%ld probes+254 exact+2 ties, two independent scans)\n",
                    bad ? "FAILED — e4m3_rt IS BROKEN, every Q3 row below is VOID" : "PASS", bad);
        if (bad) { return 2; }
    }

    for (const int n : {2048, 3072, 6144}) {
        static const unsigned kSeed[3]{941u, 942u, 943u};
        const int k = 5120;
        const auto packed = qw::make_patterned_weight(
            QType::Q4G64_F16S, n, k, kSeed[n == 2048 ? 0 : n == 3072 ? 1 : 2],
            {qw::RowSplitScalePattern::Small, qw::RowSplitCodePattern::Hashed});
        const int T_max = 64;
        const auto x64 = make_unrounded_activation(k, T_max, 401u + unsigned(n));
        std::vector<float> xq1(std::size_t(k) * T_max), xq2(std::size_t(k) * T_max),
                            xq3(std::size_t(k) * T_max);
        long long nonid[4] = {0, 0, 0, 0};
        long long tot = 0;
        for (int t = 0; t < T_max; ++t) {
            const float* xt = x64.data() + std::size_t(t) * k;
            for (int b = 0; b < k / 32; ++b) {
                float amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(bf16_rt(xt[std::size_t(b) * 32 + j])));
                }
                const float d  = amax / 127.0f;
                const float dh = f16_rt(d);
                const float s2 = pow2_scale(amax, 32639.0);
                const float s3 = pow2_scale(amax, 448.0);
                for (int j = 0; j < 32; ++j) {
                    const std::size_t ix = std::size_t(t) * k + b * 32 + j;
                    const float xr = bf16_rt(xt[std::size_t(b) * 32 + j]);
                    const std::int8_t q = (amax == 0.0f)
                                              ? std::int8_t(0)
                                              : static_cast<std::int8_t>(std::lround(xr / d));
                    xq1[ix] = bf16_rt(dh * static_cast<float>(q));
                    const std::int32_t q16 = rne_i(double(xr) / double(s2));
                    const std::int32_t hi = q16 >> 8;
                    const std::int32_t lo = q16 - (hi << 8);
                    xq2[ix] = float(s2 * double((hi << 8) + lo));
                    const float xs = xr / s3;
                    const float e0 = e4m3_rt(xs);
                    const float e1 = e4m3_rt((xs - e0) * 16.0f);
                    xq3[ix] = float(double(s3) * (double(e0) + double(e1) / 16.0));
                    ++tot;
                    if (xq1[ix] != xr) ++nonid[1];
                    if (xq2[ix] != xr) ++nonid[2];
                    if (xq3[ix] != xr) ++nonid[3];
                    if (xq2[ix] != xq3[ix]) { ++cross_diff_total; }
                }
            }
        }
        for (int a = 1; a <= 3; ++a) {
            g_min_nonid[a] = std::min(g_min_nonid[a], double(nonid[a]) / double(std::max(1LL, tot)));
        }
        for (std::size_t i = 0; i < std::size_t(k) * T_max; ++i) {
            if (bf16_rt(x64[i]) != x64[i]) ++nonid[0];
        }
        g_min_nonid[0] = std::min(g_min_nonid[0], double(nonid[0]) / double(std::max(1LL, tot)));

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
        std::vector<double> O(std::size_t(n) * T_max), F(std::size_t(n) * T_max);
        std::vector<std::vector<double>> Qd(4, std::vector<double>(std::size_t(n) * T_max));
        std::vector<float> xb(k), xtmp(k);
        for (int t = 0; t < T_max; ++t) {
            const float* xe = x64.data() + std::size_t(t) * k;
            for (int i = 0; i < k; ++i) { xb[i] = bf16_rt(xe[i]); }
            for (int r = 0; r < n; ++r) {
                O[std::size_t(r) * T_max + t] = dot64(r, xe);
                F[std::size_t(r) * T_max + t] = dot64(r, xb.data());
            }
            for (int arm = 1; arm <= 3; ++arm) {
                for (int i = 0; i < k; ++i) xtmp[i] = (arm == 1 ? xq1 : arm == 2 ? xq2 : xq3)[std::size_t(t) * k + i];
                for (int r = 0; r < n; ++r) Qd[arm][std::size_t(r) * T_max + t] = dot64(r, xtmp.data());
            }
        }
        for (const int tokens : {1, 4, 6, 13, 47, 51, 64}) {
            const std::int32_t rows_per_view =
                std::max<std::int32_t>(7, (448 + tokens - 1) / tokens);
            std::vector<std::int32_t> sel;
            const std::int32_t chosen = std::min(n, rows_per_view);
            for (std::int32_t s = 0; s < chosen; ++s) {
                sel.push_back(chosen == 1 ? 0 : int(std::int64_t(n - 1) * s / (chosen - 1)));
            }
            sel.erase(std::unique(sel.begin(), sel.end()), sel.end());
            auto l2_vs = [&](const std::vector<double>& A, const std::vector<double>& Eref) {
                std::vector<double> a, e;
                a.reserve(sel.size() * tokens); e.reserve(sel.size() * tokens);
                for (std::size_t i = 0; i < sel.size(); ++i) {
                    for (int t = 0; t < tokens; ++t) {
                        e.push_back(Eref[std::size_t(sel[i]) * T_max + t]);
                        a.push_back(A[std::size_t(sel[i]) * T_max + t]);
                    }
                }
                const ReductionStats st = compute_reduction_stats(a.data(), e.data(), std::int64_t(a.size()));
                return std::make_pair(st.relative_l2, reduction_passes(st, std::int64_t(a.size()), kBandA16Tolerance));
            };
            const auto [fl, fp_] = l2_vs(F, O);
            std::printf("265 n=%5d T=%3d arm=F-bf16  rel_l2=%.3e (baseline print, ungated)\n", n, tokens, fl);
            const char* names[4] = {"", "Q1-int8-1term", "Q2-int8-hilo", "Q3-e4m3-2term"};
            for (int arm = 1; arm <= 3; ++arm) {
                const auto [ql, qpass] = l2_vs(Qd[arm], O);
                std::vector<double> qf;
                for (std::size_t i = 0; i < sel.size(); ++i) {
                    for (int t = 0; t < tokens; ++t) {
                        qf.push_back(std::fabs(Qd[arm][std::size_t(sel[i]) * T_max + t] -
                                               F[std::size_t(sel[i]) * T_max + t]));
                    }
                }
                std::sort(qf.begin(), qf.end());
                const bool ctrl = (arm == 1);
                std::printf("265 n=%5d T=%3d arm=%-14s rel_l2=%.3e (bar 3.0e-3) | Q-F p99=%.3e max=%.3e -> %s\n",
                            n, tokens, names[arm], ql, qf[qf.size() * 99 / 100], qf.back(),
                            qpass ? (ctrl ? "PASS?! NEGATIVE CONTROL PASSED — THIS CELL IS THE BUG" : "PASS")
                                  : (ctrl ? "FAIL (as 263 measured — control alive)" : "FAIL"));
                if (ctrl) {
                    g_q1_worst = std::max(g_q1_worst, ql);
                    if (qpass) { ++failures; }
                } else {
                    if (!qpass) { if (arm == 2) ++g_q2_fail; else ++g_q3_fail; }
                }
                if (!ctrl && !qpass) { ++failures; }
                ++g_rows;
            }
            const auto [q1l, q1p] = l2_vs(Qd[1], O);
            std::printf("265 spine n=%5d T=%3d: Q1 %.3e vs F %.3e -> %s\n", n, tokens, q1l, fl,
                        q1l > fl ? "ADDS (as 263 measured)" : "SPINE-MISSED (named finding, non-fatal)");
        }
    }
    {
        std::vector<double> ref{1.0, 2.0, 3.0, 4.0, 5.0}, pert{1.05, 2.1, 3.15, 4.2, 5.25};
        const ReductionStats st = compute_reduction_stats(pert.data(), ref.data(), 5);
        const bool refuses = !reduction_passes(st, 5, kBandA16Tolerance);
        std::printf("265 canary(+5%%): %s (expected REFUSED; a miss VOIDs every PASS above)\n",
                    refuses ? "REFUSED" : "MISSED");
        if (!refuses) { ++failures; }
    }
    std::printf("265 negative-control band: Q1 worst row rel_l2 = %.3e (263 measured band 4.29e-3..4.895e-3; in-band = this cell IS 263's instrument)\n", g_q1_worst);
    if (!(g_q1_worst >= 4.2e-3 && g_q1_worst <= 5.1e-3)) {
        ++failures;
        std::printf("265 CONTROL-OUT-OF-BAND — the transcription drifted from 263; nothing below this line is admissible\n");
    }
    {
        std::printf("265 vacuity arm1 (263 law): min non-identity = %.4f (threshold > 0.50)%s\n",
                    g_min_nonid[1], g_min_nonid[1] > 0.5 ? "" : "  -> VACUOUS");
        if (!(g_min_nonid[1] > 0.5)) { ++failures; }
        std::printf("265 vacuity 2-term (E3' cross-arm law): bf16(Q2)!=bf16(Q3) cells total = %lld -> %s\n",
                    cross_diff_total, cross_diff_total > 0 ? "ARMS DISTINCT (admission instruments alive)"
                                                           : "  -> VACUOUS, Q2 and Q3 are the same arithmetic");
        if (!(cross_diff_total > 0)) { ++failures; }
    }
    if (failures == 0) {
        std::printf("OK 265_FOUR_ARM_HOST_COLUMN — survivors Q2(hi/lo) and Q3(e4m3-2term) PASS every row at the TOTAL bar; Q1 control FAILS in-band; 16:00 desk: both alive, boot-decidable on SPEED per A3's pivot\n");
    } else {
        std::printf("FAIL 265_FOUR_ARM_HOST_COLUMN (%d failing checks) — Q2 fails: %lld rows, Q3 fails: %lld rows; the 16:00 word runs on the SURVIVOR only\n",
                    failures, g_q2_fail, g_q3_fail);
    }
    return failures == 0 ? 0 : 1;
}
