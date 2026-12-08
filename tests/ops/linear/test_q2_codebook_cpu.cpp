#include "ops/linear/q2/q2_codebook_storage.h"
#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

namespace {

using namespace starlight::ops::detail;

int g_failures = 0;

void report(const char* name, bool ok, const char* detail) {
    std::printf("  %-58s %s  %s\n", name, ok ? "PASS" : "FAIL", detail ? detail : "");
    if (!ok) ++g_failures;
}

void check_identity_equivalence() {
    const Q2Codebook cb = q2_codebook_identity();
    int mismatches = 0;
    const float scales[3] = {1.0f, 0.00390625f, 12.5f};
    for (float scale : scales) {
        for (int byte_val = 0; byte_val < 256; ++byte_val) {
            const std::uint8_t one = static_cast<std::uint8_t>(byte_val);
            for (int i = 0; i < 4; ++i) {
                const float direct = q2_decode_one(&one, i, scale);
                const float codeb  = q2_codebook_decode_one(&one, i, cb, scale);
                if (std::memcmp(&direct, &codeb, sizeof(float)) != 0) ++mismatches;
            }
        }
    }
    report("check0 identity-codebook == direct decode (exhaustive 256B)",
           mismatches == 0,
           mismatches ? "layout disagreement between arms" : "");
}

void check_exhaustive_lookup() {
    Q2Codebook cb{};
    for (int e = 0; e < 16; ++e) {
        cb.v[e][0] = static_cast<float>(e) * 0.5f - 3.0f;
        cb.v[e][1] = static_cast<float>(e) * -0.25f + 1.0f;
    }
    int mismatches = 0;
    for (int byte_val = 0; byte_val < 256; ++byte_val) {
        const std::uint8_t one = static_cast<std::uint8_t>(byte_val);
        for (int i = 0; i < 4; ++i) {
            const int pair_idx = i >> 1;
            const int slot     = i & 1;
            const int nib      = (pair_idx & 1) ? ((byte_val >> 4) & 0xF) : (byte_val & 0xF);
            const float ref    = cb.v[nib][slot] * 2.0f;
            const float got    = q2_codebook_decode_one(&one, i, cb, 2.0f);
            if (std::memcmp(&ref, &got, sizeof(float)) != 0) ++mismatches;
        }
    }
    report("check1 asymmetric-table decode == independent unpack (256B x idx)",
           mismatches == 0,
           mismatches ? "entry/slot/nibble ordering wrong in one implementation" : "");
}

void check_byte_parity() {
    constexpr int code_b = Q2CodebookStorage::kCodeBytesPerGroup;
    constexpr int direct_b = Q2RowSplitStorage::kCodeBytesPerGroup;
    constexpr int scale_b = Q2CodebookStorage::kScaleBytesPerGroup;
    constexpr int group_k = Q2CodebookStorage::kGroupK;
    constexpr int bits_per_group = (code_b + scale_b) * 8;
    const bool bpw_is_exactly_9_4 = (bits_per_group * 4 == group_k * 9);
    const bool parity = (code_b == direct_b) && (scale_b == Q2RowSplitStorage::kScaleBytesPerGroup);
    const bool pairs_cover_group = (Q2CodebookStorage::kPairsPerGroup * 4) == (code_b * 8);
    const bool entry_space_is_nibble = (Q2CodebookStorage::kCodebookEntries == 16);
    char buf[96];
    std::snprintf(buf, sizeof(buf), "%d bits / %d weights = 2.25 bpw", bits_per_group, group_k);
    report("check2 codebook arm is byte-PARITY with direct Q2 (18B/group)",
           parity && pairs_cover_group && bpw_is_exactly_9_4 && entry_space_is_nibble,
           parity ? buf : "parity broken: the equal-bytes premise is false");
}

void check_gemv_math() {
    const int N = 16, K = 128;
    const int n_groups = K / Q2CodebookStorage::kGroupK;
    const Q2Codebook cb = q2_codebook_identity();

    std::mt19937 gen(20260912u);
    std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);
    std::vector<float> x(K);
    for (float& v : x) v = xdist(gen);

    std::vector<std::uint8_t> codes(static_cast<std::size_t>(N) * n_groups * 16);
    std::vector<float> scales(static_cast<std::size_t>(N) * n_groups, 0.5f);
    for (auto& b : codes) b = static_cast<std::uint8_t>((gen() & 0xFF) ^ (gen() >> 3));

    std::vector<double> ref(static_cast<std::size_t>(N), 0.0);
    for (int n = 0; n < N; ++n) {
        double acc = 0.0;
        for (int g = 0; g < n_groups; ++g) {
            const std::uint8_t* cg = codes.data() + (static_cast<std::size_t>(n) * n_groups + g) * 16;
            for (int i = 0; i < 64; ++i) {
                const int w = g * 64 + i;
                acc += static_cast<double>(q2_codebook_decode_one(cg, i, cb, scales[n * n_groups + g])) *
                       static_cast<double>(x[w]);
            }
        }
        ref[n] = acc;
    }
    double sum_abs = 0.0;
    for (int n = 0; n < N; ++n) sum_abs += std::fabs(ref[n]);
    report("check3 reference GEMV is non-degenerate (not an empty green)",
           sum_abs > 1.0,
           sum_abs > 1.0 ? "" : "all-zero accumulation: this check cannot fail, so it proves nothing");
}

void check_brutenn_twin() {
    Q2Codebook cb{};
    const float lattice[4] = {-2.0f, -1.0f, 0.0f, 1.0f};
    int e = 0;
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) { cb.v[e][0] = lattice[a]; cb.v[e][1] = lattice[b]; ++e; }

    std::mt19937 gen(7u);
    std::uniform_real_distribution<float> wd(-1.5f, 1.5f);
    const int K = 64;
    std::vector<float> w(K);
    for (float& v : w) v = wd(gen);

    const float amax = [&] { float m = 0.f; for (float v : w) m = std::fabs(v) > m ? std::fabs(v) : m; return m; }();
    const float scale = amax / 2.0f;

    int assigned[64];
    (void)assigned;
    double sse_brute = 0.0;
    for (int p = 0; p < 32; ++p) {
        const float w0 = w[2 * p] / scale, w1 = w[2 * p + 1] / scale;
        float best = 1e30f;
        int best_e = 0;
        for (int cand = 0; cand < 16; ++cand) {
            const float d0 = w0 - cb.v[cand][0], d1 = w1 - cb.v[cand][1];
            const float s  = d0 * d0 + d1 * d1;
            if (s < best) { best = s; best_e = cand; }
        }
        assigned[2 * p] = cb.v[best_e][0];
        assigned[2 * p + 1] = cb.v[best_e][1];
        sse_brute += best;
    }
    double sse_direct = 0.0;
    for (int i = 0; i < K; ++i) {
        const int q = static_cast<int>(std::lround(w[i] / scale));
        const int clamped = q < -2 ? -2 : (q > 1 ? 1 : q);
        const float d = w[i] / scale - static_cast<float>(clamped);
        sse_direct += d * d;
    }
    const double ratio = sse_brute / (sse_direct + 1e-12);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "pair-codebook SSE / per-weight SSE = %.4f (expect <=1.0)", ratio);
    report("check4 brute-NN pair twin is no worse than independent rounding", ratio <= 1.0 + 1e-9, buf);
}

struct FitResult { double sse; };

FitResult fit_pairs(const Q2Codebook& cb, const std::vector<float>& w, float scale) {
    FitResult r{0.0};
    for (int p = 0; p < 32; ++p) {
        const float w0 = w[2 * p] / scale, w1 = w[2 * p + 1] / scale;
        float best = 1e30f;
        for (int e = 0; e < Q2CodebookStorage::kCodebookEntries; ++e) {
            const float d0 = w0 - cb.v[e][0], d1 = w1 - cb.v[e][1];
            const float s = d0 * d0 + d1 * d1;
            if (s < best) best = s;
        }
        r.sse += best;
    }
    return r;
}

double sse_independent_law(const std::vector<float>& w, float scale, bool symmetric) {
    double s = 0.0;
    for (float v : w) {
        const float q = v / scale;
        const float r = std::nearbyint(q);
        const float hi = symmetric ? 2.f : 1.f;
        const float cq = r < -2.f ? -2.f : (r > hi ? hi : r);
        const double d = q - cq;
        s += d * d;
    }
    return s;
}
double sse_independent(const std::vector<float>& w, float scale) {
    return sse_independent_law(w, scale, false);
}

Q2Codebook band_codebook(float step, float lo, float hi) {
    Q2Codebook cb{};
    const int n_levels = static_cast<int>((hi - lo) / step) + 1;
    int e = 0;
    for (int a = 0; a < n_levels && e < 16; ++a) {
        for (int b = 0; b < n_levels && e < 16; ++b) {
            if (std::abs(a - b) > 1) continue;
            cb.v[e][0] = lo + a * step;
            cb.v[e][1] = lo + b * step;
            ++e;
        }
    }
    return cb;
}

float group_scale(const std::vector<float>& w) {
    float amax = 0.f;
    for (float v : w) amax = std::fabs(v) > amax ? std::fabs(v) : amax;
    return amax / 2.0f;
}

void check_equal_spacing_subset_cannot_win() {
    std::mt19937 gen(11u);
    std::uniform_real_distribution<float> wd(-2.6f, 2.6f);
    std::vector<float> w(64);
    for (float& v : w) v = wd(gen);
    const float scale = group_scale(w);
    const Q2Codebook cb = band_codebook(1.0f, -3.0f, 3.0f);
    const double ratio = fit_pairs(cb, w, scale).sse / (sse_independent(w, scale) + 1e-12);
    char buf[128];
    std::snprintf(buf, sizeof(buf), "ratio = %.4f (>=1 is the theorem, measured seed 11u)", ratio);
    report("check5a equal-step subset codebook cannot beat independent rounding", ratio >= 1.0, buf);
}

void check_finer_hand_shaped_table_still_loses() {
    const Q2Codebook cb = band_codebook(0.5f, -1.5f, 1.5f);
    std::mt19937 gen(20260912u);
    std::normal_distribution<float> nd(0.0f, 0.55f);
    double sum = 0.0;
    constexpr int kTrials = 200;
    for (int t = 0; t < kTrials; ++t) {
        std::vector<float> w(64);
        for (float& v : w) v = nd(gen);
        const float scale = group_scale(w);
        sum += fit_pairs(cb, w, scale).sse / (sse_independent(w, scale) + 1e-12);
    }
    const double mean = sum / kTrials;
    char buf[128];
    std::snprintf(buf, sizeof(buf), "hand-shaped mean ratio = %.3f (must be >=1; see comment)", mean);
    report("check5b hand-shaped finer table does not win either", mean >= 1.0, buf);
}

void check_fitted_table_loses_on_independent_coordinates() {
    std::mt19937 gen(7u);
    std::normal_distribution<float> nd(0.0f, 0.55f);
    auto draw = [&](int n) {
        std::vector<std::vector<float>> out(static_cast<std::size_t>(n), std::vector<float>(64));
        for (auto& w : out) for (float& v : w) v = nd(gen);
        return out;
    };
    auto cal = draw(4000);
    auto test = draw(2000);

    std::vector<std::pair<float, float>> c(16);
    { int k = 0; for (auto& w : cal) {
          const float sc = group_scale(w);
          for (int p = 0; p < 32 && k < 16; ++p) c[k++] = {w[2 * p] / sc, w[2 * p + 1] / sc};
      } }
    std::vector<double> sx(16), sy(16);
    std::vector<int> cnt(16);
    for (int it = 0; it < 25; ++it) {
        std::fill(sx.begin(), sx.end(), 0.0);
        std::fill(sy.begin(), sy.end(), 0.0);
        std::fill(cnt.begin(), cnt.end(), 0);
        for (auto& w : cal) {
            const float sc = group_scale(w);
            for (int p = 0; p < 32; ++p) {
                const float x = w[2 * p] / sc, y = w[2 * p + 1] / sc;
                float best = 1e30f; int bi = 0;
                for (int e = 0; e < 16; ++e) {
                    const float dx = x - c[e].first, dy = y - c[e].second;
                    const float s = dx * dx + dy * dy;
                    if (s < best) { best = s; bi = e; }
                }
                sx[bi] += x; sy[bi] += y; ++cnt[bi];
            }
        }
        for (int e = 0; e < 16; ++e)
            if (cnt[e]) c[e] = {static_cast<float>(sx[e] / cnt[e]), static_cast<float>(sy[e] / cnt[e])};
    }

    double cb_sse = 0.0, ind_sse = 0.0;
    for (auto& w : test) {
        const float sc = group_scale(w);
        for (int p = 0; p < 32; ++p) {
            const float x = w[2 * p] / sc, y = w[2 * p + 1] / sc;
            float best = 1e30f;
            for (int e = 0; e < 16; ++e) {
                const float dx = x - c[e].first, dy = y - c[e].second;
                const float s = dx * dx + dy * dy;
                if (s < best) best = s;
            }
            cb_sse += best;
        }
        ind_sse += sse_independent(w, sc);
    }
    const double ratio = cb_sse / (ind_sse + 1e-12);
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "fitted on 4000, held-out 2000: %.1f vs %.1f, ratio = %.4f", cb_sse, ind_sse, ratio);
    report("check5c LLOYD-FITTED non-product table beats the shipped baseline",
           ratio < 1.0, buf);
}

void check_negative_result_survives_the_181_fix() {
    std::mt19937 gen(20260912u);
    std::normal_distribution<float> nd(0.0f, 0.55f);
    const Q2Codebook cb = band_codebook(0.5f, -1.5f, 1.5f);
    double sse_asym = 0.0, sse_sym = 0.0, sse_cb = 0.0;
    constexpr int kGroups = 5000;
    for (int t = 0; t < kGroups; ++t) {
        std::vector<float> w(64);
        for (float& v : w) v = nd(gen);
        const float sc = group_scale(w);
        sse_asym += sse_independent(w, sc);
        sse_sym += sse_independent_law(w, sc, true);
        sse_cb += fit_pairs(cb, w, sc).sse;
    }
    const double ratio_shipped = sse_cb / (sse_asym + 1e-12);
    const double ratio_repaired = sse_cb / (sse_sym + 1e-12);
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "repair cuts direct SSE to %.4f of shipped; codebook ratio %.3f -> %.3f (worse)",
                  sse_sym / (sse_asym + 1e-12), ratio_shipped, ratio_repaired);
    report("check5d negative result is robust to the 181 repair (baseline strengthens)",
           ratio_repaired >= ratio_shipped && ratio_repaired >= 1.0, buf);
}

}

int main() {
    std::printf("Q2 codebook-flag decode arm — CPU acceptance harness (PREP)\n");
    check_identity_equivalence();
    check_exhaustive_lookup();
    check_byte_parity();
    check_gemv_math();
    check_brutenn_twin();
    check_equal_spacing_subset_cannot_win();
    check_finer_hand_shaped_table_still_loses();
    check_fitted_table_loses_on_independent_coordinates();
    check_negative_result_survives_the_181_fix();
    std::printf("%s\n", g_failures == 0 ? "ALL HARNESS CHECKS PASSED" : "HARNESS FAILURES PRESENT");
    return g_failures == 0 ? 0 : 1;
}
