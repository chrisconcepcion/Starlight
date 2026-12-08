#include "ops/input_projection_test_common.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"
#include "ops/linear/q3/q3_mma_catalog.h"
#include "ops/op_check.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <tuple>
#include <vector>

namespace {

using namespace starlight;
using namespace starlight::test;
using namespace starlight::test::input_projection;
namespace qw = starlight::test::quantized_weight;
using starlight::ops::detail::kQ3MmaC16PairCatalog;
using starlight::ops::detail::kQ3MmaC16PairCatalogSize;

constexpr ReductionCriterion kBandA16Tolerance{ 3.0e-3,
                                               4.0e-3,
                                               3.5e-3};

inline float bf16_rt(float f) { return bf16_to_f32(f32_to_bf16(f)); }

template <bool PairMerge>
double emulate_dot(const qw::PackedWeight& w, std::int32_t row, const float* x, std::int32_t k) {
    const std::int32_t kg = w.weight.padded_shape[1] / 64;
    const std::uint8_t* codep = w.payload.data();
    float acc = 0.0f;
    for (std::int32_t g = 0; g < kg; ++g) {
        const std::size_t gi = static_cast<std::size_t>(row) * kg + g;
        const std::uint8_t* cg = codep + gi * 24;
        const std::uint16_t sh = qw::detail::load_u16_le(w.payload, w.scale_plane_offset + gi * 2);
        const float scale      = qw::detail::f16_to_f32(sh);
        if constexpr (!PairMerge) {
            for (std::int32_t i = 0; i < 64; ++i) {
                const float wq = bf16_rt(starlight::ops::detail::q3_decode_one(cg, i, scale));
                acc += wq * x[g * 64 + i];
            }
        } else {
            for (std::int32_t s = 0; s < 4; ++s) {
                float t[8];
                for (std::int32_t j = 0; j < 8; ++j) {
                    const int e0 = s * 16 + j, e1 = s * 16 + j + 8;
                    const float w0 = bf16_rt(starlight::ops::detail::q3_decode_one(cg, e0, scale));
                    const float w1 = bf16_rt(starlight::ops::detail::q3_decode_one(cg, e1, scale));
                    t[j] = w0 * x[g * 64 + e0] + w1 * x[g * 64 + e1];
                }
                for (std::int32_t j = 0; j < 8; ++j) { acc += t[j]; }
            }
        }
    }
    (void)k;
    return static_cast<double>(acc);
}

int failures = 0;
double worst_t4 = 0.0, worst_other = 0.0;

void golden_row(const qw::PackedWeight& w, const std::vector<float>& act, std::int32_t n,
                std::int32_t k, std::int32_t tokens, const char* label) {
    const std::int32_t rows_per_view = std::min<std::int32_t>(
        n, std::max<std::int32_t>(7, (448 + tokens - 1) / tokens));
    const std::vector<std::int32_t> rows = sampled_rows(n, rows_per_view);
    std::vector<double> expected, actual_a, actual_b, actual_o;
    for (std::int32_t r : rows) {
        for (std::int32_t t = 0; t < tokens; ++t) {
            const float* x = act.data() + static_cast<std::size_t>(t) * k;
            expected.push_back(qw::dot_fp64(w, r, x, k));
            const double a = emulate_dot<false>(w, r, x, k);
            actual_a.push_back(a);
            actual_b.push_back(emulate_dot<true>(w, r, x, k));
            actual_o.push_back(static_cast<double>(bf16_rt(static_cast<float>(a))));
        }
    }
    for (int ord = 0; ord < 3; ++ord) {
        const std::vector<double>& a = ord == 0 ? actual_a : ord == 1 ? actual_b : actual_o;
        const ReductionStats st =
            compute_reduction_stats(a.data(), expected.data(), static_cast<std::int64_t>(a.size()));
        const bool pass = reduction_passes(st, static_cast<std::int64_t>(a.size()),
                                           kBandA16Tolerance);
        std::printf("233R1-DENSE %-18s order=%s n=%6d k=%6d T=%3d rows_per_view=%3d samples=%zu "
                    "rel_l2=%.3e (bar 3.0e-3) max_abs=%.3e gross_limit=%.3e -> %s\n",
                    label, ord == 0 ? "A-seq" : ord == 1 ? "B-pairmerge" : "O-store-round", n,
                    k, tokens, rows_per_view, a.size(), st.relative_l2,
                    st.maximum_absolute_error, gross_error_limit(st, kBandA16Tolerance),
                    pass ? "PASS" : "FAIL");
        if (!pass) { ++failures; }
        if (tokens == 4) { worst_t4 = std::max(worst_t4, st.relative_l2); }
        else             { worst_other = std::max(worst_other, st.relative_l2); }
    }
}

}

int main() {
    std::printf("233R1-DENSE population: battery-maker q3 "
                "fixtures (Small/Hashed), shapes READ FROM kQ3MmaC16PairCatalog, token-spans "
                "{4,47,51,64}; DENSITY RULE rows_per_view=ceil(448/T) per a3-e7's pre-stated "
                "general formula (T=64 reproduces the committed 7-row/448-sample grammar exactly); "
                "criterion = gdn A16 bar {3.0e-3,4.0e-3,3.5e-3} CITED, UNMOVED; seeds 921.. "
                "UNCHANGED deterministic; no row dropped; registered per a3-e7 ruling §4 "
                "after the dense full-grid 36/36 PASS at seeds 921..\n");
    static_assert(kQ3MmaC16PairCatalogSize == 3,
                  "band rows changed; this golden must follow the table (or be re-commissioned)");
    int rows = 0;
    unsigned seed = 921u;
    for (std::size_t i = 0; i < kQ3MmaC16PairCatalogSize; ++i) {
        const int n = kQ3MmaC16PairCatalog[i].n, k = kQ3MmaC16PairCatalog[i].k;
        const auto packed = qw::make_patterned_weight(
            QType::Q3G64_F16S, n, k, seed++,
            {qw::RowSplitScalePattern::Small, qw::RowSplitCodePattern::Hashed});
        for (const int tokens : {4, 47, 51, 64}) {
            const auto act = make_bf16_activation(k, tokens, 401u + static_cast<unsigned>(n));
            golden_row(packed, act, n, k, tokens,
                       n == 2048 ? "pair-qk-TP2"
                                 : n == 3072 ? "pair-vz-rowview" : "pair-value_z-TP2");
            rows += 3;
        }
    }
    {
        std::vector<double> ref{1.0, 2.0, 3.0, 4.0, 5.0};
        std::vector<double> pert{1.05, 2.1, 3.15, 4.2, 5.25};
        const ReductionStats st =
            compute_reduction_stats(pert.data(), ref.data(), static_cast<std::int64_t>(ref.size()));
        const bool refuses = !reduction_passes(st, static_cast<std::int64_t>(ref.size()),
                                               kBandA16Tolerance);
        std::printf("233R1-DENSE canary(+5%%): %s (expected: REFUSED)\n",
                    refuses ? "REFUSED" : "MISSED — bar not biting, PASS rows above are VOID");
        if (!refuses) { ++failures; }
    }
    std::printf("233R1-DENSE spine-leg RETIRED (witness-only): worst T=4 rel_l2 %.3e vs worst non-4 "
                "%.3e, ratio %.3f — span-equalization witness; domination claim dead at density "
                "since f2c23031 (thin twin keeps its live reading)\n",
                worst_t4, worst_other, worst_t4 > 0.0 ? worst_other / worst_t4 : 0.0);
    std::printf(failures == 0 ? "OK 233_PAIR_C16_GOLDEN_DENSE (%d/%d rows PASS at the battery bar)\n"
                              : "FAIL 233_PAIR_C16_GOLDEN_DENSE (%d of %d)\n",
                failures == 0 ? rows : failures, rows);
    return failures == 0 ? 0 : 1;
}
