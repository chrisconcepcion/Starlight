#include "ops/input_projection_test_common.h"
#include "ops/linear/q2/q2_rowsplit_storage.h"
#include "ops/linear/q2/q2_order_leg_model.h"
#include "ops/linear/q2/q2_mma_catalog.h"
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
using starlight::ops::detail::kQ2MmaC16PairCatalog;
using starlight::ops::detail::kQ2MmaC16PairCatalogSize;

constexpr ReductionCriterion kBandA16Tolerance{ 3.0e-3,
                                               4.0e-3,
                                               3.5e-3};

inline float bf16_rt(float f) { return bf16_to_f32(f32_to_bf16(f)); }

template <bool PairMerge>
double emulate_dot(const qw::PackedWeight& w, std::int32_t row, const float* x, std::int32_t k) {
    const std::int32_t kg = w.weight.padded_shape[1] / 64;
    const std::size_t rb  = static_cast<std::size_t>(row) * kg;
    return PairMerge
        ? starlight::ops::detail::order_model::emulate_dot_b(
              w.payload.data() + rb * 16, w.payload.data() + w.scale_plane_offset + rb * 2,
              x, kg, bf16_rt)
        : starlight::ops::detail::order_model::emulate_dot_a(
              w.payload.data() + rb * 16, w.payload.data() + w.scale_plane_offset + rb * 2,
              x, kg, bf16_rt);
}

int failures = 0;
long long g_diff_nonzero = 0;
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
        std::printf("252-Q2-DENSE %-18s order=%s n=%6d k=%6d T=%3d rows_per_view=%3d samples=%zu "
                    "rel_l2=%.3e (bar 3.0e-3) max_abs=%.3e gross_limit=%.3e -> %s\n",
                    label, ord == 0 ? "A-seq" : ord == 1 ? "B-pairmerge" : "O-store-round", n,
                    k, tokens, rows_per_view, a.size(), st.relative_l2,
                    st.maximum_absolute_error, gross_error_limit(st, kBandA16Tolerance),
                    pass ? "PASS" : "FAIL");
        if (!pass) { ++failures; }
        if (tokens == 4) { worst_t4 = std::max(worst_t4, st.relative_l2); }
        else             { worst_other = std::max(worst_other, st.relative_l2); }
    }
    for (std::size_t i = 0; i < actual_a.size(); ++i) {
        if (actual_a[i] != actual_b[i]) { ++g_diff_nonzero; }
    }
}

}

int main() {
    std::printf("252-Q2-DENSE channel anchor (199-B served q2): 0.5423-0.5465 of bar; order legs add reduction risk ON TOP; verdict population = FIXTURE (215b's named follow-up survives this cell, said not hidden)\n");
    std::printf("252-Q2-DENSE population: battery-maker q2 fixtures (Small/Hashed), shapes READ FROM kQ2MmaC16PairCatalog (ACT-244's band table — the door's own admission, fifth door), token-spans {4,47,51,64} (the 244 boot's witnessed {4,47,51} + precedent-density 64 for continuity); DENSITY RULE rows_per_view=max(7,ceil(448/T)) per a3-e7 f2c23031 §1; criterion = gdn A16 bar CITED UNMOVED; seeds 931.. DISJOINT from 916../921..; registered same-commit per G2.20 (the add_test line beside this file IS the E1 expectation; if E4 fires, that line is withdrawn to an in-file named declaration at the same commit's writing)\n");
    static_assert(kQ2MmaC16PairCatalogSize == 3,
                  "q2 band rows changed; this golden must follow the table (or be re-commissioned)");
    int rows = 0;
    unsigned seed = 931u;
    for (std::size_t i = 0; i < kQ2MmaC16PairCatalogSize; ++i) {
        const int n = kQ2MmaC16PairCatalog[i].n, k = kQ2MmaC16PairCatalog[i].k;
        const auto packed = qw::make_patterned_weight(
            QType::Q2G64_F16S, n, k, seed++,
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
        std::printf("252-Q2-DENSE canary(+5%%): %s (expected: REFUSED)\n",
                    refuses ? "REFUSED" : "MISSED — bar not biting, PASS rows above are VOID");
        if (!refuses) { ++failures; }
    }
    std::printf("252-Q2-DENSE spine: worst T=4 rel_l2 %.3e vs worst non-4 %.3e -> %s\n",
                worst_t4, worst_other,
                worst_t4 + 1e-12 >= worst_other
                    ? "HOLDS (T=4 dominates; store-round term rides the modeled worst span)"
                    : "SPINE-MISSED (modeling finding, named, non-fatal — E2's stated risk)");
    {
        const bool alive = g_diff_nonzero > 0;
        std::printf("252-Q2-DENSE vacuity probe: %lld sampled pairs show A!=B -> %s\n",
                    g_diff_nonzero,
                    alive ? "ORDER-SENSITIVE (legs can disagree on this population)"
                          : "VACUOUS — every order bit-identical here; ORDER PASSes prove nothing");
        if (!alive) { ++failures; }
    }
    std::printf(failures == 0
                    ? "OK 252_Q2_PAIR_C16_GOLDEN_DENSE (%d/%d rows PASS at the battery bar, E1 holds)\n"
                    : "FAIL 252_Q2_PAIR_C16_GOLDEN_DENSE (%d of %d) — E4 STOP CLAUSE CHECKED against the (3072,O,T=4) row before ANY further word\n",
                failures == 0 ? rows : failures, rows);
    return failures == 0 ? 0 : 1;
}
