#include "ops/input_projection_test_common.h"
#include "ops/linear/q2/q2_rowsplit_storage.h"
#include "ops/linear/q2/q2_order_leg_model.h"
#include "ops/op_check.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <tuple>
#include <vector>

namespace {

using namespace starlight;
using namespace starlight::test;
using namespace starlight::test::input_projection;
namespace qw = starlight::test::quantized_weight;

constexpr ReductionCriterion kMirrorA16Tolerance{ 3.0e-3,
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

void golden_row(const qw::PackedWeight& w, const std::vector<float>& act, std::int32_t n,
                std::int32_t k, std::int32_t tokens, const char* label) {
    const std::vector<std::int32_t> rows = sampled_rows(n, 7);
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
                                           kMirrorA16Tolerance);
        std::printf("215-GOLDEN %-18s order=%s n=%6d k=5120 samples=%zu rel_l2=%.3e "
                    "(bar 3.0e-3) max_abs=%.3e gross_limit=%.3e -> %s\n",
                    label, ord == 0 ? "A-seq" : ord == 1 ? "B-pairmerge" : "O-store-round", n, a.size(), st.relative_l2,
                    st.maximum_absolute_error, gross_error_limit(st, kMirrorA16Tolerance),
                    pass ? "PASS" : "FAIL");
        if (!pass) { ++failures; }
    }
    for (std::size_t i = 0; i < actual_a.size(); ++i) {
        if (actual_a[i] != actual_b[i]) { ++g_diff_nonzero; }
    }
}

}

int main() {
    std::printf("215-GOLDEN channel anchor (199-B served q2): 0.5423-0.5465 of bar; orders add reduction risk on TOP; verdict population = FIXTURE (named below);\n");
    std::printf("215-GOLDEN population: q2 fixtures via the SAME patterned maker the shipping "
                "battery grammar uses (make_patterned_weight(Q2G64_F16S, Small/Hashed) body — "
                "199-C's self-declared correction transcribed: patterned codes, not a requantizer; "
                "gate-1's atom law is exhaustive over the q2 code space, so decode-product "
                "coverage is not fixture-limited), tokens=64, "
                "sampled_rows(7) battery grammar; criterion = gdn A16 battery bar "
                "{3.0e-3,4.0e-3,3.5e-3} CITED from test_gdn_input_proj.cpp:20, not moved; "
                "host-form: zero device, MTP N/A\n");
    int rows = 0;
    for (const auto& [n, seed, label] : std::vector<std::tuple<int, unsigned, const char*>>{
             {4096, 916u, "query_key-full"}, {12288, 917u, "value_z-full"},
             {2048, 918u, "query_key-TP-half"}, {6144, 919u, "value_z-TP-half"},
             {3072, 920u, "vz-verify-rowview"}}) {
        const auto packed = qw::make_patterned_weight(
            QType::Q2G64_F16S, n, 5120, seed,
            {qw::RowSplitScalePattern::Small, qw::RowSplitCodePattern::Hashed});
        const auto act    = make_bf16_activation(5120, 64, 401u + static_cast<unsigned>(n));
        golden_row(packed, act, n, 5120, 64, label);
        rows += 3;
    }
    {
        std::vector<double> ref{1.0, 2.0, 3.0, 4.0, 5.0};
        std::vector<double> pert{1.05, 2.1, 3.15, 4.2, 5.25};
        const ReductionStats st =
            compute_reduction_stats(pert.data(), ref.data(), static_cast<std::int64_t>(ref.size()));
        const bool refuses = !reduction_passes(st, static_cast<std::int64_t>(ref.size()),
                                               kMirrorA16Tolerance);
        std::printf("215-GOLDEN canary: +5%% population %s (expected: REFUSED)\n",
                    refuses ? "REFUSED" : "MISSED — bar not biting, PASS rows above are VOID");
        if (!refuses) { ++failures; }
    }
    {
        const bool alive = g_diff_nonzero > 0;
        std::printf("215-GOLDEN vacuity probe: %lld sampled pairs show A!=B (orders can "
                    "DISAGREE on this population) -> %s\n", g_diff_nonzero,
                    alive ? "ORDER-SENSITIVE (legs can disagree with each other)"
                          : "VACUOUS — every order bit-identical here; ORDER PASSes prove nothing");
        if (!alive) { ++failures; }
    }
    std::printf(failures == 0 ? "OK 215_Q2_MIRROR_GOLDEN (%d/%d rows PASS at the battery bar)\n"
                              : "FAIL 215_Q2_MIRROR_GOLDEN (%d of %d)\n",
                failures == 0 ? rows : failures, rows);
    return failures == 0 ? 0 : 1;
}
