#include "ops/input_projection_test_common.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"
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
    const std::uint8_t* codep = w.payload.data();
    float acc = 0.0f;
    for (std::int32_t g = 0; g < kg; ++g) {
        const std::size_t gi = static_cast<std::size_t>(row) * kg + g;
        const std::uint8_t* cg = codep + gi * 24;
        const std::uint16_t sh =
            qw::detail::load_u16_le(w.payload, w.scale_plane_offset + gi * 2);
        const float scale = qw::detail::f16_to_f32(sh);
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
        std::printf("199C-GOLDEN %-18s order=%s n=%6d k=5120 samples=%zu rel_l2=%.3e "
                    "(bar 3.0e-3) max_abs=%.3e gross_limit=%.3e -> %s\n",
                    label, ord == 0 ? "A-seq" : ord == 1 ? "B-pairmerge" : "O-store-round", n, a.size(), st.relative_l2,
                    st.maximum_absolute_error, gross_error_limit(st, kMirrorA16Tolerance),
                    pass ? "PASS" : "FAIL");
        if (!pass) { ++failures; }
    }
}

}

int main() {
    std::printf("199C-GOLDEN population: q3 fixtures via the SAME maker the shipping linear q3 "
                "battery uses (make_q3g64_f16s_weight body, Small/Hashed), tokens=64, "
                "sampled_rows(7) battery grammar; criterion = gdn A16 battery bar "
                "{3.0e-3,4.0e-3,3.5e-3} CITED from test_gdn_input_proj.cpp:20, not moved; "
                "host-form: zero device, MTP N/A\n");
    int rows = 0;
    for (const auto& [n, seed, label] : std::vector<std::tuple<int, unsigned, const char*>>{
             {4096, 911u, "query_key-full"}, {12288, 912u, "value_z-full"},
             {2048, 913u, "query_key-TP-half"}, {6144, 914u, "value_z-TP-half"},
             {3072, 915u, "vz-verify-rowview"}}) {
        const auto packed = qw::make_patterned_weight(
            QType::Q3G64_F16S, n, 5120, seed,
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
        std::printf("199C-GOLDEN canary: +5%% population %s (expected: REFUSED)\n",
                    refuses ? "REFUSED" : "MISSED — bar not biting, PASS rows above are VOID");
        if (!refuses) { ++failures; }
    }
    std::printf(failures == 0 ? "OK 199C_MIRROR_GOLDEN (%d/%d rows PASS at the battery bar)\n"
                              : "FAIL 199C_MIRROR_GOLDEN (%d of %d)\n",
                failures == 0 ? rows : failures, rows);
    return failures == 0 ? 0 : 1;
}
