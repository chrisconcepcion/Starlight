#include "targets/qwen3_6_27b/impl/route_labels.h"

#include <cstdio>
#include <initializer_list>
#include <string_view>

namespace qwen36 = starlight::targets::qwen3_6_27b::detail;
using qwen36::policy_label;
using qwen36::qtype_label;
using starlight::ops::LinearPolicy;
using starlight::QType;

namespace {

int failures = 0;
void check(const char* name, bool cond) {
    std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ++failures;
}

constexpr const char* const kAllQTypes[] = {
    "Q4G64_F16S", "Q5G64_F16S", "Q6G64_F16S", "W8G32_F16S", "BF16", "FP32", "I32",
    "NVFP4", "FP8_E4M3FN_ROW_BF16S", "Q3G64_F16S", "Q2G64_F16S"};

}

int main() {
    const QType qs[] = {QType::Q4G64_F16S, QType::Q5G64_F16S, QType::Q6G64_F16S,
                        QType::W8G32_F16S, QType::BF16_CTRL, QType::FP32_CTRL,
                        QType::I32_CTRL, QType::NVFP4, QType::FP8_E4M3FN_ROW_BF16S,
                        QType::Q3G64_F16S, QType::Q2G64_F16S};
    bool distinct = true;
    for (int i = 0; i < 11; ++i) {
        for (int j = i + 1; j < 11; ++j) {
            if (std::string_view(qtype_label(qs[i])) == qtype_label(qs[j])) distinct = false;
        }
        bool found = false;
        for (const auto* n : kAllQTypes) {
            if (std::string_view(n) == qtype_label(qs[i])) found = true;
        }
        if (!found) distinct = false;
    }
    check("qtype_label DISTINCT over all 11 enumerators (mut: one collapsed case dies)", distinct);

    check("policy_label distinct A16Only/AllowA8/AllowA4",
          std::string_view(policy_label(LinearPolicy::A16Only)) !=
              std::string_view(policy_label(LinearPolicy::AllowA8)) &&
          std::string_view(policy_label(LinearPolicy::AllowA8)) !=
              std::string_view(policy_label(LinearPolicy::AllowA4)) &&
          std::string_view(policy_label(LinearPolicy::A16Only)) !=
              std::string_view(policy_label(LinearPolicy::AllowA4)));

    struct Row { int t; QType qk, v, z; bool want; const char* why; };
    const Row table[] = {
        {4,  QType::Q4G64_F16S, QType::Q5G64_F16S, QType::Q5G64_F16S, false, "Q4/Q5 pair at verify t=4 -> strided tiles exist"},
        {4,  QType::Q3G64_F16S, QType::Q3G64_F16S, QType::Q3G64_F16S, true,  "Q3 pair delegates at EVERY t -> pack (the 202 cells)"},
        {4,  QType::Q2G64_F16S, QType::Q4G64_F16S, QType::Q4G64_F16S, true,  "one Q2 member drags the pair to pack"},
        {4,  QType::Q4G64_F16S, QType::Q2G64_F16S, QType::Q4G64_F16S, true,  "delegating value member -> pack"},
        {4,  QType::Q4G64_F16S, QType::Q4G64_F16S, QType::Q3G64_F16S, true,  "delegating z member -> pack"},
        {8,  QType::Q6G64_F16S, QType::W8G32_F16S, QType::W8G32_F16S, false, "t==8 boundary, non-delegating -> strided"},
        {9,  QType::Q4G64_F16S, QType::Q5G64_F16S, QType::Q5G64_F16S, true,  "t>8 flips non-delegating to pack"},
        {16, QType::Q4G64_F16S, QType::Q5G64_F16S, QType::Q5G64_F16S, true,  "DFlash2 batched verify width"},
        {1,  QType::Q4G64_F16S, QType::Q4G64_F16S, QType::Q4G64_F16S, false, "pure-Q4 T=1 stays strided (regression pin)"},
        {1,  QType::Q3G64_F16S, QType::Q3G64_F16S, QType::Q3G64_F16S, true,  "Q3@t=1 delegates -> pack (act-202 truth, qtype not t)"},
    };
    bool table_ok = true;
    for (const auto& r : table) {
        const bool got = qwen36::gdn_pair_pack_arm(r.t, r.qk, r.v, r.z);
        if (got != r.want) {
            table_ok = false;
            std::printf("    row MISMATCH (%s): got=%d want=%d\n", r.why, got, r.want);
        }
    }
    check("gdn_pair_pack_arm mutation table 10/10 (both directions alive; a constant dies)",
          table_ok);

    const QType allq[] = {QType::Q4G64_F16S, QType::Q5G64_F16S, QType::Q6G64_F16S,
                          QType::W8G32_F16S, QType::BF16_CTRL, QType::FP32_CTRL,
                          QType::I32_CTRL, QType::NVFP4, QType::FP8_E4M3FN_ROW_BF16S,
                          QType::Q3G64_F16S, QType::Q2G64_F16S};
    long equiv_checked = 0, equiv_bad = 0;
    for (const QType a : allq)
        for (const QType b : allq)
            for (const QType c : allq)
                for (int t = 1; t <= 64; ++t) {
                    const bool legacy = t > 8 || qwen36::gdn_pair_delegates_at_small_t(a) ||
                                        qwen36::gdn_pair_delegates_at_small_t(b) ||
                                        qwen36::gdn_pair_delegates_at_small_t(c);
                    if (qwen36::gdn_pair_pack_arm(t, a, b, c) != legacy) ++equiv_bad;
                    ++equiv_checked;
                }
    std::printf("    (equivalence sweep: %ld cells, %ld mismatches)\n", equiv_checked, equiv_bad);
    check("ACT-261 table == old bool over 11^3 x t[1,64] cross-product (zero served moves)",
          equiv_checked == 11 * 11 * 11 * 64 && equiv_bad == 0);

    const int widths[] = {1, 2, 3, 4, 6, 8, 9, 16, 63, 64, 127, 128, 129, 4096};
    bool covered = true, basis_nonempty = true;
    for (const QType q : allq)
        for (const int t : widths) {
            const auto row = qwen36::gdn_pair_route_row(t, q);
            if (row.kind == qwen36::GdnRowBasis::kUncovered) covered = false;
        }
    for (const auto& r : qwen36::kGdnPairRouteTable)
        if (r.basis == nullptr || r.basis[0] == '\0') basis_nonempty = false;
    check("ACT-261 table covers all 11 tiers x 14 widths with no UNCOVERED cell", covered);
    check("ACT-261 every row carries a non-empty bank basis string", basis_nonempty);
    static_assert(qwen36::gdn_pair_route_row(7, QType::Q4G64_F16S).kind !=
                      qwen36::GdnRowBasis::kUncovered,
                  "ACT-261: Q4 small-t row drifted (win3 served basis lost)");

    const int q3_band_widths[] = {4, 6, 12, 13, 47, 51, 65, 127};
    bool band_ok = true;
    for (const int t : q3_band_widths) {
        const auto r = qwen36::gdn_pair_route(t, QType::Q3G64_F16S, QType::Q3G64_F16S,
                                              QType::Q3G64_F16S);
        if (r != qwen36::GdnPairRoute::kPackPairBand) {
            band_ok = false;
            std::printf("    q3 band-preference MISMATCH at T=%d\n", t);
        }
    }
    check("ACT-261 q3 pair prefers band at every served width {4,6,12,13,47,51,65,127}",
          band_ok);
    check("ACT-261 q3 knee: interim below catalog MinT, band from MinT, pack at/above 128",
          qwen36::gdn_pair_route(starlight::ops::detail::kQ3MmaC16PairMinT - 1, QType::Q3G64_F16S,
                                 QType::Q3G64_F16S, QType::Q3G64_F16S) ==
              qwen36::GdnPairRoute::kPackInterim &&
          qwen36::gdn_pair_route(starlight::ops::detail::kQ3MmaC16PairMinT, QType::Q3G64_F16S,
                                 QType::Q3G64_F16S, QType::Q3G64_F16S) ==
              qwen36::GdnPairRoute::kPackPairBand &&
          qwen36::gdn_pair_route(starlight::ops::detail::kQ3MmaC16PairMaxT, QType::Q3G64_F16S,
                                 QType::Q3G64_F16S, QType::Q3G64_F16S) ==
              qwen36::GdnPairRoute::kPackInterim);

    check("ACT-261 Q4 era pins: strided@6 (win3), pack-interim@12 (win3), NO band claim",
          qwen36::gdn_pair_route(6, QType::Q4G64_F16S, QType::Q4G64_F16S, QType::Q4G64_F16S)
              == qwen36::GdnPairRoute::kStridedSimt &&
          qwen36::gdn_pair_route(12, QType::Q4G64_F16S, QType::Q4G64_F16S, QType::Q4G64_F16S)
              == qwen36::GdnPairRoute::kPackInterim);
    check("ACT-261 Q2 draft law: pack by structure, band NOT claimed (no served q2 row)",
          qwen36::gdn_pair_route(6, QType::Q2G64_F16S, QType::Q2G64_F16S, QType::Q2G64_F16S)
              == qwen36::GdnPairRoute::kPackInterim &&
          qwen36::gdn_pair_route(1, QType::Q2G64_F16S, QType::Q2G64_F16S, QType::Q2G64_F16S)
              == qwen36::GdnPairRoute::kPackInterim);

    check("ACT-261 drag: mixed pair packs at interim rank, all-Q3 keeps band",
          qwen36::gdn_pair_route(6, QType::Q3G64_F16S, QType::Q4G64_F16S, QType::Q4G64_F16S)
              == qwen36::GdnPairRoute::kPackInterim &&
          qwen36::gdn_pair_pack_arm(6, QType::Q3G64_F16S, QType::Q4G64_F16S,
                                    QType::Q4G64_F16S) &&
          qwen36::gdn_pair_route(6, QType::Q3G64_F16S, QType::Q3G64_F16S, QType::Q3G64_F16S)
              == qwen36::GdnPairRoute::kPackPairBand);

    check("gdn_pair_delegates_at_small_t true ONLY for Q2/Q3",
          qwen36::gdn_pair_delegates_at_small_t(QType::Q2G64_F16S) &&
          qwen36::gdn_pair_delegates_at_small_t(QType::Q3G64_F16S) &&
          !qwen36::gdn_pair_delegates_at_small_t(QType::Q4G64_F16S) &&
          !qwen36::gdn_pair_delegates_at_small_t(QType::Q5G64_F16S) &&
          !qwen36::gdn_pair_delegates_at_small_t(QType::Q6G64_F16S) &&
          !qwen36::gdn_pair_delegates_at_small_t(QType::W8G32_F16S) &&
          !qwen36::gdn_pair_delegates_at_small_t(QType::NVFP4));

    struct AttnRow { int T; bool want; const char* why; };
    const AttnRow attn_table[] = {
        {1,  false, "T==1 strided slices (regression pin: the door's T==1 arm)"},
        {2,  true,  "T=2 packs -- a t>8 copy would print strided beside a pack dispatch"},
        {4,  true,  "T=4 verify-class width packs (the row a gdn-grammar paste dies on)"},
        {8,  true,  "T=8: the gdn boundary has NO meaning at this door"},
        {9,  true,  "T=9 pack (upper-shape sanity)"},
        {16, true,  "DFlash2 batched verify width packs here too"},
    };
    bool attn_ok = true;
    for (const auto& r : attn_table) {
        const bool got = qwen36::attn_pair_pack_arm(r.T);
        if (got != r.want) {
            attn_ok = false;
            std::printf("    attn row MISMATCH (T=%d, %s): got=%d want=%d\n", r.T, r.why, got,
                        r.want);
        }
    }
    check("attn_pair_pack_arm mutation table 6/6 (T-only both directions; constant or "
          "gdn-copy dies)",
          attn_ok);

    std::printf("ACT-212 LABEL BATTERY: %s (%d failures)\n",
                failures == 0 ? "PASS" : "FAIL — a banner in the fleet may be dead or lying",
                failures);
    return failures == 0 ? 0 : 1;
}
