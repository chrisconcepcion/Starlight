#pragma once
#include "core/tensor.h"
#include "starlight/ops/linear.h"
#include "ops/linear/q3/q3_mma_catalog.h"
#include <cstddef>
#include <cstdint>

namespace starlight::targets::qwen3_6_27b::detail {

constexpr const char* qtype_label(QType q) noexcept {
    switch (q) {
        case QType::Q4G64_F16S:           return "Q4G64_F16S";
        case QType::Q5G64_F16S:           return "Q5G64_F16S";
        case QType::Q6G64_F16S:           return "Q6G64_F16S";
        case QType::W8G32_F16S:           return "W8G32_F16S";
        case QType::BF16_CTRL:            return "BF16";
        case QType::FP32_CTRL:            return "FP32";
        case QType::I32_CTRL:             return "I32";
        case QType::NVFP4:                return "NVFP4";
        case QType::FP8_E4M3FN_ROW_BF16S: return "FP8_E4M3FN_ROW_BF16S";
        case QType::Q3G64_F16S:           return "Q3G64_F16S";
        case QType::Q2G64_F16S:           return "Q2G64_F16S";
        case QType::Q1G64_F16S:           return "Q1G64_F16S";
    }
    return "OTHER";
}

constexpr const char* policy_label(ops::LinearPolicy p) noexcept {
    switch (p) {
        case ops::LinearPolicy::A16Only: return "A16Only";
        case ops::LinearPolicy::AllowA8: return "AllowA8";
        case ops::LinearPolicy::AllowA4: return "AllowA4";
    }
    return "OTHER";
}

constexpr bool gdn_pair_delegates_at_small_t(QType qt) noexcept {
    return qt == QType::Q2G64_F16S || qt == QType::Q3G64_F16S;
}

enum class GdnPairRoute : std::uint8_t { kStridedSimt, kPackInterim, kPackPairBand };

enum class GdnRowBasis : std::uint8_t { kServedPrint, kBenchCurve, kStructural, kInherited, kUncovered };

struct GdnPairRouteRow {
    QType tier;
    int t_min;
    int t_max;
    GdnPairRoute route;
    GdnRowBasis kind;
    const char* basis;
};

constexpr GdnPairRouteRow kGdnPairRouteTable[] = {
    {QType::Q3G64_F16S, 1, ops::detail::kQ3MmaC16PairMinT - 1, GdnPairRoute::kPackInterim,
     GdnRowBasis::kBenchCurve,
     "act-202 structural delegation; 227 pair-leg curves: served interim BEATS C16 twin at "
     "M=1..2 (2048: 41.0/62.6 vs 83.0/83.1; 3072: 51.2/66.6 vs 90.5/90.6; 6144: 94.5 vs 104.9 "
     "at M=1) — interim stands BELOW the knee, band preference starts AT it"},
    {QType::Q3G64_F16S, ops::detail::kQ3MmaC16PairMinT, ops::detail::kQ3MmaC16PairMaxT - 1,
     GdnPairRoute::kPackPairBand, GdnRowBasis::kServedPrint,
     "227: interim loses to C16 from T=4 at 2048/3072, T=2 at 6144 (T=4: qk 99.5->82.8, v+z "
     "105.7->90.6, fused 203.9->104.9 us; flat-to-knee C16 vs linear-in-M interim); 233 door "
     "prints ACCEPT at T=4/47/51 on the Q3-tier artifact; win4 SERVED pair route at batch "
     "T=6/13/51/65: C round 108.7 ms vs D 143.9 ms same-boot (-24.5%), decode 25.8 vs 17.9 "
     "tok/s (ratio 1.441, prefill-separated to decode-only x1.196-1.441 at the A1 twin desk); "
     "band domain read from this row's own catalog constants — agreement by construction"},
    {QType::Q3G64_F16S, ops::detail::kQ3MmaC128VerifyMinT, 2147483647,
     GdnPairRoute::kPackInterim, GdnRowBasis::kStructural,
     "above the pair band's MaxT the C128 verify arm owns [128,inf) (q3_mma_catalog "
     "kQ3MmaC128VerifyMinT, disjointness static_asserted there); route_labels only claims "
     "pack-vs-strided at/over the band edge — which linear arm serves is the catalog's home"},
    {QType::Q2G64_F16S, 1, 2147483647, GdnPairRoute::kPackInterim, GdnRowBasis::kStructural,
     "act-202 structural delegation (no in-switch Q2 arm); 244 q2 pair band is DRAFT"
     "(q2_mma_c16pair_default_on()=false, no served row at T in [4,128) anywhere on disk) —"
     "pack true by construction, band NOT claimed until a Q2-tier print exists"},
    {QType::Q4G64_F16S, 1, 8, GdnPairRoute::kStridedSimt, GdnRowBasis::kServedPrint,
     "win3: gdn_input_proj ACCEPT route=tp_verify_split arm=strided fmt=Q4G64_F16S t=6, "
     "kern rows q4_rowsplit_gemm_simt 30.8% + q5 42.4% of GPU time — strided is what "
     "SERVES today and no admitted Q4 pair alternative exists to prefer (SEAM 3 of the "
     "ACT-258 map: q4_dispatch k=5120 has no n=3072 case; the dp4a family will own this row)"},
    {QType::Q4G64_F16S, 9, 2147483647, GdnPairRoute::kPackInterim, GdnRowBasis::kServedPrint,
     "win3: arm=pack fmt=Q4G64_F16S t=12 same boot — pack above the SIMT tile domain is "
     "device-verified ((d.3) commit-2a finding)"},
    {QType::Q5G64_F16S, 1, 8, GdnPairRoute::kStridedSimt, GdnRowBasis::kServedPrint,
     "win3 same boot: q5_rowsplit_gemm_simt_kernel = 42.4% of GPU time serving the pair's "
     "strided route at t=6 (Q4-era artifact carrying Q5 members — same-tier kern rows)"},
    {QType::Q5G64_F16S, 9, 2147483647, GdnPairRoute::kPackInterim, GdnRowBasis::kInherited,
     "INHERITED from win3's t=12 pair-level pack print (pair members travel together); no "
     "Q5-alone served print exists at this door"},
    {QType::Q6G64_F16S, 1, 8, GdnPairRoute::kStridedSimt, GdnRowBasis::kInherited,
     "act-202 comment: Q6 has a legitimate in-switch t<=8 SIMT arm; no Q6 pair served print "
     "exists at this door"},
    {QType::Q6G64_F16S, 9, 2147483647, GdnPairRoute::kPackInterim, GdnRowBasis::kInherited,
     "t-law (contiguous-out requirement above the SIMT tile domain), Q4-era proof; "
     "UNMEASURED at Q6 tier at this door"},
    {QType::W8G32_F16S, 1, 8, GdnPairRoute::kStridedSimt, GdnRowBasis::kInherited,
     "act-202 comment: W8 has a legitimate in-switch t<=8 SIMT arm (win3 kern rows show "
     "w8_rowsplit_gemm_simt serving the artifact, but the gdn PAIR door never printed W8)"},
    {QType::W8G32_F16S, 9, 2147483647, GdnPairRoute::kPackInterim, GdnRowBasis::kInherited,
     "t-law, Q4-era proof; UNMEASURED at W8 tier at this door"},
    {QType::BF16_CTRL, 1, 8, GdnPairRoute::kStridedSimt, GdnRowBasis::kInherited,
     "no served/print evidence at this door for BF16 pairs; inherits the old bool's answer"},
    {QType::BF16_CTRL, 9, 2147483647, GdnPairRoute::kPackInterim, GdnRowBasis::kInherited,
     "t-law; UNMEASURED at this tier at this door"},
    {QType::FP32_CTRL, 1, 8, GdnPairRoute::kStridedSimt, GdnRowBasis::kInherited,
     "no served/print evidence; inherits the old bool's answer"},
    {QType::FP32_CTRL, 9, 2147483647, GdnPairRoute::kPackInterim, GdnRowBasis::kInherited,
     "t-law; UNMEASURED at this tier at this door"},
    {QType::I32_CTRL, 1, 8, GdnPairRoute::kStridedSimt, GdnRowBasis::kInherited,
     "no served/print evidence; inherits the old bool's answer"},
    {QType::I32_CTRL, 9, 2147483647, GdnPairRoute::kPackInterim, GdnRowBasis::kInherited,
     "t-law; UNMEASURED at this tier at this door"},
    {QType::NVFP4, 1, 8, GdnPairRoute::kStridedSimt, GdnRowBasis::kInherited,
     "no served/print evidence at this door (nvfp4 linear refuses these shapes elsewhere); "
     "inherits the old bool's answer"},
    {QType::NVFP4, 9, 2147483647, GdnPairRoute::kPackInterim, GdnRowBasis::kInherited,
     "t-law; UNMEASURED at this tier at this door"},
    {QType::FP8_E4M3FN_ROW_BF16S, 1, 8, GdnPairRoute::kStridedSimt, GdnRowBasis::kInherited,
     "no served/print evidence; inherits the old bool's answer"},
    {QType::FP8_E4M3FN_ROW_BF16S, 9, 2147483647, GdnPairRoute::kPackInterim,
     GdnRowBasis::kInherited, "t-law; UNMEASURED at this tier at this door"},
};

constexpr std::size_t kGdnPairRouteTableSize =
    sizeof(kGdnPairRouteTable) / sizeof(kGdnPairRouteTable[0]);

constexpr GdnPairRouteRow gdn_pair_route_row(int t, QType qt) noexcept {
    for (const auto& r : kGdnPairRouteTable) {
        if (r.tier == qt && t >= r.t_min && t <= r.t_max) return r;
    }
    return {qt, t, t, GdnPairRoute::kPackInterim, GdnRowBasis::kUncovered, "UNCOVERED CELL"};
}

constexpr GdnPairRoute gdn_pair_route(int t, QType qk, QType value, QType z) noexcept {
    const auto a = gdn_pair_route_row(t, qk);
    const auto b = gdn_pair_route_row(t, value);
    const auto c = gdn_pair_route_row(t, z);
    const bool any_strided_ok = a.route == GdnPairRoute::kStridedSimt &&
                                b.route == GdnPairRoute::kStridedSimt &&
                                c.route == GdnPairRoute::kStridedSimt;
    if (any_strided_ok) return GdnPairRoute::kStridedSimt;
    const bool all_band = a.route == GdnPairRoute::kPackPairBand &&
                          b.route == GdnPairRoute::kPackPairBand &&
                          c.route == GdnPairRoute::kPackPairBand;
    return all_band ? GdnPairRoute::kPackPairBand : GdnPairRoute::kPackInterim;
}

constexpr bool gdn_pair_pack_arm(int t, QType qk, QType value, QType z) noexcept {
    return gdn_pair_route(t, qk, value, z) != GdnPairRoute::kStridedSimt;
}

constexpr bool attn_pair_pack_arm(int T) noexcept {
    return T != 1;
}

}
