#include "ops/linear_add/q2/q2_linear_add_plan.h"

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string_view>

namespace {

using namespace starlight::ops::detail;

int check(bool cond, const char* what) {
    if (!cond) {
        std::cerr << "FAIL: " << what << '\n';
        return 1;
    }
    return 0;
}

int throws_admission(const Q2LinearAddProblem& problem, const char* what) {
    try {
        (void)q2_linear_add_resolve_plan(problem);
    } catch (const std::invalid_argument&) {
        std::cout << "OK(refused): " << what << '\n';
        return 0;
    }
    std::cerr << "FAIL(no refusal): " << what << '\n';
    return 1;
}

int admits(const Q2LinearAddProblem& problem, Q2LinearAddScheduleId expected, const char* what) {
    try {
        const Q2LinearAddPlan plan = q2_linear_add_resolve_plan(problem);
        return check(plan.schedule == expected, what);
    } catch (const std::exception& error) {
        std::cerr << "FAIL(threw " << error.what() << "): " << what << '\n';
        return 1;
    }
}

int route_is(std::int32_t n, std::int32_t k, std::int32_t padded_k, std::int32_t cols,
             Q2PrefillRoute expected, const char* what) {
    return check(q2_prefill_route(n, k, padded_k, cols) == expected, what);
}

}

int main() {
    int failures = 0;

    constexpr Q2LinearAddProblem kGdnOutT1{5120, 6144, 6144, 1};
    constexpr Q2LinearAddProblem kGdnOutT2{5120, 6144, 6144, 2};
    constexpr Q2LinearAddProblem kDownT16{5120, 17408, 17408, 16};
    constexpr Q2LinearAddProblem kTpHalfT2{5120, 3072, 3072, 2};
    constexpr Q2LinearAddProblem kTpHalfT1{5120, 3072, 3072, 1};
    constexpr Q2LinearAddProblem kPadMismatchT2{5120, 6144, 6208, 2};

    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "0", 1);
    failures += admits(kGdnOutT1, Q2LinearAddScheduleId::GemvResidual,
                       "OFF: T=1 gdn/out shape still routes GEMV (sealed route unmoved)");
    failures += throws_admission(kGdnOutT2, "OFF: T=2 must refuse (cols==1 STRICT preserved)");
    failures += throws_admission(kDownT16, "OFF: T=16 must refuse");
    failures += throws_admission(kTpHalfT1, "OFF: TP-half never admitted by linear_add plan");
    failures += throws_admission(kTpHalfT2, "OFF: TP-half T=2 refused");
    failures += throws_admission(kPadMismatchT2, "OFF: pad-mismatch refused");

    unsetenv("STARLIGHT_Q2_MMA_PREFILL");
    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "1", 1);
    failures += admits(kGdnOutT1, Q2LinearAddScheduleId::GemvResidual,
                       "ON: T=1 STILL routes the GEMV — the switch opens widths, not decode");
    failures += admits(kGdnOutT2, Q2LinearAddScheduleId::GemmResidual,
                       "ON: T=2 gdn/out routes the prefill schedule");
    failures += admits(kDownT16, Q2LinearAddScheduleId::GemmResidual, "ON: T=16 down routes prefill");
    failures += throws_admission(kTpHalfT2, "ON: near-miss TP-half shape MUST still refuse");
    failures += throws_admission(kPadMismatchT2, "ON: pad-mismatch MUST still refuse");

    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "0", 1);
    setenv("STARLIGHT_Q2_MMA_PREFILL", "1", 1);
    failures += admits(kGdnOutT1, Q2LinearAddScheduleId::GemvResidual,
                       "MMA: T=1 still GEMV — the MMA switch also opens widths only");
    failures += admits(kGdnOutT2, Q2LinearAddScheduleId::MmaResidual,
                       "MMA-only: T=2 routes the twin");
    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "1", 1);
    failures += admits(kGdnOutT2, Q2LinearAddScheduleId::MmaResidual,
                       "BOTH ON: precedence resolved to MMA as pre-registered at the door");
    setenv("STARLIGHT_Q2_MMA_PREFILL", "0", 1);
    failures += admits(kGdnOutT2, Q2LinearAddScheduleId::GemmResidual,
                       "SIMT-only restored: GemmResidual still reachable, precedence is not a ratchet");
    failures += throws_admission(kTpHalfT2, "MMA: near-miss shape refuses through the twin too");

    failures += check(std::string_view(q2_linear_add_schedule_name(
                          Q2LinearAddScheduleId::GemvResidual)) == "linear_add.q2.gemv.residual",
                      "gemv schedule name verbatim");
    failures += check(std::string_view(q2_linear_add_schedule_name(
                          Q2LinearAddScheduleId::GemmResidual))
                          .find("correctness_class") != std::string_view::npos,
                      "prefill schedule name carries correctness_class");
    failures += check(std::string_view(q2_linear_add_schedule_name(
                          Q2LinearAddScheduleId::MmaResidual))
                          .find("perf_candidate") != std::string_view::npos,
                      "twin schedule name carries perf_candidate (class EARNED, not assumed)");
    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "0", 1);
    try {
        (void)q2_linear_add_capacity_workspace_bytes(5120, 6144, 6144, 1, 2);
        std::cerr << "FAIL(no refusal): capacity interval crossed the closed door\n";
        ++failures;
    } catch (const std::invalid_argument&) {
        std::cout << "OK(refused): capacity interval respects the closed door\n";
    }
    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "1", 1);
    failures += check(q2_linear_add_capacity_workspace_bytes(5120, 6144, 6144, 1, 16) == 0,
                      "ON: capacity resolves the whole width interval at zero workspace (SIMT route)");

    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "0", 1);
    setenv("STARLIGHT_Q2_MMA_PREFILL", "0", 1);
    failures += route_is(5120, 6144, 6144, 16, Q2PrefillRoute::Sealed,
                          "LINEAR door OFF: T=16 6144 refused (sealed second gate stays sealed by default)");
    failures += route_is(5120, 8704, 8704, 16, Q2PrefillRoute::Sealed,
                          "LINEAR door OFF: TP-half T=16 refused");
    failures += route_is(5120, 6144, 6144, 1, Q2PrefillRoute::Sealed,
                          "LINEAR door: T=1 never routes through the prefill door (GEMV territory)");
    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "1", 1);
    failures += route_is(5120, 6144, 6144, 16, Q2PrefillRoute::SimtPrefill,
                          "LINEAR door SIMT-only: single-card 6144 routes correctness_class store");
    failures += route_is(5120, 8704, 8704, 2, Q2PrefillRoute::SimtPrefill,
                          "LINEAR door SIMT-only: TP-half 8704 routes (pair boot depends on this row)");
    failures += route_is(5120, 8704, 8704, 1, Q2PrefillRoute::Sealed,
                          "LINEAR door SIMT-only: T=1 STILL refused here — the switch opens widths, not decode");
    failures += route_is(5120, 6208, 6208, 16, Q2PrefillRoute::Sealed,
                          "LINEAR door SIMT-only: shape outside the launcher set still refuses (not a skeleton key)");
    failures += route_is(4096, 6144, 6144, 16, Q2PrefillRoute::Sealed,
                          "LINEAR door SIMT-only: wrong n refuses");
    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "0", 1);
    setenv("STARLIGHT_Q2_MMA_PREFILL", "1", 1);
    failures += route_is(5120, 6144, 6144, 16, Q2PrefillRoute::MmaPrefill,
                          "LINEAR door MMA-only: single-card 6144 routes the twin");
    failures += route_is(5120, 17408, 17408, 16, Q2PrefillRoute::MmaPrefill,
                          "LINEAR door MMA-only: single-card 17408 routes the twin");
    failures += route_is(5120, 8704, 8704, 16, Q2PrefillRoute::Sealed,
                          "LINEAR door MMA-only: TP-half refuses through the twin (closed set is single-card)");
    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "1", 1);
    failures += route_is(5120, 6144, 6144, 16, Q2PrefillRoute::MmaPrefill,
                          "LINEAR door BOTH ON: precedence resolves to the twin as pre-registered");
    failures += route_is(5120, 8704, 8704, 16, Q2PrefillRoute::SimtPrefill,
                          "LINEAR door BOTH ON: halves go SIMT — precedence binds where the twin exists, not past its door");
    setenv("STARLIGHT_Q2_MMA_PREFILL", "0", 1);
    failures += route_is(5120, 6144, 6144, 16, Q2PrefillRoute::SimtPrefill,
                          "LINEAR door SIMT-only restored: not a ratchet (both directions)");

    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "0", 1);
    setenv("STARLIGHT_Q2_MMA_PREFILL", "0", 1);
    unsetenv("STARLIGHT_Q2_MMA_PREFILL_K5120");
    failures += route_is(4096, 5120, 5120, 16, Q2PrefillRoute::MmaPrefill,
                          "PAIR door default (260, unset): full query_key n=4096 serves the twin — promoted route");
    failures += route_is(12288, 5120, 5120, 16, Q2PrefillRoute::MmaPrefill,
                          "PAIR door default (260, unset): full value_z n=12288 serves the twin");
    failures += route_is(2048, 5120, 5120, 2, Q2PrefillRoute::MmaPrefill,
                          "PAIR door default (260, unset): TP-local n=2048 serves the twin");
    setenv("STARLIGHT_Q2_MMA_PREFILL_K5120", "0", 1);
    failures += route_is(4096, 5120, 5120, 16, Q2PrefillRoute::SimtPrefill,
                          "PAIR door =0 FIXTURE: n=4096 back to SIMT bit-for-bit — the pre-260 served path, one env set");
    failures += route_is(12288, 5120, 5120, 16, Q2PrefillRoute::SimtPrefill,
                          "PAIR door =0 FIXTURE: n=12288 back to SIMT");
    failures += route_is(2048, 5120, 5120, 2, Q2PrefillRoute::SimtPrefill,
                          "PAIR door =0 FIXTURE: TP-local n=2048 back to SIMT");
    failures += route_is(4096, 5120, 5120, 1, Q2PrefillRoute::Sealed,
                          "PAIR door: T=1 never routes here (GEMV territory is switch-state-free)");
    setenv("STARLIGHT_Q2_MMA_PREFILL", "1", 1);
    failures += route_is(4096, 5120, 5120, 16, Q2PrefillRoute::SimtPrefill,
                          "LEGACY MMA switch does NOT open the pair door (population-named switches, direction 1)");
    failures += route_is(5120, 6144, 6144, 16, Q2PrefillRoute::MmaPrefill,
                          "(and the plan door it DOES own still answers — the non-leak is one-sided, not a disable)");
    setenv("STARLIGHT_Q2_MMA_PREFILL", "0", 1);
    setenv("STARLIGHT_Q2_MMA_PREFILL_K5120", "1", 1);
    failures += route_is(4096, 5120, 5120, 16, Q2PrefillRoute::MmaPrefill,
                          "PAIR door K5120-ON: n=4096 routes the twin");
    failures += route_is(12288, 5120, 5120, 16, Q2PrefillRoute::MmaPrefill,
                          "PAIR door K5120-ON: n=12288 routes the twin");
    failures += route_is(2048, 5120, 5120, 16, Q2PrefillRoute::MmaPrefill,
                          "PAIR door K5120-ON: n=2048 (TP-local) routes the twin");
    failures += route_is(6144, 5120, 5120, 16, Q2PrefillRoute::MmaPrefill,
                          "PAIR door K5120-ON: n=6144 (TP-local) routes the twin");
    failures += route_is(3072, 5120, 5120, 16, Q2PrefillRoute::MmaPrefill,
                          "PAIR door K5120-ON: n=3072 (verify row-view) routes the twin — cell proves every family n");
    failures += route_is(5120, 6144, 6144, 16, Q2PrefillRoute::Sealed,
                          "K5120 switch does NOT open the plan door (direction 2 of the no-skeleton law)");
    failures += route_is(5120, 5120, 5120, 16, Q2PrefillRoute::Sealed,
                          "n=5120 k=5120 is NOT in A4's membership law — refused through the pair door armed (fence, not folklore)");
    failures += route_is(4096, 5120, 5248, 16, Q2PrefillRoute::Sealed,
                          "padded!=k closes the pair door even armed (the padded-law half of admits)");
    failures += route_is(4096, 5120, 5120, 1, Q2PrefillRoute::Sealed,
                          "PAIR door armed: T=1 STILL Sealed here — the switch opens widths only");
    unsetenv("STARLIGHT_Q2_MMA_PREFILL_K5120");
    failures += route_is(4096, 5120, 5120, 16, Q2PrefillRoute::MmaPrefill,
                          "K5120 unset-after-0 restored: pair door back to the 260 DEFAULT (twin) — not a ratchet, both directions");
    failures += check(std::string_view(q2_prefill_route_name(Q2PrefillRoute::SimtPrefill)) ==
                          "linear.q2.gemm_simt.store.correctness_class",
                      "LINEAR door SIMT name verbatim (store epilogue, correctness class)");
    failures += check(std::string_view(q2_prefill_route_name(Q2PrefillRoute::MmaPrefill)) ==
                          "linear.q2.mma_r64c16_s2.pingpong.store.perf_candidate",
                      "LINEAR door twin name verbatim (store epilogue, class NOT self-promoted)");
    failures += check(std::string_view(q2_prefill_route_name(Q2PrefillRoute::Sealed)) ==
                          "linear.q2.gemv.t1_only.refusal",
                      "LINEAR door refusal name verbatim");
    failures += check(std::string_view(q2_prefill_route_name(Q2PrefillRoute::MmaPrefill))
                              .find("linear.q2.mma_r64c16") == 0,
                          "[244] served prefill-C16 name still carries the guarded prefix");

    std::cout << (failures == 0 ? "OK" : "FAIL") << " Q2_linear_add_admission (host)\n";
    return failures == 0 ? 0 : 1;
}
