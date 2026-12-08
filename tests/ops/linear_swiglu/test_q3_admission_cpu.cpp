#include "ops/linear_swiglu/q3/q3_linear_swiglu_plan.h"

#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace {

using namespace starlight::ops::detail;
using Problem = Q3LinearSwiGluProblem;

int failures = 0;

void expect(const bool condition, std::string_view what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %.*s\n", static_cast<int>(what.size()), what.data());
        ++failures;
    }
}

template <class Body>
void expect_throws(std::string_view what, Body body) {
    try {
        body();
        std::fprintf(stderr, "FAIL (no throw): %.*s\n", static_cast<int>(what.size()),
                     what.data());
        ++failures;
    } catch (const std::invalid_argument&) {
    } catch (const std::exception& error) {
        std::fprintf(stderr, "FAIL (wrong class): %.*s: %s\n", static_cast<int>(what.size()),
                     what.data(), error.what());
        ++failures;
    }
}

constexpr Problem kInside{34816, 17408, 5120, 5120, 1};

}

int main() {
    expect(q3_linear_swiglu_admits(kInside), "exact shape cols=1 admits");
    const Q3LinearSwiGluPlan plan = q3_linear_swiglu_resolve_plan(kInside);
    expect(plan.schedule == Q3LinearSwiGluScheduleId::GemvPair, "cols=1 resolves to GemvPair");
    expect(plan.workspace_bytes == 0, "GemvPair ask is zero");
    expect(std::string_view(q3_linear_swiglu_schedule_name(plan.schedule)) ==
               "linear_swiglu.q3.gemv.paired_rows.perf_candidate",
           "class-in-route-name: perf_candidate, not correctness_class (65a55f79 door-vi)");
    expect(std::string_view(q3_linear_swiglu_schedule_name(
               static_cast<Q3LinearSwiGluScheduleId>(42))) == "linear_swiglu.q3.unknown",
           "unknown schedule falls to named unknown string");

    unsetenv("STARLIGHT_Q3_SWIGLU_MMA");
    expect_throws("cols=2 (prefill band, MMA door UNARMED — today's served behavior)",
                  [] { (void)q3_linear_swiglu_resolve_plan({34816, 17408, 5120, 5120, 2}); });
    expect_throws("cols=88 (census-class prefill width, door UNARMED)",
                  [] { (void)q3_linear_swiglu_resolve_plan({34816, 17408, 5120, 5120, 88}); });
    expect_throws("gate_up_rows=34815 (odd fused rows)",
                  [] { (void)q3_linear_swiglu_resolve_plan({34815, 17408, 5120, 5120, 1}); });
    expect_throws("output_rows=17407 (not half of fused rows)",
                  [] { (void)q3_linear_swiglu_resolve_plan({34816, 17407, 5120, 5120, 1}); });
    expect_throws("k=5120 with padded_k=5184 (q3 admits exact 5120: 80 even groups)",
                  [] { (void)q3_linear_swiglu_resolve_plan({34816, 17408, 5120, 5184, 1}); });
    expect_throws("k=5118 (not group-divisible)",
                  [] { (void)q3_linear_swiglu_resolve_plan({34816, 17408, 5118, 5118, 1}); });
    expect_throws("q4 swiglu's W8 shape 12288x2048 is NOT admitted to q3",
                  [] { (void)q3_linear_swiglu_resolve_plan({12288, 6144, 2048, 2048, 1}); });
    expect_throws("cols=0", [] { (void)q3_linear_swiglu_resolve_plan({34816, 17408, 5120, 5120, 0}); });

    expect(q3_linear_swiglu_capacity_workspace_bytes(34816, 17408, 5120, 5120, 1, 1) == 0,
           "capacity [1,1] == 0");
    expect(q3_linear_swiglu_capacity_workspace_bytes(34816, 17408, 5120, 5120, 1, 13611) == 0,
           "capacity over the FULL serve range == 0 and DOES NOT throw on parked bands "
           "(VRAM law: no planning-time refusal for a dispatch that may never happen)");
    expect_throws("capacity max<min",
                  [] { (void)q3_linear_swiglu_capacity_workspace_bytes(34816, 17408, 5120, 5120, 2, 1); });
    expect_throws("capacity min<=0",
                  [] { (void)q3_linear_swiglu_capacity_workspace_bytes(34816, 17408, 5120, 5120, 0, 1); });
    expect_throws("capacity wrong shape still throws (shape is capability, not budget)",
                  [] { (void)q3_linear_swiglu_capacity_workspace_bytes(12288, 6144, 2048, 2048, 1, 1); });

    setenv("STARLIGHT_Q3_SWIGLU_MMA", "1", 1);
    expect(q3_linear_swiglu_admits({34816, 17408, 5120, 5120, 2}), "door ON: cols=2 admits");
    {
        const Q3LinearSwiGluPlan p = q3_linear_swiglu_resolve_plan({34816, 17408, 5120, 5120, 88});
        expect(p.schedule == Q3LinearSwiGluScheduleId::MmaSplitHalfPairR32C128,
               "door ON: cols=88 resolves to MmaSplitHalfPairR32C128");
        expect(p.workspace_bytes == 0, "MMA ask is zero workspace (staged smem only)");
        expect(std::string_view(q3_linear_swiglu_schedule_name(p.schedule)) ==
                   "linear_swiglu.q3.mma.split_half_pair.r32.c128.perf_candidate",
               "class-in-route-name on the MMA arm too: perf_candidate until a boot receipt");
    }
    expect(q3_linear_swiglu_capacity_workspace_bytes(34816, 17408, 5120, 5120, 1, 25000) == 0,
           "capacity query is DOOR-INDEPENDENT: armed or not, it is 0 and never reads the env");
    unsetenv("STARLIGHT_Q3_SWIGLU_MMA");
    expect_throws("door back OFF in-process: cols=2 refuses again (arm-state is live, not cached)",
                  [] { (void)q3_linear_swiglu_resolve_plan({34816, 17408, 5120, 5120, 2}); });
    expect(!q3_linear_swiglu_admits({34816, 17408, 5120, 5120, 2}),
           "admits() agrees with the refusal after unsetenv");
    setenv("STARLIGHT_Q3_SWIGLU_MMA", "1", 1);
    expect_throws("door ON but shape wrong: still throws (env is a band-opener, not an admissions bypass)",
                  [] { (void)q3_linear_swiglu_resolve_plan({12288, 6144, 2048, 2048, 4}); });
    unsetenv("STARLIGHT_Q3_SWIGLU_MMA");

    std::printf("%s Q3_SWIGLU_ADMISSION cpu battery (%d failures)\n", failures == 0 ? "OK" : "FAIL",
                failures);
    return failures == 0 ? 0 : 1;
}
