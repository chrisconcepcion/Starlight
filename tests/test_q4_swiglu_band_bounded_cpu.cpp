#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"

#include <cstddef>
#include <cstdint>
#include <iostream>

namespace {

int failures = 0;

void expect(bool ok, const char* what) {
    if (!ok) {
        std::cerr << "FAIL: " << what << "\n";
        ++failures;
    }
}

using starlight::ops::detail::Q4LinearSwiGluPlan;
using starlight::ops::detail::Q4LinearSwiGluProblem;
using starlight::ops::detail::Q4LinearSwiGluScheduleId;
using S = Q4LinearSwiGluScheduleId;

constexpr Q4LinearSwiGluProblem problem_at(std::int32_t cols) {
    return Q4LinearSwiGluProblem{34816, 17408, 5120, 5120, cols};
}

constexpr std::size_t kRefusedAsk = 6127616;

Q4LinearSwiGluPlan checked_resolve(const Q4LinearSwiGluProblem& p, const char* what) {
    try {
        return starlight::ops::detail::q4_linear_swiglu_resolve_plan(p);
    } catch (...) {
        std::cerr << "FAIL: resolve_plan threw at " << what << "\n";
        ++failures;
        return Q4LinearSwiGluPlan{S::Materialized, 0};
    }
}

}

int main() {
    {
        const Q4LinearSwiGluPlan plan = checked_resolve(problem_at(88), "cols=88 (refused slice)");
        expect(plan.schedule == S::Materialized, "cell1: cols=88 must still route Materialized");
        expect(plan.workspace_bytes > 0, "cell1: Materialized must report its scratch");
        expect(plan.workspace_bytes < kRefusedAsk,
               "cell1: Materialized scratch at cols=88 must be band-bounded, not cols-wide "
               "(refused ask 6,127,616 B at q4_linear_swiglu_plan.cpp:173)");
    }

    {
        const std::size_t headroom = kRefusedAsk - 1;
        try {
            const Q4LinearSwiGluPlan plan =
                starlight::ops::detail::q4_linear_swiglu_resolve_plan_in_headroom(problem_at(88),
                                                                               headroom);
            expect(plan.workspace_bytes <= headroom,
                   "cell2: returned plan must fit the live headroom it was measured against");
        } catch (...) {
            expect(false, "cell2: near-capacity synthetic cell must LAUNCH (return a plan), "
                          "never refuse — VRAM law, allocator is the gate");
        }
    }

    {
        bool sweep_ok = true;
        for (std::size_t headroom = 0; headroom <= kRefusedAsk; headroom += 4096) {
            try {
                const Q4LinearSwiGluPlan plan =
                    starlight::ops::detail::q4_linear_swiglu_resolve_plan_in_headroom(problem_at(88),
                                                                                   headroom);
                const bool fits = plan.workspace_bytes <= headroom || plan.workspace_bytes == 0;
                if (!fits) { sweep_ok = false; break; }
            } catch (...) {
                sweep_ok = false;
                break;
            }
        }
        expect(sweep_ok, "cell3: headroom sweep 0..refused-ask must return fitting plans at every "
                         "position, zero throws (host analog of the int8@200k launch-and-measure)");
    }

    {
        struct Pin { std::int32_t cols; S sched; };
        const Pin pins[] = {
            {1, S::GemvPair},           {2, S::SmallTExact}, {33, S::MmaSplitHalfPairR32C40},
            {41, S::MmaSplitHalfPairR32C48}, {48, S::MmaSplitHalfPairR32C48},
            {49, S::Materialized},      {128, S::Materialized},
            {129, S::MmaSplitHalfPairR32C128}, {256, S::MmaSplitHalfPairR32C128},
            {257, S::Materialized},     {384, S::Materialized},
            {385, S::MmaSplitHalfPairR32C128}, {512, S::MmaSplitHalfPairR32C128},
            {513, S::Materialized},     {640, S::Materialized},
            {641, S::MmaSplitHalfPairR32C128},
        };
        for (const Pin& p : pins) {
            const Q4LinearSwiGluPlan plan = checked_resolve(problem_at(p.cols), "cell4 pin");
            expect(plan.schedule == p.sched, "cell4: route table must not be retuned to dodge "
                                             "the defect — band edges are measured facts");
        }
    }

    {
        const std::size_t max_h = ~std::size_t{0};
        for (std::int32_t cols : {1, 2, 33, 49, 88, 129, 257, 385, 513, 641, 1024}) {
            const Q4LinearSwiGluPlan plain = checked_resolve(problem_at(cols), "cell5 plain");
            const Q4LinearSwiGluPlan probe =
                starlight::ops::detail::q4_linear_swiglu_resolve_plan_in_headroom(problem_at(cols),
                                                                               max_h);
            expect(probe.schedule == plain.schedule && probe.workspace_bytes == plain.workspace_bytes,
                   "cell5: infinite headroom must resolve to the unmodified route table");
        }
    }

    if (failures == 0) { std::cout << "ALL PASS (green mode reached for band-bounded Part-B)\n"; }
    return failures == 0 ? 0 : 1;
}
