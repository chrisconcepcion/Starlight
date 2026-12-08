#include "ops/linear_swiglu/q3/q3_linear_swiglu_plan.h"

#include "core/arena.h"
#include "core/multi_gpu/tp_env.h"
#include <cstdlib>
#include "ops/linear_swiglu/q3/q3_linear_swiglu_kernels.h"

#include <cstddef>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr Q3LinearSwiGluProblem kShape{34816, 17408, 5120, 5120, 1};

bool supported_shape(const Q3LinearSwiGluProblem& problem) noexcept {
    const bool fused = problem.gate_up_rows == 2 * problem.output_rows;
    const bool world1 = problem.gate_up_rows == kShape.gate_up_rows &&
                        problem.output_rows == kShape.output_rows;
    const bool world2 = problem.gate_up_rows == kShape.gate_up_rows / 2 &&
                        problem.output_rows == kShape.output_rows / 2;
    return fused && (world1 || world2) && problem.k == kShape.k &&
           problem.padded_k == kShape.padded_k;
}

bool f8mma_arm_armed() {
    static const bool armed = [] {
        const char* e = std::getenv("STARLIGHT_Q3_SWIGLU_F8MMA");
        return e != nullptr && e[0] == '1';
    }();
    return armed;
}

bool mma_arm_armed() noexcept {
    return starlight::env_flag("STARLIGHT_Q3_SWIGLU_MMA", true);
}

bool w4a4_tma_armed() {
    return starlight::env_flag("STARLIGHT_Q3_SWIGLU_W4A4_TMA", false);
}

bool w4a4_tma_sfb_armed() {
    return starlight::env_flag("STARLIGHT_Q3_SWIGLU_W4A4_TMA_SFB", false);
}

bool w4a4_tma_ctag_armed() {
    return starlight::env_flag("STARLIGHT_Q3_SWIGLU_W4A4_TMA_CTAG", false);
}

bool w4a4_tma_pexp2_armed() {
    return starlight::env_flag("STARLIGHT_Q3_SWIGLU_W4A4_TMA_PEXP2", true);
}

bool w4a4_tma_pexp_armed() {
    return starlight::env_flag("STARLIGHT_Q3_SWIGLU_W4A4_TMA_PEXP", true);
}

}

const char* q3_linear_swiglu_schedule_name(Q3LinearSwiGluScheduleId schedule) noexcept {
    switch (schedule) {
    case Q3LinearSwiGluScheduleId::GemvPair:
        return "linear_swiglu.q3.gemv.paired_rows.perf_candidate";
    case Q3LinearSwiGluScheduleId::SmallTMmaCols2to32:
        return "linear_swiglu.q3.small_t_mma.paired_rows.perf_candidate";
        case Q3LinearSwiGluScheduleId::F8MmaSwiglu:
        return "linear_swiglu.q3.f8mma.perf_candidate";
case Q3LinearSwiGluScheduleId::W4a4TmaSwiglu:
        return "linear_swiglu.q3.w4a4_tma.perf_candidate";
case Q3LinearSwiGluScheduleId::W4a4TmaPexpSwiglu:
        return "linear_swiglu.q3.w4a4_tma_pexp.perf_candidate";
case Q3LinearSwiGluScheduleId::W4a4TmaPexp2Swiglu:
        return "linear_swiglu.q3.w4a4_tma_pexp2.perf_candidate";
case Q3LinearSwiGluScheduleId::W4a4TmaCtagSwiglu:
        return "linear_swiglu.q3.w4a4_tma_ctag.perf_candidate";
case Q3LinearSwiGluScheduleId::W4a4TmaSfbSwiglu:
        return "linear_swiglu.q3.w4a4_tma_sfb.perf_candidate";
case Q3LinearSwiGluScheduleId::MmaSplitHalfPairR32C128:
        return "linear_swiglu.q3.mma.split_half_pair.r32.c128.perf_candidate";
    }
    return "linear_swiglu.q3.unknown";
}

bool q3_linear_swiglu_admits(const Q3LinearSwiGluProblem& problem) noexcept {
    return supported_shape(problem) && problem.cols >= 1 &&
           (problem.cols == 1 || mma_arm_armed());
}

Q3LinearSwiGluPlan q3_linear_swiglu_resolve_plan(const Q3LinearSwiGluProblem& problem) {
    if (!supported_shape(problem)) {
        throw std::invalid_argument(
            "q3 linear_swiglu: only the exact fused gate_up shape [34816,17408,5120,5120] is "
            "admitted");
    }
    if (problem.cols == 1) {
        return Q3LinearSwiGluPlan{Q3LinearSwiGluScheduleId::GemvPair, 0};
    }
    if (problem.cols >= 2 && problem.cols <= 32 && mma_arm_armed()) {
        return Q3LinearSwiGluPlan{Q3LinearSwiGluScheduleId::SmallTMmaCols2to32, 0};
    }
    if (w4a4_tma_sfb_armed() && problem.cols >= 256 && (problem.cols % 256) == 0) {
        return Q3LinearSwiGluPlan{Q3LinearSwiGluScheduleId::W4a4TmaSfbSwiglu, 0};
    }
    if (w4a4_tma_ctag_armed() && problem.cols >= 256 && (problem.cols % 256) == 0) {
        return Q3LinearSwiGluPlan{Q3LinearSwiGluScheduleId::W4a4TmaCtagSwiglu, 0};
    }
    if (w4a4_tma_pexp2_armed() && w4a4_tma_pexp_armed() && problem.cols >= 256 &&
        (problem.cols % 256) == 0) {
        return Q3LinearSwiGluPlan{Q3LinearSwiGluScheduleId::W4a4TmaPexp2Swiglu, 0};
    }
    if (w4a4_tma_pexp_armed() && problem.cols >= 256 && (problem.cols % 256) == 0) {
        return Q3LinearSwiGluPlan{Q3LinearSwiGluScheduleId::W4a4TmaPexpSwiglu, 0};
    }
    if (w4a4_tma_armed() && problem.cols >= 256 && (problem.cols % 256) == 0) {
        return Q3LinearSwiGluPlan{Q3LinearSwiGluScheduleId::W4a4TmaSwiglu, 0};
    }
    if (f8mma_arm_armed() && problem.cols >= 128 && (problem.cols % 128) == 0) {
        return Q3LinearSwiGluPlan{Q3LinearSwiGluScheduleId::F8MmaSwiglu, 0};
    }
    if (mma_arm_armed()) {
        return Q3LinearSwiGluPlan{Q3LinearSwiGluScheduleId::MmaSplitHalfPairR32C128, 0};
    }
    throw std::invalid_argument("q3 linear_swiglu: cols>1 requires STARLIGHT_Q3_SWIGLU_MMA=1 "
                                "(191 MMA leg armed-by-default is pending golden + boot "
                                "receipt)");
}

std::size_t q3_linear_swiglu_capacity_workspace_bytes(std::int32_t gate_up_rows,
                                                      std::int32_t output_rows, std::int32_t k,
                                                      std::int32_t padded_k, std::int32_t min_cols,
                                                      std::int32_t max_cols) {
    if (min_cols <= 0 || max_cols < min_cols) {
        throw std::invalid_argument("q3 linear_swiglu: invalid column interval");
    }
    (void)q3_linear_swiglu_resolve_plan({gate_up_rows, output_rows, k, padded_k, 1});
    return 0;
}

void q3_linear_swiglu_execute_plan(const Q3LinearSwiGluPlan& plan, const Tensor& x, const Weight& w,
                                   Tensor& out, WorkspaceArena& ws, cudaStream_t stream) {
    const Q3LinearSwiGluProblem problem{w.n, out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]};
    const Q3LinearSwiGluPlan resolved = q3_linear_swiglu_resolve_plan(problem);
    if (resolved.schedule != plan.schedule || resolved.workspace_bytes != plan.workspace_bytes) {
        throw std::invalid_argument("q3 linear_swiglu: plan does not match the exact problem");
    }
    switch (plan.schedule) {
    case Q3LinearSwiGluScheduleId::GemvPair:
        q3_linear_swiglu_gemv_pair_launch(x, w, out, stream);
        return;
    case Q3LinearSwiGluScheduleId::SmallTMmaCols2to32:
        q3_linear_swiglu_small_t_launch(x, w, out, stream);
        return;
    case Q3LinearSwiGluScheduleId::F8MmaSwiglu:
        q3_linear_swiglu_f8mma_launch(x, w, out, ws, stream);
        return;
    case Q3LinearSwiGluScheduleId::W4a4TmaSwiglu:
        q3_linear_swiglu_w4a4_tma_launch(x, w, out, ws, stream);
        return;
    case Q3LinearSwiGluScheduleId::W4a4TmaPexpSwiglu:
        q3_linear_swiglu_w4a4_tma_pexp_launch(x, w, out, ws, stream);
        return;
    case Q3LinearSwiGluScheduleId::W4a4TmaPexp2Swiglu:
        q3_linear_swiglu_w4a4_tma_pexp2_launch(x, w, out, ws, stream);
        return;
    case Q3LinearSwiGluScheduleId::W4a4TmaCtagSwiglu:
        q3_linear_swiglu_w4a4_tma_ctag_launch(x, w, out, ws, stream);
        return;
    case Q3LinearSwiGluScheduleId::W4a4TmaSfbSwiglu:
        q3_linear_swiglu_w4a4_tma_sfb_launch(x, w, out, ws, stream);
        return;
    case Q3LinearSwiGluScheduleId::MmaSplitHalfPairR32C128:
        q3_linear_swiglu_mma_split_half_pair_r32_c128_launch(x, w, out, stream);
        return;
    }
    throw std::logic_error("q3 linear_swiglu: unknown schedule");
}

void q3_linear_swiglu_dispatch(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& ws,
                               cudaStream_t stream) {
    const Q3LinearSwiGluProblem problem{w.n, out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]};
    const Q3LinearSwiGluPlan plan = q3_linear_swiglu_resolve_plan(problem);
    q3_linear_swiglu_execute_plan(plan, x, w, out, ws, stream);
}

}
