#include "ops/linear_add/q2/q2_linear_add_plan.h"

#include "ops/linear_add/q2/q2_linear_add_kernels.h"
#include "ops/linear/q2/q2_mma_store_geometry.h"
#include "core/multi_gpu/tp_env.h"

#include <array>
#include <limits>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr std::int32_t kAnyCols = std::numeric_limits<std::int32_t>::max();

struct SupportSpec {
    std::int32_t rows;
    std::int32_t k;
    std::int32_t padded_k;
};

constexpr std::array<SupportSpec, 2> kSupports{{
    {5120, 6144, 6144},
    {5120, 17408, 17408},
}};

bool supported_shape(const Q2LinearAddProblem& problem) noexcept {
    for (const SupportSpec& support : kSupports) {
        if (problem.rows == support.rows && problem.k == support.k &&
            problem.padded_k == support.padded_k) {
            return true;
        }
    }
    return false;
}

}

const char* q2_linear_add_schedule_name(Q2LinearAddScheduleId schedule) noexcept {
    switch (schedule) {
    case Q2LinearAddScheduleId::GemvResidual:
        return "linear_add.q2.gemv.residual";
    case Q2LinearAddScheduleId::GemmResidual:
        return "linear_add.q2.gemm_simt.residual.correctness_class";
    case Q2LinearAddScheduleId::MmaResidual:
        return "linear_add.q2.mma_r64c16_s2.pingpong.add_residual.perf_candidate";
    }
    return "linear_add.q2.unknown";
}

bool q2_linear_add_admits(const Q2LinearAddProblem& problem) noexcept {
    if (!supported_shape(problem)) { return false; }
    if (problem.cols == 1) { return true; }
    return starlight::env_flag("STARLIGHT_Q2_LINEAR_ADD_PREFILL", false) ||
           starlight::env_flag("STARLIGHT_Q2_MMA_PREFILL", false);
}

Q2LinearAddPlan q2_linear_add_resolve_plan(const Q2LinearAddProblem& problem) {
    if (!q2_linear_add_admits(problem)) {
        throw std::invalid_argument("q2 linear_add: exact problem or column count is not admitted");
    }
    if (problem.cols > 1 && starlight::env_flag("STARLIGHT_Q2_MMA_PREFILL", false)) {
        return {Q2LinearAddScheduleId::MmaResidual, 0};
    }
    return {problem.cols > 1 ? Q2LinearAddScheduleId::GemmResidual
                             : Q2LinearAddScheduleId::GemvResidual,
            0};
}

Q2PrefillRoute q2_prefill_route(std::int32_t n, std::int32_t k, std::int32_t padded_k,
                                std::int32_t cols) noexcept {
    if (cols <= 1) { return Q2PrefillRoute::Sealed; }
    if (q2_mma_pair_door_admits(n, k, padded_k)) {
        return starlight::env_flag(kQ2MmaPairDoorSwitch, true) ? Q2PrefillRoute::MmaPrefill
                                                            : Q2PrefillRoute::SimtPrefill;
    }
    if (n != 5120 || padded_k != k) { return Q2PrefillRoute::Sealed; }
    const bool twin_closed = (k == 6144 || k == 17408);
    const bool simt_closed = twin_closed || k == 3072 || k == 8704;
    if (!simt_closed) { return Q2PrefillRoute::Sealed; }
    if (twin_closed && starlight::env_flag("STARLIGHT_Q2_MMA_PREFILL", false)) {
        return Q2PrefillRoute::MmaPrefill;
    }
    if (starlight::env_flag("STARLIGHT_Q2_LINEAR_ADD_PREFILL", false)) {
        return Q2PrefillRoute::SimtPrefill;
    }
    return Q2PrefillRoute::Sealed;
}

const char* q2_prefill_route_name(Q2PrefillRoute route) noexcept {
    switch (route) {
    case Q2PrefillRoute::SimtPrefill:
        return "linear.q2.gemm_simt.store.correctness_class";
    case Q2PrefillRoute::MmaPrefill:
        return "linear.q2.mma_r64c16_s2.pingpong.store.perf_candidate";
    case Q2PrefillRoute::Sealed:
        return "linear.q2.gemv.t1_only.refusal";
    }
    return "linear.q2.unknown";
}

std::size_t q2_linear_add_capacity_workspace_bytes(std::int32_t rows, std::int32_t k,
                                                   std::int32_t padded_k, std::int32_t min_cols,
                                                   std::int32_t max_cols) {
    if (min_cols <= 0 || max_cols < min_cols) {
        throw std::invalid_argument("q2 linear_add: invalid column interval");
    }
    (void)q2_linear_add_resolve_plan({rows, k, padded_k, min_cols});
    (void)q2_linear_add_resolve_plan({rows, k, padded_k, max_cols});
    return 0;
}

void q2_linear_add_execute_plan(const Q2LinearAddPlan& plan, const Tensor& x, const Weight& w,
                                Tensor& residual_out, WorkspaceArena& ws, cudaStream_t stream) {
    const Q2LinearAddProblem problem{residual_out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]};
    const Q2LinearAddPlan resolved = q2_linear_add_resolve_plan(problem);
    if (resolved.schedule != plan.schedule || resolved.workspace_bytes != plan.workspace_bytes) {
        throw std::invalid_argument("q2 linear_add: plan does not match the exact problem");
    }
    (void)ws;
    switch (plan.schedule) {
    case Q2LinearAddScheduleId::GemvResidual:
        q2_linear_add_gemv_residual_launch(x, w, residual_out, stream);
        return;
    case Q2LinearAddScheduleId::GemmResidual:
        q2_linear_add_gemm_simt_residual_launch(x, w, residual_out, stream);
        return;
    case Q2LinearAddScheduleId::MmaResidual:
        q2_linear_add_gemm_mma_residual_launch(x, w, residual_out, stream);
        return;
    }
    throw std::logic_error("q2 linear_add: unknown schedule");
}

void q2_linear_add_dispatch(const Tensor& x, const Weight& w, Tensor& residual_out,
                            WorkspaceArena& ws, cudaStream_t stream) {
    const Q2LinearAddProblem problem{residual_out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]};
    const Q2LinearAddPlan plan = q2_linear_add_resolve_plan(problem);
    q2_linear_add_execute_plan(plan, x, w, residual_out, ws, stream);
}

}
