#include "ops/linear_add/q3/q3_linear_add_plan.h"

#include "ops/linear_add/q3/q3_linear_add_kernels.h"
#include "ops/shape/tier_shape_table.h"

#include "core/arena.h"
#include "core/multi_gpu/tp_env.h"
#include "core/multi_gpu/tp_kernel.h"
#include "core/route_print.h"
#include "ops/linear/q3/q3_mma_launch.h"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/q4/q4_verify_f8mma_config.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

bool supported_shape(const Q3LinearAddProblem& problem) noexcept {
    return shape_table::q3_linear_add_admits_shape(problem.rows, problem.k, problem.padded_k);
}

bool verify_arm_admits(std::int32_t k) noexcept {
    return starlight::env_flag("STARLIGHT_Q3_VERIFY_F8MMA", q3_verify_f8mma_default_on()) &&
           q4_verify_f8mma_admits_shape(k);
}

}

const char* q3_linear_add_schedule_name(Q3LinearAddScheduleId schedule) noexcept {
    switch (schedule) {
    case Q3LinearAddScheduleId::GemvResidual:
        return "linear_add.q3.gemv.residual";
    case Q3LinearAddScheduleId::GemmResidual:
        return "linear_add.q3.gemm.simt.residual";
    }
    return "linear_add.q3.unknown";
}

bool q3_linear_add_admits(const Q3LinearAddProblem& problem) noexcept {
    return supported_shape(problem) && problem.cols >= 1;
}

Q3LinearAddPlan q3_linear_add_resolve_plan(const Q3LinearAddProblem& problem) {
    if (!q3_linear_add_admits(problem)) {
        throw std::invalid_argument("q3 linear_add: exact problem or column count is not admitted");
    }
    return {problem.cols > 1 ? Q3LinearAddScheduleId::GemmResidual
                             : Q3LinearAddScheduleId::GemvResidual,
            0};
}

std::size_t q3_linear_add_capacity_workspace_bytes(std::int32_t rows, std::int32_t k,
                                                   std::int32_t padded_k, std::int32_t min_cols,
                                                   std::int32_t max_cols) {
    if (min_cols <= 0 || max_cols < min_cols) {
        throw std::invalid_argument("q3 linear_add: invalid column interval");
    }
    (void)q3_linear_add_resolve_plan({rows, k, padded_k, min_cols});
    (void)q3_linear_add_resolve_plan({rows, k, padded_k, max_cols});
    return 0;
}

void q3_linear_add_execute_plan(const Q3LinearAddPlan& plan, const Tensor& x, const Weight& w,
                                Tensor& residual_out, WorkspaceArena& ws, cudaStream_t stream) {
    const Q3LinearAddProblem problem{residual_out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]};
    const Q3LinearAddPlan resolved = q3_linear_add_resolve_plan(problem);
    if (resolved.schedule != plan.schedule || resolved.workspace_bytes != plan.workspace_bytes) {
        throw std::invalid_argument("q3 linear_add: plan does not match the exact problem");
    }
    (void)ws;
    switch (plan.schedule) {
    case Q3LinearAddScheduleId::GemvResidual:
        q3_linear_add_gemv_residual_launch(x, w, residual_out, stream);
        return;
    case Q3LinearAddScheduleId::GemmResidual: {
        const std::int32_t T = x.ne[1];
        const bool           contiguous_out =
            residual_out.nb[1] == static_cast<std::int64_t>(residual_out.ne[0]) * 2;
        const bool aligned_out =
            (reinterpret_cast<std::uintptr_t>(residual_out.data) & 15u) == 0;
        if (contiguous_out && aligned_out &&
            starlight::env_flag("STARLIGHT_Q3_MMA_PREFILL", true) &&
            q3_mma_c16pair_switch_on() &&
            q3_mma_c16pair_admits_t(problem.rows, problem.k, T)) {
            starlight::route_print_once(
                "q3_linear_add: ACCEPT route=%s format=Q3G64_F16S door=linear_add/q3 n=%d k=%d T=%d arm=%s epilogue=addresidual",
                kQ3MmaC16PairScheduleName, problem.rows, problem.k, T,
                std::getenv("STARLIGHT_Q3_MMA_C16_PAIR") != nullptr ? "draft-explicit-on"
                                                                 : "draft-impossible-default-off");
            launch_q3_mma_pair_c16_addresidual(x, w, residual_out, stream);
            return;
        }
        if (verify_arm_admits(problem.k) && q3_verify_f8mma_admits_t(T) && contiguous_out &&
            aligned_out) {
            starlight::route_print_once(
                "linear_add: ACCEPT route=q3_verify_f8mma_r8 format=Q3G64_F16S "
                "door=linear_add/q3-seam t=%d n=%d k=%d",
                T, problem.rows, problem.k);
            auto   scope   = ws.scope();
            Tensor product = ws.alloc(DType::BF16, {problem.rows, T});
            ops::detail::launch_q3_verify_f8mma(x, w, product, stream, &ws, nullptr);
            multi_gpu::tp_axpy_bf16(residual_out, product, stream);
            return;
        }
        q3_linear_add_gemm_simt_residual_launch(x, w, residual_out, stream);
        return;
    }
    }
    throw std::logic_error("q3 linear_add: unknown schedule");
}

void q3_linear_add_dispatch(const Tensor& x, const Weight& w, Tensor& residual_out,
                            WorkspaceArena& ws, cudaStream_t stream) {
    const Q3LinearAddProblem problem{residual_out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]};
    const Q3LinearAddPlan plan = q3_linear_add_resolve_plan(problem);
    q3_linear_add_execute_plan(plan, x, w, residual_out, ws, stream);
}

}
