#pragma once

#include "core/arena.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

enum class Q2LinearAddScheduleId {
    GemvResidual,
    GemmResidual,
    MmaResidual,
};

struct Q2LinearAddProblem {
    std::int32_t rows;
    std::int32_t k;
    std::int32_t padded_k;
    std::int32_t cols;
};

struct Q2LinearAddPlan {
    Q2LinearAddScheduleId schedule;
    std::size_t workspace_bytes;
};

enum class Q2PrefillRoute {
    Sealed,
    SimtPrefill,
    MmaPrefill,
};

const char* q2_linear_add_schedule_name(Q2LinearAddScheduleId schedule) noexcept;

bool q2_linear_add_admits(const Q2LinearAddProblem& problem) noexcept;
Q2LinearAddPlan q2_linear_add_resolve_plan(const Q2LinearAddProblem& problem);

Q2PrefillRoute q2_prefill_route(std::int32_t n, std::int32_t k, std::int32_t padded_k,
                                std::int32_t cols) noexcept;
const char* q2_prefill_route_name(Q2PrefillRoute route) noexcept;

std::size_t q2_linear_add_capacity_workspace_bytes(std::int32_t rows, std::int32_t k,
                                                   std::int32_t padded_k, std::int32_t min_cols,
                                                   std::int32_t max_cols);

void q2_linear_add_execute_plan(const Q2LinearAddPlan& plan, const Tensor& x, const Weight& w,
                                Tensor& residual_out, WorkspaceArena& ws, cudaStream_t stream);
void q2_linear_add_dispatch(const Tensor& x, const Weight& w, Tensor& residual_out,
                            WorkspaceArena& ws, cudaStream_t stream);

}
