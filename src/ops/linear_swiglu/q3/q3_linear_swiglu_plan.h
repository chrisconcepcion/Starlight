#pragma once

#include "core/arena.h"
#include "core/gpu_runtime.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

enum class Q3LinearSwiGluScheduleId {
    GemvPair,
    SmallTMmaCols2to32,
    F8MmaSwiglu,
    W4a4TmaSwiglu,
    W4a4TmaPexpSwiglu,
    W4a4TmaPexp2Swiglu,
    W4a4TmaCtagSwiglu,
    W4a4TmaSfbSwiglu,
    MmaSplitHalfPairR32C128,
};

struct Q3LinearSwiGluProblem {
    std::int32_t gate_up_rows;
    std::int32_t output_rows;
    std::int32_t k;
    std::int32_t padded_k;
    std::int32_t cols;
};

struct Q3LinearSwiGluPlan {
    Q3LinearSwiGluScheduleId schedule;
    std::size_t workspace_bytes;
};

const char* q3_linear_swiglu_schedule_name(Q3LinearSwiGluScheduleId schedule) noexcept;

bool q3_linear_swiglu_admits(const Q3LinearSwiGluProblem& problem) noexcept;
Q3LinearSwiGluPlan q3_linear_swiglu_resolve_plan(const Q3LinearSwiGluProblem& problem);

std::size_t q3_linear_swiglu_capacity_workspace_bytes(std::int32_t gate_up_rows,
                                                      std::int32_t output_rows, std::int32_t k,
                                                      std::int32_t padded_k, std::int32_t min_cols,
                                                      std::int32_t max_cols);

void q3_linear_swiglu_execute_plan(const Q3LinearSwiGluPlan& plan, const Tensor& x, const Weight& w,
                                   Tensor& out, WorkspaceArena& ws, GpuStream stream);
void q3_linear_swiglu_dispatch(const Tensor& x, const Weight& w, Tensor& out, WorkspaceArena& ws,
                               GpuStream stream);

}
