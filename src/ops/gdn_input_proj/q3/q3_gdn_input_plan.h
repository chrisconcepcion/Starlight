#pragma once

#include "core/tensor.h"
#include "core/arena.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

enum class Q3GdnInputScheduleId {
    IndependentDirect,
    SimtChunked,
};

struct Q3GdnInputProblem {
    std::int32_t input_rows;
    std::int32_t qk_rows;
    std::int32_t value_z_rows;
    std::int32_t qkv_rows;
    std::int32_t z_rows;
    std::int32_t padded_k;
    std::int32_t cols;
};

struct Q3GdnInputPlan {
    Q3GdnInputScheduleId schedule;
};

const char* q3_gdn_input_schedule_name(Q3GdnInputScheduleId schedule) noexcept;

bool q3_gdn_input_admits(const Q3GdnInputProblem& problem) noexcept;
Q3GdnInputPlan q3_gdn_input_resolve_plan(const Q3GdnInputProblem& problem);

void q3_gdn_input_execute_plan(const Q3GdnInputPlan& plan, const Tensor& x,
                               const Weight& qk_weight, const Weight& value_z_weight,
                               Tensor& qkv, Tensor& z, cudaStream_t stream,
                               WorkspaceArena* workspace = nullptr);
void q3_gdn_input_dispatch(const Tensor& x, const Weight& qk_weight,
                           const Weight& value_z_weight, Tensor& qkv, Tensor& z,
                           cudaStream_t stream, WorkspaceArena* workspace = nullptr);

}
