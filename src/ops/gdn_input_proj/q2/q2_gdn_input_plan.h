#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

enum class Q2GdnInputScheduleId {
    IndependentDirect,
    SimtChunked,
};

struct Q2GdnInputProblem {
    std::int32_t input_rows;
    std::int32_t qk_rows;
    std::int32_t value_z_rows;
    std::int32_t qkv_rows;
    std::int32_t z_rows;
    std::int32_t padded_k;
    std::int32_t cols;
};

struct Q2GdnInputPlan {
    Q2GdnInputScheduleId schedule;
};

const char* q2_gdn_input_schedule_name(Q2GdnInputScheduleId schedule) noexcept;

bool q2_gdn_input_admits(const Q2GdnInputProblem& problem) noexcept;
Q2GdnInputPlan q2_gdn_input_resolve_plan(const Q2GdnInputProblem& problem);

void q2_gdn_input_execute_plan(const Q2GdnInputPlan& plan, const Tensor& x,
                               const Weight& qk_weight, const Weight& value_z_weight,
                               Tensor& qkv, Tensor& z, cudaStream_t stream);
void q2_gdn_input_dispatch(const Tensor& x, const Weight& qk_weight,
                           const Weight& value_z_weight, Tensor& qkv, Tensor& z,
                           cudaStream_t stream);

}
