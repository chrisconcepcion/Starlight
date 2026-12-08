#pragma once
#include "core/gpu_runtime.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "starlight/ops/linear.h"
#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

[[nodiscard]] std::size_t fp8_linear_workspace_capacity_bytes(std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              LinearPolicy policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

void fp8_dispatch(const Tensor& x, const Weight& weight, Tensor& out, LinearPolicy policy,
                  WorkspaceArena* workspace, GpuStream stream);

}
