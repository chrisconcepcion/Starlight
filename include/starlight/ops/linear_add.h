#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "core/gpu_runtime.h"
#include "starlight/ops/linear.h"


#include <cstddef>
#include <cstdint>

namespace starlight::ops {

[[nodiscard]] std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

[[nodiscard]] std::size_t linear_add_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                              std::int32_t input_rows,
                                                              LinearPolicy policy,
                                                              std::int32_t min_tokens,
                                                              std::int32_t max_tokens);

void linear_add(const Tensor& x, const Weight& w, Tensor& residual, WorkspaceArena& ws,
                GpuStream stream);

void linear_add(const Tensor& x, const Weight& w, Tensor& residual, LinearPolicy policy,
                WorkspaceArena& ws, GpuStream stream);

}
