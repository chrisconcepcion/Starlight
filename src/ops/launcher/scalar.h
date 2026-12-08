#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
#include <cstdint>

namespace starlight::ops::detail {

void set_i32_scalar_launch(Tensor& destination, std::int32_t value, GpuStream stream);
void assign_i32_scalar_launch(const Tensor& source, Tensor& destination, GpuStream stream);
void add_i32_scalars_launch(const Tensor& lhs, const Tensor& rhs, Tensor& destination,
                            GpuStream stream);
void increment_i32_scalar_launch(Tensor& scalar, GpuStream stream);
void increment_i64_scalar_launch(Tensor& scalar, GpuStream stream);

}
