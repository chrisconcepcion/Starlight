#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


#include <cstdint>

namespace starlight::ops {

void set_i32_scalar(Tensor& destination, std::int32_t value, GpuStream stream);
void assign_i32_scalar(const Tensor& source, Tensor& destination, GpuStream stream);
void add_i32_scalars(const Tensor& lhs, const Tensor& rhs, Tensor& destination,
                     GpuStream stream);
void increment_i32_scalar(Tensor& scalar, GpuStream stream);
void increment_i64_scalar(Tensor& scalar, GpuStream stream);

}
