#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


#include <cstdint>

namespace starlight::ops {

void fill_i32_positions(Tensor& positions, std::int32_t start, GpuStream stream);

void offset_i32_positions(const Tensor& source, const Tensor& delta, Tensor& destination,
                          GpuStream stream);

}
