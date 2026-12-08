#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
#include <cstdint>

namespace starlight::ops::detail {

void fill_i32_positions_launch(Tensor& positions, std::int32_t start, GpuStream stream);
void offset_i32_positions_launch(const Tensor& source, const Tensor& delta, Tensor& destination,
                                 GpuStream stream);
void offset_i32_positions_block_launch(const Tensor& source, const Tensor& delta,
                                       Tensor& destination, int block, GpuStream stream);

}
