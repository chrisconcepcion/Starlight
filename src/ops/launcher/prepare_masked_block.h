#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
#include <cstdint>

namespace starlight::ops::detail {

void prepare_masked_block_launch(const Tensor& anchors, const Tensor& lengths,
                                 const Tensor& valid_columns, std::int32_t mask_id, Tensor& ids,
                                 Tensor& positions, std::int32_t block_size, GpuStream stream);

}
