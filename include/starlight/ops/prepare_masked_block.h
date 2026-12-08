#pragma once

#include "core/gpu_runtime.h"

#include "core/tensor.h"

#include <cstdint>

namespace starlight::ops {

void prepare_masked_block(const Tensor& anchors, const Tensor& lengths, const Tensor& valid_columns,
                          std::int32_t mask_id, Tensor& ids, Tensor& positions,
                          GpuStream stream);

}
