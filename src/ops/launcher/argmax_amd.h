#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows, GpuStream stream);

}
