#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void cast_fp32_to_bf16_launch(const Tensor& source, Tensor& destination, GpuStream stream);

}
