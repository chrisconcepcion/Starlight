#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void add_bias_launch(const Tensor& bias, Tensor& x, GpuStream stream);

}
