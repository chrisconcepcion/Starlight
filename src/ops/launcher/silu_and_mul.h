#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void silu_and_mul_launch(const Tensor& gate, const Tensor& up, Tensor& out, GpuStream stream);

}
