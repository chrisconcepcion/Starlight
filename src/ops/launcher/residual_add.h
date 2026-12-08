#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void residual_add_launch(const Tensor& y, Tensor& x, GpuStream stream);

}
