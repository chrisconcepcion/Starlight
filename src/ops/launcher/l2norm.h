#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void l2norm_launch(const Tensor& x, float eps, Tensor& out, GpuStream stream);

}
