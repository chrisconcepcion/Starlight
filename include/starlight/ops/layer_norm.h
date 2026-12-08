#pragma once

#include "core/gpu_runtime.h"

#include "core/tensor.h"

namespace starlight::ops {

void layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps, Tensor& out,
                GpuStream stream);

}
