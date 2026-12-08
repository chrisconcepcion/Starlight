#pragma once

#include "core/gpu_runtime.h"

#include "core/tensor.h"

namespace starlight::ops {

void add_bias(const Tensor& bias, Tensor& x, GpuStream stream);

}
