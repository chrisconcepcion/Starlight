#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


namespace starlight::ops {

void residual_add(const Tensor& y, Tensor& x, GpuStream stream);

}
