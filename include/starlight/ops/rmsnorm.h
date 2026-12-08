#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


namespace starlight::ops {

void rmsnorm(const Tensor& x, const Tensor& weight, float eps, bool unit_offset, Tensor& out,
             GpuStream stream);

}
