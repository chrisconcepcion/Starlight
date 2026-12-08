#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


namespace starlight::ops {

void silu_mul(const Tensor& gate, const Tensor& up, Tensor& out, GpuStream stream);

}
