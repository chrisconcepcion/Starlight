#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


namespace starlight::ops {

void sigmoid_mul(const Tensor& gate, Tensor& x, GpuStream stream);

}
