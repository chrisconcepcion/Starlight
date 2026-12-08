#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


namespace starlight::ops {

void rope(const Tensor& positions, int rotary_dim, float theta, Tensor& q, Tensor& k,
          GpuStream stream);

void rope(const Tensor& positions, int rotary_dim, float theta, Tensor& x, GpuStream stream);

}
