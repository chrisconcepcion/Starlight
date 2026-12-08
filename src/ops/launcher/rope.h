#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void rope_launch(const Tensor& positions, int rotary_dim, float theta, Tensor& q, Tensor& k,
                 GpuStream stream);

void rope_single_launch(const Tensor& positions, int rotary_dim, float theta, Tensor& x,
                        GpuStream stream);

}
