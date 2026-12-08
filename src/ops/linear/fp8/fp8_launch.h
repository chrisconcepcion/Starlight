#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void launch_fp8_decode(const Tensor& x, const Weight& weight, Tensor& out, GpuStream stream);
void launch_fp8_small_t(const Tensor& x, const Weight& weight, Tensor& out, GpuStream stream);
void launch_fp8_vocabulary_a16_mma(const Tensor& x, const Weight& weight, Tensor& out,
                                   GpuStream stream);

}
