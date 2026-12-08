#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void sigmoid_gate_mul_launch(const Tensor& gate, Tensor& x, GpuStream stream);

void sigmoid_gate_mul_bf16x8_launch(const Tensor& gate, Tensor& x, int block, GpuStream stream);

}
