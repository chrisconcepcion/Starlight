#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace starlight::ops::detail {

void sigmoid_gate_mul_launch(const Tensor& gate, Tensor& x, GpuStream stream);

void sigmoid_gate_mul_bf16x8_launch(const Tensor& gate, Tensor& x, int block, GpuStream stream);

void sigmoid_gate_mul_raw(
    const std::uint16_t* gate,
    std::uint16_t* x,
    std::int64_t n,
    hipStream_t stream);

}
