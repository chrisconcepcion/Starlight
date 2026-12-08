#pragma once

#include "core/tensor.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

namespace starlight::hip_backend::ops {

void rmsnorm_offset_bf16_config(
    const hip_bfloat16* x,
    const hip_bfloat16* weight,
    hip_bfloat16* out,
    int d,
    int rows,
    float eps,
    hipStream_t stream,
    int block_size);

void rmsnorm_offset_bf16(
    const hip_bfloat16* x,
    const hip_bfloat16* weight,
    hip_bfloat16* out,
    int d,
    int rows,
    float eps,
    hipStream_t stream);

void rmsnorm_bf16_scalar_reference(
    const hip_bfloat16* x,
    const hip_bfloat16* weight,
    hip_bfloat16* out,
    int d,
    int rows,
    float eps,
    bool unit_offset,
    hipStream_t stream);

}

namespace starlight::ops {

void rmsnorm(
    const Tensor& x,
    const Tensor& weight,
    float eps,
    bool unit_offset,
    Tensor& out,
    hipStream_t stream);

}
