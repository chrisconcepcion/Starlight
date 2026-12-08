#pragma once

#include "core/tensor.h"

#include <hip/hip_runtime.h>

namespace starlight::hip_backend::ops {

constexpr int kQlowG64MaxTokens = 16;

bool qlow_g64_eligible(int bits, const void* qdata, const void* scales, const void* x_bf16, int n, int k);

void q3g64_gemv_batch(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* out_bf16,
    int n,
    int k,
    int t,
    hipStream_t stream);

void q2g64_gemv_batch(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* out_bf16,
    int n,
    int k,
    int t,
    hipStream_t stream);

}
