#pragma once
#include <cuda_bf16.h>

#include <cstdint>

namespace starlight::ops::detail {
__global__ void q4_xf8s_stage_x_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t k,
                                       std::int32_t t, std::uint8_t* __restrict__ e0,
                                       std::uint8_t* __restrict__ e1,
                                       std::uint8_t* __restrict__ xb,
                                       std::uint32_t* __restrict__ underflow);
}
