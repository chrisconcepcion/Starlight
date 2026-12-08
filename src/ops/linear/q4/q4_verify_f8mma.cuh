#pragma once
#include "ops/linear/q4/q4_verify_f8mma_config.h"
#include "ops/common/mma.cuh"
#include "ops/linear/q4/q4_rowsplit_storage.cuh"
#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace starlight::ops::detail {

__constant__ std::uint8_t kQ4NibE4M3[16] = {
    0x00, 0x38, 0x40, 0x44, 0x48, 0x4A, 0x4C, 0x4E,
    0xD0, 0xCE, 0xCC, 0xCA, 0xC8, 0xC4, 0xC0, 0xB8,
};

__device__ __forceinline__ std::uint32_t q4_nib4_to_e4m3(std::uint32_t two_bytes,
                                                         const std::uint8_t* lut) {
    return std::uint32_t(lut[(two_bytes      ) & 0xFu])       |
           std::uint32_t(lut[(two_bytes >>  4) & 0xFu]) <<  8 |
           std::uint32_t(lut[(two_bytes >>  8) & 0xFu]) << 16 |
           std::uint32_t(lut[(two_bytes >> 12) & 0xFu]) << 24;
}

__global__ void q4_xf8s_stage_x_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t k,
                                        std::int32_t t, std::uint8_t* __restrict__ e0,
                                        std::uint8_t* __restrict__ e1,
                                        std::uint8_t* __restrict__ xb,
                                        std::uint32_t* __restrict__ underflow) {
    const int task = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int nblk = static_cast<int>(k) >> 5;
    const int total = 8 * nblk;
    if (task >= total) { return; }
    const int col = task / nblk, b = task % nblk;
    std::uint8_t* d0 = e0 + static_cast<std::int64_t>(col) * k + (b << 5);
    std::uint8_t* d1 = e1 + static_cast<std::int64_t>(col) * k + (b << 5);
    if (col >= t) {
        d0[lane] = 0u; d1[lane] = 0u;
        if (lane == 0) { xb[(col * nblk) + b] = 0u; }
        return;
    }
    const __nv_bfloat16* src = x + static_cast<std::int64_t>(col) * k + (b << 5);
    const float v  = __bfloat162float(src[lane]);
    const float av = fabsf(v);
    float amax = av;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    int p;
    if (amax == 0.0f) {
        d0[lane] = 0u; d1[lane] = 0u;
        if (lane == 0) { xb[col * nblk + b] = 0u; }
        return;
    }
    int e448;
    const float m = std::frexp(amax / 448.0f, &e448);
    p = (m == 0.5f) ? e448 - 1 : e448;
    if (p < -127) { if (lane == 0 && underflow != nullptr) { atomicAdd(underflow, 1u); } p = -127; }
    const float s = std::ldexp(1.0f, p);
    const float u = v / s;
    const __nv_fp8_e4m3 f0{u};
    const float e0f = static_cast<float>(f0);
    const float r   = u - e0f;
    const __nv_fp8_e4m3 f1{r * 16.0f};
    d0[lane] = f0.__x;
    d1[lane] = f1.__x;
    if (lane == 0) { xb[col * nblk + b] = static_cast<std::uint8_t>(p + 127); }
}

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) q4_verify_f8mma_kernel(
    const std::uint8_t* __restrict__ e0, const std::uint8_t* __restrict__ e1,
    const std::uint8_t* __restrict__ xb, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    std::int32_t out_ld, std::int32_t rows, std::int32_t k, std::int32_t cols,
    std::int32_t padded_groups) {
    __shared__ std::uint8_t lut[16];
    if (threadIdx.x < 16) { lut[threadIdx.x] = kQ4NibE4M3[threadIdx.x]; }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * WARPS + warp) * 16;
    if (row0 >= rows) { return; }
    const int nblk = static_cast<int>(k) >> 5;

    const std::uint8_t* cbase0 = codes + static_cast<std::int64_t>(row0 + (lane >> 2)) *
                                                 padded_groups * 32;
    const std::uint8_t* cbase1 = codes + static_cast<std::int64_t>(row0 + 8 + (lane >> 2)) *
                                                 padded_groups * 32;
    const std::uint8_t* sp0 = scales + static_cast<std::int64_t>(row0 + (lane >> 2)) *
                                         padded_groups * 2;
    const std::uint8_t* sp1 = scales + static_cast<std::int64_t>(row0 + 8 + (lane >> 2)) *
                                         padded_groups * 2;
    const std::uint8_t* b0e0 = e0 + static_cast<std::int64_t>(lane >> 2) * k + (lane & 3) * 4;
    const std::uint8_t* b0e1 = e1 + static_cast<std::int64_t>(lane >> 2) * k + (lane & 3) * 4;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    const int ksteps = static_cast<int>(k) >> 5;
    const std::int32_t q = (lane & 3) * 2;
    for (int s = 0; s < ksteps; ++s) {
        const std::uint32_t a0 = q4_nib4_to_e4m3(*reinterpret_cast<const std::uint16_t*>(
                                       cbase0 + s * 16 + q), lut);
        const std::uint32_t a1 = q4_nib4_to_e4m3(*reinterpret_cast<const std::uint16_t*>(
                                       cbase1 + s * 16 + q), lut);
        const std::uint32_t a2 = q4_nib4_to_e4m3(*reinterpret_cast<const std::uint16_t*>(
                                       cbase0 + s * 16 + 8 + q), lut);
        const std::uint32_t a3 = q4_nib4_to_e4m3(*reinterpret_cast<const std::uint16_t*>(
                                       cbase1 + s * 16 + 8 + q), lut);
        const std::uint32_t be0_0 = *reinterpret_cast<const std::uint32_t*>(b0e0 + s * 32);
        const std::uint32_t be0_1 = *reinterpret_cast<const std::uint32_t*>(b0e0 + s * 32 + 16);
        const std::uint32_t be1_0 = *reinterpret_cast<const std::uint32_t*>(b0e1 + s * 32);
        const std::uint32_t be1_1 = *reinterpret_cast<const std::uint32_t*>(b0e1 + s * 32 + 16);
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        mma_fp8_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, be0_0, be0_1);
        mma_fp8_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, be1_0, be1_1);
        const int g = s >> 1;
        const float w0 = __half2float(*reinterpret_cast<const __half*>(sp0 + g * 2));
        const float w1 = __half2float(*reinterpret_cast<const __half*>(sp1 + g * 2));
        const int cc = (lane & 3) * 2;
        const float x0 = std::ldexp(1.0f,
            static_cast<int>(xb[static_cast<std::int64_t>(cc      ) * nblk + s]) - 127);
        const float x1 = std::ldexp(1.0f,
            static_cast<int>(xb[static_cast<std::int64_t>(cc + 1) * nblk + s]) - 127);
        acc0 = __fmaf_rn(w0 * x0, __fmaf_rn(d0, 0.0625f, c0), acc0);
        acc1 = __fmaf_rn(w0 * x1, __fmaf_rn(d1, 0.0625f, c1), acc1);
        acc2 = __fmaf_rn(w1 * x0, __fmaf_rn(d2, 0.0625f, c2), acc2);
        acc3 = __fmaf_rn(w1 * x1, __fmaf_rn(d3, 0.0625f, c3), acc3);
    }
    const int cl = (lane & 3) * 2;
    const int r0 = row0 + (lane >> 2), r1 = r0 + 8;
    if (r0 < rows) {
        if (cl < cols) { out[static_cast<std::int64_t>(cl) * out_ld + r0] = __float2bfloat16(acc0); }
        if (cl + 1 < cols) { out[static_cast<std::int64_t>(cl + 1) * out_ld + r0] = __float2bfloat16(acc1); }
    }
    if (r1 < rows) {
        if (cl < cols) { out[static_cast<std::int64_t>(cl) * out_ld + r1] = __float2bfloat16(acc2); }
        if (cl + 1 < cols) { out[static_cast<std::int64_t>(cl + 1) * out_ld + r1] = __float2bfloat16(acc3); }
    }
}

}
