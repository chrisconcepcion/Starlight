#include "ops/linear_pair/w8/w8_pair_plan.h"

#include "core/device.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace starlight::ops::detail {
namespace {

constexpr int kBlock = 256;

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ float fp16_to_float(std::uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

__global__ void w8_pair_hip_kernel(const std::uint16_t* __restrict__ x,
                                   const std::uint8_t* __restrict__ first_codes,
                                   const std::uint16_t* __restrict__ first_scales,
                                   const std::uint8_t* __restrict__ second_codes,
                                   const std::uint16_t* __restrict__ second_scales,
                                   std::uint16_t* __restrict__ first_out,
                                   std::uint16_t* __restrict__ second_out, int k, int cols,
                                   int groups_per_row) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    const bool second = blockIdx.z != 0;

    const std::uint8_t* codes = second ? second_codes : first_codes;
    const std::uint16_t* scales = second ? second_scales : first_scales;

    float sum = 0.0f;
    for (int kk = static_cast<int>(threadIdx.x); kk < k; kk += kBlock) {
        const int g = kk / 32;
        const int lane = kk - g * 32;
        const std::int64_t weight_index =
            (static_cast<std::int64_t>(row) * groups_per_row + g) * 32 + lane;
        const auto code = static_cast<std::int8_t>(codes[weight_index]);
        const float scale =
            fp16_to_float(scales[static_cast<std::int64_t>(row) * groups_per_row + g]);
        const float xv = bf16_to_float(x[static_cast<std::int64_t>(col) * k + kk]);
        sum = fmaf(xv, static_cast<float>(code) * scale, sum);
    }

    __shared__ float partial[kBlock];
    partial[threadIdx.x] = sum;
    __syncthreads();

    for (int offset = kBlock / 2; offset > 0; offset >>= 1) {
        if (static_cast<int>(threadIdx.x) < offset) {
            partial[threadIdx.x] += partial[threadIdx.x + offset];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        std::uint16_t* out = second ? second_out : first_out;
        out[static_cast<std::int64_t>(col) * 1024 + row] = float_to_bf16_rne(partial[0]);
    }
}

}

void w8_pair_dispatch(const Tensor& x, const Weight& first_weight, const Weight& second_weight,
                      Tensor& first_out, Tensor& second_out, GpuStream stream) {
    const int k = x.ne[0];
    const int cols = x.ne[1];
    const int groups_per_row = first_weight.padded_shape[1] / 32;

    hipLaunchKernelGGL(w8_pair_hip_kernel, dim3(1024, cols, 2), dim3(kBlock), 0, stream,
                       static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::uint8_t*>(first_weight.qdata),
                       static_cast<const std::uint16_t*>(first_weight.scales),
                       static_cast<const std::uint8_t*>(second_weight.qdata),
                       static_cast<const std::uint16_t*>(second_weight.scales),
                       static_cast<std::uint16_t*>(first_out.data),
                       static_cast<std::uint16_t*>(second_out.data), k, cols, groups_per_row);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
