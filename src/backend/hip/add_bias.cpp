#include "ops/launcher/add_bias.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>

namespace starlight::ops::detail {
namespace {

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

__global__ void add_bias_hip_kernel(const std::uint16_t* __restrict__ bias,
                                    std::uint16_t* __restrict__ x, std::int32_t d,
                                    std::int64_t n) {
    const std::int64_t start =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const std::int32_t col = static_cast<std::int32_t>(i % d);
        x[i] = float_to_bf16_rne(bf16_to_float(x[i]) + bf16_to_float(bias[col]));
    }
}

}

void add_bias_launch(const Tensor& bias, Tensor& x, GpuStream stream) {
    (void)bias;
    const std::int64_t n = x.numel();
    if (n <= 0) { return; }
    if (n > std::numeric_limits<std::int64_t>::max() / 1) { return; }

    constexpr int block    = 256;
    constexpr int max_grid = 4096;
    std::int64_t grid64    = (n + block - 1) / block;
    if (grid64 > max_grid) { grid64 = max_grid; }

    hipLaunchKernelGGL(add_bias_hip_kernel, dim3(static_cast<unsigned>(grid64)), dim3(block), 0,
                       stream, static_cast<const std::uint16_t*>(bias.data),
                       static_cast<std::uint16_t*>(x.data), x.ne[0], n);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
