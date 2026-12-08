#include "ops/launcher/gelu.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdint>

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

__device__ __forceinline__ float gelu_exact(float value) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    return 0.5f * value * (1.0f + erff(value * kInvSqrt2));
}

__device__ __forceinline__ float gelu_tanh(float value) {
    constexpr float kSqrt2Pi = 0.79788456080286535588f;
    return 0.5f * value *
           (1.0f + tanhf(kSqrt2Pi * (value + 0.044715f * value * value * value)));
}

template <bool Tanh>
__global__ void gelu_hip_kernel(std::uint16_t* x, std::int64_t n) {
    const std::int64_t start =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const float value = bf16_to_float(x[i]);
        x[i] = float_to_bf16_rne(Tanh ? gelu_tanh(value) : gelu_exact(value));
    }
}

}

void gelu_launch(Tensor& x, GeluMode mode, GpuStream stream) {
    const std::int64_t n = x.numel();
    if (n <= 0) { return; }

    constexpr int block = 256;
    constexpr int max_grid = 4096;
    std::int64_t grid64 = (n + block - 1) / block;
    if (grid64 > max_grid) { grid64 = max_grid; }

    if (mode == GeluMode::Tanh) {
        hipLaunchKernelGGL(gelu_hip_kernel<true>, dim3(static_cast<unsigned>(grid64)),
                           dim3(block), 0, stream, static_cast<std::uint16_t*>(x.data), n);
    } else {
        hipLaunchKernelGGL(gelu_hip_kernel<false>, dim3(static_cast<unsigned>(grid64)),
                           dim3(block), 0, stream, static_cast<std::uint16_t*>(x.data), n);
    }
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
