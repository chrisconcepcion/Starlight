#include "ops/launcher/silu_and_mul.h"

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

__global__ void silu_and_mul_hip_kernel(const std::uint8_t* __restrict__ gate_bytes,
                                        const std::uint8_t* __restrict__ up_bytes,
                                        std::uint16_t* __restrict__ out, std::int64_t n,
                                        std::int32_t d0, std::int32_t d1, std::int32_t d2,
                                        std::int64_t gnb0, std::int64_t gnb1, std::int64_t gnb2,
                                        std::int64_t gnb3, std::int64_t unb0, std::int64_t unb1,
                                        std::int64_t unb2, std::int64_t unb3) {
    const std::int64_t start =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t plane01 = static_cast<std::int64_t>(d0) * d1;
    for (std::int64_t i = start; i < n; i += stride) {
        const std::int32_t i0 = static_cast<std::int32_t>(i % d0);
        const std::int64_t q1 = i / d0;
        const std::int32_t i1 = static_cast<std::int32_t>(q1 % d1);
        const std::int64_t q2 = i / plane01;
        const std::int32_t i2 = static_cast<std::int32_t>(q2 % d2);
        const std::int32_t i3 = static_cast<std::int32_t>(q2 / d2);
        const auto* gate_ptr = reinterpret_cast<const std::uint16_t*>(
            gate_bytes + i0 * gnb0 + i1 * gnb1 + i2 * gnb2 + i3 * gnb3);
        const auto* up_ptr = reinterpret_cast<const std::uint16_t*>(
            up_bytes + i0 * unb0 + i1 * unb1 + i2 * unb2 + i3 * unb3);
        const float g = bf16_to_float(*gate_ptr);
        const float u = bf16_to_float(*up_ptr);
        const float silu = g / (1.0f + expf(-g));
        out[i] = float_to_bf16_rne(silu * u);
    }
}

}

void silu_and_mul_launch(const Tensor& gate, const Tensor& up, Tensor& out, GpuStream stream) {
    const std::int64_t n = out.numel();
    if (n <= 0) { return; }

    constexpr int block = 256;
    constexpr int max_grid = 4096;
    std::int64_t grid64 = (n + block - 1) / block;
    if (grid64 > max_grid) { grid64 = max_grid; }

    hipLaunchKernelGGL(silu_and_mul_hip_kernel, dim3(static_cast<unsigned>(grid64)), dim3(block),
                       0, stream, static_cast<const std::uint8_t*>(gate.data),
                       static_cast<const std::uint8_t*>(up.data),
                       static_cast<std::uint16_t*>(out.data), n, gate.ne[0], gate.ne[1],
                       gate.ne[2], gate.nb[0], gate.nb[1], gate.nb[2], gate.nb[3], up.nb[0],
                       up.nb[1], up.nb[2], up.nb[3]);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
