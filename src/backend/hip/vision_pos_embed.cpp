#include "ops/launcher/vision_pos_embed.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <algorithm>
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

__global__ void vision_pos_embed_add_hip_kernel(const std::uint16_t* __restrict__ table,
                                                const std::int32_t* __restrict__ indices,
                                                const float* __restrict__ weights,
                                                std::uint16_t* __restrict__ x, std::int32_t d,
                                                std::int32_t table_rows, std::int64_t n) {
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t linear = start; linear < n; linear += stride) {
        const std::int32_t row   = static_cast<std::int32_t>(linear % d);
        const std::int64_t patch = linear / d;
        float position           = 0.0f;
#pragma unroll
        for (int corner = 0; corner < 4; ++corner) {
            const std::int64_t control = patch * 4 + corner;
            const std::int32_t index   = indices[control];
            if (index >= 0 && index < table_rows) {
                position = fmaf(bf16_to_float(table[static_cast<std::int64_t>(index) * d + row]),
                                weights[control], position);
            }
        }
        x[linear] = float_to_bf16_rne(bf16_to_float(x[linear]) + position);
    }
}

}

void vision_pos_embed_add_launch(const Tensor& table, const Tensor& indices, const Tensor& weights,
                                 Tensor& x, GpuStream stream) {
    const std::int64_t n = x.numel();
    if (n <= 0) { return; }
    constexpr int block    = 256;
    constexpr int max_grid = 1 << 20;
    const std::int64_t grid64 =
        std::min<std::int64_t>((n + block - 1) / block, static_cast<std::int64_t>(max_grid));
    hipLaunchKernelGGL(vision_pos_embed_add_hip_kernel, dim3(static_cast<unsigned>(grid64)),
                       dim3(block), 0, stream, static_cast<const std::uint16_t*>(table.data),
                       static_cast<const std::int32_t*>(indices.data),
                       static_cast<const float*>(weights.data),
                       static_cast<std::uint16_t*>(x.data), x.ne[0], table.ne[1], n);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
