#include "ops/launcher/layer_norm.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kBlock = 256;

struct Moments {
    float mean;
    float m2;
    int count;
};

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

__device__ __forceinline__ void update(Moments& moments, float value) {
    ++moments.count;
    const float delta = value - moments.mean;
    moments.mean += delta / static_cast<float>(moments.count);
    moments.m2 += delta * (value - moments.mean);
}

__device__ __forceinline__ Moments merge(Moments a, Moments b) {
    if (b.count == 0) { return a; }
    if (a.count == 0) { return b; }
    const float delta = b.mean - a.mean;
    const int count = a.count + b.count;
    const float ratio = static_cast<float>(b.count) / static_cast<float>(count);
    return Moments{a.mean + delta * ratio,
                   a.m2 + b.m2 + delta * delta *
                                     (static_cast<float>(a.count) *
                                      static_cast<float>(b.count) / static_cast<float>(count)),
                   count};
}

__global__ void layer_norm_hip_kernel(const std::uint16_t* __restrict__ x,
                                      const std::uint16_t* __restrict__ weight,
                                      const std::uint16_t* __restrict__ bias,
                                      std::uint16_t* __restrict__ out, std::int32_t d,
                                      std::int64_t rows, float eps) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }
    const std::int64_t base = row * d;

    Moments local{0.0f, 0.0f, 0};
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += kBlock) {
        update(local, bf16_to_float(x[base + i]));
    }

    __shared__ float means[kBlock];
    __shared__ float m2s[kBlock];
    __shared__ int counts[kBlock];
    means[threadIdx.x] = local.mean;
    m2s[threadIdx.x] = local.m2;
    counts[threadIdx.x] = local.count;
    __syncthreads();

    for (int offset = kBlock / 2; offset > 0; offset >>= 1) {
        if (static_cast<int>(threadIdx.x) < offset) {
            const Moments a{means[threadIdx.x], m2s[threadIdx.x], counts[threadIdx.x]};
            const Moments b{means[threadIdx.x + offset], m2s[threadIdx.x + offset],
                            counts[threadIdx.x + offset]};
            const Moments merged = merge(a, b);
            means[threadIdx.x] = merged.mean;
            m2s[threadIdx.x] = merged.m2;
            counts[threadIdx.x] = merged.count;
        }
        __syncthreads();
    }

    const float mean = means[0];
    const float inv = rsqrtf(m2s[0] / static_cast<float>(d) + eps);
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += kBlock) {
        const float value = (bf16_to_float(x[base + i]) - mean) * inv;
        out[base + i] =
            float_to_bf16_rne(value * bf16_to_float(weight[i]) + bf16_to_float(bias[i]));
    }
}

}

void layer_norm_launch(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps,
                       Tensor& out, GpuStream stream) {
    const std::int64_t rows = x.numel() / x.ne[0];
    if (rows <= 0) { return; }
    if (rows > std::numeric_limits<unsigned>::max()) {
        throw std::overflow_error("layer_norm: launch grid exceeds HIP limit");
    }

    hipLaunchKernelGGL(layer_norm_hip_kernel, dim3(static_cast<unsigned>(rows)), dim3(kBlock), 0,
                       stream, static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::uint16_t*>(weight.data),
                       static_cast<const std::uint16_t*>(bias.data),
                       static_cast<std::uint16_t*>(out.data), x.ne[0], rows, eps);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
