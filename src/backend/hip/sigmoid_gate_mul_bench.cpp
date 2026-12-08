#include "core/device.h"
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

__device__ __forceinline__
float dev_bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t dev_float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

static inline float host_bf16_to_float(std::uint16_t x) {
    std::uint32_t u = static_cast<std::uint32_t>(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline std::uint16_t host_float_to_bf16(float x) {
    std::uint32_t bits;
    std::memcpy(&bits, &x, 4);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__
std::uint16_t sigmoid_gate_mul_op(std::uint16_t g_raw, std::uint16_t x_raw) {
    const float g = dev_bf16_to_float(g_raw);
    const float xv = dev_bf16_to_float(x_raw);
    const float sig = 1.0f / (1.0f + expf(-g));
    return dev_float_to_bf16_rne(xv * sig);
}

struct alignas(4) Bf16Pair {
    std::uint16_t x;
    std::uint16_t y;
};

template <int Block>
__global__
void sigmoid_gate_mul_pair_kernel(
    const Bf16Pair* __restrict__ gate,
    Bf16Pair* __restrict__ x,
    std::int64_t pairs)
{
    const std::int64_t start =
        static_cast<std::int64_t>(blockIdx.x) * Block + threadIdx.x;
    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) * Block;

    for (std::int64_t i = start; i < pairs; i += stride) {
        const Bf16Pair g = gate[i];
        Bf16Pair v = x[i];
        v.x = sigmoid_gate_mul_op(g.x, v.x);
        v.y = sigmoid_gate_mul_op(g.y, v.y);
        x[i] = v;
    }
}

template <int Block>
__global__
void sigmoid_gate_mul_pair2_kernel(
    const Bf16Pair* __restrict__ gate,
    Bf16Pair* __restrict__ x,
    std::int64_t pairs)
{
    const std::int64_t tid =
        static_cast<std::int64_t>(blockIdx.x) * Block + threadIdx.x;
    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) * Block * 2;

    for (std::int64_t i = tid * 2; i < pairs; i += stride) {
        const Bf16Pair g0 = gate[i];
        Bf16Pair v0 = x[i];
        v0.x = sigmoid_gate_mul_op(g0.x, v0.x);
        v0.y = sigmoid_gate_mul_op(g0.y, v0.y);
        x[i] = v0;

        if (i + 1 < pairs) {
            const Bf16Pair g1 = gate[i + 1];
            Bf16Pair v1 = x[i + 1];
            v1.x = sigmoid_gate_mul_op(g1.x, v1.x);
            v1.y = sigmoid_gate_mul_op(g1.y, v1.y);
            x[i + 1] = v1;
        }
    }
}

template <typename F>
float run_bench(F&& func, hipStream_t stream) {
    constexpr int warmup = 50;
    constexpr int iters = 1000;
    for (int i = 0; i < warmup; ++i) func(stream);

    hipEvent_t start{}, stop{};
    STARLIGHT_GPU_CHECK(hipEventCreate(&start));
    STARLIGHT_GPU_CHECK(hipEventCreate(&stop));
    STARLIGHT_GPU_CHECK(hipEventRecord(start, stream));
    for (int i = 0; i < iters; ++i) func(stream);
    STARLIGHT_GPU_CHECK(hipEventRecord(stop, stream));
    STARLIGHT_GPU_CHECK(hipEventSynchronize(stop));

    float ms = 0.0f;
    STARLIGHT_GPU_CHECK(hipEventElapsedTime(&ms, start, stop));
    STARLIGHT_GPU_CHECK(hipEventDestroy(start));
    STARLIGHT_GPU_CHECK(hipEventDestroy(stop));
    return (ms * 1000.0f) / static_cast<float>(iters);
}

}

int main() {
    hipStream_t stream;
    STARLIGHT_GPU_CHECK(hipStreamCreate(&stream));

    constexpr int D = 5120;
    for (int t : {1, 2, 4, 8, 16}) {
        const std::int64_t N = static_cast<std::int64_t>(D) * t;
        const std::int64_t pairs = N / 2;

        std::uint16_t* d_gate = nullptr;
        std::uint16_t* d_x = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&d_gate, N * sizeof(std::uint16_t)));
        STARLIGHT_GPU_CHECK(hipMalloc(&d_x, N * sizeof(std::uint16_t)));

        int grid_p1 = static_cast<int>(std::min<std::int64_t>(4096, (pairs + 255) / 256));
        int grid_p2 = static_cast<int>(std::min<std::int64_t>(4096, ((pairs / 2) + 255) / 256));

        float t_p1 = run_bench([&](hipStream_t s) {
            hipLaunchKernelGGL((sigmoid_gate_mul_pair_kernel<256>), dim3(grid_p1), dim3(256), 0, s,
                               reinterpret_cast<const Bf16Pair*>(d_gate), reinterpret_cast<Bf16Pair*>(d_x), pairs);
        }, stream);

        float t_p2 = run_bench([&](hipStream_t s) {
            hipLaunchKernelGGL((sigmoid_gate_mul_pair2_kernel<256>), dim3(grid_p2), dim3(256), 0, s,
                               reinterpret_cast<const Bf16Pair*>(d_gate), reinterpret_cast<Bf16Pair*>(d_x), pairs);
        }, stream);

        std::printf("T=%2d: Pair1 (256)=%.3f us, Pair2 (256)=%.3f us\n", t, t_p1, t_p2);

        STARLIGHT_GPU_CHECK(hipFree(d_gate));
        STARLIGHT_GPU_CHECK(hipFree(d_x));
    }

    STARLIGHT_GPU_CHECK(hipStreamDestroy(stream));
    return 0;
}
