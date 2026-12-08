#include "ops/launcher/sigmoid_gate_mul.h"
#include "sigmoid_gate_mul.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>

namespace starlight::ops::detail {
namespace {

__device__ __forceinline__
float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);

    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }

    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__
std::uint16_t sigmoid_gate_mul_op(std::uint16_t g_raw, std::uint16_t x_raw) {
    const float g = bf16_to_float(g_raw);
    const float xv = bf16_to_float(x_raw);
    const float sig = 1.0f / (1.0f + expf(-g));
    return float_to_bf16_rne(xv * sig);
}

struct alignas(16) Bf16x8Pack {
    std::uint16_t v[8];
};

__launch_bounds__(256)
__global__
void sigmoid_gate_mul_bf16x8_kernel(
    const Bf16x8Pack* __restrict__ gate,
    Bf16x8Pack* __restrict__ x,
    std::int64_t packs)
{
    const std::int64_t start =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) * blockDim.x;

    for (std::int64_t i = start; i < packs; i += stride) {
        const Bf16x8Pack g = gate[i];
        Bf16x8Pack val = x[i];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            val.v[k] = sigmoid_gate_mul_op(g.v[k], val.v[k]);
        }
        x[i] = val;
    }
}

struct alignas(4) Bf16Pair {
    std::uint16_t x;
    std::uint16_t y;
};

__launch_bounds__(256)
__global__
void sigmoid_gate_mul_pair_kernel(
    const Bf16Pair* __restrict__ gate,
    Bf16Pair* __restrict__ x,
    std::int64_t pairs)
{
    const std::int64_t start =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) * blockDim.x;

    for (std::int64_t i = start; i < pairs; i += stride) {
        const Bf16Pair g = gate[i];
        Bf16Pair val = x[i];
        val.x = sigmoid_gate_mul_op(g.x, val.x);
        val.y = sigmoid_gate_mul_op(g.y, val.y);
        x[i] = val;
    }
}

__launch_bounds__(256)
__global__
void sigmoid_gate_mul_scalar_kernel(
    const std::uint16_t* __restrict__ gate,
    std::uint16_t* __restrict__ x,
    std::int64_t n)
{
    const std::int64_t start =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) * blockDim.x;

    for (std::int64_t i = start; i < n; i += stride) {
        x[i] = sigmoid_gate_mul_op(gate[i], x[i]);
    }
}

}

void sigmoid_gate_mul_bf16x8_launch(
    const Tensor& gate,
    Tensor& x,
    int block,
    GpuStream stream)
{
    const std::int64_t packs = x.numel() / 8;
    if (packs <= 0)
        return;

    constexpr int max_grid = 4096;
    const int grid = static_cast<int>(
        std::min<std::int64_t>(
            max_grid,
            std::max<std::int64_t>(1, (packs + block - 1) / block)));

    hipLaunchKernelGGL(
        sigmoid_gate_mul_bf16x8_kernel,
        dim3(grid),
        dim3(block),
        0,
        stream,
        reinterpret_cast<const Bf16x8Pack*>(gate.data),
        reinterpret_cast<Bf16x8Pack*>(x.data),
        packs);

    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void sigmoid_gate_mul_raw(
    const std::uint16_t* gate,
    std::uint16_t* x,
    std::int64_t n,
    hipStream_t stream)
{
    if (n <= 0 || gate == nullptr || x == nullptr)
        return;

    constexpr int block = 256;
    constexpr int max_grid = 4096;
    const auto gate_addr = reinterpret_cast<std::uintptr_t>(gate);
    const auto x_addr = reinterpret_cast<std::uintptr_t>(x);

    if (((gate_addr | x_addr) & 15ULL) == 0 && (n % 8) == 0) {
        const std::int64_t packs = n / 8;
        const int grid = static_cast<int>(
            std::min<std::int64_t>(
                max_grid,
                std::max<std::int64_t>(1, (packs + block - 1) / block)));

        hipLaunchKernelGGL(
            sigmoid_gate_mul_bf16x8_kernel,
            dim3(grid),
            dim3(block),
            0,
            stream,
            reinterpret_cast<const Bf16x8Pack*>(gate),
            reinterpret_cast<Bf16x8Pack*>(x),
            packs);

        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    if (((gate_addr | x_addr) & 3ULL) == 0 && (n % 2) == 0) {
        const std::int64_t pairs = n / 2;
        const int grid = static_cast<int>(
            std::min<std::int64_t>(
                max_grid,
                std::max<std::int64_t>(1, (pairs + block - 1) / block)));

        hipLaunchKernelGGL(
            sigmoid_gate_mul_pair_kernel,
            dim3(grid),
            dim3(block),
            0,
            stream,
            reinterpret_cast<const Bf16Pair*>(gate),
            reinterpret_cast<Bf16Pair*>(x),
            pairs);

        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    const int grid = static_cast<int>(
        std::min<std::int64_t>(
            max_grid,
            std::max<std::int64_t>(1, (n + block - 1) / block)));

    hipLaunchKernelGGL(
        sigmoid_gate_mul_scalar_kernel,
        dim3(grid),
        dim3(block),
        0,
        stream,
        gate,
        x,
        n);

    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void sigmoid_gate_mul_launch(
    const Tensor& gate,
    Tensor& x,
    GpuStream stream)
{
    const std::int64_t n = x.numel();
    if (n <= 0)
        return;

    sigmoid_gate_mul_raw(
        static_cast<const std::uint16_t*>(gate.data),
        static_cast<std::uint16_t*>(x.data),
        n,
        stream);
}

}
