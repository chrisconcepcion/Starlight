#include "starlight/ops/gated_rmsnorm.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops {
namespace {

constexpr int D = 128;
constexpr int HEADS = 48;
constexpr int kWave = 32;

__device__ __forceinline__
float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(
        static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t u = __float_as_uint(x);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>(
            (u >> 16) | 0x0040U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__
float silu(float x) {
    return x / (1.0f + expf(-x));
}

struct alignas(4) Bf16Pair {
    std::uint16_t x;
    std::uint16_t y;
};

__global__
void gated_rmsnorm_wave_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint16_t* __restrict__ weight,
    const std::uint16_t* __restrict__ z,
    std::uint16_t* __restrict__ out,
    float eps)
{
    const int item = int(blockIdx.x);
    const int lane = int(threadIdx.x);

    const std::int64_t base =
        std::int64_t(item) * D;

    const auto* x_pairs =
        reinterpret_cast<const Bf16Pair*>(x + base);
    const auto* z_pairs =
        reinterpret_cast<const Bf16Pair*>(z + base);
    const auto* w_pairs =
        reinterpret_cast<const Bf16Pair*>(weight);
    auto* out_pairs =
        reinterpret_cast<Bf16Pair*>(out + base);

    const Bf16Pair x_lo = x_pairs[lane];
    const Bf16Pair x_hi = x_pairs[kWave + lane];

    const float e0 = bf16_to_float(x_lo.x);
    const float e1 = bf16_to_float(x_lo.y);
    const float e2 = bf16_to_float(x_hi.x);
    const float e3 = bf16_to_float(x_hi.y);

    float p = e0 * e0 + e2 * e2;
    float q = e1 * e1 + e3 * e3;

    p += __shfl_down(p, 16);
    q += __shfl_down(q, 16);
    p += __shfl_down(p, 8);
    q += __shfl_down(q, 8);
    p += __shfl_down(p, 4);
    q += __shfl_down(q, 4);
    p += __shfl_down(p, 2);
    q += __shfl_down(q, 2);
    p += __shfl_down(p, 1);
    q += __shfl_down(q, 1);

    const float total = __shfl(p + q, 0);

    const float inv =
        rsqrtf(total / float(D) + eps);

    const Bf16Pair w_lo = w_pairs[lane];
    const Bf16Pair w_hi = w_pairs[kWave + lane];
    const Bf16Pair z_lo = z_pairs[lane];
    const Bf16Pair z_hi = z_pairs[kWave + lane];

    Bf16Pair o_lo;
    o_lo.x = float_to_bf16_rne(
        e0 * inv * bf16_to_float(w_lo.x) *
        silu(bf16_to_float(z_lo.x)));
    o_lo.y = float_to_bf16_rne(
        e1 * inv * bf16_to_float(w_lo.y) *
        silu(bf16_to_float(z_lo.y)));
    out_pairs[lane] = o_lo;

    Bf16Pair o_hi;
    o_hi.x = float_to_bf16_rne(
        e2 * inv * bf16_to_float(w_hi.x) *
        silu(bf16_to_float(z_hi.x)));
    o_hi.y = float_to_bf16_rne(
        e3 * inv * bf16_to_float(w_hi.y) *
        silu(bf16_to_float(z_hi.y)));
    out_pairs[kWave + lane] = o_hi;
}

}

void gated_rmsnorm(
    const Tensor& x,
    const Tensor& weight,
    const Tensor& z,
    float eps,
    Tensor& out,
    GpuStream stream)
{
    if (x.dtype != DType::BF16 ||
        weight.dtype != DType::BF16 ||
        z.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument(
            "HIP gated_rmsnorm requires BF16");
    }

    if (x.ne[0] != D ||
        x.ne[1] != HEADS ||
        x.ne[2] <= 0 ||
        weight.ne[0] != D ||
        weight.ne[1] != 1 ||
        z.ne[0] != D ||
        z.ne[1] != HEADS ||
        z.ne[2] != x.ne[2] ||
        out.ne[0] != D ||
        out.ne[1] != HEADS ||
        out.ne[2] != x.ne[2]) {
        throw std::invalid_argument(
            "HIP gated_rmsnorm requires Qwen27 [128,48,T]");
    }

    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument(
            "HIP gated_rmsnorm eps must be positive and finite");
    }

    hipLaunchKernelGGL(
        gated_rmsnorm_wave_kernel,
        dim3(HEADS * x.ne[2]),
        dim3(kWave),
        0,
        stream,
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint16_t*>(weight.data),
        static_cast<const std::uint16_t*>(z.data),
        static_cast<std::uint16_t*>(out.data),
        eps);

    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
