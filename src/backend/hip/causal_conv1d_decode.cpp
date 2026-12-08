#include "ops/launcher/causal_conv1d.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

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

__global__
void causal_conv1d_decode_hip_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint16_t* __restrict__ weight,
    const std::uint16_t* __restrict__ state_in,
    std::uint16_t* __restrict__ state_out,
    std::uint16_t* __restrict__ out,
    int C)
{
    const int c =
        int(blockIdx.x) * int(blockDim.x) +
        int(threadIdx.x);

    if (c >= C)
        return;

    const std::uint16_t s0 = state_in[c];
    const std::uint16_t s1 = state_in[C + c];
    const std::uint16_t s2 = state_in[2 * C + c];
    const std::uint16_t x0 = x[c];

    float acc = 0.0f;

    acc +=
        bf16_to_float(weight[c]) *
        bf16_to_float(s0);

    acc +=
        bf16_to_float(weight[C + c]) *
        bf16_to_float(s1);

    acc +=
        bf16_to_float(weight[2 * C + c]) *
        bf16_to_float(s2);

    acc +=
        bf16_to_float(weight[3 * C + c]) *
        bf16_to_float(x0);

    out[c] =
        float_to_bf16_rne(
            silu(acc));

    state_out[c]       = s1;
    state_out[C + c]   = s2;
    state_out[2*C + c] = x0;
}

}

void causal_conv1d_decode_launch(
    const Tensor& x,
    const Tensor& weight,
    const Tensor& conv_state_in,
    Tensor& conv_state_out,
    Tensor& out,
    GpuStream stream)
{
    const int C = x.ne[0];

    if (x.dtype != DType::BF16 ||
        weight.dtype != DType::BF16 ||
        conv_state_in.dtype != DType::BF16 ||
        conv_state_out.dtype != DType::BF16 ||
        out.dtype != DType::BF16 ||
        x.ne[1] != 1 ||
        weight.ne[0] != C ||
        weight.ne[1] != 4 ||
        conv_state_in.ne[0] != C ||
        conv_state_in.ne[1] != 3 ||
        conv_state_out.ne[0] != C ||
        conv_state_out.ne[1] != 3 ||
        out.ne[0] != C ||
        out.ne[1] != 1) {
        throw std::invalid_argument(
            "HIP causal_conv1d decode: invalid T=1 geometry");
    }

    constexpr int block = 256;
    const int grid =
        (C + block - 1) / block;

    hipLaunchKernelGGL(
        causal_conv1d_decode_hip_kernel,
        dim3(grid),
        dim3(block),
        0,
        stream,
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint16_t*>(weight.data),
        static_cast<const std::uint16_t*>(conv_state_in.data),
        static_cast<std::uint16_t*>(conv_state_out.data),
        static_cast<std::uint16_t*>(out.data),
        C);

    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
