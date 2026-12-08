#include "ops/linear_add/bf16/bf16_linear_add_plan.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040u);
    }
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(bits >> 16);
}

__global__ void bf16_linear_add_kernel(const std::uint16_t* __restrict__ x,
                                       const std::uint16_t* __restrict__ weight,
                                       std::uint16_t* __restrict__ residual, int rows, int cols,
                                       int k) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows || col >= cols) { return; }

    float acc = 0.0f;
    for (int kk = tid; kk < k; kk += blockDim.x) {
        const float xv = bf16_to_float(x[static_cast<std::int64_t>(kk) +
                                         static_cast<std::int64_t>(k) * col]);
        const float wv = bf16_to_float(weight[static_cast<std::int64_t>(row) +
                                             static_cast<std::int64_t>(rows) * kk]);
        acc = fmaf(wv, xv, acc);
    }

    __shared__ float partial[256];
    partial[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        __syncthreads();
    }
    if (tid == 0) {
        const std::int64_t offset = static_cast<std::int64_t>(row) +
                                    static_cast<std::int64_t>(rows) * col;
        residual[offset] = float_to_bf16_rne(bf16_to_float(residual[offset]) + partial[0]);
    }
}

void launch_generic(const Tensor& x, const Weight& weight, Tensor& residual, GpuStream stream) {
    hipLaunchKernelGGL(bf16_linear_add_kernel,
                       dim3(static_cast<unsigned>(residual.ne[0]),
                            static_cast<unsigned>(residual.ne[1])),
                       dim3(256), 0, stream, static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::uint16_t*>(weight.qdata),
                       static_cast<std::uint16_t*>(residual.data), residual.ne[0], residual.ne[1],
                       x.ne[0]);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}

bool bf16_linear_add_admits(std::int32_t output_rows, std::int32_t input_rows,
                            std::int32_t tokens) noexcept {
    return output_rows == 5120 && input_rows == 6144 && tokens > 0;
}

Bf16LinearAddScheduleId bf16_linear_add_select(std::int32_t output_rows,
                                               std::int32_t input_rows, std::int32_t tokens) {
    if (!bf16_linear_add_admits(output_rows, input_rows, tokens)) {
        throw std::invalid_argument("HIP BF16 linear_add: unsupported exact problem");
    }
    return Bf16LinearAddScheduleId::Decode;
}

const char* bf16_linear_add_schedule_name(Bf16LinearAddScheduleId) noexcept {
    return "linear_add.bf16.hip.generic";
}

void bf16_linear_add_decode_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                                   GpuStream stream) {
    launch_generic(x, weight, residual, stream);
}

void bf16_linear_add_small_t_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                                    GpuStream stream) {
    launch_generic(x, weight, residual, stream);
}

void bf16_linear_add_aggregate_mma_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                                          GpuStream stream) {
    launch_generic(x, weight, residual, stream);
}

void bf16_linear_add_mma_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                                GpuStream stream) {
    launch_generic(x, weight, residual, stream);
}

void bf16_linear_add_dispatch(const Tensor& x, const Weight& weight, Tensor& residual,
                              GpuStream stream) {
    launch_generic(x, weight, residual, stream);
}

}
