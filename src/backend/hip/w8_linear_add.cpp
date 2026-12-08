#include "ops/linear_add/w8/w8_linear_add_plan.h"

#include "core/device.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kGroupSize = 32;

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

__global__ void w8_linear_add_kernel(const std::uint16_t* __restrict__ x,
                                     const std::int8_t* __restrict__ codes,
                                     const std::uint16_t* __restrict__ scales,
                                     std::uint16_t* __restrict__ residual, int rows, int cols,
                                     int k) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= rows || col >= cols) { return; }

    const int groups = k / kGroupSize;
    float acc = 0.0f;
    for (int kk = tid; kk < k; kk += blockDim.x) {
        const int group = kk / kGroupSize;
        const float scale =
            __half2float(__ushort_as_half(scales[static_cast<std::int64_t>(row) * groups +
                                           group]));
        const float wv =
            static_cast<float>(codes[static_cast<std::int64_t>(row) * k + kk]) * scale;
        const float xv = bf16_to_float(x[static_cast<std::int64_t>(kk) +
                                         static_cast<std::int64_t>(k) * col]);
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

void launch_generic(const Tensor& x, const Weight& w, Tensor& residual, GpuStream stream) {
    hipLaunchKernelGGL(w8_linear_add_kernel,
                       dim3(static_cast<unsigned>(residual.ne[0]),
                            static_cast<unsigned>(residual.ne[1])),
                       dim3(256), 0, stream, static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::int8_t*>(w.qdata),
                       static_cast<const std::uint16_t*>(w.scales),
                       static_cast<std::uint16_t*>(residual.data), residual.ne[0], residual.ne[1],
                       x.ne[0]);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}

const char* w8_linear_add_schedule_name(W8LinearAddScheduleId) noexcept {
    return "linear_add.w8.hip.generic";
}

bool w8_linear_add_schedule_uses_mma(W8LinearAddScheduleId) noexcept {
    return false;
}

bool w8_linear_add_admits(const W8LinearAddProblem& problem) noexcept {
    return problem.rows == 2048 && (problem.k == 4096 || problem.k == 6144) &&
           problem.padded_k == problem.k && problem.cols > 0;
}

W8LinearAddPlan w8_linear_add_resolve_plan(const W8LinearAddProblem& problem) {
    if (!w8_linear_add_admits(problem)) {
        throw std::invalid_argument("HIP W8 linear_add: problem is not admitted");
    }
    return {W8LinearAddScheduleId::DecodeR16};
}

void w8_linear_add_execute_plan(const W8LinearAddPlan&, const Tensor& x, const Weight& w,
                                Tensor& residual_out, GpuStream stream) {
    launch_generic(x, w, residual_out, stream);
}

void w8_linear_add_dispatch(const Tensor& x, const Weight& w, Tensor& residual_out,
                            GpuStream stream) {
    w8_linear_add_execute_plan(
        w8_linear_add_resolve_plan({residual_out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]}), x,
        w, residual_out, stream);
}

}
