#include "ops/linear_swiglu/w8/w8_linear_swiglu_plan.h"

#include "core/device.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kK            = 2048;
constexpr int kIntermediate = 6144;
constexpr int kGateUpRows   = 12288;
constexpr int kGroupSize    = 32;
constexpr int kGroupsPerRow = kK / kGroupSize;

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

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void w8_linear_swiglu_kernel(const std::uint16_t* __restrict__ x,
                                        const std::int8_t* __restrict__ codes,
                                        const std::uint16_t* __restrict__ scales,
                                        std::uint16_t* __restrict__ out, int cols) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= kIntermediate || col >= cols) { return; }

    float gate_acc = 0.0f;
    float up_acc   = 0.0f;
    const int up_row = row + kIntermediate;
    for (int kk = tid; kk < kK; kk += blockDim.x) {
        const int group = kk / kGroupSize;
        const float activation =
            bf16_to_float(x[static_cast<std::int64_t>(kk) +
                            static_cast<std::int64_t>(kK) * col]);
        const float gate_scale =
            __half2float(__ushort_as_half(scales[static_cast<std::int64_t>(row) *
                                                   kGroupsPerRow +
                                               group]));
        const float up_scale =
            __half2float(__ushort_as_half(scales[static_cast<std::int64_t>(up_row) *
                                                   kGroupsPerRow +
                                               group]));
        const float gate =
            static_cast<float>(codes[static_cast<std::int64_t>(row) * kK + kk]) * gate_scale;
        const float up =
            static_cast<float>(codes[static_cast<std::int64_t>(up_row) * kK + kk]) * up_scale;
        gate_acc = fmaf(gate, activation, gate_acc);
        up_acc   = fmaf(up, activation, up_acc);
    }

    __shared__ float gate_reduce[256];
    __shared__ float up_reduce[256];
    gate_reduce[tid] = gate_acc;
    up_reduce[tid]   = up_acc;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            gate_reduce[tid] += gate_reduce[tid + stride];
            up_reduce[tid] += up_reduce[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        const float value = silu(gate_reduce[0]) * up_reduce[0];
        out[static_cast<std::int64_t>(row) + static_cast<std::int64_t>(kIntermediate) * col] =
            float_to_bf16_rne(value);
    }
}

bool supported_shape(const W8LinearSwiGluProblem& problem) noexcept {
    return problem.gate_up_rows == kGateUpRows && problem.output_rows == kIntermediate &&
           problem.k == kK && problem.padded_k == kK && problem.cols > 0;
}

void launch_generic_w8_swiglu(const Tensor& x, const Weight& w, Tensor& out, GpuStream stream) {
    const int cols = static_cast<int>(x.ne[1]);
    hipLaunchKernelGGL(w8_linear_swiglu_kernel, dim3(kIntermediate, cols), dim3(256), 0, stream,
                       static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::int8_t*>(w.qdata),
                       static_cast<const std::uint16_t*>(w.scales),
                       static_cast<std::uint16_t*>(out.data), cols);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}

const char* w8_linear_swiglu_schedule_name(W8LinearSwiGluScheduleId schedule) noexcept {
    switch (schedule) {
    case W8LinearSwiGluScheduleId::DecodePairR16:
        return "linear_swiglu.w8.hip.generic";
    case W8LinearSwiGluScheduleId::SplitKMmaExactT:
        return "linear_swiglu.w8.hip.generic";
    case W8LinearSwiGluScheduleId::MmaR32C64:
        return "linear_swiglu.w8.hip.generic";
    case W8LinearSwiGluScheduleId::MmaR32C80:
        return "linear_swiglu.w8.hip.generic";
    case W8LinearSwiGluScheduleId::MmaR32C96:
        return "linear_swiglu.w8.hip.generic";
    case W8LinearSwiGluScheduleId::MmaR32C128:
        return "linear_swiglu.w8.hip.generic";
    case W8LinearSwiGluScheduleId::MmaR64C64:
        return "linear_swiglu.w8.hip.generic";
    case W8LinearSwiGluScheduleId::MmaR64C96:
        return "linear_swiglu.w8.hip.generic";
    case W8LinearSwiGluScheduleId::MmaR64C128:
        return "linear_swiglu.w8.hip.generic";
    case W8LinearSwiGluScheduleId::MmaR128C64:
        return "linear_swiglu.w8.hip.generic";
    case W8LinearSwiGluScheduleId::MmaR128C80:
        return "linear_swiglu.w8.hip.generic";
    }
    return "linear_swiglu.w8.hip.unknown";
}

bool w8_linear_swiglu_schedule_uses_mma(W8LinearSwiGluScheduleId) noexcept {
    return false;
}

bool w8_linear_swiglu_admits(const W8LinearSwiGluProblem& problem) noexcept {
    return supported_shape(problem);
}

W8LinearSwiGluPlan w8_linear_swiglu_resolve_plan(const W8LinearSwiGluProblem& problem) {
    if (!w8_linear_swiglu_admits(problem)) {
        throw std::invalid_argument("HIP W8 LinearSwiGLU: problem is not admitted");
    }
    return {W8LinearSwiGluScheduleId::DecodePairR16};
}

void w8_linear_swiglu_execute_plan(const W8LinearSwiGluPlan& plan, const Tensor& x, const Weight& w,
                                   Tensor& out, GpuStream stream) {
    const W8LinearSwiGluProblem problem{w.n, out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]};
    const W8LinearSwiGluPlan resolved = w8_linear_swiglu_resolve_plan(problem);
    if (plan.schedule != resolved.schedule) {
        throw std::invalid_argument("HIP W8 LinearSwiGLU: plan does not match problem");
    }
    launch_generic_w8_swiglu(x, w, out, stream);
}

void w8_linear_swiglu_dispatch(const Tensor& x, const Weight& w, Tensor& out, GpuStream stream) {
    w8_linear_swiglu_execute_plan(w8_linear_swiglu_resolve_plan(
                                      {w.n, out.ne[0], x.ne[0], w.padded_shape[1], x.ne[1]}),
                                  x, w, out, stream);
}

}
