#include "ops/attn_input_proj/w8/w8_attn_input_plan.h"

#include "core/device.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kInputRows = 2048;
constexpr int kGroupSize = 32;
constexpr int kGroups    = kInputRows / kGroupSize;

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

__global__ void project_rows_kernel(const std::uint16_t* __restrict__ x,
                                    const std::int8_t* __restrict__ codes,
                                    const std::uint16_t* __restrict__ scales,
                                    std::uint16_t* __restrict__ out, int out_rows, int cols,
                                    int row_offset) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (row >= out_rows || col >= cols) { return; }

    const int parent_row = row_offset + row;
    float acc = 0.0f;
    for (int kk = tid; kk < kInputRows; kk += blockDim.x) {
        const int group = kk / kGroupSize;
        const float scale =
            __half2float(__ushort_as_half(scales[static_cast<std::int64_t>(parent_row) *
                                               kGroups +
                                           group]));
        const float w =
            static_cast<float>(codes[static_cast<std::int64_t>(parent_row) * kInputRows + kk]) *
            scale;
        const float xv = bf16_to_float(x[static_cast<std::int64_t>(kk) +
                                         static_cast<std::int64_t>(kInputRows) * col]);
        acc = fmaf(w, xv, acc);
    }

    __shared__ float partial[256];
    partial[tid] = acc;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { partial[tid] += partial[tid + stride]; }
        __syncthreads();
    }
    if (tid == 0) {
        out[static_cast<std::int64_t>(row) + static_cast<std::int64_t>(out_rows) * col] =
            float_to_bf16_rne(partial[0]);
    }
}

bool is_four_output(const W8AttnInputProblem& problem) noexcept {
    return problem.input_rows == 2048 && problem.query_rows == 4096 && problem.kv_rows == 512 &&
           problem.parent_rows == 9216 && problem.padded_k == 2048 && problem.cols > 0;
}

bool is_three_output(const W8AttnInputProblem& problem) noexcept {
    return problem.input_rows == 2048 && problem.query_rows == 4096 && problem.kv_rows == 1024 &&
           problem.parent_rows == 6144 && problem.padded_k == 2048 && problem.cols > 0;
}

void launch_slice(const Tensor& x, const Weight& weight, Tensor& out, int row_offset,
                  GpuStream stream) {
    hipLaunchKernelGGL(project_rows_kernel,
                       dim3(static_cast<unsigned>(out.ne[0]), static_cast<unsigned>(out.ne[1])),
                       dim3(256), 0, stream, static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::int8_t*>(weight.qdata),
                       static_cast<const std::uint16_t*>(weight.scales),
                       static_cast<std::uint16_t*>(out.data), out.ne[0], out.ne[1], row_offset);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}

const char* w8_attn_input_schedule_name(W8AttnInputScheduleId) noexcept {
    return "attn_input_proj.w8.hip.generic";
}

bool w8_attn_input_admits(const W8AttnInputProblem& problem) noexcept {
    return is_four_output(problem) || is_three_output(problem);
}

W8AttnInputPlan w8_attn_input_resolve_plan(const W8AttnInputProblem& problem) {
    if (!w8_attn_input_admits(problem)) {
        throw std::invalid_argument("HIP W8 attention input: problem is not admitted");
    }
    return {W8AttnInputScheduleId::DecodeR8Direct};
}

void w8_attn_input_execute_plan(const W8AttnInputPlan&, const Tensor& x, const Weight& weight,
                                Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
                                GpuStream stream) {
    launch_slice(x, weight, q, 0, stream);
    launch_slice(x, weight, k, q.ne[0], stream);
    launch_slice(x, weight, gate, q.ne[0] + k.ne[0], stream);
    launch_slice(x, weight, v, q.ne[0] + k.ne[0] + gate.ne[0], stream);
}

void w8_attn_input_execute_plan(const W8AttnInputPlan&, const Tensor& x, const Weight& weight,
                                Tensor& q, Tensor& k, Tensor& v, GpuStream stream) {
    launch_slice(x, weight, q, 0, stream);
    launch_slice(x, weight, k, q.ne[0], stream);
    launch_slice(x, weight, v, q.ne[0] + k.ne[0], stream);
}

void w8_attn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                            Tensor& k, Tensor& v, GpuStream stream) {
    w8_attn_input_execute_plan(w8_attn_input_resolve_plan(
                                   {x.ne[0], q.ne[0], k.ne[0], weight.n, weight.padded_shape[1],
                                    x.ne[1]}),
                               x, weight, q, gate, k, v, stream);
}

void w8_attn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& k, Tensor& v,
                            GpuStream stream) {
    w8_attn_input_execute_plan(w8_attn_input_resolve_plan(
                                   {x.ne[0], q.ne[0], k.ne[0], weight.n, weight.padded_shape[1],
                                    x.ne[1]}),
                               x, weight, q, k, v, stream);
}

}
