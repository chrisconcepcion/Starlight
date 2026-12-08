#include "ops/linear_swiglu/nvfp4/nvfp4_linear_swiglu_plan.h"
#include "backend/hip/ops/mxfp4_gemv.cuh"
#include "backend/hip/ops/mxfp4_shadow.h"

#include <cmath>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void mxfp4_linear_swiglu_kernel(
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ out,
    int intermediate, int K,
    int k_scale_tiles_per_row,
    float inv_weight_divisor,
    int per32)
{
    const int lane  = threadIdx.x & 31;
    const int wave  = threadIdx.x >> 5;
    const int row   = blockIdx.x * (blockDim.x >> 5) + wave;
    const int token = blockIdx.y;

    if (row >= intermediate) return;

    const int steps = K / 64;
    const std::int64_t gate_row_code_offset = static_cast<std::int64_t>(row) * (K / 2);
    const std::int64_t up_row_code_offset   = static_cast<std::int64_t>(row + intermediate) * (K / 2);
    const std::uint16_t* x_token = x + static_cast<std::int64_t>(token) * K;

    float gate_sum = 0.0f;
    float up_sum   = 0.0f;

    for (int step = 0; step < steps; ++step) {
        const int base = step * 64;
        const int group = (base + lane * 2) / 16;
        const float x0 = bf16_to_float(x_token[base + lane * 2]);
        const float x1 = bf16_to_float(x_token[base + lane * 2 + 1]);

        const std::uint8_t gate_packed = codes[gate_row_code_offset + (base / 2) + lane];
        const float gw0 = kE2M1Table[gate_packed & 0x0F];
        const float gw1 = kE2M1Table[gate_packed >> 4];
        const float gate_scale =
            decode_mxfp4_scale_at(scales, row, group, K, per32, inv_weight_divisor);
        gate_sum += (gw0 * x0 + gw1 * x1) * gate_scale;

        const std::uint8_t up_packed = codes[up_row_code_offset + (base / 2) + lane];
        const float uw0 = kE2M1Table[up_packed & 0x0F];
        const float uw1 = kE2M1Table[up_packed >> 4];
        const float up_scale =
            decode_mxfp4_scale_at(scales, row + intermediate, group, K, per32, inv_weight_divisor);
        up_sum += (uw0 * x0 + uw1 * x1) * up_scale;
    }

    gate_sum = wave_sum(gate_sum);
    up_sum   = wave_sum(up_sum);

    if (lane == 0) {
        const float result = silu(gate_sum) * up_sum;
        out[static_cast<std::int64_t>(token) * intermediate + row] = float_to_bf16_rne(result);
    }
}

}

std::size_t nvfp4_linear_swiglu_workspace_capacity_bytes(LinearPolicy, std::int32_t,
                                                         std::int32_t) {
    return 0;
}

void nvfp4_linear_swiglu_decode_launch(const Tensor& x, const Weight& weight, Tensor& out,
                                       GpuStream stream) {
    const float inv_divisor = weight.weight_scale_divisor != 0.0f
                                  ? (1.0f / weight.weight_scale_divisor)
                                  : 1.0f;
    const int intermediate = weight.n / 2;
    const int K = weight.k;
    const int T = static_cast<int>(x.ne[1]);
    constexpr int kThreads = 256;
    constexpr int kRowsPerBlock = kThreads / 32;
    const dim3 grid((intermediate + kRowsPerBlock - 1) / kRowsPerBlock, static_cast<unsigned>(T));
    const int k_scale_tiles = K / 64;
    const int per32 = mxfp4_shadow_per32(mxfp4_shadow_get(weight.qdata));

    hipLaunchKernelGGL(
        mxfp4_linear_swiglu_kernel,
        grid, dim3(kThreads), 0, stream,
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales),
        static_cast<const std::uint16_t*>(x.data),
        static_cast<std::uint16_t*>(out.data),
        intermediate, K, k_scale_tiles, inv_divisor, per32);
}

void nvfp4_linear_swiglu_small_t_launch(const Tensor& x, const Weight& weight, Tensor& out,
                                        GpuStream stream) {
    nvfp4_linear_swiglu_decode_launch(x, weight, out, stream);
}

void nvfp4_linear_swiglu_w4a4_launch(const Tensor& x, const Weight& weight, Tensor& out,
                                     WorkspaceArena&, GpuStream stream) {
    nvfp4_linear_swiglu_decode_launch(x, weight, out, stream);
}

void nvfp4_linear_swiglu_dispatch(const Tensor& x, const Weight& weight, Tensor& out,
                                  LinearPolicy, WorkspaceArena&, GpuStream stream) {
    nvfp4_linear_swiglu_decode_launch(x, weight, out, stream);
}

}
