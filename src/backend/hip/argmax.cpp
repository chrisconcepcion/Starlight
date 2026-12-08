#include "ops/launcher/argmax.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace starlight::ops::detail {
namespace {

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ bool better(float value, std::int32_t index, float best_value,
                                       std::int32_t best_index) {
    return value > best_value || (value == best_value && index < best_index);
}

__global__ void argmax_kernel(const std::uint16_t* __restrict__ logits,
                              std::int32_t* __restrict__ out, std::int32_t valid_rows,
                              std::int32_t physical_rows) {
    const std::int32_t token = static_cast<std::int32_t>(blockIdx.x);
    const std::int64_t base  = static_cast<std::int64_t>(token) * physical_rows;
    float best_value         = bf16_to_float(logits[base]);
    std::int32_t best_index  = 0;

    for (std::int32_t row = static_cast<std::int32_t>(threadIdx.x); row < valid_rows;
         row += blockDim.x) {
        const float value = bf16_to_float(logits[base + row]);
        if (better(value, row, best_value, best_index)) {
            best_value = value;
            best_index = row;
        }
    }

    __shared__ float values[256];
    __shared__ std::int32_t indices[256];
    values[threadIdx.x]  = best_value;
    indices[threadIdx.x] = best_index;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride &&
            better(values[threadIdx.x + stride], indices[threadIdx.x + stride],
                   values[threadIdx.x], indices[threadIdx.x])) {
            values[threadIdx.x]  = values[threadIdx.x + stride];
            indices[threadIdx.x] = indices[threadIdx.x + stride];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) { out[token] = indices[0]; }
}

}

void argmax_launch(const Tensor& logits, Tensor& out, std::int32_t valid_rows, GpuStream stream) {
    const std::int32_t t_count = logits.ne[1];
    if (t_count == 0) { return; }
    hipLaunchKernelGGL(argmax_kernel, dim3(static_cast<unsigned>(t_count)), dim3(256), 0, stream,
                       static_cast<const std::uint16_t*>(logits.data),
                       static_cast<std::int32_t*>(out.data), valid_rows, logits.ne[0]);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
