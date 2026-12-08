#include "ops/launcher/position.h"

#include "core/device.h"
#include "ops/common/math.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace starlight::ops::detail {
namespace {

__global__ void fill_positions_kernel(std::int32_t* positions, std::int32_t n,
                                      std::int32_t start) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) { positions[i] = start + i; }
}

__global__ void offset_positions_kernel(const std::int32_t* source, const std::int32_t* delta,
                                        std::int32_t* destination, std::int32_t n) {
    const std::int32_t i = static_cast<std::int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) { destination[i] = source[i] + delta[0]; }
}

}

void fill_i32_positions_launch(Tensor& positions, std::int32_t start, GpuStream stream) {
    constexpr int kBlock = 256;
    const int grid       = static_cast<int>(div_up(positions.ne[0], kBlock));
    hipLaunchKernelGGL(fill_positions_kernel, dim3(grid), dim3(kBlock), 0, stream,
                       static_cast<std::int32_t*>(positions.data), positions.ne[0], start);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void offset_i32_positions_launch(const Tensor& source, const Tensor& delta, Tensor& destination,
                                 GpuStream stream) {
    offset_i32_positions_block_launch(source, delta, destination, 256, stream);
}

void offset_i32_positions_block_launch(const Tensor& source, const Tensor& delta,
                                       Tensor& destination, int block, GpuStream stream) {
    const int grid = static_cast<int>(div_up(source.ne[0], block));
    hipLaunchKernelGGL(offset_positions_kernel, dim3(grid), dim3(block), 0, stream,
                       static_cast<const std::int32_t*>(source.data),
                       static_cast<const std::int32_t*>(delta.data),
                       static_cast<std::int32_t*>(destination.data), source.ne[0]);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
