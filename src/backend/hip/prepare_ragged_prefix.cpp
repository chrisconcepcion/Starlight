#include "ops/launcher/prepare_ragged_prefix.h"

#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace starlight::ops::detail {
namespace {

__global__ void prepare_ragged_prefix_hip_kernel(
    const uint4* __restrict__ source, const std::int32_t* __restrict__ lanes,
    const std::int32_t* __restrict__ starts, const std::int32_t* __restrict__ ends,
    uint4* __restrict__ destination, std::int32_t* __restrict__ positions,
    std::int32_t* __restrict__ counts, std::int32_t vectors_per_column, std::int32_t width,
    std::int64_t source_column_stride, std::int64_t source_lane_stride) {
    const std::int32_t column = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t batch = static_cast<std::int32_t>(blockIdx.y);
    const std::int32_t count = ends[batch] - starts[batch];
    const bool live = column < count;
    const std::int64_t source_base = static_cast<std::int64_t>(lanes[batch]) * source_lane_stride +
                                     static_cast<std::int64_t>(column) * source_column_stride;
    const std::int64_t destination_base =
        (static_cast<std::int64_t>(batch) * width + column) * vectors_per_column;
    const uint4 zero{};
    for (std::int32_t vector = static_cast<std::int32_t>(threadIdx.x);
         vector < vectors_per_column; vector += static_cast<std::int32_t>(blockDim.x)) {
        destination[destination_base + vector] = live ? source[source_base + vector] : zero;
    }
    if (threadIdx.x == 0) {
        const std::int32_t tail = count > 0 ? count - 1 : 0;
        positions[column + width * batch] = starts[batch] + (live ? column : tail);
        if (column == 0) { counts[batch] = count; }
    }
}

}

void prepare_ragged_prefix_launch(const Tensor& source, const Tensor& lanes, const Tensor& starts,
                                  const Tensor& ends, Tensor& destination, Tensor& positions,
                                  Tensor& counts, GpuStream stream) {
    constexpr int block = 128;
    const dim3 grid(static_cast<unsigned>(source.ne[1]), static_cast<unsigned>(destination.ne[2]),
                    1);
    hipLaunchKernelGGL(prepare_ragged_prefix_hip_kernel, grid, dim3(block), 0, stream,
                       static_cast<const uint4*>(source.data),
                       static_cast<const std::int32_t*>(lanes.data),
                       static_cast<const std::int32_t*>(starts.data),
                       static_cast<const std::int32_t*>(ends.data),
                       static_cast<uint4*>(destination.data),
                       static_cast<std::int32_t*>(positions.data),
                       static_cast<std::int32_t*>(counts.data), source.ne[0] / 8, source.ne[1],
                       source.nb[1] / static_cast<std::int64_t>(sizeof(uint4)),
                       source.nb[2] / static_cast<std::int64_t>(sizeof(uint4)));
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
