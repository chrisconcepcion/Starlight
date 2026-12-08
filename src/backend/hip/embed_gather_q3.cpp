#include "ops/launcher/embed_gather.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"
#include "core/device.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace starlight::ops::detail {
namespace {

constexpr int kGroup   = 64;
constexpr int kCodeBpr = 24;
constexpr int kBlock   = 256;
constexpr int kMaxGrid = 4096;

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__global__ void embed_gather_q3_hip_kernel(const std::int32_t* __restrict__ ids,
                                           const std::uint8_t* __restrict__ codes,
                                           const std::uint8_t* __restrict__ scales,
                                           std::uint16_t* __restrict__ out, std::int32_t d,
                                           std::int32_t T, std::int32_t padded_d) {
    const std::int32_t groups_per_row = padded_d / kGroup;
    const std::int64_t n = static_cast<std::int64_t>(d) * static_cast<std::int64_t>(T);
    const std::int64_t start =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;

    for (std::int64_t i = start; i < n; i += stride) {
        const std::int32_t t = static_cast<std::int32_t>(i / d);
        const std::int32_t k = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * d);
        const std::int32_t row  = ids[t];
        const std::int32_t g    = k / kGroup;
        const std::int32_t lane = k - g * kGroup;
        const std::int64_t group_index = static_cast<std::int64_t>(row) * groups_per_row + g;

        const std::uint16_t scale_bits =
            static_cast<std::uint16_t>(scales[group_index * 2]) |
            static_cast<std::uint16_t>(static_cast<std::uint16_t>(scales[group_index * 2 + 1])
                                       << 8);
        const float scale = __half2float(__ushort_as_half(scale_bits));
        const float val = q3_decode_one(codes + group_index * kCodeBpr, lane, scale);
        out[i] = float_to_bf16_rne(val);
    }
}

}

void embed_gather_q3_launch(const Tensor& ids, const Weight& table, Tensor& out,
                            GpuStream stream) {
    const std::int32_t d = out.ne[0];
    const std::int32_t T = ids.ne[0];
    const std::int64_t n = static_cast<std::int64_t>(d) * static_cast<std::int64_t>(T);
    if (n <= 0) { return; }

    std::int64_t grid64 = (n + kBlock - 1) / kBlock;
    if (grid64 > kMaxGrid) { grid64 = kMaxGrid; }

    hipLaunchKernelGGL(embed_gather_q3_hip_kernel, dim3(static_cast<unsigned>(grid64)),
                       dim3(kBlock), 0, stream, static_cast<const std::int32_t*>(ids.data),
                       static_cast<const std::uint8_t*>(table.qdata),
                       static_cast<const std::uint8_t*>(table.scales),
                       static_cast<std::uint16_t*>(out.data), d, T, table.padded_shape[1]);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
