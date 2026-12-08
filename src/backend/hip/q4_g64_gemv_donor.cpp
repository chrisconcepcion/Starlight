#include "backend/hip/q4_g64_gemv_donor.h"

#include "core/device.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kWave   = 32;
constexpr int kNwarps = 8;
constexpr int kBlock  = kWave * kNwarps;
constexpr int kGroup  = 64;
constexpr int kK      = 5120;
constexpr int kN      = 4096;

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
    }
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float2 bf16_pair_to_float2(std::uint32_t bits) {
    return make_float2(bf16_to_float(static_cast<std::uint16_t>(bits)),
                       bf16_to_float(static_cast<std::uint16_t>(bits >> 16)));
}

__device__ __forceinline__ float wave_sum(float x) {
    for (int d = 16; d > 0; d >>= 1) {
        x += __shfl_down(x, d, kWave);
    }
    return x;
}

__launch_bounds__(kBlock, 1) __global__ void q4_g64_gemv_donor_t1_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::uint16_t* __restrict__ out) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x);
    if (row >= kN) { return; }

    constexpr int kGroups  = kK / kGroup;
    constexpr int kChunks  = kK / 8;
    const auto* row_codes  = codes + static_cast<std::int64_t>(row) * kGroups * 32;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * kGroups * 2;

    float acc = 0.0f;
    for (int chunk = static_cast<int>(threadIdx.x); chunk < kChunks; chunk += kBlock) {
        const int k0      = chunk * 8;
        const int group   = k0 / kGroup;
        const int g_off   = k0 - group * kGroup;
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(row_codes + group * 32 + (g_off >> 1));
        const std::uint16_t scale_bits =
            static_cast<std::uint16_t>(row_scales[group * 2]) |
            static_cast<std::uint16_t>(static_cast<std::uint16_t>(row_scales[group * 2 + 1]) << 8);
        const float scale = __half2float(__ushort_as_half(scale_bits));
        const uint4 xv    = *reinterpret_cast<const uint4*>(x + k0);
        const float2 x0   = bf16_pair_to_float2(xv.x);
        const float2 x1   = bf16_pair_to_float2(xv.y);
        const float2 x2   = bf16_pair_to_float2(xv.z);
        const float2 x3   = bf16_pair_to_float2(xv.w);
        const float xs[8] = {x0.x, x0.y, x1.x, x1.y, x2.x, x2.y, x3.x, x3.y};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned nibble = (packed >> (4 * i)) & 0x0fU;
            const int q           = (nibble & 8U) ? static_cast<int>(nibble) - 16
                                                 : static_cast<int>(nibble);
            acc                   = fmaf(static_cast<float>(q) * scale, xs[i], acc);
        }
    }

    acc = wave_sum(acc);

    __shared__ float warp_partial[kNwarps];
    if (lane == 0) { warp_partial[warp] = acc; }
    __syncthreads();
    if (warp == 0) {
        float v = lane < kNwarps ? warp_partial[lane] : 0.0f;
        v += __shfl_down(v, 4, kWave);
        v += __shfl_down(v, 2, kWave);
        v += __shfl_down(v, 1, kWave);
        if (lane == 0) { out[row] = float_to_bf16_rne(v); }
    }
}

GemvKernelAttrs query_attrs(const void* kernel, int block) {
    GemvKernelAttrs out;
    hipFuncAttributes attr{};
    if (hipFuncGetAttributes(&attr, kernel) == hipSuccess) {
        out.registers             = attr.numRegs;
        out.local_memory_bytes    = static_cast<int>(attr.localSizeBytes);
        out.shared_bytes          = static_cast<int>(attr.sharedSizeBytes);
        out.max_threads_per_block = attr.maxThreadsPerBlock;
    }
    int occ = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, block, 0) == hipSuccess) {
        out.occupancy_blocks_per_cu = occ;
    }
    return out;
}

}

void q4_g64_gemv_donor_t1_launch(const Tensor& x, const Weight& q4_weight, Tensor& out,
                                 GpuStream stream) {
    if (x.dtype != DType::BF16 || out.dtype != DType::BF16 || x.ne[0] != kK || x.ne[1] != 1 ||
        out.ne[0] != kN || out.ne[1] != 1 || q4_weight.qtype != QType::Q4G64_F16S ||
        q4_weight.layout != QuantLayout::RowSplit || q4_weight.group_size != 64 ||
        q4_weight.n != kN || q4_weight.k != kK || q4_weight.qdata == nullptr ||
        q4_weight.scales == nullptr) {
        throw std::invalid_argument("q4_g64_gemv_donor_t1 requires Q4 GDN QK 4096x5120 T=1");
    }

    hipLaunchKernelGGL(q4_g64_gemv_donor_t1_kernel, dim3(kN), dim3(kBlock), 0, stream,
                       static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::uint8_t*>(q4_weight.qdata),
                       static_cast<const std::uint8_t*>(q4_weight.scales),
                       static_cast<std::uint16_t*>(out.data));
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

GemvKernelAttrs q4_g64_gemv_donor_t1_attrs() {
    return query_attrs(reinterpret_cast<const void*>(q4_g64_gemv_donor_t1_kernel), kBlock);
}

}
