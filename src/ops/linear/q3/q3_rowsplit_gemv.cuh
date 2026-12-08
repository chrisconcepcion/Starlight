#pragma once

#include "ops/common/warp.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <stdexcept>

#include <cstdint>

namespace starlight::ops::detail {

template <int kN, int kK, bool kResidual, bool kSplitOutput = false, int kSplitRow = 0>
__global__ void q3_rowsplit_gemv_kernel(const __nv_bfloat16* __restrict__ x,
                                        const std::uint8_t* __restrict__ codes,
                                        const std::uint16_t* __restrict__ scales,
                                        __nv_bfloat16* __restrict__ out,
                                        __nv_bfloat16* __restrict__ out_tail,
                                        std::int32_t rows = 0) {
    constexpr int kGroupK = Q3RowSplitStorage::kGroupK;
    constexpr int kGroups = kK / kGroupK;
    static_assert(kN % 32 == 0, "N must be a multiple of a warp");
    static_assert(kK % kGroupK == 0, "K must be a multiple of the group size (64)");

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (row >= (rows > 0 ? rows : kN)) { return; }

    const std::uint8_t* row_codes   = codes + static_cast<std::size_t>(row) * kGroups * 24;
    const std::uint16_t* row_scales = scales + static_cast<std::size_t>(row) * kGroups;

    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
        const float scale = __half2float(__ushort_as_half(row_scales[g]));
        const std::uint8_t* cg = row_codes + static_cast<std::size_t>(g) * 24;
        const float w0         = q3_decode_one(cg, lane, scale);
        const float w1         = q3_decode_one(cg, lane + 32, scale);
        const float x0 = __bfloat162float(x[static_cast<std::size_t>(g) * kGroupK + lane]);
        const float x1 = __bfloat162float(x[static_cast<std::size_t>(g) * kGroupK + lane + 32]);
        acc             = fmaf(w0, x0, acc);
        acc             = fmaf(w1, x1, acc);
    }

    acc = starlight::ops::warp_reduce_sum(acc);
    if constexpr (kResidual) {
        if (lane == 0) { acc = __bfloat162float(out[row]) + acc; }
    }
    if (lane == 0) {
        if constexpr (kSplitOutput) {
            if (row < kSplitRow) {
                out[row] = __float2bfloat16_rn(acc);
            } else {
                out_tail[row - kSplitRow] = __float2bfloat16_rn(acc);
            }
        } else {
            out[row] = __float2bfloat16_rn(acc);
        }
    }
}

template <int kN, int kK, bool kResidual = false>
inline void q3_rowsplit_gemv_launch_kernel(const __nv_bfloat16* x, const std::uint8_t* codes,
                                           const std::uint16_t* scales, __nv_bfloat16* out,
                                           cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    constexpr int kBlockThreads  = kWarpsPerBlock * 32;
    const int grid               = (kN + kWarpsPerBlock - 1) / kWarpsPerBlock;
    q3_rowsplit_gemv_kernel<kN, kK, kResidual>
        <<<grid, kBlockThreads, 0, stream>>>(x, codes, scales, out, nullptr);
}

template <int kNmax, int kK>
inline void q3_rowsplit_gemv_launch_rows(const __nv_bfloat16* x, const std::uint8_t* codes,
                                         const std::uint16_t* scales, __nv_bfloat16* out,
                                         std::int32_t rows, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    constexpr int kBlockThreads  = kWarpsPerBlock * 32;
    if (rows > kNmax) { throw std::invalid_argument("q3 gemv rows exceed instantiated bound"); }
    const int grid = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    q3_rowsplit_gemv_kernel<kNmax, kK, false><<<grid, kBlockThreads, 0, stream>>>(
        x, codes, scales, out, nullptr, rows);
}

}
