#pragma once

#include "ops/common/warp.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace starlight::ops::detail {

template <int kK, int kTokens, bool kResidual>
__global__ void q3_rowsplit_gemm_simt_kernel(const __nv_bfloat16* __restrict__ x,
                                             const std::uint8_t* __restrict__ codes,
                                             const std::uint16_t* __restrict__ scales,
                                             __nv_bfloat16* __restrict__ out, std::int32_t n,
                                             std::int32_t t_count) {
    constexpr int kGroupK = Q3RowSplitStorage::kGroupK;
    constexpr int kGroups = kK / kGroupK;
    static_assert(kK % kGroupK == 0);

    const std::int32_t t_begin = static_cast<std::int32_t>(blockIdx.y) * kTokens;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (row >= n) { return; }

    const std::uint8_t* row_codes   = codes + static_cast<std::size_t>(row) * kGroups * 24;
    const std::uint16_t* row_scales = scales + static_cast<std::size_t>(row) * kGroups;

    float acc[kTokens];
#pragma unroll
    for (int ti = 0; ti < kTokens; ++ti) { acc[ti] = 0.0f; }

    const std::int32_t tokens_here =
        t_count - t_begin < kTokens ? t_count - t_begin : kTokens;

    for (int g = 0; g < kGroups; ++g) {
        const float scale = __half2float(__ushort_as_half(row_scales[g]));
        const std::uint8_t* cg = row_codes + static_cast<std::size_t>(g) * 24;
        const float w0         = q3_decode_one(cg, lane, scale);
        const float w1         = q3_decode_one(cg, lane + 32, scale);
        for (int ti = 0; ti < tokens_here; ++ti) {
            const __nv_bfloat16* xt = x + static_cast<std::size_t>(t_begin + ti) * kK +
                                      static_cast<std::size_t>(g) * kGroupK;
            acc[ti] = fmaf(w0, __bfloat162float(xt[lane]),
                           fmaf(w1, __bfloat162float(xt[lane + 32]), acc[ti]));
        }
    }

    for (int ti = 0; ti < tokens_here; ++ti) {
        float v = starlight::ops::warp_reduce_sum(acc[ti]);
        if (lane == 0) {
            const std::size_t o =
                static_cast<std::size_t>(t_begin + ti) * n + static_cast<std::size_t>(row);
            if constexpr (kResidual) { v += __bfloat162float(out[o]); }
            out[o] = __float2bfloat16_rn(v);
        }
    }
}

template <int kK, bool kResidual>
inline void q3_rowsplit_gemm_simt_launch_kernel(const __nv_bfloat16* x, const std::uint8_t* codes,
                                                const std::uint16_t* scales, __nv_bfloat16* out,
                                                std::int32_t n, std::int32_t T,
                                                cudaStream_t stream) {
    constexpr int kTokens        = 8;
    constexpr int kWarpsPerBlock = 4;
    dim3 grid(static_cast<unsigned>((n + kWarpsPerBlock - 1) / kWarpsPerBlock),
              static_cast<unsigned>((T + kTokens - 1) / kTokens));
    q3_rowsplit_gemm_simt_kernel<kK, kTokens, kResidual>
        <<<grid, kWarpsPerBlock * 32, 0, stream>>>(x, codes, scales, out, n, T);
    CUDA_CHECK(cudaGetLastError());
}

}
