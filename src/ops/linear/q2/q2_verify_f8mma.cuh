#pragma once
#include "ops/linear/q4/q4_verify_f8mma_config.h"
#include "ops/common/mma.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"
#include "ops/linear/q2/q2_codebook_e4m3_lut.cuh"
#include "ops/linear/q2/q2_quad_codebook_storage.h"
#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace starlight::ops::detail {

__constant__ std::uint8_t kQ2CodeE4M3[4] = {
    0x00,
    0x38,
    0xC0,
    0xB8,
};

__device__ __forceinline__ std::uint32_t q2_byte4_to_e4m3(std::uint8_t byte,
                                                          const std::uint8_t* lut) {
    return std::uint32_t(lut[(byte      ) & 0x3u])       |
           std::uint32_t(lut[(byte >> 2  ) & 0x3u]) <<  8 |
           std::uint32_t(lut[(byte >> 4  ) & 0x3u]) << 16 |
           std::uint32_t(lut[(byte >> 6  ) & 0x3u]) << 24;
}

__device__ __forceinline__ std::uint32_t q1_nibble_to_e4m3(unsigned n) {
    return 0xB8B8B8B8u ^ (((n & 8u) << 4) | ((n & 4u) << 13) | ((n & 2u) << 22) |
                          ((n & 1u) << 31));
}

template <int WARPS, bool kCodebook = false, bool kQuad = false, bool kQ1Sign = false>
__global__ void __launch_bounds__(WARPS * 32) q2_verify_f8mma_kernel(
    const std::uint8_t* __restrict__ e0, const std::uint8_t* __restrict__ e1,
    const std::uint8_t* __restrict__ xb, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    std::int32_t out_ld, std::int32_t rows, std::int32_t k, std::int32_t cols,
    std::int32_t padded_groups) {
    static_assert(!(kCodebook && kQuad), "pair and quad codebook arms are exclusive");
    static_assert(!kQ1Sign || (!kCodebook && !kQuad), "Q1 sign arm is exclusive");
    constexpr int kLutBytes = kQ1Sign ? 4 : (kQuad ? 1024 : (kCodebook ? 32 : 4));
    __shared__ std::uint8_t lut[kLutBytes];
    if constexpr (!kQ1Sign) {
        for (int i = static_cast<int>(threadIdx.x); i < kLutBytes; i += static_cast<int>(blockDim.x)) {
            lut[i] = kQuad ? reinterpret_cast<const std::uint8_t*>(kQ2QuadCodebookE4M3U32Dev)[i]
                   : kCodebook ? kQ2PairCodebookE4M3BytesDev[i]
                               : kQ2CodeE4M3[i];
        }
        __syncthreads();
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * WARPS + warp) * 16;
    if (row0 >= rows) { return; }
    const int nblk = static_cast<int>(k) >> 5;

    constexpr int kGroupCodeBytes = kQ1Sign ? 8 : 16;
    const std::uint8_t* cbase0 = codes + static_cast<std::int64_t>(row0 + (lane >> 2)) *
                                                 padded_groups * kGroupCodeBytes;
    const std::uint8_t* cbase1 = codes + static_cast<std::int64_t>(row0 + 8 + (lane >> 2)) *
                                                 padded_groups * kGroupCodeBytes;
    const std::uint8_t* sp0 = scales + static_cast<std::int64_t>(row0 + (lane >> 2)) *
                                         padded_groups * 2;
    const std::uint8_t* sp1 = scales + static_cast<std::int64_t>(row0 + 8 + (lane >> 2)) *
                                         padded_groups * 2;
    const std::uint8_t* b0e0 = e0 + static_cast<std::int64_t>(lane >> 2) * k + (lane & 3) * 4;
    const std::uint8_t* b0e1 = e1 + static_cast<std::int64_t>(lane >> 2) * k + (lane & 3) * 4;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    const int ksteps = static_cast<int>(k) >> 5;
    const int q = lane & 3;
    for (int s = 0; s < ksteps; ++s) {
        std::uint32_t a0, a1, a2, a3;
        if constexpr (kQ1Sign) {
            const int g8      = (s >> 1) * 8;
            const int bytecol = (s & 1) * 4 + (q >> 1);
            const int shift   = (q & 1) ? 0 : 4;
            a0 = q1_nibble_to_e4m3(static_cast<unsigned>((cbase0[g8 + bytecol] >> shift) & 0xF));
            a1 = q1_nibble_to_e4m3(static_cast<unsigned>((cbase1[g8 + bytecol] >> shift) & 0xF));
            a2 = q1_nibble_to_e4m3(static_cast<unsigned>((cbase0[g8 + bytecol + 2] >> shift) & 0xF));
            a3 = q1_nibble_to_e4m3(static_cast<unsigned>((cbase1[g8 + bytecol + 2] >> shift) & 0xF));
        } else {
            a0 = kQuad    ? reinterpret_cast<const std::uint32_t*>(lut)[cbase0[s * 8 + q]]
              : kCodebook ? q2_cbook_byte_to_e4m3(cbase0[s * 8 + q], lut)
                          : q2_byte4_to_e4m3(cbase0[s * 8 + q], lut);
            a1 = kQuad    ? reinterpret_cast<const std::uint32_t*>(lut)[cbase1[s * 8 + q]]
              : kCodebook ? q2_cbook_byte_to_e4m3(cbase1[s * 8 + q], lut)
                          : q2_byte4_to_e4m3(cbase1[s * 8 + q], lut);
            a2 = kQuad    ? reinterpret_cast<const std::uint32_t*>(lut)[cbase0[s * 8 + 4 + q]]
              : kCodebook ? q2_cbook_byte_to_e4m3(cbase0[s * 8 + 4 + q], lut)
                          : q2_byte4_to_e4m3(cbase0[s * 8 + 4 + q], lut);
            a3 = kQuad    ? reinterpret_cast<const std::uint32_t*>(lut)[cbase1[s * 8 + 4 + q]]
              : kCodebook ? q2_cbook_byte_to_e4m3(cbase1[s * 8 + 4 + q], lut)
                          : q2_byte4_to_e4m3(cbase1[s * 8 + 4 + q], lut);
        }
        const std::uint32_t be0_0 = *reinterpret_cast<const std::uint32_t*>(b0e0 + s * 32);
        const std::uint32_t be0_1 = *reinterpret_cast<const std::uint32_t*>(b0e0 + s * 32 + 16);
        const std::uint32_t be1_0 = *reinterpret_cast<const std::uint32_t*>(b0e1 + s * 32);
        const std::uint32_t be1_1 = *reinterpret_cast<const std::uint32_t*>(b0e1 + s * 32 + 16);
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        mma_fp8_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, be0_0, be0_1);
        mma_fp8_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, be1_0, be1_1);
        const int g = s >> 1;
        const float w0 = __half2float(*reinterpret_cast<const __half*>(sp0 + g * 2));
        const float w1 = __half2float(*reinterpret_cast<const __half*>(sp1 + g * 2));
        const int cc = (lane & 3) * 2;
        const float x0 = std::ldexp(1.0f,
            static_cast<int>(xb[static_cast<std::int64_t>(cc      ) * nblk + s]) - 127);
        const float x1 = std::ldexp(1.0f,
            static_cast<int>(xb[static_cast<std::int64_t>(cc + 1) * nblk + s]) - 127);
        acc0 = __fmaf_rn(w0 * x0, __fmaf_rn(d0, 0.0625f, c0), acc0);
        acc1 = __fmaf_rn(w0 * x1, __fmaf_rn(d1, 0.0625f, c1), acc1);
        acc2 = __fmaf_rn(w1 * x0, __fmaf_rn(d2, 0.0625f, c2), acc2);
        acc3 = __fmaf_rn(w1 * x1, __fmaf_rn(d3, 0.0625f, c3), acc3);
    }
    const int cl = (lane & 3) * 2;
    const int r0 = row0 + (lane >> 2), r1 = r0 + 8;
    if (r0 < rows) {
        if (cl < cols) { out[static_cast<std::int64_t>(cl) * out_ld + r0] = __float2bfloat16(acc0); }
        if (cl + 1 < cols) { out[static_cast<std::int64_t>(cl + 1) * out_ld + r0] = __float2bfloat16(acc1); }
    }
    if (r1 < rows) {
        if (cl < cols) { out[static_cast<std::int64_t>(cl) * out_ld + r1] = __float2bfloat16(acc2); }
        if (cl + 1 < cols) { out[static_cast<std::int64_t>(cl + 1) * out_ld + r1] = __float2bfloat16(acc3); }
    }
}

}
