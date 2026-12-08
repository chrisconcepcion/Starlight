#pragma once
#include "ops/linear/q4/q4_verify_f8mma_config.h"
#include "ops/common/mma.cuh"
#include "ops/linear/q5/q5_rowsplit_storage.cuh"
#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>

namespace starlight::ops::detail {

__constant__ std::uint8_t kQ5CodeE4M3[32] = {
    0x00, 0x38, 0x40, 0x44, 0x48, 0x4A, 0x4C, 0x4E, 0x50, 0x51, 0x52, 0x53, 0x54, 0x55, 0x56, 0x57,
    0xD8, 0xD7, 0xD6, 0xD5, 0xD4, 0xD3, 0xD2, 0xD1, 0xD0, 0xCE, 0xCC, 0xCA, 0xC8, 0xC4, 0xC0, 0xB8,
};

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) q5_verify_f8mma_kernel(
    const std::uint8_t* __restrict__ e0, const std::uint8_t* __restrict__ e1,
    const std::uint8_t* __restrict__ xb, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    __nv_bfloat16* __restrict__ out, std::int32_t out_ld, std::int32_t rows, std::int32_t k,
    std::int32_t cols, std::int32_t padded_groups) {
    __shared__ std::uint8_t lut[32];
    for (int i = threadIdx.x; i < 32; i += WARPS * 32) { lut[i] = kQ5CodeE4M3[i]; }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row0 = (blockIdx.x * WARPS + warp) * 16;
    if (row0 >= rows) { return; }
    const int nblk = static_cast<int>(k) >> 5;

    const std::int64_t crow = static_cast<std::int64_t>(row0 + (lane >> 2)) * padded_groups;
    const std::int64_t crow1 = static_cast<std::int64_t>(row0 + 8 + (lane >> 2)) * padded_groups;
    const std::uint8_t* cbase0 = codes + crow * Q5RowSplitStorage::kCodeBytesPerGroup;
    const std::uint8_t* cbase1 = codes + crow1 * Q5RowSplitStorage::kCodeBytesPerGroup;
    const std::uint8_t* hbase0 = high + crow * Q5RowSplitStorage::kHighBytesPerGroup;
    const std::uint8_t* hbase1 = high + crow1 * Q5RowSplitStorage::kHighBytesPerGroup;
    const std::uint8_t* sp0 = scales + crow * Q5RowSplitStorage::kScaleBytesPerGroup;
    const std::uint8_t* sp1 = scales + crow1 * Q5RowSplitStorage::kScaleBytesPerGroup;
    const std::uint8_t* b0e0 = e0 + static_cast<std::int64_t>(lane >> 2) * k + (lane & 3) * 4;
    const std::uint8_t* b0e1 = e1 + static_cast<std::int64_t>(lane >> 2) * k + (lane & 3) * 4;

    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    const int ksteps = static_cast<int>(k) >> 5;
    const int qb = (lane & 3) * 2;
    const int hb = (lane & 3) >> 1;
    const int bitrun = ((lane & 3) & 1) * 4;
    for (int s = 0; s < ksteps; ++s) {
        const int gs = s >> 1;
        const int half = s & 1;
        const int coff = gs * Q5RowSplitStorage::kCodeBytesPerGroup + half * 16 + qb;
        const int hoff = gs * Q5RowSplitStorage::kHighBytesPerGroup + half * 4 + hb;
        const int soff = gs * Q5RowSplitStorage::kScaleBytesPerGroup;
        const std::uint32_t w0 = *reinterpret_cast<const std::uint16_t*>(cbase0 + coff);
        const std::uint32_t w1 = *reinterpret_cast<const std::uint16_t*>(cbase1 + coff);
        const std::uint32_t h0 = hbase0[hoff];
        const std::uint32_t h1 = hbase1[hoff];
        auto fill4 = [&](std::uint32_t two_bytes, std::uint32_t hbyte) {
            const std::uint32_t hi = (hbyte >> bitrun) & 0xFu;
            const std::uint32_t n0 = (two_bytes      ) & 0xFu | ((hi      ) & 1u) << 4;
            const std::uint32_t n1 = (two_bytes >>  4) & 0xFu | ((hi >> 1 ) & 1u) << 4;
            const std::uint32_t n2 = (two_bytes >>  8) & 0xFu | ((hi >> 2 ) & 1u) << 4;
            const std::uint32_t n3 = (two_bytes >> 12) & 0xFu | ((hi >> 3 ) & 1u) << 4;
            return static_cast<std::uint32_t>(lut[n0])         | (static_cast<std::uint32_t>(lut[n1]) << 8)
                 | (static_cast<std::uint32_t>(lut[n2]) << 16) | (static_cast<std::uint32_t>(lut[n3]) << 24);
        };
        const std::uint32_t a0 = fill4(w0, h0);
        const std::uint32_t a1 = fill4(w1, h1);
        const std::uint32_t a2 = fill4(*reinterpret_cast<const std::uint16_t*>(cbase0 + coff + 8),
                                       hbase0[hoff + 2]);
        const std::uint32_t a3 = fill4(*reinterpret_cast<const std::uint16_t*>(cbase1 + coff + 8),
                                       hbase1[hoff + 2]);
        const std::uint32_t be0_0 = *reinterpret_cast<const std::uint32_t*>(b0e0 + s * 32);
        const std::uint32_t be0_1 = *reinterpret_cast<const std::uint32_t*>(b0e0 + s * 32 + 16);
        const std::uint32_t be1_0 = *reinterpret_cast<const std::uint32_t*>(b0e1 + s * 32);
        const std::uint32_t be1_1 = *reinterpret_cast<const std::uint32_t*>(b0e1 + s * 32 + 16);
        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
        mma_fp8_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, be0_0, be0_1);
        mma_fp8_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, be1_0, be1_1);
        const float w0f = __half2float(*reinterpret_cast<const __half*>(sp0 + soff));
        const float w1f = __half2float(*reinterpret_cast<const __half*>(sp1 + soff));
        const int cc = (lane & 3) * 2;
        const float x0 = std::ldexp(
            1.0f, static_cast<int>(xb[static_cast<std::int64_t>(cc      ) * nblk + s]) - 127);
        const float x1 = std::ldexp(
            1.0f, static_cast<int>(xb[static_cast<std::int64_t>(cc + 1) * nblk + s]) - 127);
        acc0 = __fmaf_rn(w0f * x0, __fmaf_rn(d0, 0.0625f, c0), acc0);
        acc1 = __fmaf_rn(w0f * x1, __fmaf_rn(d1, 0.0625f, c1), acc1);
        acc2 = __fmaf_rn(w1f * x0, __fmaf_rn(d2, 0.0625f, c2), acc2);
        acc3 = __fmaf_rn(w1f * x1, __fmaf_rn(d3, 0.0625f, c3), acc3);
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
