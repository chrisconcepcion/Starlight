#pragma once

#include "ops/common/warp.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"
#include "ops/linear/q2/q2_codebook_e4m3_lut.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {

template <int kN, int kK, bool kResidual, bool kSplitOutput = false, int kSplitRow = 0,
          bool kCodebook = false, bool kQuad = false, bool kQ1Sign = false>
__global__ void q2_rowsplit_gemv_kernel(const __nv_bfloat16* __restrict__ x,
                                        const std::uint8_t* __restrict__ codes,
                                        const std::uint16_t* __restrict__ scales,
                                        __nv_bfloat16* __restrict__ out,
                                        __nv_bfloat16* __restrict__ out_tail,
                                        std::int32_t rows = 0) {
    constexpr int kGroupK = Q2RowSplitStorage::kGroupK;
    constexpr int kGroups = kK / kGroupK;
    static_assert(kN % 32 == 0, "N must be a multiple of a warp");
    static_assert(kK % kGroupK == 0, "K must be a multiple of the group size (64)");

    static_assert(!(kCodebook && kQuad), "pair and quad arms are exclusive");
    static_assert(!kQ1Sign || (!kCodebook && !kQuad), "Q1 sign arm is exclusive");
    __shared__ float s_table[16][2];
    __shared__ float s_qtable[256][4];
    if constexpr (kCodebook) {
        q2_cbook_stage_table(s_table);
        __syncthreads();
    } else if constexpr (kQuad) {
        q2_quad_stage_table(s_qtable);
        __syncthreads();
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (row >= (rows > 0 ? rows : kN)) { return; }

    const std::uint8_t* row_codes   = codes + static_cast<std::size_t>(row) * kGroups * 16;
    const std::uint16_t* row_scales = scales + static_cast<std::size_t>(row) * kGroups;

    float acc = 0.0f;
#pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
        const float scale = __half2float(__ushort_as_half(row_scales[g]));
        if constexpr (kQuad) {
            const int e_lo = row_codes[static_cast<std::size_t>(g) * 16 + (lane >> 2)];
            const int e_hi = row_codes[static_cast<std::size_t>(g) * 16 + 8 + (lane >> 2)];
            const float w0 = s_qtable[e_lo][lane & 3] * scale;
            const float w1 = s_qtable[e_hi][lane & 3] * scale;
            const float x0 = __bfloat162float(x[static_cast<std::size_t>(g) * kGroupK + lane]);
            const float x1 = __bfloat162float(x[static_cast<std::size_t>(g) * kGroupK + lane + 32]);
            acc = fmaf(w0, x0, fmaf(w1, x1, acc));
        } else if constexpr (kCodebook) {
            const std::uint8_t b =
                row_codes[static_cast<std::size_t>(g) * 16 + (lane >> 1)];
            const int entry        = (lane & 1) ? ((b >> 4) & 0xF) : (b & 0xF);
            const float w0         = s_table[entry][0] * scale;
            const float w1         = s_table[entry][1] * scale;
            const float x0         = __bfloat162float(x[static_cast<std::size_t>(g) * kGroupK + 2 * lane]);
            const float x1         = __bfloat162float(x[static_cast<std::size_t>(g) * kGroupK + 2 * lane + 1]);
            acc                    = fmaf(w0, x0, fmaf(w1, x1, acc));
        } else if constexpr (kQ1Sign) {
            const std::uint8_t* q1_codes =
                codes + static_cast<std::size_t>(row) * kGroups * 8;
            const std::uint8_t b = q1_codes[static_cast<std::size_t>(g) * 8 + (lane >> 2)];
            const int bit0       = (b >> (7 - ((2 * lane) & 7))) & 1;
            const int bit1       = (b >> (7 - ((2 * lane + 1) & 7))) & 1;
            const float w0       = scale * (2 * bit0 - 1);
            const float w1       = scale * (2 * bit1 - 1);
            const float x0       = __bfloat162float(x[static_cast<std::size_t>(g) * kGroupK + 2 * lane]);
            const float x1       = __bfloat162float(x[static_cast<std::size_t>(g) * kGroupK + 2 * lane + 1]);
            acc                  = fmaf(w0, x0, fmaf(w1, x1, acc));
        } else {
            const std::uint8_t* cg = row_codes + static_cast<std::size_t>(g) * 16;
            const float w0         = q2_decode_one(cg, lane, scale);
            const float w1         = q2_decode_one(cg, lane + 32, scale);
            const float x0 = __bfloat162float(x[static_cast<std::size_t>(g) * kGroupK + lane]);
            const float x1 = __bfloat162float(x[static_cast<std::size_t>(g) * kGroupK + lane + 32]);
            acc             = fmaf(w0, x0, acc);
            acc             = fmaf(w1, x1, acc);
        }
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
inline void q2_rowsplit_gemv_launch_kernel(const __nv_bfloat16* x, const std::uint8_t* codes,
                                           const std::uint16_t* scales, __nv_bfloat16* out,
                                           cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    constexpr int kBlockThreads  = kWarpsPerBlock * 32;
    const int grid               = (kN + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (q1_sign_gemv_env_on()) {
        q2_rowsplit_gemv_kernel<kN, kK, kResidual, false, 0, false, false, true>
            <<<grid, kBlockThreads, 0, stream>>>(x, codes, scales, out, nullptr);
    } else if (q2_quad_codebook_env_on()) {
        q2_rowsplit_gemv_kernel<kN, kK, kResidual, false, 0, false, true>
            <<<grid, kBlockThreads, 0, stream>>>(x, codes, scales, out, nullptr);
    } else if (q2_pair_codebook_env_on()) {
        q2_rowsplit_gemv_kernel<kN, kK, kResidual, false, 0, true>
            <<<grid, kBlockThreads, 0, stream>>>(x, codes, scales, out, nullptr);
    } else {
        q2_rowsplit_gemv_kernel<kN, kK, kResidual>
            <<<grid, kBlockThreads, 0, stream>>>(x, codes, scales, out, nullptr);
    }
}

template <int kNmax, int kK>
inline void q2_rowsplit_gemv_launch_rows(const __nv_bfloat16* x, const std::uint8_t* codes,
                                         const std::uint16_t* scales, __nv_bfloat16* out,
                                         std::int32_t rows, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    constexpr int kBlockThreads  = kWarpsPerBlock * 32;
    if (rows > kNmax) { throw std::invalid_argument("q2 gemv rows exceed instantiated bound"); }
    const int grid = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    if (q1_sign_gemv_env_on()) {
        q2_rowsplit_gemv_kernel<kNmax, kK, false, false, 0, false, false, true>
            <<<grid, kBlockThreads, 0, stream>>>(x, codes, scales, out, nullptr, rows);
    } else if (q2_quad_codebook_env_on()) {
        q2_rowsplit_gemv_kernel<kNmax, kK, false, false, 0, false, true>
            <<<grid, kBlockThreads, 0, stream>>>(x, codes, scales, out, nullptr, rows);
    } else if (q2_pair_codebook_env_on()) {
        q2_rowsplit_gemv_kernel<kNmax, kK, false, false, 0, true><<<grid, kBlockThreads, 0, stream>>>(
            x, codes, scales, out, nullptr, rows);
    } else {
        q2_rowsplit_gemv_kernel<kNmax, kK, false><<<grid, kBlockThreads, 0, stream>>>(
            x, codes, scales, out, nullptr, rows);
    }
}

template <int kN, int kK, bool kResidual = false>
inline void q1_rowsplit_gemv_launch_kernel(const __nv_bfloat16* x, const std::uint8_t* codes,
                                           const std::uint16_t* scales, __nv_bfloat16* out,
                                           cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    constexpr int kBlockThreads  = kWarpsPerBlock * 32;
    const int grid               = (kN + kWarpsPerBlock - 1) / kWarpsPerBlock;
    q2_rowsplit_gemv_kernel<kN, kK, kResidual, false, 0, false, false, true>
        <<<grid, kBlockThreads, 0, stream>>>(x, codes, scales, out, nullptr);
}

template <int kNmax, int kK>
inline void q1_rowsplit_gemv_launch_rows(const __nv_bfloat16* x, const std::uint8_t* codes,
                                         const std::uint16_t* scales, __nv_bfloat16* out,
                                         std::int32_t rows, cudaStream_t stream) {
    constexpr int kWarpsPerBlock = 4;
    constexpr int kBlockThreads  = kWarpsPerBlock * 32;
    if (rows > kNmax) { throw std::invalid_argument("q1 gemv rows exceed instantiated bound"); }
    const int grid = (rows + kWarpsPerBlock - 1) / kWarpsPerBlock;
    q2_rowsplit_gemv_kernel<kNmax, kK, false, false, 0, false, false, true>
        <<<grid, kBlockThreads, 0, stream>>>(x, codes, scales, out, nullptr, rows);
}

}
