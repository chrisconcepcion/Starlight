#pragma once

#include "core/multi_gpu/tp_env.h"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdio>

namespace starlight::ops::detail {

namespace q3_pipe_detail {

constexpr int kGroupsPerTile = 16;
constexpr int kCodeBytesPerTile = kGroupsPerTile * Q3RowSplitStorage::kCodeBytesPerGroup;
constexpr int kCodeVecsPerTile  = kCodeBytesPerTile / 16;
constexpr int kScaleVecsPerTile = kGroupsPerTile * 2 / 16;

__device__ __forceinline__ void
issue_tile(uint4* __restrict__ s_codes, const std::uint8_t* __restrict__ code_row,
           int tile, int tile_groups, int lane) {
    if (lane < tile_groups) {
        const std::uint8_t* src = code_row +
            static_cast<std::int64_t>(tile * kGroupsPerTile + lane) *
                Q3RowSplitStorage::kCodeBytesPerGroup;
        std::uint8_t* dst = reinterpret_cast<std::uint8_t*>(&s_codes[0]) + lane *
                            Q3RowSplitStorage::kCodeBytesPerGroup;
        pipe_copy<8>(dst, src);
        pipe_copy<8>(dst + 8, src + 8);
        pipe_copy<8>(dst + 16, src + 16);
    }
    pipe_commit();
}

__device__ __forceinline__ float
consume_tile(const __nv_bfloat16* __restrict__ xg, const uint4* __restrict__ s_codes,
             const std::uint16_t* __restrict__ scale_row, int tile, int tile_groups, int lane,
             float acc) {
    const auto* codes = reinterpret_cast<const std::uint8_t*>(s_codes);
    const int g0      = tile * kGroupsPerTile;
#pragma unroll
    for (int tg = 0; tg < kGroupsPerTile; ++tg) {
        if (tg >= tile_groups) { break; }
        const float scale = __half2float(__ushort_as_half(scale_row[g0 + tg]));
        const std::uint8_t* cg = codes + tg * Q3RowSplitStorage::kCodeBytesPerGroup;
        const float w0 = q3_decode_one(cg, lane, scale);
        const float w1 = q3_decode_one(cg, lane + 32, scale);
        const int k0   = (g0 + tg) * Q3RowSplitStorage::kGroupK;
        acc = fmaf(w0, __bfloat162float(xg[k0 + lane]), acc);
        acc = fmaf(w1, __bfloat162float(xg[k0 + lane + 32]), acc);
    }
    return acc;
}

__device__ __forceinline__ float
consume_tile_t2(const __nv_bfloat16* __restrict__ xg, const uint4* __restrict__ s_codes,
                const std::uint16_t* __restrict__ scale_row, int tile, int tile_groups, int lane,
                float acc) {
    const auto* codes = reinterpret_cast<const std::uint8_t*>(s_codes);
    const int g0      = tile * kGroupsPerTile;
    const int kPair   = 2 * lane;
#pragma unroll
    for (int tg = 0; tg < kGroupsPerTile; ++tg) {
        if (tg >= tile_groups) { break; }
        const float scale = __half2float(__ushort_as_half(scale_row[g0 + tg]));
        const std::uint8_t* cg = codes + tg * Q3RowSplitStorage::kCodeBytesPerGroup;
        float w0, w1;
        q3_decode_pair_even(cg, lane, scale, w0, w1);
        const int k0 = (g0 + tg) * Q3RowSplitStorage::kGroupK + kPair;
        const __nv_bfloat162 xv = *reinterpret_cast<const __nv_bfloat162*>(&xg[k0]);
        acc = fmaf(w0, __bfloat162float(xv.x), acc);
        acc = fmaf(w1, __bfloat162float(xv.y), acc);
    }
    return acc;
}

}

template <int kN, int kK, int kRowsPerBlock, int kStages, bool kStageX, bool kResidual = true,
          bool kT2Consume = false>
__global__ void __launch_bounds__(kRowsPerBlock * 32, 12)
q3_rowsplit_gemv_pipe_kernel(const __nv_bfloat16* __restrict__ x,
                             const std::uint8_t* __restrict__ codes,
                             const std::uint16_t* __restrict__ scales,
                             __nv_bfloat16* __restrict__ out) {
    namespace qd = q3_pipe_detail;
    constexpr int kGroups   = kK / Q3RowSplitStorage::kGroupK;
    constexpr int kTiles    = (kGroups + qd::kGroupsPerTile - 1) / qd::kGroupsPerTile;
    constexpr int kPrefetch = kStages - 1;
    static_assert(kRowsPerBlock >= 1, "need a row");
    static_assert(kStages >= 2, "need at least double buffering");

    __shared__ __align__(16) __nv_bfloat16 x_sh[kStageX ? kK : 1];
    __shared__ __align__(16) uint4 s_codes[kRowsPerBlock][kStages]
                                          [qd::kGroupsPerTile * 3 / 2];

    if constexpr (kStageX) {
        auto* x_sh_v    = reinterpret_cast<uint4*>(x_sh);
        const auto* x_g = reinterpret_cast<const uint4*>(x);
        constexpr int kXVecs = kK / 8;
        for (int i = static_cast<int>(threadIdx.x); i < kXVecs; i += static_cast<int>(blockDim.x)) {
            x_sh_v[i] = x_g[i];
        }
        __syncthreads();
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kRowsPerBlock + warp;
    if (row >= kN) { return; }

    const std::uint8_t*   code_row  = codes + static_cast<std::int64_t>(row) * kGroups *
                                      Q3RowSplitStorage::kCodeBytesPerGroup;
    const std::uint16_t*  scale_row = scales + static_cast<std::int64_t>(row) * kGroups;
    const __nv_bfloat16*  xg        = kStageX ? x_sh : x;

#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
        if (p < kTiles) {
            qd::issue_tile(s_codes[warp][p], code_row, p,
                           min(qd::kGroupsPerTile, kGroups - p * qd::kGroupsPerTile), lane);
        } else {
            pipe_commit();
        }
    }

    float acc = 0.0f;
#pragma unroll 1
    for (int tile = 0; tile < kTiles; ++tile) {
        const int fetch = tile + kPrefetch;
        if (fetch < kTiles) {
            qd::issue_tile(s_codes[warp][fetch % kStages], code_row, fetch,
                           min(qd::kGroupsPerTile, kGroups - fetch * qd::kGroupsPerTile), lane);
        } else {
            pipe_commit();
        }
        pipe_wait<kPrefetch>();
        __syncwarp();
        acc = kT2Consume
                  ? qd::consume_tile_t2(xg, s_codes[warp][tile % kStages], scale_row, tile,
                                        min(qd::kGroupsPerTile, kGroups - tile * qd::kGroupsPerTile),
                                        lane, acc)
                  : qd::consume_tile(xg, s_codes[warp][tile % kStages], scale_row, tile,
                                     min(qd::kGroupsPerTile, kGroups - tile * qd::kGroupsPerTile),
                                     lane, acc);
        __syncwarp();
    }

    acc = starlight::ops::warp_reduce_sum(acc);
    if constexpr (kResidual) {
        if (lane == 0) { acc = __bfloat162float(out[row]) + acc; }
    }
    if (lane == 0) { out[row] = __float2bfloat16_rn(acc); }
}

template <int kN, int kK, bool kResidual = true>
inline void q3_rowsplit_gemv_pipe_launch(const __nv_bfloat16* x, const std::uint8_t* codes,
                                         const std::uint16_t* scales, __nv_bfloat16* out,
                                         cudaStream_t stream) {
    constexpr int kRowsPerBlock = 4;
    constexpr int kStages       = 2;
    constexpr bool kStageX      = (kK * static_cast<long long>(sizeof(__nv_bfloat16)) <= 16384);
    constexpr int kGrid         = (kN + kRowsPerBlock - 1) / kRowsPerBlock;
    const bool t2               = starlight::env_flag("STARLIGHT_Q3_GEMV_T2", true);
    if (t2) {
        static const bool t2_logged = [n = kN, kk = kK] {
            std::fprintf(stderr,
                         "q3_gemv ARM: kN=%d kK=%d arm=T2/uint4-consume (STARLIGHT_Q3_GEMV_T2=1, "
                         "pair ownership lane->(2l,2l+1))\n",
                         n, kk);
            return true;
        }();
        (void)t2_logged;
    } else {
        static const bool scalar_logged = [n = kN, kk = kK] {
            std::fprintf(stderr, "q3_gemv ARM: kN=%d kK=%d pipe-scalar (STARLIGHT_Q3_GEMV_T2 unset/0)\n",
                         n, kk);
            return true;
        }();
        (void)scalar_logged;
    }
    if (t2) {
        q3_rowsplit_gemv_pipe_kernel<kN, kK, kRowsPerBlock, kStages, kStageX, kResidual, true>
            <<<kGrid, kRowsPerBlock * 32, 0, stream>>>(x, codes, scales, out);
    } else {
        q3_rowsplit_gemv_pipe_kernel<kN, kK, kRowsPerBlock, kStages, kStageX, kResidual, false>
            <<<kGrid, kRowsPerBlock * 32, 0, stream>>>(x, codes, scales, out);
    }
    CUDA_CHECK(cudaGetLastError());
}

}
