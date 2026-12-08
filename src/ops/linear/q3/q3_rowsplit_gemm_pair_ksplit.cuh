#pragma once

#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/q3/q3_mma_decode_atom.cuh"
#include "ops/linear/q3/q3_prmt_decode_atom.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace starlight::ops::detail {

template <bool PairCodesStage_ = false, Cache QuantCache_ = Cache::ca,
          class Atom_ = Q3MmaDecodeAtom>
struct Q3PairKSplitScheduleT {
    using Atom = Atom_;

    static constexpr int kBlockRows = 64;
    static constexpr int kBlockCols = 16;
    static constexpr int kBlockK    = Q3RowSplitStorage::kGroupK;
    static constexpr int kKSplit    = 2;
    static constexpr int kRowGroups = 4;
    static constexpr int kWarps     = kRowGroups * kKSplit;
    static constexpr int kThreads   = kWarps * 32;
    static constexpr int kStages    = 2;
    static constexpr int kMinBlocks = 6;
    static constexpr int kWarpRows  = 16;
    static constexpr int kWarpCols  = 16;
    static constexpr int kMmaRows   = kWarpRows / 16;
    static constexpr int kMmaCols   = kWarpCols / 8;
    static constexpr int kMmaKSteps = kBlockK / 16;
    static constexpr int kCodeBytes = Q3RowSplitStorage::kCodeBytesPerGroup;

    static constexpr bool kPairCodesStage = PairCodesStage_;
    static constexpr Cache kQuantCache    = QuantCache_;
    static constexpr int kPairCodesBytes  = 2 * kCodeBytes;
    static constexpr int kPairScaleBytes  = 2 * 2;
    static constexpr int kPairChunks      = kPairCodesBytes / 16;
    static_assert(!kPairCodesStage || kPairChunks * 16 == kPairCodesBytes,
                  "pair codes plane must tile exactly into 16 B chunks (cg contract)");
    static_assert(!kPairCodesStage || kStages == 2,
                  "pair-slot staging schedule (codes go out on even tiles only, pair "
                  "slot = pair%S) is derived at S==2; re-derive before widening");

    static constexpr int kQuantPlaneBytes =
        kPairCodesStage
            ? kStages * kKSplit * kBlockRows * (kPairCodesBytes + kPairScaleBytes)
            : kStages * kKSplit * kBlockRows * (kCodeBytes + 2);
    static constexpr int kSharedBytes =
        kKSplit * kBlockRows * kBlockK * static_cast<int>(sizeof(__nv_bfloat16)) +
        kStages * kKSplit * kBlockCols * kBlockK *
            static_cast<int>(sizeof(__nv_bfloat16)) +
        kQuantPlaneBytes +
        kBlockRows * kBlockCols * static_cast<int>(sizeof(float));
    static_assert(kSharedBytes == (kPairCodesStage ? 41984 : 35328),
                  "pair k-split smem budget drifted from the header note");
    static_assert(kSharedBytes <= 48 * 1024, "pair k-split smem exceeds the 48 KiB budget");
};

using Q3PairKSplitSchedule = Q3PairKSplitScheduleT<false, Cache::ca>;
using Q3PairKSplitScheduleCG = Q3PairKSplitScheduleT<true, Cache::cg>;
using Q3PairKSplitScheduleCAPRMT = Q3PairKSplitScheduleT<false, Cache::ca, Q3PrmtDecodeAtom>;
using Q3PairKSplitScheduleCGPRMT = Q3PairKSplitScheduleT<true, Cache::cg, Q3PrmtDecodeAtom>;
static_assert(Q3PairKSplitScheduleCAPRMT::kSharedBytes == Q3PairKSplitSchedule::kSharedBytes &&
                  Q3PairKSplitScheduleCGPRMT::kSharedBytes == Q3PairKSplitScheduleCG::kSharedBytes,
              "the PRMT atom must not move the k-split staging budget (layout is size-0)");

__device__ __forceinline__ int q3_pair_ksplit_swizzle_k64(int row, int col) {
    return ((((col >> 3) ^ (row & 7)) & 7) << 3) | (col & 7);
}

template <class Schedule_>
__global__ __launch_bounds__(Schedule_::kThreads, Schedule_::kMinBlocks) void
q3_rowsplit_gemm_pair_ksplit_kernel(const __nv_bfloat16* __restrict__ x,
                                    const std::uint8_t* __restrict__ codes,
                                    const std::uint16_t* __restrict__ scales,
                                    __nv_bfloat16* __restrict__ out, std::int32_t rows,
                                    std::int32_t k, std::int32_t cols,
                                    std::int32_t padded_k) {
    using Schedule = Schedule_;
    constexpr int BM = Schedule::kBlockRows;
    constexpr int BN = Schedule::kBlockCols;
    constexpr int BK = Schedule::kBlockK;
    constexpr int KS = Schedule::kKSplit;
    constexpr int S  = Schedule::kStages;
    constexpr int MT = Schedule::kMmaRows;
    constexpr int NT = Schedule::kMmaCols;
    constexpr int KSUB = Schedule::kMmaKSteps;

    __shared__ __align__(16) __nv_bfloat16 As[KS][BM * BK];
    __shared__ __align__(16) __nv_bfloat16 Bs[S][KS][BN * BK];
    constexpr int kCrSlotBytes = BM * Schedule::kCodeBytes;
    constexpr int kSrSlotBytes = BM * 2;
    constexpr int kCpSlotBytes = BM * Schedule::kPairCodesBytes;
    constexpr int kSpSlotBytes = BM * Schedule::kPairScaleBytes;
    constexpr int kQuantSmemBytes =
        Schedule::kPairCodesStage ? S * KS * (kCpSlotBytes + kSpSlotBytes)
                                  : S * KS * (kCrSlotBytes + kSrSlotBytes);
    __shared__ __align__(16) std::uint8_t QuantSmem[kQuantSmemBytes];
    constexpr int kSrOffset = Schedule::kPairCodesStage ? 0 : S * KS * kCrSlotBytes;
    constexpr int kSpOffset = Schedule::kPairCodesStage ? S * KS * kCpSlotBytes : 0;
    [[maybe_unused]] auto* Cr = reinterpret_cast<std::uint8_t (*)[KS][kCrSlotBytes]>(
        QuantSmem);
    [[maybe_unused]] auto* Sr = reinterpret_cast<std::uint16_t (*)[KS][BM]>(
        QuantSmem + kSrOffset);
    [[maybe_unused]] std::uint8_t* const Cp = QuantSmem;
    [[maybe_unused]] std::uint8_t* const Sp = QuantSmem + kSpOffset;
    __shared__ __align__(16) float Psum[BM * BN];

    const int groups_per_row = padded_k / Schedule::kBlockK;
    const int tiles_per_split = padded_k / (Schedule::kBlockK * KS);
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ks   = warp / Schedule::kRowGroups;
    const int rg   = warp % Schedule::kRowGroups;
    const int mma_row    = lane >> 2;
    const int mma_col    = lane & 3;
    const int row0       = static_cast<int>(blockIdx.x) * BM;
    const int col0       = static_cast<int>(blockIdx.y) * BN;
    const int k_group0   = ks * tiles_per_split;

    float accum[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int ni = 0; ni < NT; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) accum[mi][ni][q] = 0.0f;

    auto stage_activation = [&](int stage, int local_tile) {
        const int kk0 = (k_group0 + local_tile) * BK;
        constexpr int kStagers = Schedule::kThreads / KS;
        const int stid = tid % kStagers;
#pragma unroll 1
        for (int item = stid; item < BN * (BK / 8); item += kStagers) {
            const int local_col = item / (BK / 8);
            const int k8        = item - local_col * (BK / 8);
            const int kk        = kk0 + k8 * 8;
            const int col       = col0 + local_col;
            auto* dst = &Bs[stage][ks][local_col * BK + q3_pair_ksplit_swizzle_k64(local_col, k8 * 8)];
            if (col < cols && kk + 8 <= k) {
                cp_async<16, Cache::ca>(dst, &x[static_cast<std::int64_t>(col) * k + kk]);
            } else {
                store_vec(dst, make_int4(0, 0, 0, 0));
            }
        }
    };
    auto stage_quant_codes = [&](int stage, int local_tile) {
        if constexpr (!Schedule::kPairCodesStage) {
        const int group = k_group0 + local_tile;
        constexpr int kStagers = Schedule::kThreads / KS;
        const int stid = tid % kStagers;
#pragma unroll 1
        for (int item = stid; item < BM * 3; item += kStagers) {
            const int local_row = item / 3;
            const int chunk     = item - local_row * 3;
            const int row       = row0 + local_row;
            if (row < rows) {
                const std::int64_t gidx = static_cast<std::int64_t>(row) * groups_per_row + group;
                cp_async<8, Schedule::kQuantCache>(&Cr[stage][ks][local_row * Schedule::kCodeBytes + chunk * 8],
                                       &codes[gidx * Schedule::kCodeBytes + chunk * 8]);
            } else {
                store_vec(&Cr[stage][ks][local_row * Schedule::kCodeBytes + chunk * 8],
                          static_cast<std::uint64_t>(0));
            }
        }
        for (int local_row = stid; local_row < BM; local_row += kStagers) {
            const int row = row0 + local_row;
            Sr[stage][ks][local_row] =
                (row < rows && group < groups_per_row)
                    ? scales[static_cast<std::int64_t>(row) * groups_per_row + group]
                    : std::uint16_t(0);
        }
        } else {
        if (local_tile % 2 == 0) {
            const int pair = (k_group0 + local_tile) / 2;
            const int slot = pair % S;
            const int pairs_per_row = groups_per_row / 2;
            constexpr int kStagers = Schedule::kThreads / KS;
            const int stid = tid % kStagers;
#pragma unroll 1
            for (int item = stid; item < BM * Schedule::kPairChunks; item += kStagers) {
                const int row_chunk = item / Schedule::kPairChunks;
                const int chunk     = item - row_chunk * Schedule::kPairChunks;
                const int row       = row0 + row_chunk;
                const std::int64_t pidx =
                    (static_cast<std::int64_t>(row) * pairs_per_row + pair) *
                    Schedule::kPairCodesBytes;
                std::uint8_t* dst =
                    &Cp[(slot * KS + ks) * kCpSlotBytes +
                        row_chunk * Schedule::kPairCodesBytes + chunk * 16];
                if (row < rows) {
                    cp_async<16, Schedule::kQuantCache>(dst, &codes[pidx + chunk * 16]);
                } else {
                    store_vec(dst, make_uint4(0, 0, 0, 0));
                }
            }
#pragma unroll 1
            for (int local_row = stid; local_row < BM; local_row += kStagers) {
                const int row = row0 + local_row;
                const std::uint16_t* src =
                    &scales[(static_cast<std::int64_t>(row) * pairs_per_row + pair) * 2];
                auto* dst = reinterpret_cast<std::uint16_t*>(
                    &Sp[(slot * KS + ks) * kSpSlotBytes +
                        local_row * Schedule::kPairScaleBytes]);
                dst[0] = (row < rows) ? src[0] : std::uint16_t(0);
                dst[1] = (row < rows) ? src[1] : std::uint16_t(0);
            }
        }
        (void)stage;
        }
    };
    auto stage_inputs = [&](int stage, int local_tile) {
        stage_activation(stage, local_tile);
        stage_quant_codes(stage, local_tile);
    };

    auto decode_weight = [&](int stage, int local_tile) {
        if constexpr (Schedule::kPairCodesStage) {
        const int pair = (k_group0 + local_tile) / 2;
        const int half = local_tile & 1;
        const int slot = pair % S;
        const int rows_per_warp = BM / Schedule::kRowGroups;
        const int row_begin = rg * rows_per_warp;
#pragma unroll 1
        for (int lr = 0; lr < rows_per_warp; ++lr) {
            const int local_row = row_begin + lr;
            auto* dst = &As[ks][local_row * BK];
            const std::uint8_t* codes_base =
                &Cp[(slot * KS + ks) * kCpSlotBytes + local_row * Schedule::kPairCodesBytes +
                    half * Schedule::kCodeBytes];
            const std::uint8_t* scale_ptr =
                &Sp[(slot * KS + ks) * kSpSlotBytes + local_row * Schedule::kPairScaleBytes +
                    half * 2];
            const __nv_bfloat162 weights =
                Schedule::Atom::decode_pair(codes_base, scale_ptr, 0, lane);
            const int shared_col = q3_pair_ksplit_swizzle_k64(local_row, 2 * lane);
            store_vec(&dst[shared_col], weights);
        }
        } else {
        const int rows_per_warp = BM / Schedule::kRowGroups;
        const int row_begin = rg * rows_per_warp;
#pragma unroll 1
        for (int lr = 0; lr < rows_per_warp; ++lr) {
            const int local_row = row_begin + lr;
            auto* dst = &As[ks][local_row * BK];
            const std::uint8_t* scale_ptr =
                reinterpret_cast<const std::uint8_t*>(&Sr[stage][ks][local_row]);
            const __nv_bfloat162 weights =
                Schedule::Atom::decode_pair(Cr[stage][ks], scale_ptr, local_row, lane);
            const int shared_col = q3_pair_ksplit_swizzle_k64(local_row, 2 * lane);
            store_vec(&dst[shared_col], weights);
        }
        }
    };

#pragma unroll
    for (int stage = 0; stage < S; ++stage) {
        if (stage < tiles_per_split) { stage_inputs(stage, stage); }
        cp_commit();
    }

    const int a_matrix     = lane >> 3;
    const int a_inner_row  = lane & 7;
    const int a_row_offset = a_inner_row + ((a_matrix & 1) << 3);
    const int a_col_offset = (a_matrix >> 1) << 3;
    const int b_inner_row  = lane & 7;
    const int b_k_offset   = ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int local_tile = 0; local_tile < tiles_per_split; ++local_tile) {
        const int stage = local_tile % S;
        cp_wait<S - 1>();
        __syncthreads();
        decode_weight(stage, local_tile);
        __syncthreads();

        auto load_fragments = [&](int k_step, unsigned (&a_frag)[MT][4],
                                  unsigned (&b_frag)[NT][2]) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int row = rg * Schedule::kWarpRows + mi * 16 + a_row_offset;
                const int col = k_step + a_col_offset;
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            smem_addr(&As[ks][row * BK + q3_pair_ksplit_swizzle_k64(row, col)]));
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int row = ni * 8 + b_inner_row;
                const int col = k_step + b_k_offset;
                ldmatrix_x2(b_frag[ni][0], b_frag[ni][1],
                            smem_addr(&Bs[stage][ks][row * BK +
                                                     q3_pair_ksplit_swizzle_k64(row, col)]));
            }
        };

        unsigned a_frag[2][MT][4];
        unsigned b_frag[2][NT][2];
        load_fragments(0, a_frag[0], b_frag[0]);
#pragma unroll
        for (int ki = 0; ki < KSUB; ++ki) {
            const int cur = ki & 1, nxt = (ki + 1) & 1;
            if (ki + 1 < KSUB) { load_fragments((ki + 1) * 16, a_frag[nxt], b_frag[nxt]); }
            (void)cur;
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                for (int ni = 0; ni < NT; ++ni)
                    mma_bf16(accum[mi][ni][0], accum[mi][ni][1], accum[mi][ni][2],
                             accum[mi][ni][3], a_frag[cur][mi][0], a_frag[cur][mi][1],
                             a_frag[cur][mi][2], a_frag[cur][mi][3], b_frag[cur][ni][0],
                             b_frag[cur][ni][1]);
        }

        __syncthreads();
        const int prefetch_tile = local_tile + S;
        if (prefetch_tile < tiles_per_split) { stage_inputs(stage, prefetch_tile); }
        cp_commit();
    }

    if (ks == 0) {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int out_row0 = rg * Schedule::kWarpRows + mi * 16 + mma_row;
            const int out_row1 = out_row0 + 8;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int out_col0 = ni * 8 + 2 * mma_col;
                Psum[out_row0 * BN + out_col0]     = accum[mi][ni][0];
                Psum[out_row0 * BN + out_col0 + 1] = accum[mi][ni][1];
                Psum[out_row1 * BN + out_col0]     = accum[mi][ni][2];
                Psum[out_row1 * BN + out_col0 + 1] = accum[mi][ni][3];
            }
        }
    }
    __syncthreads();
    if (ks == 1) {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int out_row0 = rg * Schedule::kWarpRows + mi * 16 + mma_row;
            const int out_row1 = out_row0 + 8;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int out_col0 = ni * 8 + 2 * mma_col;
                const float v00 = Psum[out_row0 * BN + out_col0] + accum[mi][ni][0];
                const float v01 = Psum[out_row0 * BN + out_col0 + 1] + accum[mi][ni][1];
                const float v10 = Psum[out_row1 * BN + out_col0] + accum[mi][ni][2];
                const float v11 = Psum[out_row1 * BN + out_col0 + 1] + accum[mi][ni][3];
                const int r0 = row0 + out_row0;
                const int r1 = row0 + out_row1;
                const int c0 = col0 + out_col0;
                if (r0 < rows) {
                    if (c0 < cols) { out[static_cast<std::int64_t>(c0) * rows + r0] = __float2bfloat16_rn(v00); }
                    if (c0 + 1 < cols) { out[static_cast<std::int64_t>(c0 + 1) * rows + r0] = __float2bfloat16_rn(v01); }
                }
                if (r1 < rows) {
                    if (c0 < cols) { out[static_cast<std::int64_t>(c0) * rows + r1] = __float2bfloat16_rn(v10); }
                    if (c0 + 1 < cols) { out[static_cast<std::int64_t>(c0 + 1) * rows + r1] = __float2bfloat16_rn(v11); }
                }
            }
        }
    }
}

template <class Schedule_, int CrossKS_ = 2>
__global__ __launch_bounds__(Schedule_::kThreads, Schedule_::kMinBlocks) void
q3_rowsplit_gemm_pair_ctasksplit_kernel(const __nv_bfloat16* __restrict__ x,
                                        const std::uint8_t* __restrict__ codes,
                                        const std::uint16_t* __restrict__ scales,
                                        float* __restrict__ partial, std::int32_t rows,
                                        std::int32_t k, std::int32_t cols,
                                        std::int32_t padded_k) {
    using Schedule = Schedule_;
    constexpr int BM = Schedule::kBlockRows;
    constexpr int BN = Schedule::kBlockCols;
    constexpr int BK = Schedule::kBlockK;
    constexpr int KS = Schedule::kKSplit;
    constexpr int S  = Schedule::kStages;
    constexpr int MT = Schedule::kMmaRows;
    constexpr int NT = Schedule::kMmaCols;
    constexpr int KSUB = Schedule::kMmaKSteps;
    constexpr int XKS = CrossKS_;
    static_assert(XKS >= 2 && (XKS & (XKS - 1)) == 0,
                  "cross-CTA split factor must be a power of two (fixed reduce order)");
    static_assert(Schedule::kPairCodesStage,
                  "the cross-CTA arm composes with the promoted cg staging grammar");

    __shared__ __align__(16) __nv_bfloat16 As[KS][BM * BK];
    __shared__ __align__(16) __nv_bfloat16 Bs[S][KS][BN * BK];
    constexpr int kCpSlotBytes = BM * Schedule::kPairCodesBytes;
    constexpr int kSpSlotBytes = BM * Schedule::kPairScaleBytes;
    constexpr int kQuantSmemBytes = S * KS * (kCpSlotBytes + kSpSlotBytes);
    __shared__ __align__(16) std::uint8_t QuantSmem[kQuantSmemBytes];
    std::uint8_t* const Cp = QuantSmem;
    std::uint8_t* const Sp = QuantSmem + S * KS * kCpSlotBytes;

    const int groups_per_row    = padded_k / Schedule::kBlockK;
    const int groups_per_cross  = groups_per_row / XKS;
    const int tiles_per_split   = groups_per_cross / KS;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ks   = warp / Schedule::kRowGroups;
    const int rg   = warp % Schedule::kRowGroups;
    const int mma_row    = lane >> 2;
    const int mma_col    = lane & 3;
    const int row0       = static_cast<int>(blockIdx.x) * BM;
    const int col0       = 0;
    const int cross      = static_cast<int>(blockIdx.y);
    const int k_group0   = cross * groups_per_cross + ks * tiles_per_split;

    float accum[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int ni = 0; ni < NT; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) accum[mi][ni][q] = 0.0f;

    auto stage_activation = [&](int stage, int local_tile) {
        const int kk0 = (k_group0 + local_tile) * BK;
        constexpr int kStagers = Schedule::kThreads / KS;
        const int stid = tid % kStagers;
#pragma unroll 1
        for (int item = stid; item < BN * (BK / 8); item += kStagers) {
            const int local_col = item / (BK / 8);
            const int k8        = item - local_col * (BK / 8);
            const int kk        = kk0 + k8 * 8;
            const int col       = col0 + local_col;
            auto* dst = &Bs[stage][ks][local_col * BK + q3_pair_ksplit_swizzle_k64(local_col, k8 * 8)];
            if (col < cols && kk + 8 <= k) {
                cp_async<16, Cache::ca>(dst, &x[static_cast<std::int64_t>(col) * k + kk]);
            } else {
                store_vec(dst, make_int4(0, 0, 0, 0));
            }
        }
    };
    auto stage_quant_codes = [&](int stage, int local_tile) {
        if (local_tile % 2 == 0) {
            const int pair = (k_group0 + local_tile) / 2;
            const int slot = pair % S;
            const int pairs_per_row = groups_per_row / 2;
            constexpr int kStagers = Schedule::kThreads / KS;
            const int stid = tid % kStagers;
#pragma unroll 1
            for (int item = stid; item < BM * Schedule::kPairChunks; item += kStagers) {
                const int row_chunk = item / Schedule::kPairChunks;
                const int chunk     = item - row_chunk * Schedule::kPairChunks;
                const int row       = row0 + row_chunk;
                const std::int64_t pidx =
                    (static_cast<std::int64_t>(row) * pairs_per_row + pair) *
                    Schedule::kPairCodesBytes;
                std::uint8_t* dst =
                    &Cp[(slot * KS + ks) * kCpSlotBytes +
                        row_chunk * Schedule::kPairCodesBytes + chunk * 16];
                if (row < rows) {
                    cp_async<16, Schedule::kQuantCache>(dst, &codes[pidx + chunk * 16]);
                } else {
                    store_vec(dst, make_uint4(0, 0, 0, 0));
                }
            }
#pragma unroll 1
            for (int local_row = stid; local_row < BM; local_row += kStagers) {
                const int row = row0 + local_row;
                const std::uint16_t* src =
                    &scales[(static_cast<std::int64_t>(row) * pairs_per_row + pair) * 2];
                auto* dst = reinterpret_cast<std::uint16_t*>(
                    &Sp[(slot * KS + ks) * kSpSlotBytes +
                        local_row * Schedule::kPairScaleBytes]);
                dst[0] = (row < rows) ? src[0] : std::uint16_t(0);
                dst[1] = (row < rows) ? src[1] : std::uint16_t(0);
            }
        }
        (void)stage;
    };
    auto stage_inputs = [&](int stage, int local_tile) {
        stage_activation(stage, local_tile);
        stage_quant_codes(stage, local_tile);
    };
    auto decode_weight = [&](int stage, int local_tile) {
        const int pair = (k_group0 + local_tile) / 2;
        const int half = local_tile & 1;
        const int slot = pair % S;
        const int rows_per_warp = BM / Schedule::kRowGroups;
        const int row_begin = rg * rows_per_warp;
#pragma unroll 1
        for (int lr = 0; lr < rows_per_warp; ++lr) {
            const int local_row = row_begin + lr;
            auto* dst = &As[ks][local_row * BK];
            const std::uint8_t* codes_base =
                &Cp[(slot * KS + ks) * kCpSlotBytes + local_row * Schedule::kPairCodesBytes +
                    half * Schedule::kCodeBytes];
            const std::uint8_t* scale_ptr =
                &Sp[(slot * KS + ks) * kSpSlotBytes + local_row * Schedule::kPairScaleBytes +
                    half * 2];
            const __nv_bfloat162 weights =
                Schedule::Atom::decode_pair(codes_base, scale_ptr, 0, lane);
            const int shared_col = q3_pair_ksplit_swizzle_k64(local_row, 2 * lane);
            store_vec(&dst[shared_col], weights);
        }
    };

#pragma unroll
    for (int stage = 0; stage < S; ++stage) {
        if (stage < tiles_per_split) { stage_inputs(stage, stage); }
        cp_commit();
    }

    const int a_matrix     = lane >> 3;
    const int a_inner_row  = lane & 7;
    const int a_row_offset = a_inner_row + ((a_matrix & 1) << 3);
    const int a_col_offset = (a_matrix >> 1) << 3;
    const int b_inner_row  = lane & 7;
    const int b_k_offset   = ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int local_tile = 0; local_tile < tiles_per_split; ++local_tile) {
        const int stage = local_tile % S;
        cp_wait<S - 1>();
        __syncthreads();
        decode_weight(stage, local_tile);
        __syncthreads();

        auto load_fragments = [&](int k_step, unsigned (&a_frag)[MT][4],
                                  unsigned (&b_frag)[NT][2]) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int row = rg * Schedule::kWarpRows + mi * 16 + a_row_offset;
                const int col = k_step + a_col_offset;
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            smem_addr(&As[ks][row * BK + q3_pair_ksplit_swizzle_k64(row, col)]));
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int row = ni * 8 + b_inner_row;
                const int col = k_step + b_k_offset;
                ldmatrix_x2(b_frag[ni][0], b_frag[ni][1],
                            smem_addr(&Bs[stage][ks][row * BK +
                                                     q3_pair_ksplit_swizzle_k64(row, col)]));
            }
        };

        unsigned a_frag[2][MT][4];
        unsigned b_frag[2][NT][2];
        load_fragments(0, a_frag[0], b_frag[0]);
#pragma unroll
        for (int ki = 0; ki < KSUB; ++ki) {
            const int cur = ki & 1, nxt = (ki + 1) & 1;
            if (ki + 1 < KSUB) { load_fragments((ki + 1) * 16, a_frag[nxt], b_frag[nxt]); }
            (void)cur;
#pragma unroll
            for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                for (int ni = 0; ni < NT; ++ni)
                    mma_bf16(accum[mi][ni][0], accum[mi][ni][1], accum[mi][ni][2],
                             accum[mi][ni][3], a_frag[cur][mi][0], a_frag[cur][mi][1],
                             a_frag[cur][mi][2], a_frag[cur][mi][3], b_frag[cur][ni][0],
                             b_frag[cur][ni][1]);
        }

        __syncthreads();
        const int prefetch_tile = local_tile + S;
        if (prefetch_tile < tiles_per_split) { stage_inputs(stage, prefetch_tile); }
        cp_commit();
    }

    __shared__ __align__(16) float Psum[BM * BN];
    if (ks == 0) {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int out_row0 = rg * Schedule::kWarpRows + mi * 16 + mma_row;
            const int out_row1 = out_row0 + 8;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int out_col0 = ni * 8 + 2 * mma_col;
                Psum[out_row0 * BN + out_col0]     = accum[mi][ni][0];
                Psum[out_row0 * BN + out_col0 + 1] = accum[mi][ni][1];
                Psum[out_row1 * BN + out_col0]     = accum[mi][ni][2];
                Psum[out_row1 * BN + out_col0 + 1] = accum[mi][ni][3];
            }
        }
    }
    __syncthreads();
    if (ks == 1) {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int loc_row0 = rg * Schedule::kWarpRows + mi * 16 + mma_row;
            const int out_row0 = row0 + loc_row0;
            const int out_row1 = out_row0 + 8;
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int out_col0 = ni * 8 + 2 * mma_col;
                const float v00 = Psum[loc_row0 * BN + out_col0]         + accum[mi][ni][0];
                const float v01 = Psum[loc_row0 * BN + out_col0 + 1]     + accum[mi][ni][1];
                const float v10 = Psum[(loc_row0 + 8) * BN + out_col0]     + accum[mi][ni][2];
                const float v11 = Psum[(loc_row0 + 8) * BN + out_col0 + 1] + accum[mi][ni][3];
                const std::int64_t base0 =
                    static_cast<std::int64_t>(cross) * cols * rows +
                    static_cast<std::int64_t>(col0 + out_col0) * rows;
                const std::int64_t base1 =
                    static_cast<std::int64_t>(cross) * cols * rows +
                    static_cast<std::int64_t>(col0 + out_col0 + 1) * rows;
                if (out_row0 < rows) {
                    if (col0 + out_col0 < cols) { partial[base0 + out_row0] = v00; }
                    if (col0 + out_col0 + 1 < cols) { partial[base1 + out_row0] = v01; }
                }
                if (out_row1 < rows) {
                    if (col0 + out_col0 < cols) { partial[base0 + out_row1] = v10; }
                    if (col0 + out_col0 + 1 < cols) { partial[base1 + out_row1] = v11; }
                }
            }
        }
    }
}

template <int CrossKS_ = 2>
__global__ void q3_pair_ctasksplit_reduce(const float* __restrict__ partial,
                                          __nv_bfloat16* __restrict__ out,
                                          std::int32_t rows, std::int32_t cols) {
    const int stride = gridDim.x * blockDim.x;
    const int total  = rows * cols;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int c = idx / rows;
        const int r = idx - c * rows;
        float v = partial[c * static_cast<std::int64_t>(rows) + r];
#pragma unroll
        for (int s = 1; s < CrossKS_; ++s) {
            v += partial[(static_cast<std::int64_t>(s) * cols + c) * rows + r];
        }
        out[static_cast<std::int64_t>(c) * rows + r] = __float2bfloat16_rn(v);
    }
}

}
