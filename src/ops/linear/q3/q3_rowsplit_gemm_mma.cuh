#pragma once

#include "ops/common/bf16_vector.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/q3/q3_mma_decode_atom.cuh"
#include "ops/linear/q3/q3_mma_decode_atom_v2.cuh"
#include "ops/linear/q3/q3_prmt_decode_atom.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace starlight::ops::detail {

__device__ __forceinline__ int q3_mma_swizzle_k64(int row, int col) {
    return ((((col >> 3) ^ (row & 7)) & 7) << 3) | (col & 7);
}

enum class Q3FragmentPipeline { PingPong, Serial };
enum class Q3MmaEpilogue { Store, AddResidual };

template <int BlockRows_, int BlockCols_, int WarpRows_, int WarpCols_, int PipelineStages_,
          int LaunchBoundsMinBlocks_, Q3FragmentPipeline FragmentPipeline_,
          Cache QuantCache_ = Cache::cg, Cache ActivationCache_ = Cache::cg,
          int CodeBytes_ = Q3RowSplitStorage::kCodeBytesPerGroup,
          class Atom_ = Q3MmaDecodeAtom, bool PairCodesStage_ = false>
struct Q3RowSplitMmaGemmSchedule {
    static constexpr int kBlockRows  = BlockRows_;
    static constexpr int kBlockCols  = BlockCols_;
    static constexpr int kBlockK     = Q3RowSplitStorage::kGroupK;
    using Atom = Atom_;
    static constexpr int kGroupK = Q3RowSplitStorage::kGroupK;
    static constexpr int kWarpRows   = WarpRows_;
    static constexpr int kWarpCols   = WarpCols_;
    static constexpr int kPipelineStages        = PipelineStages_;
    static constexpr int kLaunchBoundsMinBlocks = LaunchBoundsMinBlocks_;
    static constexpr Q3FragmentPipeline kFragmentPipeline = FragmentPipeline_;
    static constexpr Cache kQuantCache      = QuantCache_;
    static constexpr Cache kActivationCache = ActivationCache_;

    static constexpr int kWarpGridRows = kBlockRows / kWarpRows;
    static constexpr int kWarpGridCols = kBlockCols / kWarpCols;
    static constexpr int kWarps   = kWarpGridRows * kWarpGridCols;
    static constexpr int kThreads = kWarps * 32;
    static constexpr int kMmaRows    = kWarpRows / 16;
    static constexpr int kMmaCols    = kWarpCols / 8;
    static constexpr int kMmaKSteps  = kBlockK / 16;
    static constexpr int kGroupsPerK = kBlockK / Q3RowSplitStorage::kGroupK;
    static constexpr int kScaleBytes = 2;
    static constexpr int kCodeBytesPerGroup = CodeBytes_;
    static constexpr int kStageChunks       = CodeBytes_ / 8;
    static constexpr bool kPairCodesStage = PairCodesStage_;
    static constexpr int kPairCodesBytes = 2 * kCodeBytesPerGroup;
    static constexpr int kPairScaleBytes = 2 * kScaleBytes;
    static constexpr int kPairChunks     = kPairCodesBytes / 16;
    static_assert(!kPairCodesStage || kPairChunks * 16 == kPairCodesBytes,
                  "pair codes plane must tile exactly into 16 B chunks (cg contract)");
    static_assert(!kPairCodesStage || kPipelineStages == 2 || kPipelineStages == 3 ||
                      kPipelineStages == 4,
                  "pair-slot staging (codes out on even staged tiles only, slot = "
                  "pair%S) re-derived for S in {2,3,4}; S>4 needs a fresh hazard+budget "
                  "pass before widening further");
    static_assert(!kPairCodesStage || kBlockK == kGroupK,
                  "pair staging maps k_tile==group (GPB==1); the group-loop arm covers GPB>1");

    static constexpr int kQuantPlaneBytes =
        kPairCodesStage
            ? kPipelineStages * kBlockRows * (kPairCodesBytes + kPairScaleBytes)
            : kPipelineStages * kBlockRows * kGroupsPerK * kCodeBytesPerGroup +
                  kPipelineStages * kBlockRows * kGroupsPerK * kScaleBytes;
    static constexpr int kSharedBytes =
        kBlockRows * kBlockK * static_cast<int>(sizeof(__nv_bfloat16)) +
        kPipelineStages * kBlockCols * kBlockK * static_cast<int>(sizeof(__nv_bfloat16)) +
        kQuantPlaneBytes;

    static_assert(kBlockRows % kWarpRows == 0 && kBlockCols % kWarpCols == 0);
    static_assert(kWarpRows % 16 == 0 && kWarpCols % 8 == 0);
    static_assert(kPipelineStages >= 2 && kPipelineStages <= 8);
    static_assert(kLaunchBoundsMinBlocks >= 1);
    static_assert(kWarps >= 1 && kThreads <= 1024);
    static_assert(kSharedBytes <= 48 * 1024,
                  "Q3 MMA staged shared memory exceeds the static 48 KiB budget");
};

using Q3MmaR64C16S2W4  = Q3RowSplitMmaGemmSchedule<64, 16,  16, 16, 2, 12,
                                                   Q3FragmentPipeline::PingPong,
                                                   Cache::ca>;
using Q3MmaR64C64S2W4  = Q3RowSplitMmaGemmSchedule<64, 64,  16, 32, 2, 12,
                                                   Q3FragmentPipeline::Serial,
                                                   Cache::ca>;
using Q3MmaR64C128S2W4 = Q3RowSplitMmaGemmSchedule<64, 128, 64, 32, 2, 12,
                                                   Q3FragmentPipeline::Serial,
                                                   Cache::ca>;
using Q3MmaC128VerifyW64N16 = Q3RowSplitMmaGemmSchedule<64, 128, 64, 16, 2, 2,
                                                        Q3FragmentPipeline::Serial,
                                                        Cache::ca>;

using Q3C128VerifyW64N16CGPRMT = Q3RowSplitMmaGemmSchedule<64, 128, 64, 16, 2, 2,
                                                           Q3FragmentPipeline::Serial,
                                                           Cache::cg, Cache::cg,
                                                           Q3RowSplitStorage::kCodeBytesPerGroup,
                                                           Q3PrmtDecodeAtom,
                                                           true>;
static_assert(Q3C128VerifyW64N16CGPRMT::kBlockCols ==
                      Q3MmaC128VerifyW64N16::kBlockCols &&
                  Q3C128VerifyW64N16CGPRMT::kThreads == Q3MmaC128VerifyW64N16::kThreads,
              "the C128 wave twin must keep the served arm's tile geometry (a schedule "
              "swap inside the band's own rows, not a new shape door)");

using Q3MmaR64C32S2W4  = Q3RowSplitMmaGemmSchedule<64, 32,  16, 32, 2,  8,
                                                   Q3FragmentPipeline::PingPong,
                                                   Cache::ca>;

using Q3MmaR64C16S2W4CG = Q3RowSplitMmaGemmSchedule<64, 16,  16, 16, 2, 12,
                                                     Q3FragmentPipeline::PingPong,
                                                     Cache::cg, Cache::cg,
                                                     Q3RowSplitStorage::kCodeBytesPerGroup,
                                                     Q3MmaDecodeAtom,
                                                     true>;
using Q3MmaR64C32S2W4CG = Q3RowSplitMmaGemmSchedule<64, 32,  16, 32, 2,  8,
                                                     Q3FragmentPipeline::PingPong,
                                                     Cache::cg, Cache::cg,
                                                     Q3RowSplitStorage::kCodeBytesPerGroup,
                                                     Q3MmaDecodeAtom,
                                                     true>;

using Q3MmaR64C16S2W4CAPRMT = Q3RowSplitMmaGemmSchedule<64, 16,  16, 16, 2, 12,
                                                         Q3FragmentPipeline::PingPong,
                                                         Cache::ca, Cache::cg,
                                                         Q3RowSplitStorage::kCodeBytesPerGroup,
                                                         Q3PrmtDecodeAtom,
                                                         false>;
using Q3MmaR64C16S2W4CGPRMT = Q3RowSplitMmaGemmSchedule<64, 16,  16, 16, 2, 12,
                                                         Q3FragmentPipeline::PingPong,
                                                         Cache::cg, Cache::cg,
                                                         Q3RowSplitStorage::kCodeBytesPerGroup,
                                                         Q3PrmtDecodeAtom,
                                                         true>;
using Q3MmaR64C32S2W4CAPRMT = Q3RowSplitMmaGemmSchedule<64, 32,  16, 32, 2,  8,
                                                         Q3FragmentPipeline::PingPong,
                                                         Cache::ca, Cache::cg,
                                                         Q3RowSplitStorage::kCodeBytesPerGroup,
                                                         Q3PrmtDecodeAtom,
                                                         false>;
using Q3MmaR64C32S2W4CGPRMT = Q3RowSplitMmaGemmSchedule<64, 32,  16, 32, 2,  8,
                                                         Q3FragmentPipeline::PingPong,
                                                         Cache::cg, Cache::cg,
                                                         Q3RowSplitStorage::kCodeBytesPerGroup,
                                                         Q3PrmtDecodeAtom,
                                                         true>;
static_assert(Q3MmaR64C16S2W4CAPRMT::kSharedBytes == Q3MmaR64C16S2W4::kSharedBytes &&
                  Q3MmaR64C16S2W4CGPRMT::kSharedBytes == Q3MmaR64C16S2W4CG::kSharedBytes &&
                  Q3MmaR64C32S2W4CAPRMT::kSharedBytes == Q3MmaR64C32S2W4::kSharedBytes &&
                  Q3MmaR64C32S2W4CGPRMT::kSharedBytes == Q3MmaR64C32S2W4CG::kSharedBytes,
              "the PRMT atom must not move the staging budget (layout is size-0)");

using Q3MmaR64C32S2W4CGV2 = Q3RowSplitMmaGemmSchedule<64, 32,  16, 32, 2,  8,
                                                      Q3FragmentPipeline::PingPong,
                                                      Cache::cg, Cache::cg,
                                                      Q3RowSplitStorage::kCodeBytesPerGroup,
                                                      Q3MmaDecodeAtomV2,
                                                      true>;
static_assert(Q3MmaR64C32S2W4CGV2::kSharedBytes == Q3MmaR64C32S2W4CG::kSharedBytes,
              "the V2 atom must not move the staging budget (layout is size-0)");

using Q3MmaR64C32S3W4CG = Q3RowSplitMmaGemmSchedule<64, 32,  16, 32, 3,  8,
                                                     Q3FragmentPipeline::PingPong,
                                                     Cache::cg, Cache::cg,
                                                     Q3RowSplitStorage::kCodeBytesPerGroup,
                                                     Q3MmaDecodeAtom,
                                                     true>;
using Q3MmaR64C32S4W4CG = Q3RowSplitMmaGemmSchedule<64, 32,  16, 32, 4,  8,
                                                     Q3FragmentPipeline::PingPong,
                                                     Cache::cg, Cache::cg,
                                                     Q3RowSplitStorage::kCodeBytesPerGroup,
                                                     Q3MmaDecodeAtom,
                                                     true>;

using Q3MmaR64C8S2W4   = Q3RowSplitMmaGemmSchedule<64,  8,  16,  8, 2, 12,
                                                   Q3FragmentPipeline::PingPong,
                                                   Cache::ca>;

template <class Schedule_, bool Full, Q3MmaEpilogue Epilogue>
__global__ __launch_bounds__(Schedule_::kThreads, Schedule_::kLaunchBoundsMinBlocks)
void q3_rowsplit_gemm_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint16_t* __restrict__ scales, const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out, std::int32_t rows, std::int32_t k, std::int32_t cols,
    std::int32_t padded_k) {
    using Schedule = Schedule_;
    constexpr bool kFull = Full;
    constexpr int BM   = Schedule::kBlockRows;
    constexpr int BN   = Schedule::kBlockCols;
    constexpr int BK   = Schedule::kBlockK;
    constexpr int WM   = Schedule::kWarpRows;
    constexpr int WN   = Schedule::kWarpCols;
    constexpr int MT   = Schedule::kMmaRows;
    constexpr int NT   = Schedule::kMmaCols;
    constexpr int KSUB = Schedule::kMmaKSteps;
    constexpr int S    = Schedule::kPipelineStages;
    constexpr int GPB  = Schedule::kGroupsPerK;
    constexpr int SB   = Schedule::kScaleBytes;

    __shared__ __align__(16) __nv_bfloat16 As[BM * BK];
    __shared__ __align__(16) __nv_bfloat16 Bs[S][BN * BK];
    constexpr int kCrStageBytes = BM * GPB * Schedule::kCodeBytesPerGroup;
    constexpr int kSrStageBytes = BM * GPB * SB;
    constexpr int kCpSlotBytes  = BM * Schedule::kPairCodesBytes;
    constexpr int kSpSlotBytes  = BM * Schedule::kPairScaleBytes;
    constexpr int kQuantSmemBytes =
        Schedule::kPairCodesStage ? S * (kCpSlotBytes + kSpSlotBytes)
                                  : S * (kCrStageBytes + kSrStageBytes);
    __shared__ __align__(16) std::uint8_t QuantSmem[kQuantSmemBytes];
    constexpr int kSrOffset = Schedule::kPairCodesStage ? 0 : S * kCrStageBytes;
    constexpr int kSpOffset = Schedule::kPairCodesStage ? S * kCpSlotBytes : 0;
    [[maybe_unused]] std::uint8_t* const Cr = QuantSmem;
    [[maybe_unused]] std::uint8_t* const Sr = QuantSmem + kSrOffset;
    [[maybe_unused]] std::uint8_t* const Cp = QuantSmem;
    [[maybe_unused]] std::uint8_t* const Sp = QuantSmem + kSpOffset;

    const int groups_per_row = padded_k / Schedule::kGroupK;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_row   = warp / Schedule::kWarpGridCols;
    const int warp_col   = warp % Schedule::kWarpGridCols;
    const int mma_row    = lane >> 2;
    const int mma_col    = lane & 3;
    const int row0       = static_cast<int>(blockIdx.x) * BM;
    const int col0       = static_cast<int>(blockIdx.y) * BN;
    const int k_tiles    = padded_k / BK;

    float accum[MT][NT][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi)
#pragma unroll
        for (int ni = 0; ni < NT; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) accum[mi][ni][q] = 0.0f;

    auto stage_activation = [&](int stage, int k_tile) {
        const int k0 = k_tile * BK;
#pragma unroll 1
        for (int item = tid; item < BN * (BK / 8); item += Schedule::kThreads) {
            const int local_col = item / (BK / 8);
            const int k8        = item - local_col * (BK / 8);
            const int kk        = k0 + k8 * 8;
            const int col       = col0 + local_col;
            auto* dst = &Bs[stage][local_col * BK + q3_mma_swizzle_k64(local_col, k8 * 8)];
            if constexpr (kFull) {
                cp_async<16, Schedule::kActivationCache>(
                    dst, &x[static_cast<std::int64_t>(col) * k + kk]);
            } else {
                if (col < cols && kk + 8 <= k) {
                    cp_async<16, Schedule::kActivationCache>(
                        dst, &x[static_cast<std::int64_t>(col) * k + kk]);
                } else {
                    store_vec(dst, make_int4(0, 0, 0, 0));
                }
            }
        }
    };

    auto stage_quant = [&](int stage, int k_tile) {
        const int group0 = (k_tile * BK) / Schedule::kGroupK;
        if constexpr (!Schedule::kPairCodesStage) {
#pragma unroll 1
        for (int item = tid; item < BM * GPB * Schedule::kStageChunks; item += Schedule::kThreads) {
            const int row_group = item / Schedule::kStageChunks;
            const int chunk     = item - row_group * Schedule::kStageChunks;
            const int local_row = row_group / GPB;
            const int group     = row_group - local_row * GPB;
            const int row       = row0 + local_row;
            const std::int64_t gidx =
                static_cast<std::int64_t>(row) * groups_per_row + group0 + group;
            const std::uint8_t* src =
                &codes[gidx * Schedule::kCodeBytesPerGroup + chunk * 8];
            std::uint8_t* dst =
                &Cr[stage * kCrStageBytes +
                    static_cast<std::size_t>(row_group) * Schedule::kCodeBytesPerGroup +
                    chunk * 8];
            if constexpr (kFull) {
                cp_async<8, Schedule::kQuantCache>(dst, src);
            } else {
                if (row < rows) {
                    cp_async<8, Schedule::kQuantCache>(dst, src);
                } else {
                    store_vec(dst, static_cast<std::uint64_t>(0));
                }
            }
        }
#pragma unroll 1
        for (int row_group = tid; row_group < BM * GPB; row_group += Schedule::kThreads) {
            const int local_row = row_group / GPB;
            const int group     = row_group - local_row * GPB;
            const int row       = row0 + local_row;
            const int scale_group = group0 + group;
            auto* dst = reinterpret_cast<std::uint16_t*>(&Sr[stage * kSrStageBytes + row_group * SB]);
            if constexpr (kFull) {
                *dst = scales[static_cast<std::int64_t>(row) * groups_per_row + scale_group];
            } else {
                *dst = (row < rows && scale_group < groups_per_row)
                           ? scales[static_cast<std::int64_t>(row) * groups_per_row + scale_group]
                           : std::uint16_t(0);
            }
        }
        } else {
        if (k_tile % 2 == 0) {
            const int pair = k_tile / 2;
            const int slot = pair % S;
            const int pairs_per_row = groups_per_row / 2;
#pragma unroll 1
            for (int item = tid; item < BM * Schedule::kPairChunks; item += Schedule::kThreads) {
                const int row_chunk = item / Schedule::kPairChunks;
                const int chunk     = item - row_chunk * Schedule::kPairChunks;
                const int row       = row0 + row_chunk;
                const std::int64_t pidx =
                    (static_cast<std::int64_t>(row) * pairs_per_row + pair) *
                    Schedule::kPairCodesBytes;
                std::uint8_t* dst = &Cp[slot * kCpSlotBytes +
                                        row_chunk * Schedule::kPairCodesBytes + chunk * 16];
                if constexpr (kFull) {
                    cp_async<16, Schedule::kQuantCache>(dst, &codes[pidx + chunk * 16]);
                } else {
                    if (row < rows) {
                        cp_async<16, Schedule::kQuantCache>(dst, &codes[pidx + chunk * 16]);
                    } else {
                        store_vec(dst, make_uint4(0, 0, 0, 0));
                    }
                }
            }
#pragma unroll 1
            for (int local_row = tid; local_row < BM; local_row += Schedule::kThreads) {
                const int row = row0 + local_row;
                const std::uint16_t* src =
                    &scales[(static_cast<std::int64_t>(row) * pairs_per_row + pair) * 2];
                auto* dst = reinterpret_cast<std::uint16_t*>(
                    &Sp[slot * kSpSlotBytes + local_row * Schedule::kPairScaleBytes]);
                if constexpr (kFull) {
                    dst[0] = src[0];
                    dst[1] = src[1];
                } else {
                    dst[0] = (row < rows) ? src[0] : std::uint16_t(0);
                    dst[1] = (row < rows) ? src[1] : std::uint16_t(0);
                }
            }
        }
        (void)stage;
        (void)group0;
        }
    };

    auto stage_inputs = [&](int stage, int k_tile) {
        stage_activation(stage, k_tile);
        stage_quant(stage, k_tile);
    };

    auto decode_weight = [&](int stage, int k_tile) {
        if constexpr (Schedule::kPairCodesStage) {
        const int pair = k_tile / 2;
        const int half = k_tile & 1;
        const int slot = pair % S;
        for (int local_row = warp; local_row < BM; local_row += Schedule::kWarps) {
            auto* dst = &As[local_row * BK];
            const std::uint8_t* codes_base =
                &Cp[slot * kCpSlotBytes + local_row * Schedule::kPairCodesBytes +
                    half * Schedule::kCodeBytesPerGroup];
            const std::uint8_t* scale_ptr =
                &Sp[slot * kSpSlotBytes + local_row * Schedule::kPairScaleBytes + half * SB];
            const __nv_bfloat162 weights =
                Schedule::Atom::decode_pair(codes_base, scale_ptr, 0, lane);
            const int shared_col = q3_mma_swizzle_k64(local_row, 2 * lane);
            store_vec(&dst[shared_col], weights);
        }
        (void)stage;
        } else {
        const int scale_group = (k_tile * BK) / Schedule::kGroupK;
        for (int local_row = warp; local_row < BM; local_row += Schedule::kWarps) {
            auto* dst = &As[local_row * BK];
#pragma unroll
            for (int group = 0; group < GPB; ++group) {
                const int staged_group = local_row * GPB + group;
                const std::uint8_t* scale_ptr = &Sr[stage * kSrStageBytes + staged_group * SB];
                const __nv_bfloat162 weights = Schedule::Atom::decode_pair(
                    Cr + stage * kCrStageBytes, scale_ptr, staged_group, lane);
                const int shared_col = q3_mma_swizzle_k64(
                    local_row, group * Schedule::kGroupK + 2 * lane);
                store_vec(&dst[shared_col], weights);
            }
        }
        }
    };

#pragma unroll
    for (int stage = 0; stage < S; ++stage) {
        if (stage < k_tiles) { stage_inputs(stage, stage); }
        cp_commit();
    }

    const int a_matrix     = lane >> 3;
    const int a_inner_row  = lane & 7;
    const int a_row_offset = a_inner_row + ((a_matrix & 1) << 3);
    const int a_col_offset = (a_matrix >> 1) << 3;
    const int b_inner_row  = lane & 7;
    const int b_k_offset   = ((lane >> 3) & 1) << 3;

#pragma unroll 1
    for (int k_tile = 0; k_tile < k_tiles; ++k_tile) {
        const int stage = k_tile % S;
        cp_wait<S - 1>();
        __syncthreads();
        decode_weight(stage, k_tile);
        __syncthreads();

        auto load_fragments = [&](int k_step, unsigned (&a_frag)[MT][4],
                                  unsigned (&b_frag)[NT][2]) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int row = warp_row * WM + mi * 16 + a_row_offset;
                const int col = k_step + a_col_offset;
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            smem_addr(&As[row * BK + q3_mma_swizzle_k64(row, col)]));
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int row = warp_col * WN + ni * 8 + b_inner_row;
                const int col = k_step + b_k_offset;
                ldmatrix_x2(b_frag[ni][0], b_frag[ni][1],
                            smem_addr(&Bs[stage][row * BK + q3_mma_swizzle_k64(row, col)]));
            }
        };

        if constexpr (Schedule::kFragmentPipeline == Q3FragmentPipeline::PingPong) {
            unsigned a_frag[2][MT][4];
            unsigned b_frag[2][NT][2];
            load_fragments(0, a_frag[0], b_frag[0]);
#pragma unroll
            for (int ki = 0; ki < KSUB; ++ki) {
                const int cur = ki & 1, nxt = (ki + 1) & 1;
                if (ki + 1 < KSUB) { load_fragments((ki + 1) * 16, a_frag[nxt], b_frag[nxt]); }
                (void)cur; (void)nxt;
#pragma unroll
                for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni)
                        mma_bf16(accum[mi][ni][0], accum[mi][ni][1], accum[mi][ni][2],
                                 accum[mi][ni][3], a_frag[cur][mi][0], a_frag[cur][mi][1],
                                 a_frag[cur][mi][2], a_frag[cur][mi][3], b_frag[cur][ni][0],
                                 b_frag[cur][ni][1]);
            }
        } else {
            unsigned a_frag[MT][4];
            unsigned b_frag[NT][2];
#pragma unroll
            for (int ki = 0; ki < KSUB; ++ki) {
                load_fragments(ki * 16, a_frag, b_frag);
#pragma unroll
                for (int mi = 0; mi < MT; ++mi)
#pragma unroll
                    for (int ni = 0; ni < NT; ++ni)
                        mma_bf16(accum[mi][ni][0], accum[mi][ni][1], accum[mi][ni][2],
                                 accum[mi][ni][3], a_frag[mi][0], a_frag[mi][1], a_frag[mi][2],
                                 a_frag[mi][3], b_frag[ni][0], b_frag[ni][1]);
            }
        }

        __syncthreads();
        const int prefetch_tile = k_tile + S;
        if (prefetch_tile < k_tiles) { stage_inputs(stage, prefetch_tile); }
        cp_commit();
    }

#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        const int output_row0 = row0 + warp_row * WM + mi * 16 + mma_row;
        const int output_row1 = output_row0 + 8;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int output_col0 = col0 + warp_col * WN + ni * 8 + 2 * mma_col;
            const int output_col1 = output_col0 + 1;
            const float* values   = accum[mi][ni];
            auto store_value      = [&](std::int64_t index, float value) {
                if constexpr (Epilogue == Q3MmaEpilogue::AddResidual) {
                    value = __bfloat162float(residual[index]) + value;
                }
                out[index] = __float2bfloat16_rn(value);
            };
            if constexpr (kFull) {
                store_value(static_cast<std::int64_t>(output_col0) * rows + output_row0, values[0]);
                store_value(static_cast<std::int64_t>(output_col1) * rows + output_row0, values[1]);
                store_value(static_cast<std::int64_t>(output_col0) * rows + output_row1, values[2]);
                store_value(static_cast<std::int64_t>(output_col1) * rows + output_row1, values[3]);
            } else {
                if (output_row0 < rows) {
                    if (output_col0 < cols)
                        store_value(static_cast<std::int64_t>(output_col0) * rows + output_row0, values[0]);
                    if (output_col1 < cols)
                        store_value(static_cast<std::int64_t>(output_col1) * rows + output_row0, values[1]);
                }
                if (output_row1 < rows) {
                    if (output_col0 < cols)
                        store_value(static_cast<std::int64_t>(output_col0) * rows + output_row1, values[2]);
                    if (output_col1 < cols)
                        store_value(static_cast<std::int64_t>(output_col1) * rows + output_row1, values[3]);
                }
            }
        }
    }
}

}
