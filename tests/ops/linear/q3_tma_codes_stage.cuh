#pragma once

#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/q3/q3_mma_decode_atom.cuh"
#include "ops/linear/q3/q3_prmt_decode_atom.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"
#include "ops/linear/q3/q3_wide_ksplit.cuh"

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace starlight::ops::detail {

inline void q3_tma_check_driver(CUresult status, const char* operation) {
    if (status == CUDA_SUCCESS) { return; }
    const char* name = nullptr;
    (void)cuGetErrorName(status, &name);
    throw std::runtime_error(std::string(operation) + ": " +
                             (name != nullptr ? name : "CUDA error"));
}

inline CUtensorMap q3_wide_make_codes_tma_map(const std::uint8_t* codes_base, int rows,
                                              int groups_per_row, const char* operation) {
    CUtensorMap map{};
    const std::uint64_t row_bytes = static_cast<std::uint64_t>(groups_per_row) * 24;
    const std::uint64_t global_dim[] = {row_bytes, static_cast<std::uint64_t>(rows)};
    const std::uint64_t global_stride[] = {row_bytes};
    const std::uint32_t box_dim[]       = {48, 64};
    const std::uint32_t element_stride[] = {1, 1};
    q3_tma_check_driver(
        cuTensorMapEncodeTiled(&map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2,
                               const_cast<std::uint8_t*>(codes_base), global_dim,
                               global_stride, box_dim, element_stride,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
                               CU_TENSOR_MAP_L2_PROMOTION_NONE,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE),
        operation);
    return map;
}

__device__ __forceinline__ void q3_tma_mbarrier_init(std::uint64_t* barrier,
                                                     std::uint32_t arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(smem_addr(barrier)), "r"(arrivals)
                 : "memory");
}

__device__ __forceinline__ void q3_tma_mbarrier_wait(std::uint64_t* barrier,
                                                     std::uint32_t phase) {
    constexpr std::uint32_t kSuspendTicks = 0x989680;
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_loop:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done;\n"
                 "bra wait_loop;\n"
                 "wait_done:\n"
                 "}\n"
                 :
                 : "r"(smem_addr(barrier)), "r"(phase), "r"(kSuspendTicks)
                 : "memory");
}

__device__ __forceinline__ void q3_tma_mbarrier_arrive_expect_tx(std::uint64_t* barrier,
                                                                 std::uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(smem_addr(barrier)), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void q3_tma_load_2d(void* destination,
                                               const CUtensorMap* descriptor,
                                               std::int32_t coordinate0,
                                               std::int32_t coordinate1,
                                               std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(destination)), "l"(descriptor), "r"(coordinate0),
                   "r"(coordinate1), "r"(smem_addr(barrier))
                 : "memory");
}

template <class Schedule_, int KS_, bool ConsumeOnly_ = false>
__global__ __launch_bounds__(Schedule_::kThreads, Schedule_::kLaunchBoundsMinBlocks) void
q3_wide_ctasksplit_tma_kernel(const __nv_bfloat16* __restrict__ x,
                              const std::uint16_t* __restrict__ scales,
                              float* __restrict__ partial, std::uint8_t* __restrict__ sink,
                              const __grid_constant__ CUtensorMap codes_map,
                              std::int32_t rows, std::int32_t k, std::int32_t cols,
                              std::int32_t padded_k) {
    using Schedule = Schedule_;
    constexpr int BM = Schedule::kBlockRows;
    constexpr int BN = Schedule::kBlockCols;
    constexpr int BK = Schedule::kBlockK;
    constexpr int KS = KS_;
    constexpr int S  = Schedule::kPipelineStages;
    constexpr int MT = Schedule::kMmaRows;
    constexpr int NT = Schedule::kMmaCols;
    constexpr int KSUB = Schedule::kMmaKSteps;
    constexpr int GPB  = Schedule::kGroupsPerK;
    constexpr int SB   = Schedule::kScaleBytes;
    static_assert(Schedule::kPairCodesStage,
                  "the TMA arm composes with the promoted cg+prmt staging");
    static_assert(S == 2, "slot/phase bookkeeping derived at S==2 (the served grammar)");
    constexpr bool kConsumeOnly = ConsumeOnly_;
    constexpr int kCpSlotBytes = BM * Schedule::kPairCodesBytes;
    constexpr int kSpSlotBytes = BM * Schedule::kPairScaleBytes;

    static_assert(Schedule::kPairCodesBytes == 48 && 48 % 16 == 0,
                  "TMA box inner extent must be a multiple of 16 B");
    static_assert(kCpSlotBytes % 128 == 0,
                  "slot stride must keep every slot 128 B aligned for the bulk copy");

    __shared__ __align__(16) __nv_bfloat16 As[BM * BK];
    __shared__ __align__(16) __nv_bfloat16 Bs[S][BN * BK];
    __shared__ __align__(128) std::uint8_t QuantSmem[S * (kCpSlotBytes + kSpSlotBytes)];
    __shared__ __align__(8) std::uint64_t tma_bar[2];
    std::uint8_t* const Cp = QuantSmem;
    std::uint8_t* const Sp = QuantSmem + S * kCpSlotBytes;

    const int groups_per_row  = padded_k / Schedule::kGroupK;
    const int k_tiles_total   = padded_k / BK;
    const int tiles_per_split = k_tiles_total / KS;
    const int split           = static_cast<int>(blockIdx.y);
    const int k0_tile         = split * tiles_per_split;
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int warp_row   = warp / Schedule::kWarpGridCols;
    const int warp_col   = 0;
    const int mma_row    = lane >> 2;
    const int mma_col    = lane & 3;
    const int row0       = static_cast<int>(blockIdx.x) * BM;

    if (tid == 0) {
        q3_tma_mbarrier_init(&tma_bar[0], 1);
        q3_tma_mbarrier_init(&tma_bar[1], 1);
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    float accum[MT][NT][4];
    if constexpr (!kConsumeOnly) {
#pragma unroll
        for (int mi = 0; mi < MT; ++mi)
#pragma unroll
            for (int ni = 0; ni < NT; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) accum[mi][ni][q] = 0.0f;
    }

    auto stage_activation = [&](int stage, int local_tile) {
        const int kk0 = (k0_tile + local_tile) * BK;
#pragma unroll 1
        for (int item = tid; item < BN * (BK / 8); item += Schedule::kThreads) {
            const int local_col = item / (BK / 8);
            const int k8        = item - local_col * (BK / 8);
            const int kk        = kk0 + k8 * 8;
            const int col       = local_col;
            auto* dst = &Bs[stage][local_col * BK +
                                        q3_wide_ksplit_swizzle_k64(local_col, k8 * 8)];
            if (col < cols && kk + 8 <= k) {
                cp_async<16, Schedule::kActivationCache>(
                    dst, &x[static_cast<std::int64_t>(col) * k + kk]);
            } else {
                store_vec(dst, make_int4(0, 0, 0, 0));
            }
        }
    };

    auto stage_quant = [&](int stage, int local_tile) {
        if (local_tile % 2 == 0) {
            const int pair = (k0_tile + local_tile) / 2;
            const int slot = pair % S;
            const int pairs_per_row = groups_per_row / 2;
            if (tid == 0) {
                q3_tma_mbarrier_arrive_expect_tx(&tma_bar[slot], kCpSlotBytes);
                q3_tma_load_2d(Cp + slot * kCpSlotBytes, &codes_map, pair * 48, row0,
                               &tma_bar[slot]);
            }
#pragma unroll 1
            for (int local_row = tid; local_row < BM; local_row += Schedule::kThreads) {
                const int row = row0 + local_row;
                const std::uint16_t* src =
                    &scales[(static_cast<std::int64_t>(row) * pairs_per_row + pair) * 2];
                auto* dst = reinterpret_cast<std::uint16_t*>(
                    &Sp[slot * kSpSlotBytes + local_row * Schedule::kPairScaleBytes]);
                dst[0] = (row < rows) ? src[0] : std::uint16_t(0);
                dst[1] = (row < rows) ? src[1] : std::uint16_t(0);
            }
        }
        (void)stage;
    };

    auto stage_inputs = [&](int stage, int local_tile) {
        stage_activation(stage, local_tile);
        stage_quant(stage, local_tile);
    };

#pragma unroll
    for (int stage = 0; stage < S; ++stage) {
        if (stage < tiles_per_split) { stage_inputs(stage, stage); }
        cp_commit();
    }

    std::uint32_t xacc = 0x9e3779b9u;
    if constexpr (!kConsumeOnly) {
    const int a_matrix     = lane >> 3;
    const int a_inner_row  = lane & 7;
    const int a_row_offset = a_inner_row + ((a_matrix & 1) << 3);
    const int a_col_offset = (a_matrix >> 1) << 3;
    const int b_inner_row  = lane & 7;
    const int b_k_offset   = ((lane >> 3) & 1) << 3;
    (void)a_inner_row; (void)b_inner_row;

#pragma unroll 1
    for (int local_tile = 0; local_tile < tiles_per_split; ++local_tile) {
        const int stage = local_tile % S;
        cp_wait<S - 1>();
        __syncthreads();
        {
            const int pl = local_tile >> 1;
            const int pair = (k0_tile + local_tile) / 2;
            const int slot = pair % S;
            q3_tma_mbarrier_wait(&tma_bar[slot], (pl >> 1) & 1);
        }
        {
        const int pair = (k0_tile + local_tile) / 2;
        const int half = local_tile & 1;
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
            const int shared_col = q3_wide_ksplit_swizzle_k64(local_row, 2 * lane);
            store_vec(&dst[shared_col], weights);
        }
        }
        __syncthreads();

        auto load_fragments = [&](int k_step, unsigned (&a_frag)[MT][4],
                                  unsigned (&b_frag)[NT][2]) {
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int row = warp_row * Schedule::kWarpRows + mi * 16 + a_row_offset;
                const int col = k_step + a_col_offset;
                ldmatrix_x4(a_frag[mi][0], a_frag[mi][1], a_frag[mi][2], a_frag[mi][3],
                            smem_addr(&As[row * BK +
                                                 q3_wide_ksplit_swizzle_k64(row, col)]));
            }
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int row = warp_col * Schedule::kWarpCols + ni * 8 + b_inner_row;
                const int col = k_step + b_k_offset;
                ldmatrix_x2(b_frag[ni][0], b_frag[ni][1],
                            smem_addr(&Bs[stage][row * BK +
                                                 q3_wide_ksplit_swizzle_k64(row, col)]));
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
                                 accum[mi][ni][3], a_frag[mi][0], a_frag[mi][1],
                                 a_frag[mi][2], a_frag[mi][3], b_frag[ni][0], b_frag[ni][1]);
            }
        }

        __syncthreads();
        const int prefetch_tile = local_tile + S;
        if (prefetch_tile < tiles_per_split) { stage_inputs(stage, prefetch_tile); }
        cp_commit();
    }
    } else {
#pragma unroll 1
    for (int local_tile = 0; local_tile < tiles_per_split; ++local_tile) {
        const int stage = local_tile % S;
        cp_wait<S - 1>();
        __syncthreads();
        {
            const int pl = local_tile >> 1;
            const int pair = (k0_tile + local_tile) / 2;
            const int slot = pair % S;
            q3_tma_mbarrier_wait(&tma_bar[slot], (pl >> 1) & 1);
        }
        {
            const int slot = ((k0_tile + local_tile) / 2) % S;
            const uint4* q4 = reinterpret_cast<const uint4*>(Cp + slot * kCpSlotBytes);
            const uint4* s4 = reinterpret_cast<const uint4*>(Sp + slot * kSpSlotBytes);
            const uint4* b4 = reinterpret_cast<const uint4*>(&Bs[stage][0]);
            constexpr int kQ4 = kCpSlotBytes / 16;
            constexpr int kS4 = kSpSlotBytes / 16;
            constexpr int kB4 = BN * BK * static_cast<int>(sizeof(__nv_bfloat16)) / 16;
            uint4 v = q4[tid % kQ4];
            xacc ^= v.x ^ v.y ^ v.z ^ v.w;
            v = s4[tid % kS4];
            xacc ^= v.x ^ v.y ^ v.z ^ v.w;
            v = b4[tid % kB4];
            xacc ^= v.x ^ v.y ^ v.z ^ v.w;
        }
        __syncthreads();
        const int prefetch_tile = local_tile + S;
        if (prefetch_tile < tiles_per_split) { stage_inputs(stage, prefetch_tile); }
        cp_commit();
    }
    }

    if constexpr (kConsumeOnly) {
        const std::int64_t sidx = static_cast<std::int64_t>(blockIdx.y) * rows;
        if (tid < BM) { sink[sidx + row0 + tid] = static_cast<std::uint8_t>(xacc >> 24); }
        return;
    }

#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        const int output_row0 = row0 + warp_row * Schedule::kWarpRows + mi * 16 + mma_row;
        const int output_row1 = output_row0 + 8;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int output_col0 = ni * 8 + 2 * mma_col;
            const int output_col1 = output_col0 + 1;
            const float* values   = accum[mi][ni];
            const std::int64_t base0 =
                static_cast<std::int64_t>(split) * cols * rows +
                static_cast<std::int64_t>(output_col0) * rows;
            const std::int64_t base1 =
                static_cast<std::int64_t>(split) * cols * rows +
                static_cast<std::int64_t>(output_col1) * rows;
            if (output_row0 < rows) {
                if (output_col0 < cols) { partial[base0 + output_row0] = values[0]; }
                if (output_col1 < cols) { partial[base1 + output_row0] = values[1]; }
            }
            if (output_row1 < rows) {
                if (output_col0 < cols) { partial[base0 + output_row1] = values[2]; }
                if (output_col1 < cols) { partial[base1 + output_row1] = values[3]; }
            }
        }
    }
    (void)GPB; (void)SB;
}

}
