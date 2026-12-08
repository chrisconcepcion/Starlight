#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/nvfp4/nvfp4_w4a4_tma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#ifdef STARLIGHT_Q3_SWIGLU_TMA_SWIZZLE_64B
#define Q3_W4A4_TMA_ACODES_SWIZZLE CU_TENSOR_MAP_SWIZZLE_64B
#else
#define Q3_W4A4_TMA_ACODES_SWIZZLE CU_TENSOR_MAP_SWIZZLE_NONE
#endif

namespace starlight::ops::detail {

__device__ constexpr std::uint8_t kQ3ToE2M1Nibble[8] = {
    0x0,
    0x2,
    0x4,
    0x5,
    0xE,
    0xD,
    0xC,
    0xA,
};

template <int BlockM, int Stages, int MinBlocksPerSm, bool ProducerExpand = false,
          int CtaGroup = 1, bool SfbHardware = false, bool FastExpand = false, int FoldRegion = 0>
struct Q3W4a4TmaSchedule {
    static constexpr int kBlockM           = BlockM;
    static constexpr int kBlockN           = 128;
    static constexpr int kBlockK           = 128;
    static constexpr int kStages           = Stages;
    static constexpr int kPairN            = kBlockN / 2;
    static constexpr int kWarpsM           = 4;
    static constexpr int kWarpsN           = 2;
    static constexpr int kConsumerWarps    = kWarpsM * kWarpsN;
    static constexpr int kConsumerThreads  = kConsumerWarps * 32;
    static constexpr int kProducerThreads  = BlockM == 256 ? 128 : 32;
    static constexpr int kThreads          = kConsumerThreads + kProducerThreads;
    static constexpr int kWarpM            = kBlockM / kWarpsM;
    static constexpr int kWarpN            = kBlockN / kWarpsN;
    static constexpr int kMmaM             = kWarpM / 16;
    static constexpr int kMmaN             = kWarpN / 8;
    static constexpr int kK64PerStage      = 2;
    static constexpr int kScaleWordsPerRow = 4;
    static constexpr int kQ3GroupBytes     = 24;
    static constexpr int kQ3RowBytes       = kBlockK / 64 * kQ3GroupBytes;
    static constexpr int kMinBlocksPerSm   = MinBlocksPerSm;
    static constexpr bool kProducerExpand  = ProducerExpand;
    static constexpr int kNibRowBytes      = 32;
    static constexpr int kCtaGroup         = CtaGroup;
    static constexpr bool kSfbHardware     = SfbHardware;
    static constexpr bool kFastExpand      = FastExpand;
    static_assert(!FastExpand || ProducerExpand, "FastExpand rides the producer-expanded kernel");
    static constexpr int kFoldRegion       = FoldRegion;
    static_assert(FoldRegion == 0 || ProducerExpand, "FoldRegion fences the producer-expanded fold loop");
};

__device__ __forceinline__ std::uint32_t q3_pack8_prmt(std::uint32_t v) {
    const std::uint32_t se = (v & 0x7u) | ((v >> 2) & 0x70u) | ((v >> 4) & 0x700u) | ((v >> 6) & 0x7000u);
    const std::uint32_t so = ((v >> 3) & 0x7u) | ((v >> 5) & 0x70u) | ((v >> 7) & 0x700u) | ((v >> 9) & 0x7000u);
    const std::uint32_t e  = __byte_perm(0x05040200u, 0x0A0C0D0Eu, se);
    const std::uint32_t o  = __byte_perm(0x50402000u, 0xA0C0D0E0u, so);
    return e | o;
}

template <class Schedule>
struct Q3W4a4TmaTensorStorage {
    alignas(128) std::uint8_t a_codes[Schedule::kStages][Schedule::kBlockM * 64];
    alignas(128) std::uint8_t b_codes[Schedule::kStages][Schedule::kBlockN * Schedule::kQ3RowBytes];
    alignas(16) std::uint32_t a_scale4[Schedule::kStages][Schedule::kBlockM * Schedule::kScaleWordsPerRow];
    alignas(128) std::uint8_t
        b_nib[Schedule::kProducerExpand ? Schedule::kStages * Schedule::kBlockN * Schedule::kNibRowBytes
                                        : 1];
    alignas(16) std::uint32_t
        scale_sm[Schedule::kProducerExpand ? Schedule::kStages * Schedule::kBlockN : 1];
};

template <class Schedule>
union alignas(128) Q3W4a4TmaScratch {
    Q3W4a4TmaTensorStorage<Schedule> tensors;
    __nv_bfloat16 output[Schedule::kBlockM * (Schedule::kPairN + 8)];
};

template <class Schedule>
struct Q3W4a4TmaSharedStorage {
    Q3W4a4TmaScratch<Schedule> scratch;
    alignas(8) std::uint64_t full[Schedule::kStages];
    alignas(8) std::uint64_t empty[Schedule::kStages];
    alignas(8) std::uint64_t
        expanded[Schedule::kProducerExpand ? Schedule::kStages * 2 : 1];
    alignas(8) std::uint64_t
        consumed[Schedule::kProducerExpand ? Schedule::kStages * 2 : 1];
};

template <class Schedule>
__global__ __launch_bounds__(
    Schedule::kThreads,
    Schedule::kMinBlocksPerSm) void q3_linear_swiglu_w4a4_tma_kernel(const __grid_constant__
                                                                         Nvfp4W4a4TmaDescriptors
                                                                             descriptors,
                                                                     const std::int32_t n_tokens,
                                                                     __nv_bfloat16* __restrict__
                                                                         output,
                                                                     const std::uint8_t* __restrict__
                                                                         weight_scales,
                                                                     const std::uint8_t* __restrict__
                                                                         weight_scales4,
                                                                     std::int32_t intermediate_stride,
                                                                     std::uint32_t* dbg = nullptr) {
    const int kIntermediate       = intermediate_stride;
    constexpr int kPairN          = Schedule::kPairN;
    constexpr int kQ3RowBytes   = Schedule::kQ3RowBytes;

    extern __shared__ __align__(128) unsigned char shared_bytes[];
    auto& shared = *reinterpret_cast<Q3W4a4TmaSharedStorage<Schedule>*>(shared_bytes);
    int token_begin = 0;
    int pair_begin  = 0;
    if constexpr (Schedule::kCtaGroup > 1) {
        constexpr int kG    = Schedule::kCtaGroup;
        const int n_pair    = kIntermediate / kPairN;
        const int n_tiles   = n_tokens / Schedule::kBlockM;
        const int lin       = static_cast<int>(blockIdx.x + blockIdx.y * gridDim.x);
        const int group     = lin / (n_pair * kG);
        const int rem       = lin - group * n_pair * kG;
        const int col       = rem / kG;
        const int tile      = group * kG + (rem - col * kG);
        if (tile >= n_tiles) {
            return;
        }
        token_begin = tile * Schedule::kBlockM;
        pair_begin  = col * kPairN;
    } else {
        token_begin = static_cast<int>(blockIdx.y) * Schedule::kBlockM;
        pair_begin  = static_cast<int>(blockIdx.x) * kPairN;
    }

    if (threadIdx.x == 0) {
#pragma unroll
        for (int stage = 0; stage < Schedule::kStages; ++stage) {
            nvfp4_mbarrier_init(&shared.full[stage], 1);
            nvfp4_mbarrier_init(&shared.empty[stage], Schedule::kConsumerWarps);
        }
        if constexpr (Schedule::kProducerExpand) {
#pragma unroll
            for (int stage = 0; stage < Schedule::kStages * 2; ++stage) {
                nvfp4_mbarrier_init(&shared.expanded[stage], 1);
                nvfp4_mbarrier_init(&shared.consumed[stage], Schedule::kConsumerWarps);
            }
        }
        asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
    }
    __syncthreads();

    constexpr int kKTiles = 5120 / Schedule::kBlockK;

    if (threadIdx.x < Schedule::kProducerThreads) {
        if constexpr (Schedule::kProducerThreads == 128) {
            asm volatile("setmaxnreg.dec.sync.aligned.u32 40;" : : : "memory");
        }
        if (threadIdx.x == 0) {
#pragma unroll 1
            for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
                const int stage                 = k_tile % Schedule::kStages;
                const std::uint32_t empty_phase = 1U ^ ((k_tile / Schedule::kStages) & 1U);
                nvfp4_mbarrier_wait(&shared.empty[stage], empty_phase);
                constexpr std::uint32_t kTransactionBytes =
                    Schedule::kBlockM * 64 + Schedule::kBlockM * Schedule::kScaleWordsPerRow * 4 +
                    2 * kPairN * kQ3RowBytes;
                nvfp4_mbarrier_arrive_expect_tx(&shared.full[stage], kTransactionBytes);

                auto& tensors = shared.scratch.tensors;
                nvfp4_tma_load_2d(tensors.a_codes[stage], &descriptors.a_codes,
                                  k_tile * 64, token_begin, &shared.full[stage]);
                nvfp4_tma_load_2d(tensors.a_scale4[stage], &descriptors.a_scales,
                                  (k_tile / 2) * 16, token_begin, &shared.full[stage]);
                nvfp4_tma_load_2d(tensors.b_codes[stage], &descriptors.b_codes,
                                  k_tile * kQ3RowBytes, pair_begin, &shared.full[stage]);
                nvfp4_tma_load_2d(tensors.b_codes[stage] + kPairN * kQ3RowBytes,
                                  &descriptors.b_codes, k_tile * kQ3RowBytes,
                                  pair_begin + kIntermediate, &shared.full[stage]);

            }
            return;
        }
        if constexpr (Schedule::kProducerExpand) {
            const int expand_threads = Schedule::kProducerThreads - 32;
            const int etid           = static_cast<int>(threadIdx.x) - 32;
            if constexpr (Schedule::kFastExpand) {
            if (etid >= 0) {
                constexpr int kRing = Schedule::kStages;
                auto& scratch       = shared.scratch.tensors;
#pragma unroll 1
                for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
                    const int stage = k_tile % Schedule::kStages;
                    nvfp4_mbarrier_wait(&shared.full[stage], (k_tile / Schedule::kStages) & 1U);
                    for (int row = etid; row < Schedule::kBlockN; row += expand_threads) {
                        const int global_row = pair_begin +
                            (row < Schedule::kPairN ? row : kIntermediate + (row - Schedule::kPairN));
                        scratch.scale_sm[stage * Schedule::kBlockN + row] =
                            *reinterpret_cast<const std::uint32_t*>(
                                weight_scales +
                                (static_cast<std::int64_t>(global_row) * 80 + k_tile * 2) * 2);
                    }
#pragma unroll 1
                    for (int half = 0; half < 2; ++half) {
                        const int H    = 2 * k_tile + half;
                        const int slot = H % kRing;
                        if (H >= kRing) {
                            nvfp4_mbarrier_wait(&shared.consumed[slot], ((H / kRing) - 1) & 1U);
                        }
                        const std::uint8_t* raw = scratch.b_codes[stage] + half * (Schedule::kQ3RowBytes / 2);
                        std::uint8_t* nib = scratch.b_nib + slot * (Schedule::kBlockN * Schedule::kNibRowBytes);
#pragma unroll 1
                        for (int u = etid; u < 2 * Schedule::kBlockN; u += expand_threads) {
                            const int row = u >> 1;
                            const int q   = u & 1;
                            const std::uint32_t* src = reinterpret_cast<const std::uint32_t*>(
                                raw + row * Schedule::kQ3RowBytes + q * 12);
                            const std::uint32_t r0 = src[0], r1 = src[1], r2 = src[2];
                            uint4 packed;
                            packed.x = q3_pack8_prmt(r0);
                            packed.y = q3_pack8_prmt(__funnelshift_r(r0, r1, 24));
                            packed.z = q3_pack8_prmt(__funnelshift_r(r1, r2, 16));
                            packed.w = q3_pack8_prmt(r2 >> 8);
                            const int chunk = q ^ ((row >> 2) & 1);
                            *reinterpret_cast<uint4*>(nib + row * Schedule::kNibRowBytes + chunk * 16) = packed;
                        }
                        asm volatile("bar.sync 2, %0;" : : "r"(expand_threads) : "memory");
                        if (etid == 0) {
                            nvfp4_mbarrier_arrive(&shared.expanded[slot]);
                        }
                    }
                }
            }
            } else {
            if (etid >= 0) {
            auto pack8 = [](const std::uint8_t* src) {
                const std::uint32_t v = std::uint32_t(src[0]) | (std::uint32_t(src[1]) << 8) |
                                        (std::uint32_t(src[2]) << 16);
                return std::uint32_t(kQ3ToE2M1Nibble[(v >> 0) & 7u]) |
                       (std::uint32_t(kQ3ToE2M1Nibble[(v >> 3) & 7u]) << 4) |
                       (std::uint32_t(kQ3ToE2M1Nibble[(v >> 6) & 7u]) << 8) |
                       (std::uint32_t(kQ3ToE2M1Nibble[(v >> 9) & 7u]) << 12) |
                       (std::uint32_t(kQ3ToE2M1Nibble[(v >> 12) & 7u]) << 16) |
                       (std::uint32_t(kQ3ToE2M1Nibble[(v >> 15) & 7u]) << 20) |
                       (std::uint32_t(kQ3ToE2M1Nibble[(v >> 18) & 7u]) << 24) |
                       (std::uint32_t(kQ3ToE2M1Nibble[(v >> 21) & 7u]) << 28);
            };
            for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
                const int stage                 = k_tile % Schedule::kStages;
                const std::uint32_t full_phase  = (k_tile / Schedule::kStages) & 1U;
                nvfp4_mbarrier_wait(&shared.full[stage], full_phase);
                auto& scratch = shared.scratch.tensors;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    if (half == 0 && k_tile >= Schedule::kStages) {
                        nvfp4_mbarrier_wait(&shared.consumed[stage * 2 + 1],
                                            ((k_tile / Schedule::kStages) - 1) & 1U);
                    }
                    if (half == 1) {
                        nvfp4_mbarrier_wait(&shared.consumed[stage * 2 + 0],
                                            (k_tile / Schedule::kStages) & 1U);
                    }
                    if constexpr (Schedule::kSfbHardware) {
                        for (int row = etid; row < Schedule::kBlockN; row += expand_threads) {
                            const int global_row = pair_begin +
                                (row < Schedule::kPairN ? row
                                                        : kIntermediate + (row - Schedule::kPairN));
                            const unsigned e4 =
                                weight_scales4[static_cast<std::int64_t>(global_row) * 80 +
                                               k_tile * 2 + half];
                            scratch.scale_sm[stage * Schedule::kBlockN + row] =
                                e4 | (e4 << 8) | (e4 << 16) | (e4 << 24);
                        }
                    } else if (half == 0) {
                        for (int row = etid; row < Schedule::kBlockN; row += expand_threads) {
                            const int global_row = pair_begin +
                                (row < Schedule::kPairN ? row
                                                        : kIntermediate + (row - Schedule::kPairN));
                            scratch.scale_sm[stage * Schedule::kBlockN + row] =
                                *reinterpret_cast<const std::uint32_t*>(
                                    weight_scales +
                                    (static_cast<std::int64_t>(global_row) * 80 + k_tile * 2) * 2);
                        }
                    }
                    for (int row = etid; row < Schedule::kBlockN; row += expand_threads) {
                        const std::uint8_t* src =
                            scratch.b_codes[stage] + row * Schedule::kQ3RowBytes +
                            half * (Schedule::kQ3RowBytes / 2);
                        std::uint8_t* dst = scratch.b_nib +
                                            (stage * Schedule::kBlockN + row) *
                                                Schedule::kNibRowBytes;
#pragma unroll
                        for (int g = 0; g < 8; ++g) {
                            reinterpret_cast<std::uint32_t*>(dst)[g] = pack8(src + g * 3);
                        }
                    }
                    asm volatile("bar.sync 2, %0;" : : "r"(expand_threads) : "memory");
                    if (etid == 0) {
                        nvfp4_mbarrier_arrive(&shared.expanded[stage * 2 + half]);
                    }
                }
            }
            }
            }
        }
        return;
    }

    if constexpr (Schedule::kProducerThreads == 128) {
        asm volatile("setmaxnreg.inc.sync.aligned.u32 232;" : : : "memory");
    }
    auto& tensors             = shared.scratch.tensors;
    const int consumer_thread = static_cast<int>(threadIdx.x) - Schedule::kProducerThreads;
    const int lane            = consumer_thread & 31;
    const int warp            = consumer_thread >> 5;
    const int warp_m          = warp / Schedule::kWarpsN;
    const int warp_n          = warp - warp_m * Schedule::kWarpsN;

    const int a_matrix      = lane >> 3;
    const int a_row_offset  = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte = (a_matrix >> 1) * 16;
    const int b_n_in_window = lane >> 2;
    const int b_k_quartet   = lane & 3;
    const int sfa_row       = ((lane & 1) << 3) | (lane >> 2);

    __shared__ std::uint8_t lut[8];
    if (consumer_thread == 0) {
#pragma unroll
        for (int i = 0; i < 8; ++i) { lut[i] = kQ3ToE2M1Nibble[i]; }
    }
    asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");

    float accumulators[Schedule::kMmaM][Schedule::kMmaN][4] = {};
    [[maybe_unused]] const int fence_zero = n_tokens >> 30;
    const int b_window_base = warp_n * (kPairN / Schedule::kWarpsN);
#pragma unroll 1
    for (int k_tile = 0; k_tile < kKTiles; ++k_tile) {
        const int stage                = k_tile % Schedule::kStages;
        const std::uint32_t full_phase = (k_tile / Schedule::kStages) & 1U;
        nvfp4_mbarrier_wait(&shared.full[stage], full_phase);

        if (dbg != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && consumer_thread == 0 &&
            (k_tile == 0 || k_tile == 1)) {
            std::uint32_t* slot = dbg + (k_tile & 1) * 4096;
            const std::uint32_t* ac = reinterpret_cast<const std::uint32_t*>(tensors.a_codes[stage]);
            for (int i = 0; i < 4096; ++i) { slot[i] = ac[i]; }
        }

#pragma unroll
        for (int local_k64 = 0; local_k64 < Schedule::kK64PerStage; ++local_k64) {
            unsigned a_fragments[Schedule::kMmaM][4];
            unsigned b_fragments[Schedule::kMmaN][2];
            unsigned a_scales[Schedule::kMmaM];

#pragma unroll
            for (int mma_m = 0; mma_m < Schedule::kMmaM; ++mma_m) {
                const int row          = warp_m * Schedule::kWarpM + mma_m * 16 + a_row_offset;
                const int logical_byte = local_k64 * 32 + a_column_byte;
#ifdef STARLIGHT_Q3_SWIGLU_TMA_SWIZZLE_64B
                const int physical_byte =
                    ((logical_byte >> 4) ^ (((row >> 1) + 1) & 3)) * 16 + (logical_byte & 15);
#else
                const int physical_byte = logical_byte;
#endif
                const auto* address =
                    tensors.a_codes[stage] + row * 64 + physical_byte;
                ldmatrix_x4(a_fragments[mma_m][0], a_fragments[mma_m][1], a_fragments[mma_m][2],
                            a_fragments[mma_m][3], STARLIGHT_LDM_ADDR(address));
                const int scale_row = warp_m * Schedule::kWarpM + mma_m * 16 + sfa_row;
                a_scales[mma_m] =
                    tensors.a_scale4[stage][scale_row * Schedule::kScaleWordsPerRow +
                                            (k_tile & 1) * Schedule::kK64PerStage + local_k64];
                if (dbg != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && warp == 0 &&
                    mma_m == 0 && local_k64 == 0 && lane < 8 && (k_tile == 0 || k_tile == 1)) {
                    std::uint32_t* slot = dbg + 8192 + (k_tile & 1) * 64 + lane * 8;
                    slot[0] = a_fragments[mma_m][0];
                    slot[1] = a_fragments[mma_m][1];
                    slot[2] = a_fragments[mma_m][2];
                    slot[3] = a_fragments[mma_m][3];
                }
            }

            [[maybe_unused]] const int fast_h    = 2 * k_tile + local_k64;
            [[maybe_unused]] const int fast_slot = fast_h % Schedule::kStages;
            if constexpr (Schedule::kProducerExpand) {
                if constexpr (Schedule::kFastExpand) {
                    nvfp4_mbarrier_wait(&shared.expanded[fast_slot],
                                        static_cast<std::uint32_t>((fast_h / Schedule::kStages) & 1));
                } else {
                    nvfp4_mbarrier_wait(&shared.expanded[stage * 2 + local_k64], full_phase);
                }
            }
#pragma unroll
            for (int mma_n = 0; mma_n < Schedule::kMmaN; ++mma_n) {
                constexpr int kFragmentsPerBranch = Schedule::kMmaN / 2;
                const int branch                  = mma_n / kFragmentsPerBranch;
                const int pair_fragment           = mma_n - branch * kFragmentsPerBranch;
                if constexpr (Schedule::kProducerExpand) {
                    const int ldm_row = branch * kPairN + b_window_base +
                                        pair_fragment * 8 + (lane & 7);
                    const auto* address = [&]() {
                        if constexpr (Schedule::kFastExpand) {
                            return tensors.b_nib +
                                   (fast_slot * Schedule::kBlockN + ldm_row) * Schedule::kNibRowBytes +
                                   (((lane >> 3) ^ (lane >> 2)) & 1) * 16;
                        } else {
                            return tensors.b_nib +
                                   (stage * Schedule::kBlockN + ldm_row) * Schedule::kNibRowBytes +
                                   ((lane >> 3) & 1) * 16;
                        }
                    }();
                    ldmatrix_x2(b_fragments[mma_n][0], b_fragments[mma_n][1],
                                STARLIGHT_LDM_ADDR(address));
                } else {
                const int storage_row = branch * kPairN + b_window_base +
                                        pair_fragment * 8 + b_n_in_window;
                const std::uint8_t* q3row =
                    tensors.b_codes[stage] + storage_row * kQ3RowBytes +
                    local_k64 * kQ3RowBytes / 2;
                auto pack8 = [&](int byte_off) {
                    const std::uint32_t v = std::uint32_t(q3row[byte_off + 0]) |
                                            (std::uint32_t(q3row[byte_off + 1]) << 8) |
                                            (std::uint32_t(q3row[byte_off + 2]) << 16);
                    return std::uint32_t(lut[(v >> 0) & 7u]) |
                           (std::uint32_t(lut[(v >> 3) & 7u]) << 4) |
                           (std::uint32_t(lut[(v >> 6) & 7u]) << 8) |
                           (std::uint32_t(lut[(v >> 9) & 7u]) << 12) |
                           (std::uint32_t(lut[(v >> 12) & 7u]) << 16) |
                           (std::uint32_t(lut[(v >> 15) & 7u]) << 20) |
                           (std::uint32_t(lut[(v >> 18) & 7u]) << 24) |
                           (std::uint32_t(lut[(v >> 21) & 7u]) << 28);
                };
                b_fragments[mma_n][0] = pack8(b_k_quartet * 3);
                b_fragments[mma_n][1] = pack8(12 + b_k_quartet * 3);
                }
            }

            if constexpr (Schedule::kSfbHardware) {
#pragma unroll
                for (int mma_n = 0; mma_n < Schedule::kMmaN; ++mma_n) {
                    constexpr int kFragmentsPerBranch = Schedule::kMmaN / 2;
                    const int branch        = mma_n / kFragmentsPerBranch;
                    const int pair_fragment = mma_n - branch * kFragmentsPerBranch;
                    const int sfb_row       = branch * kPairN + b_window_base +
                                              pair_fragment * 8 + (lane >> 2);
                    const unsigned sfb_word =
                        tensors.scale_sm[stage * Schedule::kBlockN + sfb_row];
#pragma unroll
                    for (int mma_m = 0; mma_m < Schedule::kMmaM; ++mma_m) {
                        mma_nvfp4_e4m3(
                            accumulators[mma_m][mma_n][0], accumulators[mma_m][mma_n][1],
                            accumulators[mma_m][mma_n][2], accumulators[mma_m][mma_n][3],
                            a_fragments[mma_m][0], a_fragments[mma_m][1],
                            a_fragments[mma_m][2], a_fragments[mma_m][3],
                            b_fragments[mma_n][0], b_fragments[mma_n][1], a_scales[mma_m],
                            sfb_word);
                    }
                }
            } else {
            if constexpr (Schedule::kProducerExpand) {
#pragma unroll
                for (int mma_n = 0; mma_n < Schedule::kMmaN; ++mma_n) {
                    if constexpr (Schedule::kFoldRegion > 0) {
                        if ((mma_n % Schedule::kFoldRegion) == 0) {
                            if (fence_zero != 0) { __trap(); }
                        }
                    }
                    constexpr int kFragmentsPerBranch = Schedule::kMmaN / 2;
                    const int branch  = mma_n / kFragmentsPerBranch;
                    const int pair_fragment = mma_n - branch * kFragmentsPerBranch;
                    const int scale_row0 = branch * kPairN + b_window_base +
                                           pair_fragment * 8 + 2 * (lane & 3);
                    const std::uint32_t* slab =
                        &tensors.scale_sm[stage * Schedule::kBlockN + scale_row0];
                    const __half2 ha = *reinterpret_cast<const __half2*>(slab + 0);
                    const __half2 hb = *reinterpret_cast<const __half2*>(slab + 1);
                    const float w0 = (local_k64 == 0) ? __low2float(ha) : __high2float(ha);
                    const float w1 = (local_k64 == 0) ? __low2float(hb) : __high2float(hb);
#pragma unroll
                    for (int mma_m = 0; mma_m < Schedule::kMmaM; ++mma_m) {
                        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
                        mma_nvfp4_e4m3(c0, c1, c2, c3, a_fragments[mma_m][0], a_fragments[mma_m][1],
                                       a_fragments[mma_m][2], a_fragments[mma_m][3],
                                       b_fragments[mma_n][0], b_fragments[mma_n][1], a_scales[mma_m],
                                       0x38383838u);
                        accumulators[mma_m][mma_n][0] += w0 * c0;
                        accumulators[mma_m][mma_n][1] += w1 * c1;
                        accumulators[mma_m][mma_n][2] += w0 * c2;
                        accumulators[mma_m][mma_n][3] += w1 * c3;
                    }
                }
            } else {
#pragma unroll
                for (int mma_m = 0; mma_m < Schedule::kMmaM; ++mma_m) {
#pragma unroll
                    for (int mma_n = 0; mma_n < Schedule::kMmaN; ++mma_n) {
                        float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
                        mma_nvfp4_e4m3(c0, c1, c2, c3, a_fragments[mma_m][0], a_fragments[mma_m][1],
                                       a_fragments[mma_m][2], a_fragments[mma_m][3],
                                       b_fragments[mma_n][0], b_fragments[mma_n][1], a_scales[mma_m],
                                       0x38383838u);
                        constexpr int kFragmentsPerBranch = Schedule::kMmaN / 2;
                        const int branch  = mma_n / kFragmentsPerBranch;
                        const int pair_fragment = mma_n - branch * kFragmentsPerBranch;
                        const int scale_row0 = pair_begin + branch * kIntermediate + b_window_base +
                                               pair_fragment * 8 + 2 * (lane & 3);
                        const int g_group = k_tile * 2 + local_k64;
                        const float w0 = __half2float(*reinterpret_cast<const __half*>(
                            weight_scales + (static_cast<std::int64_t>(scale_row0) * 80 + g_group) * 2));
                        const float w1 = __half2float(*reinterpret_cast<const __half*>(
                            weight_scales + (static_cast<std::int64_t>(scale_row0 + 1) * 80 + g_group) * 2));
                        accumulators[mma_m][mma_n][0] += w0 * c0;
                        accumulators[mma_m][mma_n][1] += w1 * c1;
                        accumulators[mma_m][mma_n][2] += w0 * c2;
                        accumulators[mma_m][mma_n][3] += w1 * c3;
                    }
                }
            }
            }
            if constexpr (Schedule::kProducerExpand) {
                if (lane == 0) {
                    if constexpr (Schedule::kFastExpand) {
                        nvfp4_mbarrier_arrive(&shared.consumed[fast_slot]);
                    } else {
                        nvfp4_mbarrier_arrive(&shared.consumed[stage * 2 + local_k64]);
                    }
                }
            }
        }
            if (lane == 0) { nvfp4_mbarrier_arrive(&shared.empty[stage]); }
    }

    asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");

    constexpr int kOutputStride     = kPairN + 8;
    constexpr int kGateMmaFragments = Schedule::kMmaN / 2;
    auto* shared_output             = shared.scratch.output;
    const int accumulator_row       = lane >> 2;
    const int accumulator_col       = 2 * (lane & 3);
#pragma unroll
    for (int mma_m = 0; mma_m < Schedule::kMmaM; ++mma_m) {
        const int token0 = warp_m * Schedule::kWarpM + mma_m * 16 + accumulator_row;
        const int token1 = token0 + 8;
#pragma unroll
        for (int mma_n = 0; mma_n < kGateMmaFragments; ++mma_n) {
            const int pair_row =
                warp_n * (kPairN / Schedule::kWarpsN) + mma_n * 8 + accumulator_col;
            auto* destination0 = reinterpret_cast<__nv_bfloat162*>(
                shared_output + token0 * kOutputStride + pair_row);
            auto* destination1 = reinterpret_cast<__nv_bfloat162*>(
                shared_output + token1 * kOutputStride + pair_row);
            const auto& gate = accumulators[mma_m][mma_n];
            const auto& up   = accumulators[mma_m][mma_n + kGateMmaFragments];
            *destination0    = __floats2bfloat162_rn(silu(gate[0]) * up[0], silu(gate[1]) * up[1]);
            *destination1    = __floats2bfloat162_rn(silu(gate[2]) * up[2], silu(gate[3]) * up[3]);
        }
    }

    asm volatile("bar.sync 1, %0;" : : "r"(Schedule::kConsumerThreads) : "memory");
    constexpr int kVectorsPerRow = kPairN / 8;
    constexpr int kOutputVectors = Schedule::kBlockM * kVectorsPerRow;
    for (int task = consumer_thread; task < kOutputVectors; task += Schedule::kConsumerThreads) {
        const int token_local = task / kVectorsPerRow;
        const int row_vector  = task - token_local * kVectorsPerRow;
        const int token       = token_begin + token_local;
        const uint4 values =
            load_vec<uint4>(shared_output + token_local * kOutputStride + row_vector * 8);
        store_vec(output + static_cast<std::int64_t>(token) * kIntermediate + pair_begin +
                      row_vector * 8,
                  values);
    }
}

}
