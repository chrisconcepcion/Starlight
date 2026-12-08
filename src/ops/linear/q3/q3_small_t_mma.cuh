#pragma once

#include "ops/common/mma.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <array>
#include <cstdint>
#include <utility>

namespace starlight::ops::detail {

struct Q3SmallTMmaSchedule {
    static constexpr int kKWarps         = 8;
    static constexpr int kMinBlocksPerSm = 6;
    static constexpr auto kCodeCache     = Cache::cg;
    static constexpr int kThreads        = kKWarps * 32;
    static constexpr int kTileKPerWarp   = 64;
    static constexpr int kGroupK         = kKWarps * kTileKPerWarp;
    static constexpr int kRowsPerCta     = 16;
    static constexpr int kRowsPerLoaderWarp = kRowsPerCta / kKWarps;
};

template <int InputRows>
struct Q3SmallTMmaServeGeometry {
    static constexpr int kOutputRows   = 0;
    static constexpr int kInputRows    = InputRows;
    static constexpr int kGroupsPerRow = InputRows / 64;
};

__device__ __forceinline__ int q3_small_t_swizzle_64(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

union Q3SmallTBf16PairBits {
    __nv_bfloat162 pair;
    unsigned bits;
};

__device__ __forceinline__ unsigned q3_small_t_bf16_pair(const std::uint8_t* row_codes,
                                                          int elem) {
    const int pack   = elem >> 3;
    const int within = elem & 7;
    const int off    = pack * 3;
    const std::uint32_t u0 = row_codes[off];
    const std::uint32_t u1 = row_codes[off + 1];
    const std::uint32_t u2 = row_codes[off + 2];
    const std::uint32_t val24 = u0 | (u1 << 8) | (u2 << 16);
    const int q0 = q3_sign_extend3(static_cast<int>((val24 >> (within * 3)) & 0x7u));
    const int q1 = q3_sign_extend3(static_cast<int>((val24 >> (within * 3 + 3)) & 0x7u));
    Q3SmallTBf16PairBits result;
    result.pair = __floats2bfloat162_rn(static_cast<float>(q0), static_cast<float>(q1));
    return result.bits;
}

struct Q3SmallTAtomBytes {
    struct Lane {};
    static __device__ __forceinline__ Lane make_lane(int ) { return {}; }
    static __device__ __forceinline__ void decode(const std::uint8_t* row_group, int ks, int lid,
                                                  const Lane&, unsigned& a_lo, unsigned& a_hi) {
        const int elem = ks * 16 + 2 * lid;
        a_lo = q3_small_t_bf16_pair(row_group, elem);
        a_hi = q3_small_t_bf16_pair(row_group, elem + 8);
    }
};

#if !defined(__HIP__)
struct Q3SmallTAtomMagic {
    struct Lane {
        unsigned n_even;
        unsigned n_odd;
        int odd_word_extra;
    };
    static __device__ __forceinline__ Lane make_lane(int lid) {
        Lane lane;
        lane.n_even         = static_cast<unsigned>(6 * lid);
        lane.n_odd          = static_cast<unsigned>((16 + 6 * lid) & 31);
        lane.odd_word_extra = (lid == 3) ? 1 : 0;
        return lane;
    }
    static __device__ __forceinline__ unsigned fields_to_bf16x2(unsigned eight_bits) {
        const unsigned spread = eight_bits * 0x2001u;
        const unsigned biased = (spread & 0x00070007u) ^ 0x43044304u;
        unsigned out;
        asm("sub.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(biased), "r"(0x43044304u));
        return out;
    }
    static __device__ __forceinline__ void decode(const std::uint8_t* row_group, int ks, int ,
                                                  const Lane& lane, unsigned& a_lo, unsigned& a_hi) {
        const bool odd = (ks & 1) != 0;
        const int word = (ks >> 1) * 3 + (odd ? 1 + lane.odd_word_extra : 0);
        const unsigned lo = *reinterpret_cast<const unsigned*>(row_group + 4 * word);
        const unsigned hi = *reinterpret_cast<const unsigned*>(row_group + 4 * (word + 1));
        const unsigned f  = __funnelshift_r(lo, hi, odd ? lane.n_odd : lane.n_even);
        a_lo = fields_to_bf16x2(f & 0xFFu);
        a_hi = fields_to_bf16x2(f >> 24);
    }
};
#endif

template <class Geometry, int TileCols, int ActiveCols, class Epilogue, class RowPolicy,
          class Atom = Q3SmallTAtomBytes>
__launch_bounds__(Q3SmallTMmaSchedule::kThreads, Q3SmallTMmaSchedule::kMinBlocksPerSm) __global__
    void q3_small_t_mma_kernel(const __nv_bfloat16* __restrict__ x,
                               const std::uint8_t* __restrict__ codes,
                               const std::uint8_t* __restrict__ scales,
                               __nv_bfloat16* __restrict__ out, Epilogue epilogue = {},
                               RowPolicy row_policy = {}) {
    using Schedule            = Q3SmallTMmaSchedule;
    constexpr int kHidden     = Geometry::kInputRows;
    constexpr int kTileK      = Schedule::kTileKPerWarp;
    constexpr int kWarps      = Schedule::kKWarps;
    constexpr int kRowsPerCta = Schedule::kRowsPerCta;
    constexpr int kGroupK     = Schedule::kGroupK;
    constexpr int kGroups     = kHidden / kGroupK;
    constexpr int kRowStride  = kGroupK * 3 / 8 + 16;
    constexpr int kCodeChunks = kGroupK * 3 / 8 / 16;
    constexpr int kTileCols   = TileCols;
    constexpr int kNt         = kTileCols / 8;
    static_assert(kTileCols >= 8 && kTileCols <= 32 && (kTileCols % 8) == 0);
    static_assert(ActiveCols >= 2 && ActiveCols <= kTileCols && ActiveCols > kTileCols - 8);
    static_assert((kHidden % kGroupK) == 0);
    static_assert(Q3RowSplitStorage::kCodeBytesPerGroup * (kGroupK / 64) == kGroupK * 3 / 8,
                  "row slab must be whole groups");

    union SharedStorage {
        struct {
            std::uint8_t codes[kRowsPerCta][kGroupK * 3 / 8 + 16];
            __nv_bfloat16 activations[kWarps][kTileCols * kTileK];
            std::uint16_t scales[kRowsPerCta][kWarps];
        } staging;
        float partial[kWarps * kNt * 32 * 4];
    };

    __shared__ __align__(16) SharedStorage shared;
    auto& code_shared  = shared.staging.codes;
    auto& x_shared     = shared.staging.activations;
    auto& scale_shared = shared.staging.scales;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int lid     = lane & 3;
    const int k_split = warp;
    const int row0    = static_cast<int>(blockIdx.x) * RowPolicy::kOutputRowsPerCta;

    const auto stage_x = [&](int group_k0) {
        constexpr int kItemsPerSplit = ActiveCols * (kTileK / 8);
        for (int item = lane; item < kItemsPerSplit; item += 32) {
            const int col = item / (kTileK / 8);
            const int k8  = item - col * (kTileK / 8);
            auto* dst     = &x_shared[warp][col * kTileK + q3_small_t_swizzle_64(col, k8 * 8)];
            cp_async<16>(
                dst,
                &x[static_cast<std::int64_t>(col) * kHidden + group_k0 + warp * kTileK + k8 * 8]);
        }
    };

    const auto stage_weight = [&](int group_k0) {
#pragma unroll
        for (int row_item = 0; row_item < Schedule::kRowsPerLoaderWarp; ++row_item) {
            const int row        = warp * Schedule::kRowsPerLoaderWarp + row_item;
            const int weight_row = row_policy.weight_row(row0, row);
            const std::int64_t base =
                static_cast<std::int64_t>(weight_row) * (kHidden * 3 / 8) + group_k0 * 3 / 8;
            for (int chunk = lane; chunk < kCodeChunks; chunk += 32) {
                cp_async<16, Schedule::kCodeCache>(&code_shared[row][chunk * 16],
                                                   codes + base + chunk * 16);
            }
        }
        for (int row = tid; row < kRowsPerCta; row += kWarps * 32) {
            const int weight_row = row_policy.weight_row(row0, row);
            cp_async<16>(&scale_shared[row][0],
                         scales + (static_cast<std::int64_t>(weight_row) * Geometry::kGroupsPerRow +
                                   group_k0 / 64) *
                                      2);
        }
    };

    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    float acc[kNt][4]   = {};
    const std::uint8_t* const row_top = &code_shared[gid][0] + warp * (kTileK * 3 / 8);
    const std::uint8_t* const row_bot = &code_shared[gid + 8][0] + warp * (kTileK * 3 / 8);
    const typename Atom::Lane atom_lane = Atom::make_lane(lid);

    stage_weight(0);
    stage_x(0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

#pragma unroll
    for (int group_index = 0; group_index < kGroups; ++group_index) {
        float group_acc[kNt][4] = {};

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned af0, af1, af2, af3;
            Atom::decode(row_top, ks, lid, atom_lane, af0, af2);
            Atom::decode(row_bot, ks, lid, atom_lane, af1, af3);
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                unsigned bf0, bf1;
                const int br = nt * 8 + b_rin;
                ldmatrix_x2(bf0, bf1,
                            STARLIGHT_LDM_ADDR(&x_shared[k_split][br * kTileK + q3_small_t_swizzle_64(
                                                                           br, ks * 16 + b_koff)]));
                mma_bf16(group_acc[nt][0], group_acc[nt][1], group_acc[nt][2], group_acc[nt][3],
                         af0, af1, af2, af3, bf0, bf1);
            }
        }

        const float top_scale = __half2float(__ushort_as_half(scale_shared[gid][k_split]));
        const float bot_scale = __half2float(__ushort_as_half(scale_shared[gid + 8][k_split]));
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
            acc[nt][0] = fmaf(group_acc[nt][0], top_scale, acc[nt][0]);
            acc[nt][1] = fmaf(group_acc[nt][1], top_scale, acc[nt][1]);
            acc[nt][2] = fmaf(group_acc[nt][2], bot_scale, acc[nt][2]);
            acc[nt][3] = fmaf(group_acc[nt][3], bot_scale, acc[nt][3]);
        }

        if (group_index + 1 < kGroups) {
            const int gk0_next = (group_index + 1) * kGroupK;
            __syncthreads();
            stage_weight(gk0_next);
            stage_x(gk0_next);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    auto* partial = shared.partial;
    if ((k_split & 1) != 0) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
            store_vec(partial + ((k_split * kNt + nt) * 32 + lane) * 4,
                      make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]));
        }
    }
    __syncthreads();

    if ((k_split & 1) == 0) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
            const float4 partner =
                load_vec<float4>(partial + (((k_split + 1) * kNt + nt) * 32 + lane) * 4);
            acc[nt][0] += partner.x;
            acc[nt][1] += partner.y;
            acc[nt][2] += partner.z;
            acc[nt][3] += partner.w;
            if (k_split != 0) {
                store_vec(partial + ((k_split * kNt + nt) * 32 + lane) * 4,
                          make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]));
            }
        }
    }
    __syncthreads();

    if (k_split == 0) {
#pragma unroll
        for (int nt = 0; nt < kNt; ++nt) {
            float4 sum = make_float4(acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
#pragma unroll
            for (int split = 2; split < kWarps; split += 2) {
                const float4 value =
                    load_vec<float4>(partial + ((split * kNt + nt) * 32 + lane) * 4);
                sum.x += value.x;
                sum.y += value.y;
                sum.z += value.z;
                sum.w += value.w;
            }
            const int col0 = nt * 8 + 2 * lid;
            epilogue.template store<ActiveCols>(row0 + gid, col0, sum);
        }
    }
}

}
