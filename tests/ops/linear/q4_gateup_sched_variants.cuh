#pragma once

#include "ops/common/mma.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/q4/q4_small_t_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace starlight::ops::detail {

template <class Geometry, int TileCols, int ActiveCols>
__launch_bounds__(256, 6) __global__ void q4_gateup_consume_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out) {
    using Schedule              = Q4DraftSmallTSchedule;
    constexpr int kHidden       = Geometry::kInputRows;
    constexpr int kTileK        = Schedule::kTileKPerWarp;
    constexpr int kWarps        = Schedule::kKWarps;
    constexpr int kRowsPerCta   = Schedule::kRowsPerCta;
    constexpr int kGroupK       = Schedule::kGroupK;
    constexpr int kGroups       = kHidden / kGroupK;
    constexpr int kCodeRowBytes = kHidden / 2;
    constexpr int kTileCols     = TileCols;
    constexpr int kNt           = kTileCols / 8;

    union SharedStorage {
        struct {
            std::uint8_t codes[kRowsPerCta][kGroupK / 2];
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
    const int row0    = static_cast<int>(blockIdx.x) * kRowsPerCta;

    const auto stage_x = [&](int group_k0) {
        constexpr int kItemsPerSplit = ActiveCols * (kTileK / 8);
        for (int item = lane; item < kItemsPerSplit; item += 32) {
            const int col = item / (kTileK / 8);
            const int k8  = item - col * (kTileK / 8);
            auto* dst     = &x_shared[warp][col * kTileK + q4_small_t_swizzle_64(col, k8 * 8)];
            cp_async<16>(
                dst,
                &x[static_cast<std::int64_t>(col) * kHidden + group_k0 + warp * kTileK + k8 * 8]);
        }
    };
    const auto stage_weight = [&](int group_k0) {
#pragma unroll
        for (int row_item = 0; row_item < Schedule::kRowsPerLoaderWarp; ++row_item) {
            const int row = warp * Schedule::kRowsPerLoaderWarp + row_item;
            for (int chunk = lane; chunk < kGroupK / 32; chunk += 32) {
                cp_async<16, Schedule::kCodeCache>(
                    &code_shared[row][chunk * 16],
                    codes + static_cast<std::int64_t>(row0 + row) * kCodeRowBytes + group_k0 / 2 +
                        chunk * 16);
            }
        }
        for (int row = tid; row < kRowsPerCta; row += kWarps * 32) {
            cp_async<16>(&scale_shared[row][0],
                         scales + (static_cast<std::int64_t>(row0 + row) * Geometry::kGroupsPerRow +
                                   group_k0 / 64) *
                                      2);
        }
    };

    unsigned sink = 0;
    stage_weight(0);
    stage_x(0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int group_k0 = group_index * kGroupK;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int byte_col = k_split * (kTileK / 2) + ks * 8 + lid;
            sink ^= code_shared[gid][byte_col];
            sink ^= code_shared[gid + 8][byte_col];
            sink ^= code_shared[gid][byte_col + 4];
            sink ^= code_shared[gid + 8][byte_col + 4];
            const int br0 = 0 * 8 + (lane & 7);
            sink ^= reinterpret_cast<const unsigned*>(
                &x_shared[k_split][br0 * kTileK])[ (lane >> 3) & 7 ];
        }
        sink ^= scale_shared[gid][k_split];
        sink ^= scale_shared[gid + 8][k_split];

        if (group_index + 1 < kGroups) {
            __syncthreads();
            stage_weight(group_k0 + kGroupK);
            stage_x(group_k0 + kGroupK);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
        }
    }
    if (tid == 0) { out[row0] = __float2bfloat16_rn(static_cast<float>(sink & 1u)); }
}

struct Q4GateUpRows32Schedule {
    static constexpr int kKWarps            = 8;
    static constexpr int kMinBlocksPerSm    = 6;
    static constexpr auto kCodeCache        = Cache::cg;
    static constexpr int kThreads           = kKWarps * 32;
    static constexpr int kTileKPerWarp      = 64;
    static constexpr int kGroupK            = kKWarps * kTileKPerWarp;
    static constexpr int kRowsPerCta        = 32;
    static constexpr int kRowsPerLoaderWarp = kRowsPerCta / kKWarps;
    static constexpr int kRowHalves         = kRowsPerCta / 16;
};

template <class Geometry, int TileCols, int ActiveCols, class Epilogue>
__launch_bounds__(256, 6) __global__ void q4_gateup_rows32_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, Epilogue epilogue = {}) {
    using Schedule            = Q4GateUpRows32Schedule;
    constexpr int kHidden     = Geometry::kInputRows;
    constexpr int kTileK      = Schedule::kTileKPerWarp;
    constexpr int kWarps      = Schedule::kKWarps;
    constexpr int kRowsPerCta = Schedule::kRowsPerCta;
    constexpr int kGroupK     = Schedule::kGroupK;
    constexpr int kGroups     = kHidden / kGroupK;
    constexpr int kCodeRowBytes = kHidden / 2;
    constexpr int kTileCols   = TileCols;
    constexpr int kNt         = kTileCols / 8;
    constexpr int kHalves     = Schedule::kRowHalves;
    static_assert(TileCols >= 8 && (TileCols % 8) == 0);

    union SharedStorage {
        struct {
            std::uint8_t codes[kRowsPerCta][kGroupK / 2];
            __nv_bfloat16 activations[kWarps][kTileCols * kTileK];
            std::uint16_t scales[kRowsPerCta][kWarps];
        } staging;
        float partial[kHalves * kWarps * kNt * 32 * 4];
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
    const int row0    = static_cast<int>(blockIdx.x) * kRowsPerCta;

    const auto stage_x = [&](int group_k0) {
        constexpr int kItemsPerSplit = ActiveCols * (kTileK / 8);
        for (int item = lane; item < kItemsPerSplit; item += 32) {
            const int col = item / (kTileK / 8);
            const int k8  = item - col * (kTileK / 8);
            auto* dst     = &x_shared[warp][col * kTileK + q4_small_t_swizzle_64(col, k8 * 8)];
            cp_async<16>(
                dst,
                &x[static_cast<std::int64_t>(col) * kHidden + group_k0 + warp * kTileK + k8 * 8]);
        }
    };
    const auto stage_weight = [&](int group_k0) {
#pragma unroll
        for (int row_item = 0; row_item < Schedule::kRowsPerLoaderWarp; ++row_item) {
            const int row = warp * Schedule::kRowsPerLoaderWarp + row_item;
            for (int chunk = lane; chunk < kGroupK / 32; chunk += 32) {
                cp_async<16, Schedule::kCodeCache>(
                    &code_shared[row][chunk * 16],
                    codes + static_cast<std::int64_t>(row0 + row) * kCodeRowBytes + group_k0 / 2 +
                        chunk * 16);
            }
        }
        for (int row = tid; row < kRowsPerCta; row += kWarps * 32) {
            cp_async<16>(&scale_shared[row][0],
                         scales + (static_cast<std::int64_t>(row0 + row) * Geometry::kGroupsPerRow +
                                   group_k0 / 64) *
                                      2);
        }
    };

    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const int warp_koff = k_split * kTileK;
    float acc[kHalves][kNt][4] = {};

    stage_weight(0);
    stage_x(0);
    cp_commit();
    cp_wait<0>();
    __syncthreads();

    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int group_k0      = group_index * kGroupK;
        float group_acc[kHalves][kNt][4] = {};

#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int byte_col = warp_koff / 2 + ks * 8 + lid;
            const unsigned a00 = q4_small_t_bf16_pair(code_shared[gid][byte_col]);
            const unsigned a01 = q4_small_t_bf16_pair(code_shared[gid + 8][byte_col]);
            const unsigned a02 = q4_small_t_bf16_pair(code_shared[gid][byte_col + 4]);
            const unsigned a03 = q4_small_t_bf16_pair(code_shared[gid + 8][byte_col + 4]);
            const unsigned a10 = q4_small_t_bf16_pair(code_shared[gid + 16][byte_col]);
            const unsigned a11 = q4_small_t_bf16_pair(code_shared[gid + 24][byte_col]);
            const unsigned a12 = q4_small_t_bf16_pair(code_shared[gid + 16][byte_col + 4]);
            const unsigned a13 = q4_small_t_bf16_pair(code_shared[gid + 24][byte_col + 4]);
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                unsigned bf0, bf1;
                const int br = nt * 8 + b_rin;
                ldmatrix_x2(bf0, bf1,
                            STARLIGHT_LDM_ADDR(&x_shared[k_split][br * kTileK + q4_small_t_swizzle_64(
                                                                           br, ks * 16 + b_koff)]));
                mma_bf16(group_acc[0][nt][0], group_acc[0][nt][1], group_acc[0][nt][2],
                         group_acc[0][nt][3], a00, a01, a02, a03, bf0, bf1);
                mma_bf16(group_acc[1][nt][0], group_acc[1][nt][1], group_acc[1][nt][2],
                         group_acc[1][nt][3], a10, a11, a12, a13, bf0, bf1);
            }
        }

#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh) {
            const float top_scale = __half2float(__ushort_as_half(
                scale_shared[gid + rh * 16][k_split]));
            const float bot_scale = __half2float(__ushort_as_half(
                scale_shared[gid + rh * 16 + 8][k_split]));
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                acc[rh][nt][0] = fmaf(group_acc[rh][nt][0], top_scale, acc[rh][nt][0]);
                acc[rh][nt][1] = fmaf(group_acc[rh][nt][1], top_scale, acc[rh][nt][1]);
                acc[rh][nt][2] = fmaf(group_acc[rh][nt][2], bot_scale, acc[rh][nt][2]);
                acc[rh][nt][3] = fmaf(group_acc[rh][nt][3], bot_scale, acc[rh][nt][3]);
            }
        }

        if (group_index + 1 < kGroups) {
            __syncthreads();
            stage_weight(group_k0 + kGroupK);
            stage_x(group_k0 + kGroupK);
            cp_commit();
            cp_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    auto* partial = shared.partial;
    if ((k_split & 1) != 0) {
#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh)
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                store_vec(partial + (((rh * kWarps + k_split) * kNt + nt) * 32 + lane) * 4,
                          make_float4(acc[rh][nt][0], acc[rh][nt][1], acc[rh][nt][2],
                                      acc[rh][nt][3]));
            }
    }
    __syncthreads();
    if ((k_split & 1) == 0) {
#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh)
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                const float4 partner =
                    load_vec<float4>(partial + ((((rh * kWarps + k_split) + 1) * kNt + nt) * 32 +
                                                lane) * 4);
                acc[rh][nt][0] += partner.x;
                acc[rh][nt][1] += partner.y;
                acc[rh][nt][2] += partner.z;
                acc[rh][nt][3] += partner.w;
                if (k_split != 0) {
                    store_vec(partial + (((rh * kWarps + k_split) * kNt + nt) * 32 + lane) * 4,
                              make_float4(acc[rh][nt][0], acc[rh][nt][1], acc[rh][nt][2],
                                          acc[rh][nt][3]));
                }
            }
    }
    __syncthreads();
    if (k_split == 0) {
#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh)
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                float4 sum = make_float4(acc[rh][nt][0], acc[rh][nt][1], acc[rh][nt][2],
                                         acc[rh][nt][3]);
#pragma unroll
                for (int split = 2; split < kWarps; split += 2) {
                    const float4 value =
                        load_vec<float4>(partial + (((rh * kWarps + split) * kNt + nt) * 32 +
                                                    lane) * 4);
                    sum.x += value.x;
                    sum.y += value.y;
                    sum.z += value.z;
                    sum.w += value.w;
                }
                const int col0 = nt * 8 + 2 * lid;
                epilogue.template store<ActiveCols>(row0 + gid + rh * 16, col0, sum);
            }
    }
}

}
