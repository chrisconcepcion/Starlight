#pragma once

#include "ops/common/mma.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/q4/q4_small_t_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <type_traits>

namespace starlight::ops::detail {

template <int Halves, int Stages, bool XRegs>
struct Q4MmaPipeSchedule {
    static constexpr int kKWarps            = 8;
    static constexpr int kThreads           = kKWarps * 32;
    static constexpr int kTileKPerWarp      = 64;
    static constexpr int kGroupK            = kKWarps * kTileKPerWarp;
    static constexpr int kHalves            = Halves;
    static constexpr int kRowsPerCta        = 16 * Halves;
    static constexpr int kRowsPerLoaderWarp = kRowsPerCta / kKWarps;
    static constexpr int kStages            = Stages;
    static constexpr bool kXRegs            = XRegs;
    static_assert(Stages >= 2 && Stages <= 8);
    static_assert(Halves == 1 || Halves == 2);
};

template <class Geometry, int TileCols, int ActiveCols, class Sched, class Epilogue>
__global__ void __launch_bounds__(256) q4_mma_pipe_kernel(const __nv_bfloat16* __restrict__ x,
                                                          const std::uint8_t* __restrict__ codes,
                                                          const std::uint8_t* __restrict__ scales,
                                                          Epilogue epilogue) {
    constexpr int kHidden       = Geometry::kInputRows;
    constexpr int kTileK        = Sched::kTileKPerWarp;
    constexpr int kWarps        = Sched::kKWarps;
    constexpr int kRows         = Sched::kRowsPerCta;
    constexpr int kGroupK       = Sched::kGroupK;
    constexpr int kHalves       = Sched::kHalves;
    constexpr int kStages       = Sched::kStages;
    constexpr bool kXRegs       = Sched::kXRegs;
    constexpr int kGroups       = kHidden / kGroupK;
    constexpr int kCodeRowBytes = kHidden / 2;
    constexpr int kNt           = TileCols / 8;
    static_assert(TileCols >= 8 && TileCols <= 32 && (TileCols % 8) == 0);
    static_assert(ActiveCols >= 2 && ActiveCols <= TileCols && ActiveCols > TileCols - 8);
    static_assert((kHidden % kGroupK) == 0 && kGroups >= kStages);

    struct StageW {
        alignas(16) std::uint8_t codes[kRows][kGroupK / 2];
        alignas(16) std::uint16_t scales[kRows][kWarps];
    };
    struct StageWX : StageW {
        alignas(16) __nv_bfloat16 act[kWarps][TileCols * kTileK];
    };
    using Stage = std::conditional_t<kXRegs, StageW, StageWX>;
    union SharedStorage {
        Stage stage[kStages];
        float partial[kHalves * kWarps * kNt * 32 * 4];
    };
    __shared__ __align__(16) SharedStorage shared;

    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int gid     = lane >> 2;
    const int lid     = lane & 3;
    const int k_split = warp;
    const int row0    = static_cast<int>(blockIdx.x) * kRows;

    const auto stage_weight = [&](int s, int group_k0) {
        auto& st = shared.stage[s];
#pragma unroll
        for (int ri = 0; ri < Sched::kRowsPerLoaderWarp; ++ri) {
            const int row = warp * Sched::kRowsPerLoaderWarp + ri;
            if (lane < kGroupK / 32) {
                cp_async<16, Cache::cg>(&st.codes[row][lane * 16],
                                        codes + static_cast<std::int64_t>(row0 + row) * kCodeRowBytes +
                                            group_k0 / 2 + lane * 16);
            }
        }
        if (tid < kRows) {
            cp_async<16>(&st.scales[tid][0],
                         scales + (static_cast<std::int64_t>(row0 + tid) * Geometry::kGroupsPerRow +
                                   group_k0 / 64) *
                                      2);
        }
    };

    const auto stage_x = [&](int s, int group_k0) {
        if constexpr (!kXRegs) {
            auto& st                     = shared.stage[s];
            constexpr int kItemsPerSplit = ActiveCols * (kTileK / 8);
            for (int item = lane; item < kItemsPerSplit; item += 32) {
                const int col = item / (kTileK / 8);
                const int k8  = item - col * (kTileK / 8);
                auto* dst     = &st.act[warp][col * kTileK + q4_small_t_swizzle_64(col, k8 * 8)];
                cp_async<16>(dst, &x[static_cast<std::int64_t>(col) * kHidden + group_k0 + warp * kTileK +
                                     k8 * 8]);
            }
        }
    };

    const auto load_b = [&](int group_k0, unsigned (&b)[4][kNt][2]) {
        if constexpr (kXRegs) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
                for (int nt = 0; nt < kNt; ++nt) {
                    int col = nt * 8 + gid;
                    col     = col < ActiveCols ? col : ActiveCols - 1;
                    const __nv_bfloat16* p = x + static_cast<std::int64_t>(col) * kHidden + group_k0 +
                                             warp * kTileK + ks * 16 + 2 * lid;
                    b[ks][nt][0] = __ldg(reinterpret_cast<const unsigned*>(p));
                    b[ks][nt][1] = __ldg(reinterpret_cast<const unsigned*>(p + 8));
                }
            }
        }
    };

    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const int warp_koff = k_split * kTileK;
    float acc[kHalves][kNt][4] = {};
    unsigned bcur[4][kNt][2]   = {};
    unsigned bnext[4][kNt][2]  = {};

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        stage_weight(s, s * kGroupK);
        stage_x(s, s * kGroupK);
        cp_commit();
    }
    load_b(0, bcur);

    for (int g = 0; g < kGroups; ++g) {
        cp_wait<kStages - 2>();
        __syncthreads();
        if (g + kStages - 1 < kGroups) {
            const int s_next = (g + kStages - 1) % kStages;
            stage_weight(s_next, (g + kStages - 1) * kGroupK);
            stage_x(s_next, (g + kStages - 1) * kGroupK);
        }
        cp_commit();
        if constexpr (kXRegs) {
            if (g + 1 < kGroups) { load_b((g + 1) * kGroupK, bnext); }
        }

        const auto& st          = shared.stage[g % kStages];
        float group_acc[kHalves][kNt][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int byte_col = warp_koff / 2 + ks * 8 + lid;
            unsigned a[kHalves][4];
#pragma unroll
            for (int rh = 0; rh < kHalves; ++rh) {
                a[rh][0] = q4_small_t_bf16_pair(st.codes[gid + rh * 16][byte_col]);
                a[rh][1] = q4_small_t_bf16_pair(st.codes[gid + rh * 16 + 8][byte_col]);
                a[rh][2] = q4_small_t_bf16_pair(st.codes[gid + rh * 16][byte_col + 4]);
                a[rh][3] = q4_small_t_bf16_pair(st.codes[gid + rh * 16 + 8][byte_col + 4]);
            }
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                unsigned bf0, bf1;
                if constexpr (kXRegs) {
                    bf0 = bcur[ks][nt][0];
                    bf1 = bcur[ks][nt][1];
                } else {
                    const int br = nt * 8 + b_rin;
                    ldmatrix_x2(bf0, bf1,
                                STARLIGHT_LDM_ADDR(&st.act[k_split][br * kTileK +
                                                                 q4_small_t_swizzle_64(br, ks * 16 + b_koff)]));
                }
#pragma unroll
                for (int rh = 0; rh < kHalves; ++rh) {
                    mma_bf16(group_acc[rh][nt][0], group_acc[rh][nt][1], group_acc[rh][nt][2],
                             group_acc[rh][nt][3], a[rh][0], a[rh][1], a[rh][2], a[rh][3], bf0, bf1);
                }
            }
        }

#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh) {
            const float top_scale = __half2float(__ushort_as_half(st.scales[gid + rh * 16][k_split]));
            const float bot_scale = __half2float(__ushort_as_half(st.scales[gid + rh * 16 + 8][k_split]));
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                acc[rh][nt][0] = fmaf(group_acc[rh][nt][0], top_scale, acc[rh][nt][0]);
                acc[rh][nt][1] = fmaf(group_acc[rh][nt][1], top_scale, acc[rh][nt][1]);
                acc[rh][nt][2] = fmaf(group_acc[rh][nt][2], bot_scale, acc[rh][nt][2]);
                acc[rh][nt][3] = fmaf(group_acc[rh][nt][3], bot_scale, acc[rh][nt][3]);
            }
        }

        if constexpr (kXRegs) {
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
                for (int nt = 0; nt < kNt; ++nt) {
                    bcur[ks][nt][0] = bnext[ks][nt][0];
                    bcur[ks][nt][1] = bnext[ks][nt][1];
                }
            }
        }
    }

    cp_wait<0>();
    __syncthreads();
    auto* partial = shared.partial;
    if ((k_split & 1) != 0) {
#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh) {
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                store_vec(partial + (((rh * kWarps + k_split) * kNt + nt) * 32 + lane) * 4,
                          make_float4(acc[rh][nt][0], acc[rh][nt][1], acc[rh][nt][2], acc[rh][nt][3]));
            }
        }
    }
    __syncthreads();
    if ((k_split & 1) == 0) {
#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh) {
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                const float4 partner = load_vec<float4>(
                    partial + ((((rh * kWarps + k_split) + 1) * kNt + nt) * 32 + lane) * 4);
                acc[rh][nt][0] += partner.x;
                acc[rh][nt][1] += partner.y;
                acc[rh][nt][2] += partner.z;
                acc[rh][nt][3] += partner.w;
                if (k_split != 0) {
                    store_vec(partial + (((rh * kWarps + k_split) * kNt + nt) * 32 + lane) * 4,
                              make_float4(acc[rh][nt][0], acc[rh][nt][1], acc[rh][nt][2], acc[rh][nt][3]));
                }
            }
        }
    }
    __syncthreads();
    if (k_split == 0) {
#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh) {
#pragma unroll
            for (int nt = 0; nt < kNt; ++nt) {
                float4 sum = make_float4(acc[rh][nt][0], acc[rh][nt][1], acc[rh][nt][2], acc[rh][nt][3]);
#pragma unroll
                for (int split = 2; split < kWarps; split += 2) {
                    const float4 value = load_vec<float4>(
                        partial + (((rh * kWarps + split) * kNt + nt) * 32 + lane) * 4);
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

}
