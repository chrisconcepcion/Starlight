#pragma once

#include "ops/common/mma.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/q4/q4_small_t_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace starlight::ops::detail {

template <int RowsPerCta, int Stages, int MinBlocks>
struct Q4ServeSchedule {
    static_assert(RowsPerCta == 16 || RowsPerCta == 32);
    static_assert(Stages == 1 || Stages == 2);
    static constexpr int kKWarps     = 8;
    static constexpr int kThreads    = kKWarps * 32;
    static constexpr int kRowsPerCta = RowsPerCta;
    static constexpr int kRowHalves  = RowsPerCta / 16;
    static constexpr int kStages     = Stages;
    static constexpr int kMinBlocks  = MinBlocks;
    static constexpr int kTileK      = 64;
    static constexpr int kGroupK     = kKWarps * kTileK;
    static constexpr int kCodeRowBytes = kGroupK / 2;
};

template <class Sched, int ColTiles>
struct alignas(16) Q4ServeStage {
    std::uint8_t codes[Sched::kRowsPerCta][Sched::kCodeRowBytes];
    std::uint16_t scales[Sched::kRowsPerCta][Sched::kKWarps];
    __nv_bfloat16 xs[Sched::kKWarps][8 * ColTiles * 64];
};

template <class Sched, int ColTiles>
constexpr int q4_serve_stage_bytes() {
    return static_cast<int>(sizeof(Q4ServeStage<Sched, ColTiles>));
}

__device__ __forceinline__ std::uint32_t q4_serve_gather(const std::uint32_t w0, const std::uint32_t w1,
                                                         const std::uint32_t w2, const std::uint32_t w3,
                                                         const std::uint32_t sel) {
    const std::uint32_t p01 = __byte_perm(w0, w1, sel);
    const std::uint32_t p23 = __byte_perm(w2, w3, sel);
    return __byte_perm(p01, p23, 0x5410u);
}

__device__ __forceinline__ void q4_serve_decode_word(const std::uint32_t g, unsigned (&r)[4]) {
    const std::uint32_t x  = g ^ 0x88888888u;
    const std::uint32_t nl = x & 0x0f0f0f0fu;
    const std::uint32_t nh = (x >> 4) & 0x0f0f0f0fu;
    const __nv_bfloat162 bias =
        __halves2bfloat162(__ushort_as_bfloat16(0x4308), __ushort_as_bfloat16(0x4308));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const std::uint32_t sel = (static_cast<std::uint32_t>(4 + j) << 8) | static_cast<std::uint32_t>(j);
        const std::uint32_t t = (__byte_perm(nl, nh, sel) & 0x00ff00ffu) | 0x43004300u;
        union {
            std::uint32_t bits;
            __nv_bfloat162 pair;
        } in, outv;
        in.bits   = t;
        outv.pair = __hsub2(in.pair, bias);
        r[j]      = outv.bits;
    }
}

template <class Sched, int K, int ActiveCols>
__global__ __launch_bounds__(Sched::kThreads, Sched::kMinBlocks) void q4_serve_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, Q4SmallTMmaRuntimeRowsEpilogue epilogue) {
    static_assert(ActiveCols >= 2 && ActiveCols <= 24);
    static_assert(K % Sched::kGroupK == 0);
    constexpr int kR       = Sched::kRowsPerCta;
    constexpr int kHalves  = Sched::kRowHalves;
    constexpr int kCT      = (ActiveCols + 7) / 8;
    constexpr int kWarps   = Sched::kKWarps;
    constexpr int kThreads = Sched::kThreads;
    constexpr int kStages  = Sched::kStages;
    constexpr int kSteps   = K / Sched::kGroupK;
    using Stage            = Q4ServeStage<Sched, kCT>;
    static_assert(sizeof(Stage) >= static_cast<std::size_t>(kHalves) * kWarps * kCT * 32 * 4 * sizeof(float),
                  "partial-sum reduction buffer must fit in one stage");
    static_assert(kCT <= 2 || kStages == 1, "three 8-column N-tiles are admitted on one-stage schedules only");

    __shared__ Stage stages[kStages];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * kR;

    constexpr std::int64_t kCodeRowStride  = K / 2;
    constexpr std::int64_t kScaleRowStride = (K / 64) * 2;

    const int b_rin  = lane & 7;
    const int b_koff = ((lane >> 3) & 1) << 3;
    const int off0 = ((2 * warp) ^ gid) << 4;
    const int off1 = ((2 * warp + 1) ^ gid) << 4;
    const std::uint32_t gsel = static_cast<std::uint32_t>(lid) | (static_cast<std::uint32_t>(4 + lid) << 4) |
                               (static_cast<std::uint32_t>(lid) << 8) |
                               (static_cast<std::uint32_t>(4 + lid) << 12);

    const auto load_stage = [&](Stage& st, int k0) {
        for (int q = tid; q < kR * 16; q += kThreads) {
            const int row = q >> 4;
            const int c   = q & 15;
            cp_async<16, Cache::cg>(&st.codes[row][(c ^ (row & 7)) << 4],
                                    codes + (row0 + row) * kCodeRowStride + (k0 >> 1) + c * 16);
        }
        for (int q = tid; q < kR; q += kThreads) {
            cp_async<16>(&st.scales[q][0], scales + (row0 + q) * kScaleRowStride + (k0 >> 6) * 2);
        }
        for (int item = lane; item < ActiveCols * 8; item += 32) {
            const int col = item >> 3;
            const int k8  = item & 7;
            cp_async<16>(&st.xs[warp][col * 64 + q4_small_t_swizzle_64(col, k8 * 8)],
                         x + static_cast<std::int64_t>(col) * K + k0 + warp * 64 + k8 * 8);
        }
    };

    float acc[kHalves][kCT][4] = {};

    const auto compute = [&](const Stage& st) {
        unsigned af[kHalves][2][2][4];
#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh) {
#pragma unroll
            for (int tb = 0; tb < 2; ++tb) {
                const int row  = rh * 16 + tb * 8 + gid;
                const uint4 q0 = *reinterpret_cast<const uint4*>(&st.codes[row][off0]);
                const uint4 q1 = *reinterpret_cast<const uint4*>(&st.codes[row][off1]);
                q4_serve_decode_word(q4_serve_gather(q0.x, q0.z, q1.x, q1.z, gsel), af[rh][tb][0]);
                q4_serve_decode_word(q4_serve_gather(q0.y, q0.w, q1.y, q1.w, gsel), af[rh][tb][1]);
            }
        }

        float gacc[kHalves][kCT][4] = {};
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned bf0[kCT];
            unsigned bf1[kCT];
#pragma unroll
            for (int nt = 0; nt < kCT; ++nt) {
                const int br = nt * 8 + b_rin;
                ldmatrix_x2(bf0[nt], bf1[nt],
                            STARLIGHT_LDM_ADDR(&st.xs[warp][br * 64 + q4_small_t_swizzle_64(br, ks * 16 + b_koff)]));
            }
#pragma unroll
            for (int rh = 0; rh < kHalves; ++rh) {
#pragma unroll
                for (int nt = 0; nt < kCT; ++nt) {
                    mma_bf16(gacc[rh][nt][0], gacc[rh][nt][1], gacc[rh][nt][2], gacc[rh][nt][3],
                             af[rh][0][0][ks], af[rh][1][0][ks], af[rh][0][1][ks], af[rh][1][1][ks],
                             bf0[nt], bf1[nt]);
                }
            }
        }

#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh) {
            const float top_scale = __half2float(__ushort_as_half(st.scales[rh * 16 + gid][warp]));
            const float bot_scale = __half2float(__ushort_as_half(st.scales[rh * 16 + gid + 8][warp]));
#pragma unroll
            for (int nt = 0; nt < kCT; ++nt) {
                acc[rh][nt][0] = fmaf(gacc[rh][nt][0], top_scale, acc[rh][nt][0]);
                acc[rh][nt][1] = fmaf(gacc[rh][nt][1], top_scale, acc[rh][nt][1]);
                acc[rh][nt][2] = fmaf(gacc[rh][nt][2], bot_scale, acc[rh][nt][2]);
                acc[rh][nt][3] = fmaf(gacc[rh][nt][3], bot_scale, acc[rh][nt][3]);
            }
        }
    };

    if constexpr (kStages == 1) {
        load_stage(stages[0], 0);
        cp_commit();
        for (int s = 0; s < kSteps; ++s) {
            cp_wait<0>();
            __syncthreads();
            compute(stages[0]);
            if (s + 1 < kSteps) {
                __syncthreads();
                load_stage(stages[0], (s + 1) * Sched::kGroupK);
                cp_commit();
            }
        }
    } else {
        load_stage(stages[0], 0);
        cp_commit();
        for (int s = 0; s < kSteps; ++s) {
            cp_wait<0>();
            __syncthreads();
            if (s + 1 < kSteps) {
                load_stage(stages[(s + 1) & 1], (s + 1) * Sched::kGroupK);
                cp_commit();
            }
            compute(stages[s & 1]);
        }
    }

    __syncthreads();
    float* partial = reinterpret_cast<float*>(&stages[0]);
    if ((warp & 1) != 0) {
#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh) {
#pragma unroll
            for (int nt = 0; nt < kCT; ++nt) {
                store_vec(partial + (((rh * kWarps + warp) * kCT + nt) * 32 + lane) * 4,
                          make_float4(acc[rh][nt][0], acc[rh][nt][1], acc[rh][nt][2], acc[rh][nt][3]));
            }
        }
    }
    __syncthreads();
    if ((warp & 1) == 0) {
#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh) {
#pragma unroll
            for (int nt = 0; nt < kCT; ++nt) {
                const float4 partner =
                    load_vec<float4>(partial + ((((rh * kWarps + warp) + 1) * kCT + nt) * 32 + lane) * 4);
                acc[rh][nt][0] += partner.x;
                acc[rh][nt][1] += partner.y;
                acc[rh][nt][2] += partner.z;
                acc[rh][nt][3] += partner.w;
                if (warp != 0) {
                    store_vec(partial + (((rh * kWarps + warp) * kCT + nt) * 32 + lane) * 4,
                              make_float4(acc[rh][nt][0], acc[rh][nt][1], acc[rh][nt][2], acc[rh][nt][3]));
                }
            }
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int rh = 0; rh < kHalves; ++rh) {
#pragma unroll
            for (int nt = 0; nt < kCT; ++nt) {
                float4 sum = make_float4(acc[rh][nt][0], acc[rh][nt][1], acc[rh][nt][2], acc[rh][nt][3]);
#pragma unroll
                for (int split = 2; split < kWarps; split += 2) {
                    const float4 value =
                        load_vec<float4>(partial + (((rh * kWarps + split) * kCT + nt) * 32 + lane) * 4);
                    sum.x += value.x;
                    sum.y += value.y;
                    sum.z += value.z;
                    sum.w += value.w;
                }
                epilogue.template store<ActiveCols>(row0 + gid + rh * 16, nt * 8 + 2 * lid, sum);
            }
        }
    }
}

}
