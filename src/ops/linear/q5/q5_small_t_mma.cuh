#pragma once

#include "ops/common/mma.cuh"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace starlight::ops::detail {

struct Q5SmallTMmaEpilogue {
    __nv_bfloat16* out;
    std::int64_t out_rows;
    template <int ActiveCols>
    __device__ __forceinline__ void store(int row, int col0, float4 sum) const {
        if (col0 < ActiveCols) {
            out[static_cast<std::int64_t>(col0) * out_rows + row]     = __float2bfloat16_rn(sum.x);
            out[static_cast<std::int64_t>(col0) * out_rows + row + 8] = __float2bfloat16_rn(sum.z);
        }
        if (col0 + 1 < ActiveCols) {
            out[static_cast<std::int64_t>(col0 + 1) * out_rows + row]     = __float2bfloat16_rn(sum.y);
            out[static_cast<std::int64_t>(col0 + 1) * out_rows + row + 8] = __float2bfloat16_rn(sum.w);
        }
    }
};

template <int RowsPerCta, int Stages, int MinBlocks>
struct Q5SmallTSchedule {
    static_assert(RowsPerCta == 16 || RowsPerCta == 32);
    static_assert(Stages == 1 || Stages == 2);
    static constexpr int kKWarps     = 8;
    static constexpr int kThreads    = kKWarps * 32;
    static constexpr int kRowsPerCta = RowsPerCta;
    static constexpr int kMTiles     = RowsPerCta / 16;
    static constexpr int kStages     = Stages;
    static constexpr int kMinBlocks  = MinBlocks;
    static constexpr int kGroupK     = kKWarps * 64;
    static constexpr int kCodeRowBytes  = kGroupK / 2;
    static constexpr int kHighPayload   = kGroupK / 8;
    static constexpr int kHighRowStride = kHighPayload + 16;
    static constexpr int kScaleRowBytes = (kGroupK / 64) * 2;
    static constexpr int kXColStride    = 72;
};

template <class Sched, int ColTiles = 1>
struct alignas(16) Q5SmallTStage {
    std::uint8_t codes[Sched::kRowsPerCta][Sched::kCodeRowBytes];
    std::uint8_t high[Sched::kRowsPerCta][Sched::kHighRowStride];
    std::uint16_t scales[Sched::kRowsPerCta][Sched::kKWarps];
    __nv_bfloat16 xs[Sched::kKWarps][8 * ColTiles * Sched::kXColStride];
};

__device__ __forceinline__ void q5_small_t_decode_row(const uint2 c, const std::uint32_t hmask,
                                                      unsigned (&r)[8]) {
    const std::uint32_t inv = ~hmask;
    const __nv_bfloat162 bias = __halves2bfloat162(__ushort_as_bfloat16(0x4310),
                                                   __ushort_as_bfloat16(0x4310));
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const std::uint32_t word = (w == 0) ? c.x : c.y;
        const std::uint32_t m8   = (inv >> (8 * w)) & 0xffu;
        const std::uint32_t nl   = word & 0x0f0f0f0fu;
        const std::uint32_t nh   = (word >> 4) & 0x0f0f0f0fu;
        const std::uint32_t se = ((m8 & 0x55u) * 0x00410410u) & 0x10101010u;
        const std::uint32_t so = ((m8 & 0xaau) * 0x00208208u) & 0x10101010u;
        const std::uint32_t ul = nl | se;
        const std::uint32_t uh = nh | so;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const std::uint32_t sel = ((4 + j) << 12) | ((4 + j) << 8) | (j << 4) | j;
            const std::uint32_t t   = __byte_perm(ul, uh, sel);
            const std::uint32_t pre = (t & 0x00ff00ffu) | 0x43004300u;
            union {
                std::uint32_t bits;
                __nv_bfloat162 pair;
            } in, outv;
            in.bits   = pre;
            outv.pair = __hsub2(in.pair, bias);
            r[4 * w + j] = outv.bits;
        }
    }
}

template <class Sched, int ActiveCols>
__global__ __launch_bounds__(Sched::kThreads, Sched::kMinBlocks) void q5_small_t_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    Q5SmallTMmaEpilogue epilogue, const int k) {
    static_assert(ActiveCols >= 2 && ActiveCols <= 16);
    constexpr int kR       = Sched::kRowsPerCta;
    constexpr int kMT      = Sched::kMTiles;
    constexpr int kCT      = (ActiveCols + 7) / 8;
    constexpr int kWarps   = Sched::kKWarps;
    constexpr int kThreads = Sched::kThreads;
    constexpr int kStages  = Sched::kStages;
    using Stage            = Q5SmallTStage<Sched, kCT>;
    static_assert(sizeof(Stage) >= static_cast<std::size_t>(kWarps) * kMT * kCT * 32 * 4 * sizeof(float),
                  "partial-sum reduction buffer must fit in one stage");

    __shared__ Stage stages[kStages];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * kR;
    const int steps = k / Sched::kGroupK;

    const std::int64_t code_row_stride  = k >> 1;
    const std::int64_t high_row_stride  = k >> 3;
    const std::int64_t scale_row_stride = k >> 6;

    const auto load_stage = [&](Stage& st, int k0) {
        for (int q = tid; q < kR * 16; q += kThreads) {
            const int row = q >> 4;
            const int c   = q & 15;
            cp_async<16, Cache::cg>(&st.codes[row][(c ^ (2 * (row & 3))) << 4],
                                    codes + (row0 + row) * code_row_stride + (k0 >> 1) + c * 16);
        }
        for (int q = tid; q < kR * 4; q += kThreads) {
            const int row = q >> 2;
            const int c   = q & 3;
            cp_async<16, Cache::cg>(&st.high[row][c * 16],
                                    high + (row0 + row) * high_row_stride + (k0 >> 3) + c * 16);
        }
        for (int q = tid; q < kR; q += kThreads) {
            cp_async<16>(&st.scales[q][0],
                         scales + ((row0 + q) * scale_row_stride + (k0 >> 6)) * 2);
        }
        for (int item = lane; item < ActiveCols * 8; item += 32) {
            const int col = item >> 3;
            const int c   = item & 7;
            cp_async<16>(&st.xs[warp][col * Sched::kXColStride + c * 8],
                         x + static_cast<std::int64_t>(col) * k + k0 + warp * 64 + c * 8);
        }
    };

    float acc[kMT][kCT][4] = {};

    const auto compute = [&](const Stage& st) {
        unsigned b0[kCT][4];
        unsigned b1[kCT][4];
#pragma unroll
        for (int ct = 0; ct < kCT; ++ct) {
            const uint4* xp = reinterpret_cast<const uint4*>(
                &st.xs[warp][(ct * 8 + gid) * Sched::kXColStride + 16 * lid]);
            const uint4 xb0 = xp[0];
            const uint4 xb1 = xp[1];
            b0[ct][0] = xb0.x;
            b0[ct][1] = xb0.z;
            b0[ct][2] = xb1.x;
            b0[ct][3] = xb1.z;
            b1[ct][0] = xb0.y;
            b1[ct][1] = xb0.w;
            b1[ct][2] = xb1.y;
            b1[ct][3] = xb1.w;
        }
        const int chunk      = 2 * warp + (lid >> 1);
        const int half8      = (lid & 1) << 3;
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            const int row_a = mt * 16 + gid;
            const int row_b = row_a + 8;
            const uint2 ca =
                *reinterpret_cast<const uint2*>(&st.codes[row_a][((chunk ^ (2 * (row_a & 3))) << 4) + half8]);
            const uint2 cb =
                *reinterpret_cast<const uint2*>(&st.codes[row_b][((chunk ^ (2 * (row_b & 3))) << 4) + half8]);
            const std::uint32_t ha =
                *reinterpret_cast<const std::uint16_t*>(&st.high[row_a][warp * 8 + 2 * lid]);
            const std::uint32_t hb =
                *reinterpret_cast<const std::uint16_t*>(&st.high[row_b][warp * 8 + 2 * lid]);
            const float sa = __half2float(__ushort_as_half(st.scales[row_a][warp]));
            const float sb = __half2float(__ushort_as_half(st.scales[row_b][warp]));
            unsigned ra[8];
            unsigned rb[8];
            q5_small_t_decode_row(ca, ha, ra);
            q5_small_t_decode_row(cb, hb, rb);
#pragma unroll
            for (int ct = 0; ct < kCT; ++ct) {
                float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    mma_bf16(g0, g1, g2, g3, ra[2 * ks], rb[2 * ks], ra[2 * ks + 1], rb[2 * ks + 1],
                             b0[ct][ks], b1[ct][ks]);
                }
                acc[mt][ct][0] = fmaf(g0, sa, acc[mt][ct][0]);
                acc[mt][ct][1] = fmaf(g1, sa, acc[mt][ct][1]);
                acc[mt][ct][2] = fmaf(g2, sb, acc[mt][ct][2]);
                acc[mt][ct][3] = fmaf(g3, sb, acc[mt][ct][3]);
            }
        }
    };

    if constexpr (kStages == 1) {
        load_stage(stages[0], 0);
        cp_commit();
        for (int s = 0; s < steps; ++s) {
            cp_wait<0>();
            __syncthreads();
            compute(stages[0]);
            if (s + 1 < steps) {
                __syncthreads();
                load_stage(stages[0], (s + 1) * Sched::kGroupK);
                cp_commit();
            }
        }
    } else {
        load_stage(stages[0], 0);
        cp_commit();
        for (int s = 0; s < steps; ++s) {
            cp_wait<0>();
            __syncthreads();
            if (s + 1 < steps) {
                load_stage(stages[(s + 1) & 1], (s + 1) * Sched::kGroupK);
                cp_commit();
            }
            compute(stages[s & 1]);
        }
    }

    __syncthreads();
    float* partial = reinterpret_cast<float*>(&stages[0]);
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
        for (int ct = 0; ct < kCT; ++ct) {
            store_vec(partial + (((((warp * kMT + mt) * kCT) + ct) * 32) + lane) * 4,
                      make_float4(acc[mt][ct][0], acc[mt][ct][1], acc[mt][ct][2], acc[mt][ct][3]));
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
            for (int ct = 0; ct < kCT; ++ct) {
                float4 sum = load_vec<float4>(partial + ((((mt * kCT) + ct) * 32) + lane) * 4);
#pragma unroll
                for (int w = 1; w < kWarps; ++w) {
                    const float4 v =
                        load_vec<float4>(partial + (((((w * kMT + mt) * kCT) + ct) * 32) + lane) * 4);
                    sum.x += v.x;
                    sum.y += v.y;
                    sum.z += v.z;
                    sum.w += v.w;
                }
                epilogue.template store<ActiveCols>(row0 + mt * 16 + gid, ct * 8 + 2 * lid, sum);
            }
        }
    }
}

}
