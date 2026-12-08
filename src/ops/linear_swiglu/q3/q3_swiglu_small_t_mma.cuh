#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace starlight::ops::detail {

template <int MTiles, int Stages, int MinBlocks>
struct Q3SwiGluMmaSchedule {
    static_assert(MTiles == 1 || MTiles == 2 || MTiles == 4);
    static_assert(Stages == 1 || Stages == 2);
    static constexpr int kKWarps        = 8;
    static constexpr int kThreads       = kKWarps * 32;
    static constexpr int kMTiles        = MTiles;
    static constexpr int kStages        = Stages;
    static constexpr int kMinBlocks     = MinBlocks;
    static constexpr int kWeightRows    = 16 * MTiles;
    static constexpr int kOutputRows    = 8 * MTiles;
    static constexpr int kGroupK        = kKWarps * 64;
    static constexpr int kCodeRowBytes  = kGroupK / 64 * Q3RowSplitStorage::kCodeBytesPerGroup;
    static constexpr int kCodeRowStride = kCodeRowBytes + 16;
    static constexpr int kXColStride    = 72;
};

template <class Sched, int ColTiles = 1>
struct alignas(16) Q3SwiGluMmaStage {
    std::uint8_t codes[Sched::kWeightRows][Sched::kCodeRowStride];
    std::uint16_t scales[Sched::kWeightRows][8];
    __nv_bfloat16 xs[Sched::kKWarps][8 * ColTiles * Sched::kXColStride];
};

namespace q3_mma_embed {

union Bf16x2Bits {
    std::uint32_t bits;
    __nv_bfloat162 pair;
};

__device__ __forceinline__ std::uint32_t hfma2_bits(std::uint32_t a, std::uint32_t b, std::uint32_t c) {
    Bf16x2Bits x, y, z, r;
    x.bits = a;
    y.bits = b;
    z.bits = c;
    r.pair = __hfma2(x.pair, y.pair, z.pair);
    return r.bits;
}

constexpr std::uint32_t kFieldMask = 0x00070070u;
constexpr std::uint32_t kEmbedXor  = 0x43044340u;
constexpr std::uint32_t kMul       = 0x3f803d80u;
constexpr std::uint32_t kAdd       = 0xc304c140u;

template <int S>
__device__ __forceinline__ std::uint32_t decode_pair(std::uint32_t w) {
    static_assert(S >= 0 && S < 4);
    constexpr int kShift = 3 * S - 4;
    std::uint32_t t;
    if constexpr (kShift >= 0) {
        t = w >> kShift;
    } else {
        t = w << (-kShift);
    }
    return hfma2_bits((t & kFieldMask) ^ kEmbedXor, kMul, kAdd);
}

__device__ __forceinline__ void extract_packs(std::uint32_t w0, std::uint32_t w1, std::uint32_t sel0,
                                              std::uint32_t sel1, std::uint32_t& p0, std::uint32_t& p1) {
    p0 = __byte_perm(w0, w1, sel0);
    p1 = __byte_perm(w0, w1, sel1);
}

__device__ __forceinline__ void pack_selectors(int a, std::uint32_t& sel0, std::uint32_t& sel1) {
    sel0 = (a == 0) ? 0x3210u : 0x5432u;
    sel1 = (a == 0) ? 0x6543u : 0x7765u;
}

template <int S>
__device__ __forceinline__ void decode_step(std::uint32_t gp0, std::uint32_t up0, std::uint32_t gp1,
                                            std::uint32_t up1, std::uint32_t (&a)[4]) {
    a[0] = decode_pair<S>(gp0);
    a[1] = decode_pair<S>(up0);
    a[2] = decode_pair<S>(gp1);
    a[3] = decode_pair<S>(up1);
}

}

inline constexpr int kQ3SwiGluMmaSmemPerSm = 102400;
template <class Sched, int ActiveCols>
constexpr int q3_swiglu_mma_min_blocks() {
    if constexpr (ActiveCols <= 16) {
        return Sched::kMinBlocks;
    } else {
        constexpr std::size_t smem = sizeof(Q3SwiGluMmaStage<Sched, (ActiveCols + 7) / 8>) * Sched::kStages;
        constexpr int fit = static_cast<int>(kQ3SwiGluMmaSmemPerSm / (smem + 1024));
        return fit < 1 ? 1 : (fit < Sched::kMinBlocks ? fit : Sched::kMinBlocks);
    }
}

template <class Sched, int ActiveCols, class Epilogue>
__global__ __launch_bounds__(Sched::kThreads, (q3_swiglu_mma_min_blocks<Sched, ActiveCols>())) void q3_swiglu_small_t_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const int k, const int intermediate, Epilogue epilogue) {
    static_assert(ActiveCols >= 2 && ActiveCols <= 24);
    using namespace q3_mma_embed;
    constexpr int kMT      = Sched::kMTiles;
    constexpr int kCT      = (ActiveCols + 7) / 8;
    static_assert(kCT <= 2 || Sched::kStages == 1, "three 8-column N-tiles are admitted on one-stage schedules only");
    constexpr int kWarps   = Sched::kKWarps;
    constexpr int kThreads = Sched::kThreads;
    constexpr int kStages  = Sched::kStages;
    using Stage            = Q3SwiGluMmaStage<Sched, kCT>;
    static_assert(sizeof(Stage) >= static_cast<std::size_t>(kWarps) * kMT * kCT * 32 * 4 * sizeof(float),
                  "partial-sum reduction buffer must fit in one stage");

    __shared__ Stage stages[kStages];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int row0 = static_cast<int>(blockIdx.x) * Sched::kOutputRows;
    const int steps         = k / Sched::kGroupK;
    const int groups_per_row = k >> 6;
    const std::int64_t code_row_stride = static_cast<std::int64_t>(groups_per_row) * 24;

    const auto weight_row_of = [&](int lr) {
        const int mt  = lr >> 4;
        const int r16 = lr & 15;
        return row0 + 8 * mt + (r16 & 7) + (r16 >= 8 ? intermediate : 0);
    };

    const auto load_stage = [&](Stage& st, int k0) {
        for (int q = tid; q < Sched::kWeightRows * 12; q += kThreads) {
            const int lr = q / 12;
            const int c  = q - lr * 12;
            cp_async<16, Cache::cg>(&st.codes[lr][c * 16],
                                    codes + static_cast<std::int64_t>(weight_row_of(lr)) * code_row_stride +
                                        (k0 >> 6) * 24 + c * 16);
        }
        if (tid < Sched::kWeightRows) {
            cp_async<16>(&st.scales[tid][0],
                         scales + (static_cast<std::int64_t>(weight_row_of(tid)) * groups_per_row + (k0 >> 6)) * 2);
        }
        for (int item = lane; item < ActiveCols * 8; item += 32) {
            const int col = item >> 3;
            const int c   = item & 7;
            cp_async<16>(&st.xs[warp][col * Sched::kXColStride + c * 8],
                         x + static_cast<std::int64_t>(col) * k + k0 + warp * 64 + c * 8);
        }
    };

    float acc[kMT][kCT][4] = {};

    std::uint32_t sel0, sel1;
    pack_selectors((6 * lid) & 3, sel0, sel1);
    const int word_ofs = 6 * warp + ((6 * lid) >> 2);

    const auto compute = [&](const Stage& st) {
        std::uint32_t b0[kCT][4];
        std::uint32_t b1[kCT][4];
#pragma unroll
        for (int ct = 0; ct < kCT; ++ct) {
            const uint4* xp = reinterpret_cast<const uint4*>(
                &st.xs[warp][(ct * 8 + gid) * Sched::kXColStride + 16 * lid]);
            const uint4 xa = xp[0];
            const uint4 xb = xp[1];
            b0[ct][0] = __byte_perm(xa.x, xa.z, 0x5410);
            b0[ct][1] = __byte_perm(xa.x, xa.z, 0x7632);
            b0[ct][2] = __byte_perm(xa.y, xa.w, 0x5410);
            b0[ct][3] = __byte_perm(xa.y, xa.w, 0x7632);
            b1[ct][0] = __byte_perm(xb.x, xb.z, 0x5410);
            b1[ct][1] = __byte_perm(xb.x, xb.z, 0x7632);
            b1[ct][2] = __byte_perm(xb.y, xb.w, 0x5410);
            b1[ct][3] = __byte_perm(xb.y, xb.w, 0x7632);
        }
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            const std::uint32_t* gate_words =
                reinterpret_cast<const std::uint32_t*>(&st.codes[16 * mt + gid][0]) + word_ofs;
            const std::uint32_t* up_words =
                reinterpret_cast<const std::uint32_t*>(&st.codes[16 * mt + 8 + gid][0]) + word_ofs;
            std::uint32_t gp0, gp1, up0, up1;
            extract_packs(gate_words[0], gate_words[1], sel0, sel1, gp0, gp1);
            extract_packs(up_words[0], up_words[1], sel0, sel1, up0, up1);

            std::uint32_t a0[4], a1[4], a2[4], a3[4];
            decode_step<0>(gp0, up0, gp1, up1, a0);
            decode_step<1>(gp0, up0, gp1, up1, a1);
            decode_step<2>(gp0, up0, gp1, up1, a2);
            decode_step<3>(gp0, up0, gp1, up1, a3);

            const float gate_scale = __half2float(__ushort_as_half(st.scales[16 * mt + gid][warp]));
            const float up_scale   = __half2float(__ushort_as_half(st.scales[16 * mt + 8 + gid][warp]));
#pragma unroll
            for (int ct = 0; ct < kCT; ++ct) {
                float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
                mma_bf16(g0, g1, g2, g3, a0[0], a0[1], a0[2], a0[3], b0[ct][0], b1[ct][0]);
                mma_bf16(g0, g1, g2, g3, a1[0], a1[1], a1[2], a1[3], b0[ct][1], b1[ct][1]);
                mma_bf16(g0, g1, g2, g3, a2[0], a2[1], a2[2], a2[3], b0[ct][2], b1[ct][2]);
                mma_bf16(g0, g1, g2, g3, a3[0], a3[1], a3[2], a3[3], b0[ct][3], b1[ct][3]);
                acc[mt][ct][0] = fmaf(g0, gate_scale, acc[mt][ct][0]);
                acc[mt][ct][1] = fmaf(g1, gate_scale, acc[mt][ct][1]);
                acc[mt][ct][2] = fmaf(g2, up_scale, acc[mt][ct][2]);
                acc[mt][ct][3] = fmaf(g3, up_scale, acc[mt][ct][3]);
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
                epilogue.template store<ActiveCols>(row0 + 8 * mt + gid, ct * 8 + 2 * lid, sum);
            }
        }
    }
}

}
