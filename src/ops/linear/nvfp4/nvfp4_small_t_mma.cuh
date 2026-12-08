#pragma once

#include "ops/common/mma.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/nvfp4/nvfp4_output.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace starlight::ops::detail {

template <int RowsPerCta, int Stages, int MinBlocks>
struct Nvfp4SmallTMmaSchedule {
    static_assert(RowsPerCta == 16 || RowsPerCta == 32);
    static_assert(Stages == 1 || Stages == 2);
    static constexpr int kKWarps          = 8;
    static constexpr int kThreads         = kKWarps * 32;
    static constexpr int kRowsPerCta      = RowsPerCta;
    static constexpr int kMTiles          = RowsPerCta / 16;
    static constexpr int kStages          = Stages;
    static constexpr int kMinBlocks       = MinBlocks;
    static constexpr int kGroupK          = kKWarps * 64;
    static constexpr int kCodeRowBytes    = kGroupK / 2;
    static constexpr int kScaleTileBytes  = 4 * RowsPerCta;
    static constexpr int kXColStride      = 72;
};

template <class Sched, int ColTiles = 1>
struct alignas(16) Nvfp4SmallTMmaStage {
    std::uint8_t codes[Sched::kRowsPerCta][Sched::kCodeRowBytes];
    std::uint8_t scales[Sched::kKWarps][Sched::kScaleTileBytes];
    __nv_bfloat16 xs[Sched::kKWarps][8 * ColTiles * Sched::kXColStride];
};

namespace nvfp4_mma_detail {

union Bf16x2Bits {
    std::uint32_t bits;
    __nv_bfloat162 pair;
};

__device__ __forceinline__ std::uint32_t hmul2_bits(std::uint32_t a, std::uint32_t b) {
    Bf16x2Bits x, y, z;
    x.bits = a;
    y.bits = b;
    z.pair = __hmul2(x.pair, y.pair);
    return z.bits;
}

__device__ __forceinline__ std::uint32_t scale_pair(std::uint32_t byte) {
    const std::uint32_t embedded = ((byte & 0x7fu) * 0x00100010u) |
                                   ((byte & 0x80u) * 0x01000100u);
    return hmul2_bits(embedded, 0x7b807b80u);
}

}

__device__ __forceinline__ void nvfp4_mma_decode_row(const uint2 c, const std::uint32_t sp,
                                                     std::uint32_t (&r)[8]) {
    constexpr std::uint32_t kMagMask  = 0x01c001c0u;
    constexpr std::uint32_t kSignMask = 0x80008000u;
    constexpr std::uint32_t kPow2p126 = 0x7e807e80u;
#pragma unroll
    for (int w = 0; w < 2; ++w) {
        const std::uint32_t x = (w == 0) ? c.x : c.y;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const std::uint32_t mag = (i < 2) ? (x << (6 - 4 * i)) : (x >> (4 * i - 6));
            const std::uint32_t sgn = x << (12 - 4 * i);
            const std::uint32_t bits = (mag & kMagMask) | (sgn & kSignMask);
            r[4 * w + i] = nvfp4_mma_detail::hmul2_bits(
                nvfp4_mma_detail::hmul2_bits(bits, kPow2p126), sp);
        }
    }
}

inline constexpr int kNvfp4MmaSmemPerSm = 102400;
template <class Sched, int ActiveCols>
constexpr int nvfp4_mma_min_blocks() {
    if constexpr (ActiveCols <= 16) {
        return Sched::kMinBlocks;
    } else {
        constexpr std::size_t smem = sizeof(Nvfp4SmallTMmaStage<Sched, (ActiveCols + 7) / 8>) * Sched::kStages;
        constexpr int fit = static_cast<int>(kNvfp4MmaSmemPerSm / (smem + 1024));
        return fit < 1 ? 1 : (fit < Sched::kMinBlocks ? fit : Sched::kMinBlocks);
    }
}

template <class Sched, int ActiveCols, class Output>
__global__ __launch_bounds__(Sched::kThreads, (nvfp4_mma_min_blocks<Sched, ActiveCols>())) void nvfp4_small_t_mma_kernel(
    const __nv_bfloat16* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, const float inverse_weight_divisor, Output output,
    const int k) {
    static_assert(ActiveCols >= 2 && ActiveCols <= 24);
    constexpr int kR       = Sched::kRowsPerCta;
    constexpr int kMT      = Sched::kMTiles;
    constexpr int kCT      = (ActiveCols + 7) / 8;
    static_assert(kCT <= 2 || Sched::kStages == 1, "three 8-column N-tiles are admitted on one-stage schedules only");
    constexpr int kWarps   = Sched::kKWarps;
    constexpr int kThreads = Sched::kThreads;
    constexpr int kStages  = Sched::kStages;
    constexpr int kCtasPerM128 = 128 / kR;
    using Stage            = Nvfp4SmallTMmaStage<Sched, kCT>;
    static_assert(sizeof(Stage) >= static_cast<std::size_t>(kWarps) * kMT * kCT * 32 * 4 * sizeof(float),
                  "partial-sum reduction buffer must fit in one stage");

    __shared__ Stage stages[kStages];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int m_tile      = static_cast<int>(blockIdx.x) / kCtasPerM128;
    const int rmod_base   = (static_cast<int>(blockIdx.x) - m_tile * kCtasPerM128) * (kR / 4);
    const int steps       = k / Sched::kGroupK;
    const int k_tiles     = k >> 6;

    const std::int64_t code_row_stride = k >> 1;
    const auto parent_row_of = [&](int lr) { return m_tile * 128 + rmod_base + (lr >> 2) + 32 * (lr & 3); };

    const auto load_stage = [&](Stage& st, int k0) {
        for (int q = tid; q < kR * 16; q += kThreads) {
            const int lr = q >> 4;
            const int c  = q & 15;
            cp_async<16, Cache::cg>(&st.codes[lr][(c ^ (2 * (lr & 3))) << 4],
                                    codes + static_cast<std::int64_t>(parent_row_of(lr)) * code_row_stride +
                                        (k0 >> 1) + c * 16);
        }
        for (int q = tid; q < kWarps * (kR / 4); q += kThreads) {
            const int t = q / (kR / 4);
            const int j = q - t * (kR / 4);
            cp_async<16>(&st.scales[t][j * 16],
                         scales + (static_cast<std::int64_t>(m_tile) * k_tiles + (k0 >> 6) + t) * 512 +
                             static_cast<std::int64_t>(rmod_base + j) * 16);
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
        std::uint32_t b0[kCT][4];
        std::uint32_t b1[kCT][4];
#pragma unroll
        for (int ct = 0; ct < kCT; ++ct) {
            const uint4* xp = reinterpret_cast<const uint4*>(
                &st.xs[warp][(ct * 8 + gid) * Sched::kXColStride + 16 * lid]);
            const uint4 xa = xp[0];
            const uint4 xb = xp[1];
            b0[ct][0] = __byte_perm(xa.x, xa.z, 0x5410);
            b0[ct][1] = __byte_perm(xa.y, xa.w, 0x5410);
            b0[ct][2] = __byte_perm(xb.x, xb.z, 0x5410);
            b0[ct][3] = __byte_perm(xb.y, xb.w, 0x5410);
            b1[ct][0] = __byte_perm(xa.x, xa.z, 0x7632);
            b1[ct][1] = __byte_perm(xa.y, xa.w, 0x7632);
            b1[ct][2] = __byte_perm(xb.x, xb.z, 0x7632);
            b1[ct][3] = __byte_perm(xb.y, xb.w, 0x7632);
        }
        const int chunk = 2 * warp + (lid >> 1);
        const int half8 = (lid & 1) << 3;
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            const int row_a = mt * 16 + gid;
            const int row_b = row_a + 8;
            const uint2 ca = *reinterpret_cast<const uint2*>(
                &st.codes[row_a][((chunk ^ (2 * (row_a & 3))) << 4) + half8]);
            const uint2 cb = *reinterpret_cast<const uint2*>(
                &st.codes[row_b][((chunk ^ (2 * (row_b & 3))) << 4) + half8]);
            const std::uint32_t sa = nvfp4_mma_detail::scale_pair(st.scales[warp][4 * row_a + lid]);
            const std::uint32_t sb = nvfp4_mma_detail::scale_pair(st.scales[warp][4 * row_b + lid]);
            std::uint32_t ra[8];
            std::uint32_t rb[8];
            nvfp4_mma_decode_row(ca, sa, ra);
            nvfp4_mma_decode_row(cb, sb, rb);
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
#pragma unroll
                for (int ct = 0; ct < kCT; ++ct) {
                    mma_bf16(acc[mt][ct][0], acc[mt][ct][1], acc[mt][ct][2], acc[mt][ct][3], ra[2 * ks],
                             rb[2 * ks], ra[2 * ks + 1], rb[2 * ks + 1], b0[ct][ks], b1[ct][ks]);
                }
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
                const int row_a = parent_row_of(mt * 16 + gid);
                const int row_b = parent_row_of(mt * 16 + gid + 8);
                const int col0  = ct * 8 + 2 * lid;
                if (col0 < ActiveCols) {
                    output.store(row_a, col0, sum.x * inverse_weight_divisor);
                    output.store(row_b, col0, sum.z * inverse_weight_divisor);
                }
                if (col0 + 1 < ActiveCols) {
                    output.store(row_a, col0 + 1, sum.y * inverse_weight_divisor);
                    output.store(row_b, col0 + 1, sum.w * inverse_weight_divisor);
                }
            }
        }
    }
}

}
