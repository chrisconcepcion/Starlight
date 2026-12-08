#pragma once

#include "ops/linear_swiglu/q3/q3_linear_swiglu_kernels.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace starlight::ops::detail {

__device__ constexpr std::uint8_t kQ3SwigluF8CodeE4M3[8] = {
    0x00, 0x38, 0x40, 0x44, 0xC8, 0xC4, 0xC0, 0xB8,
};

__global__ void q3_swiglu_stage_x_kernel(const __nv_bfloat16* __restrict__ x, std::int32_t k,
                                         std::int32_t t, std::uint8_t* __restrict__ e0,
                                         std::uint8_t* __restrict__ e1,
                                         std::uint8_t* __restrict__ xb,
                                         std::int32_t two_planes);
template <int WARPS, int PLANES = 2>
__global__ void __launch_bounds__(WARPS * 32) q3_linear_swiglu_f8mma_kernel(
    const std::uint8_t* __restrict__ e0, const std::uint8_t* __restrict__ e1,
    const std::uint8_t* __restrict__ xb, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, __nv_bfloat16* __restrict__ out,
    std::int32_t out_ld, std::int32_t rows, std::int32_t k, std::int32_t cols,
    std::int32_t padded_groups, float* dbg = nullptr) {
    constexpr int BM = 64;
    constexpr int BN = 128;
    constexpr int BK = 64;
    constexpr int PM = BM / 2;
    constexpr int CB = 24;
    constexpr int S  = 2;
    constexpr int WN = 16;
    constexpr int NT = WN / 8;
    constexpr int MT = BM / 16;
    constexpr int THREADS = 256;
    constexpr int kIOut = 17408;

    __shared__ __align__(16) std::uint8_t Cr[S][BM * CB];
    __shared__ __align__(16) std::uint16_t Sr[S][BM];
    __shared__ __align__(16) std::uint8_t e0s[S][BN * BK];
    __shared__ __align__(16) std::uint8_t e1s[S][BN * BK];
    __shared__ __align__(16) std::uint8_t xbs[S][BN * 2];
    __shared__ __align__(16) std::uint8_t As[S][BM * BK];
    __shared__ std::uint8_t lut[8];

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;
    const int wn   = warp;
    const int m0   = static_cast<int>(blockIdx.x) * PM;
    const int t0   = static_cast<int>(blockIdx.y) * BN;
    if (tid < 8) { lut[tid] = kQ3SwigluF8CodeE4M3[tid]; }

    auto global_row = [&](int row) {
        return m0 + (row & (PM - 1)) + (row / PM) * (rows / 2);
    };

    const int nblk = static_cast<int>(k) >> 5;

    auto stage_load = [&](int stage, int group_index) {
        for (int c = tid; c < BM * (CB / 8); c += THREADS) {
            const int row   = c / (CB / 8);
            const int chunk = c - row * (CB / 8);
            const std::int64_t grow = global_row(row);
            const std::int64_t gi = grow * padded_groups + group_index;
            *reinterpret_cast<std::uint64_t*>(&Cr[stage][row * CB + chunk * 8]) =
                *reinterpret_cast<const std::uint64_t*>(&codes[gi * CB + chunk * 8]);
        }
        for (int row = tid; row < BM; row += THREADS) {
            const std::int64_t grow = global_row(row);
            const std::int64_t bo = (grow * padded_groups + group_index) * 2;
            Sr[stage][row] = static_cast<std::uint16_t>(scales[bo]) |
                             static_cast<std::uint16_t>(scales[bo + 1] << 8);
        }
        for (int c = tid; c < BN * (BK / 16); c += THREADS) {
            const int col   = c / (BK / 16);
            const int chunk = c - col * (BK / 16);
            const std::int64_t src = static_cast<std::int64_t>(t0 + col) * k + group_index * BK + chunk * 16;
            cp_async<16>(&e0s[stage][col * BK + chunk * 16], &e0[src]);
            if (PLANES == 2) { cp_async<16>(&e1s[stage][col * BK + chunk * 16], &e1[src]); }
        }
        for (int c = tid; c < BN; c += THREADS) {
            const std::int64_t colg = static_cast<std::int64_t>(t0 + c);
            xbs[stage][c * 2 + 0] = xb[colg * nblk + group_index * 2 + 0];
            xbs[stage][c * 2 + 1] = xb[colg * nblk + group_index * 2 + 1];
        }
        starlight::ops::cp_commit();
    };

    float acc[MT][NT][4] = {};

    const int kGroups = static_cast<int>(padded_groups);
    for (int s = 0; s < S; ++s) {
        if (s < kGroups) { stage_load(s, s); } else { starlight::ops::cp_commit(); }
    }

    for (int group_index = 0; group_index < kGroups; ++group_index) {
        const int stage = group_index % S;
        starlight::ops::cp_wait<S - 1>();
        __syncthreads();

        for (int p = tid; p < BM * (CB / 3); p += THREADS) {
            const int row  = p / (CB / 3);
            const int pack = p - row * (CB / 3);
            const std::uint8_t* rc = &Cr[stage][row * CB + pack * 3];
            const std::uint32_t v = std::uint32_t(rc[0]) |
                                    (std::uint32_t(rc[1]) << 8) |
                                    (std::uint32_t(rc[2]) << 16);
            std::uint8_t* dst = &As[stage][row * BK + pack * 8];
#pragma unroll
            for (int i = 0; i < 8; ++i) { dst[i] = lut[(v >> (i * 3)) & 7u]; }
        }
        __syncthreads();

        float xex[2][NT][2];
#pragma unroll
        for (int ks32 = 0; ks32 < 2; ++ks32) {
#pragma unroll
            for (int ni = 0; ni < NT; ++ni) {
                const int cbase = (wn * WN + ni * 8 + 2 * lid) * 2 + ks32;
                xex[ks32][ni][0] = std::ldexp(1.0f, static_cast<int>(xbs[stage][cbase]) - 127);
                xex[ks32][ni][1] = std::ldexp(1.0f, static_cast<int>(xbs[stage][cbase + 2]) - 127);
            }
        }

#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            const int rbase = mi * 16;
            const float w0f = __half2float(
                *reinterpret_cast<const __half*>(&Sr[stage][rbase + gid]));
            const float w1f = __half2float(
                *reinterpret_cast<const __half*>(&Sr[stage][rbase + gid + 8]));
#pragma unroll
            for (int ks32 = 0; ks32 < 2; ++ks32) {
                const std::uint32_t a0 = *reinterpret_cast<const std::uint32_t*>(
                    &As[stage][(rbase + gid) * BK + ks32 * 32 + (lane & 3) * 4]);
                const std::uint32_t a1 = *reinterpret_cast<const std::uint32_t*>(
                    &As[stage][(rbase + gid + 8) * BK + ks32 * 32 + (lane & 3) * 4]);
                const std::uint32_t a2 = *reinterpret_cast<const std::uint32_t*>(
                    &As[stage][(rbase + gid) * BK + ks32 * 32 + 16 + (lane & 3) * 4]);
                const std::uint32_t a3 = *reinterpret_cast<const std::uint32_t*>(
                    &As[stage][(rbase + gid + 8) * BK + ks32 * 32 + 16 + (lane & 3) * 4]);
#pragma unroll
                for (int ni = 0; ni < NT; ++ni) {
                    const int col_l = wn * WN + ni * 8 + (lane >> 2);
                    const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(
                        &e0s[stage][col_l * BK + ks32 * 32 + (lane & 3) * 4]);
                    const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(
                        &e0s[stage][col_l * BK + ks32 * 32 + 16 + (lane & 3) * 4]);
                    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
                    mma_fp8_e4m3(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                    const float xexp0 = xex[ks32][ni][0];
                    const float xexp1 = xex[ks32][ni][1];
                    if (PLANES == 2) {
                        const std::uint32_t bb0 = *reinterpret_cast<const std::uint32_t*>(
                            &e1s[stage][col_l * BK + ks32 * 32 + (lane & 3) * 4]);
                        const std::uint32_t bb1 = *reinterpret_cast<const std::uint32_t*>(
                            &e1s[stage][col_l * BK + ks32 * 32 + 16 + (lane & 3) * 4]);
                        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
                        mma_fp8_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, bb0, bb1);
                        acc[mi][ni][0] += (w0f * xexp0) * __fmaf_rn(d0, 0.0625f, c0);
                        acc[mi][ni][1] += (w0f * xexp1) * __fmaf_rn(d1, 0.0625f, c1);
                        acc[mi][ni][2] += (w1f * xexp0) * __fmaf_rn(d2, 0.0625f, c2);
                        acc[mi][ni][3] += (w1f * xexp1) * __fmaf_rn(d3, 0.0625f, c3);
                    } else {
                        acc[mi][ni][0] += (w0f * xexp0) * c0;
                        acc[mi][ni][1] += (w0f * xexp1) * c1;
                        acc[mi][ni][2] += (w1f * xexp0) * c2;
                        acc[mi][ni][3] += (w1f * xexp1) * c3;
                    }
                }
            }
        }

        if (dbg != nullptr && group_index == 0 && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < 8) {
            dbg[8 + threadIdx.x * 4 + 0] = acc[0][0][0];
            dbg[8 + threadIdx.x * 4 + 1] = acc[0][1][0];
            dbg[8 + threadIdx.x * 4 + 2] = acc[0][0][1];
            dbg[8 + threadIdx.x * 4 + 3] = acc[0][1][1];
            dbg[16 + 0] = __half2float(*reinterpret_cast<const __half*>(&Sr[stage][0]));
            dbg[16 + 1] = __half2float(*reinterpret_cast<const __half*>(&Sr[stage][8]));
            dbg[16 + 2] = static_cast<float>(xbs[stage][0]);
            dbg[16 + 3] = static_cast<float>(xbs[stage][1]);
        }
        __syncthreads();
        const int next = group_index + S;
        if (next < kGroups) {
            stage_load(stage, next);
        } else {
            starlight::ops::cp_commit();
        }
    }
    if (dbg != nullptr && blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x < 8) {
        dbg[threadIdx.x * 4 + 0] = acc[0][0][0];
        dbg[threadIdx.x * 4 + 1] = acc[0][1][0];
        dbg[threadIdx.x * 4 + 2] = acc[0][0][1];
        dbg[threadIdx.x * 4 + 3] = acc[0][1][1];
    }

#pragma unroll
    for (int mi = 0; mi < MT / 2; ++mi) {
        const int r0 = m0 + mi * 16 + gid;
        const int r1 = r0 + 8;
#pragma unroll
        for (int ni = 0; ni < NT; ++ni) {
            const int cc0 = t0 + wn * WN + ni * 8 + 2 * lid;
            const int cc1 = cc0 + 1;
            auto store = [&](int col, int row, float gv, float uv) {
                out[static_cast<std::int64_t>(col) * (rows / 2) + row] =
                    __float2bfloat16_rn(gv / (1.0f + expf(-gv)) * uv);
            };
            store(cc0, r0, acc[mi][ni][0], acc[mi + MT / 2][ni][0]);
            store(cc1, r0, acc[mi][ni][1], acc[mi + MT / 2][ni][1]);
            store(cc0, r1, acc[mi][ni][2], acc[mi + MT / 2][ni][2]);
            store(cc1, r1, acc[mi][ni][3], acc[mi + MT / 2][ni][3]);
        }
    }
}

}
