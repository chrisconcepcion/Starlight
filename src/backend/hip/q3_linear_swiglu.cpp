#include "ops/linear_swiglu/q3/q3_linear_swiglu_plan.h"
#include "ops/linear/q3/q3_rowsplit_storage.h"
#include "backend/hip/ops/q3_swiglu_decode.cuh"
#include "core/device.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {

using U32x4 = unsigned __attribute__((ext_vector_type(4)));
namespace {

constexpr int kN                 = 34816;
constexpr int kK                 = 5120;
constexpr int kIntermediate      = kN / 2;
constexpr int kGroupK            = Q3RowSplitStorage::kGroupK;
constexpr int kGroups            = kK / kGroupK;
constexpr int kCodeBytesPerGroup = Q3RowSplitStorage::kCodeBytesPerGroup;
constexpr int kWarpsPerBlock     = 4;
constexpr int kBlockThreads      = kWarpsPerBlock * 32;

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
    }
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void q3_linear_swiglu_hip_kernel(const std::uint16_t* __restrict__ x,
                                            const std::uint8_t* __restrict__ codes,
                                            const std::uint8_t* __restrict__ scales,
                                            std::uint16_t* __restrict__ out,
                                            int total_tokens) {
    const int t = static_cast<int>(blockIdx.y);
    if (t >= total_tokens) { return; }

    const auto* x_t = x + static_cast<std::int64_t>(t) * kK;
    auto* out_t = out + static_cast<std::int64_t>(t) * kIntermediate;

    __shared__ __align__(16) std::uint16_t x_sh[kK];
    constexpr int kXVecs = kK / 8;
    const auto* x_v = reinterpret_cast<const U32x4*>(x_t);
    auto* x_sh_v    = reinterpret_cast<U32x4*>(x_sh);
    for (int i = static_cast<int>(threadIdx.x); i < kXVecs; i += static_cast<int>(blockDim.x)) {
        x_sh_v[i] = x_v[i];
    }
    __syncthreads();

    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int out_row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (out_row >= kIntermediate) { return; }

    const std::uint8_t* gate_codes =
        codes + static_cast<std::int64_t>(out_row) * kGroups * kCodeBytesPerGroup;
    const std::uint8_t* up_codes =
        codes + static_cast<std::int64_t>(out_row + kIntermediate) * kGroups * kCodeBytesPerGroup;
    const std::uint8_t* gate_scales = scales + static_cast<std::int64_t>(out_row) * kGroups * 2;
    const std::uint8_t* up_scales   = scales + static_cast<std::int64_t>(out_row + kIntermediate) * kGroups * 2;

    float gate_acc = 0.0f;
    float up_acc   = 0.0f;
#pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
        const std::uint16_t g_bits = static_cast<std::uint16_t>(gate_scales[g * 2]) |
                                     (static_cast<std::uint16_t>(gate_scales[g * 2 + 1]) << 8);
        const std::uint16_t u_bits = static_cast<std::uint16_t>(up_scales[g * 2]) |
                                     (static_cast<std::uint16_t>(up_scales[g * 2 + 1]) << 8);
        const float gate_scale = __half2float(__ushort_as_half(g_bits));
        const float up_scale   = __half2float(__ushort_as_half(u_bits));

        const std::uint8_t* gc = gate_codes + static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
        const std::uint8_t* uc = up_codes + static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
        const int k0           = g * kGroupK;

        const float gw0 = q3_decode_one(gc, lane, gate_scale);
        const float gw1 = q3_decode_one(gc, lane + 32, gate_scale);
        const float uw0 = q3_decode_one(uc, lane, up_scale);
        const float uw1 = q3_decode_one(uc, lane + 32, up_scale);

        const float x0 = bf16_to_float(x_sh[k0 + lane]);
        const float x1 = bf16_to_float(x_sh[k0 + lane + 32]);

        gate_acc = fmaf(gw0, x0, gate_acc);
        gate_acc = fmaf(gw1, x1, gate_acc);
        up_acc   = fmaf(uw0, x0, up_acc);
        up_acc   = fmaf(uw1, x1, up_acc);
    }

    for (int d = 16; d > 0; d >>= 1) {
        gate_acc += __shfl_down(gate_acc, d, 32);
        up_acc   += __shfl_down(up_acc, d, 32);
    }

    if (lane == 0) {
        out_t[out_row] = float_to_bf16_rne(silu(gate_acc) * up_acc);
    }
}

constexpr int kQ3TokenTile = 16;

__global__ void q3_linear_swiglu_ttile_kernel(const std::uint16_t* __restrict__ x,
                                              const std::uint8_t* __restrict__ codes,
                                              const std::uint8_t* __restrict__ scales,
                                              std::uint16_t* __restrict__ out,
                                              int total_tokens) {
    const int warp    = static_cast<int>(threadIdx.x) >> 5;
    const int lane    = static_cast<int>(threadIdx.x) & 31;
    const int out_row = static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp;
    if (out_row >= kIntermediate) { return; }

    const int t0     = static_cast<int>(blockIdx.y) * kQ3TokenTile;
    const int tcount = min(kQ3TokenTile, total_tokens - t0);

    const std::uint8_t* gate_codes =
        codes + static_cast<std::int64_t>(out_row) * kGroups * kCodeBytesPerGroup;
    const std::uint8_t* up_codes =
        codes + static_cast<std::int64_t>(out_row + kIntermediate) * kGroups * kCodeBytesPerGroup;
    const std::uint8_t* gate_scales = scales + static_cast<std::int64_t>(out_row) * kGroups * 2;
    const std::uint8_t* up_scales   = scales + static_cast<std::int64_t>(out_row + kIntermediate) * kGroups * 2;

    float gate_acc[kQ3TokenTile];
    float up_acc[kQ3TokenTile];
#pragma unroll
    for (int i = 0; i < kQ3TokenTile; ++i) {
        gate_acc[i] = 0.0f;
        up_acc[i]   = 0.0f;
    }

#pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
        const std::uint16_t g_bits = static_cast<std::uint16_t>(gate_scales[g * 2]) |
                                     (static_cast<std::uint16_t>(gate_scales[g * 2 + 1]) << 8);
        const std::uint16_t u_bits = static_cast<std::uint16_t>(up_scales[g * 2]) |
                                     (static_cast<std::uint16_t>(up_scales[g * 2 + 1]) << 8);
        const float gate_scale = __half2float(__ushort_as_half(g_bits));
        const float up_scale   = __half2float(__ushort_as_half(u_bits));

        const std::uint8_t* gc = gate_codes + static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
        const std::uint8_t* uc = up_codes + static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
        const int k0           = g * kGroupK;

        const float gw0 = q3_decode_one(gc, lane, gate_scale);
        const float gw1 = q3_decode_one(gc, lane + 32, gate_scale);
        const float uw0 = q3_decode_one(uc, lane, up_scale);
        const float uw1 = q3_decode_one(uc, lane + 32, up_scale);

#pragma unroll
        for (int i = 0; i < kQ3TokenTile; ++i) {
            if (i < tcount) {
                const std::uint16_t* x_t = x + static_cast<std::int64_t>(t0 + i) * kK;
                const float x0 = bf16_to_float(x_t[k0 + lane]);
                const float x1 = bf16_to_float(x_t[k0 + lane + 32]);
                gate_acc[i] = fmaf(gw0, x0, gate_acc[i]);
                gate_acc[i] = fmaf(gw1, x1, gate_acc[i]);
                up_acc[i]   = fmaf(uw0, x0, up_acc[i]);
                up_acc[i]   = fmaf(uw1, x1, up_acc[i]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < kQ3TokenTile; ++i) {
        if (i < tcount) {
            float ga = gate_acc[i];
            float ua = up_acc[i];
            for (int d = 16; d > 0; d >>= 1) {
                ga += __shfl_down(ga, d, 32);
                ua += __shfl_down(ua, d, 32);
            }
            if (lane == 0) {
                out[static_cast<std::int64_t>(t0 + i) * kIntermediate + out_row] =
                    float_to_bf16_rne(silu(ga) * ua);
            }
        }
    }
}

using Bf16x8 = short __attribute__((ext_vector_type(8)));
using F32x8  = float __attribute__((ext_vector_type(8)));
using Fp8x8  = int __attribute__((ext_vector_type(2)));


__device__ __forceinline__ std::uint8_t q3_float_to_fp8(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<std::uint8_t>(__builtin_amdgcn_cvt_pk_fp8_f32(x, 0.f, 0, false) & 0xffu);
#else
    (void)x; return 0;
#endif
}

__device__ __forceinline__ void q3_group_lut8(float scale, unsigned& t0, unsigned& t1) {
#if defined(__HIP_DEVICE_COMPILE__)
    t0 = 0;
    t1 = 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const unsigned pk = __builtin_amdgcn_cvt_pk_fp8_f32(
            static_cast<float>(c) * scale, static_cast<float>(c - 4) * scale, 0, false);
        t0 |= (pk & 0xffu) << (8 * c);
        t1 |= ((pk >> 8) & 0xffu) << (8 * c);
    }
#else
    (void)scale;
    t0 = 0;
    t1 = 0;
#endif
}


template <int = 0>
__global__ void q3_bf16_row_quant_fp8_kernel(const std::uint16_t* __restrict__ x,
                                             std::uint8_t* __restrict__ a_fp8,
                                             float* __restrict__ a_scales, int tokens) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint16_t* row = x + static_cast<std::int64_t>(t) * kK;
    float amax = 0.f;
    for (int k = tid; k < kK; k += blockDim.x) {
        const float v = bf16_to_float(row[k]);
        const float av = v < 0.f ? -v : v;
        amax = av > amax ? av : amax;
    }
    __shared__ float smax[256];
    smax[tid] = amax;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            const float o = smax[tid + off];
            if (o > smax[tid]) { smax[tid] = o; }
        }
        __syncthreads();
    }
    const float scale = smax[0] > 0.f ? (smax[0] / 448.f) : 1.f;
    if (tid == 0) { a_scales[t] = scale; }
    const float inv = 1.f / scale;
    std::uint8_t* dst = a_fp8 + static_cast<std::int64_t>(t) * kK;
    for (int k = tid; k < kK; k += blockDim.x) {
        dst[k] = q3_float_to_fp8(bf16_to_float(row[k]) * inv);
    }
}

__launch_bounds__(256, 1)
__global__ void q3_linear_swiglu_fp8_rad_bm256_kernel(
    const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, int tokens) {
    constexpr int BM = 256, BN = 64, BK = 64, PAD = 8;
    constexpr int ASTR = BK + PAD, WSTR = BK + PAD, NTHREADS = 256;

    __shared__ std::uint8_t sA[BM * ASTR];
    __shared__ std::uint8_t sGate[BN * WSTR];
    __shared__ std::uint8_t sUp[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int r0 = static_cast<int>(blockIdx.x) * BN;

    F32x8 gate_acc[4][2];
    F32x8 up_acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                gate_acc[i][j][e] = 0.f;
                up_acc[i][j][e] = 0.f;
            }

    for (int k0 = 0; k0 < kK; k0 += BK) {
        for (int pass = 0; pass < 2; ++pass) {
            const int r = (tid >> 1) + pass * 128;
            const int off = (tid & 1) * 32;
            const int live_t = tokens - t0;
            const int rc = live_t > 0 ? (r < live_t ? r : live_t - 1) : 0;
            const auto* src =
                a_fp8 + static_cast<std::int64_t>(t0 + rc) * kK + k0 + off;
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + off]) =
                *reinterpret_cast<const U32x4*>(src);
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + off + 16]) =
                *reinterpret_cast<const U32x4*>(src + 16);
        }
        {
            const int r = tid >> 2;
            const int off = (tid & 3) * 16;
            const int live_n = kIntermediate - r0;
            const int rc = live_n > 0 ? (r < live_n ? r : live_n - 1) : 0;
            const int out_row = r0 + rc;
            const int g = k0 / kGroupK;
            const std::uint8_t* gc =
                codes + static_cast<std::int64_t>(out_row) * kGroups * kCodeBytesPerGroup +
                static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
            const std::uint8_t* uc =
                codes +
                static_cast<std::int64_t>(out_row + kIntermediate) * kGroups *
                    kCodeBytesPerGroup +
                static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
            const std::uint8_t* gs =
                scales + static_cast<std::int64_t>(out_row) * kGroups * 2 + g * 2;
            const std::uint8_t* us =
                scales +
                static_cast<std::int64_t>(out_row + kIntermediate) * kGroups * 2 + g * 2;
            const float gscale = __half2float(__ushort_as_half(
                static_cast<std::uint16_t>(gs[0]) | (static_cast<std::uint16_t>(gs[1]) << 8)));
            const float uscale = __half2float(__ushort_as_half(
                static_cast<std::uint16_t>(us[0]) | (static_cast<std::uint16_t>(us[1]) << 8)));
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int kk = off + i;
                sGate[r * WSTR + kk] = q3_float_to_fp8(q3_decode_one(gc, kk, gscale));
                sUp[r * WSTR + kk] = q3_float_to_fp8(q3_decode_one(uc, kk, uscale));
            }
        }
        __syncthreads();

#pragma unroll
        for (int step = 0; step < BK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[4], gf[2], uf[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint8_t* pa =
                    &sA[(wm * 64 + i * 16 + col) * ASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(pa);
                af[i][1] = *reinterpret_cast<const int*>(pa + 4);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* pg =
                    &sGate[(wn * 32 + j * 16 + col) * WSTR + kk];
                const std::uint8_t* pu =
                    &sUp[(wn * 32 + j * 16 + col) * WSTR + kk];
                gf[j][0] = *reinterpret_cast<const int*>(pg);
                gf[j][1] = *reinterpret_cast<const int*>(pg + 4);
                uf[j][0] = *reinterpret_cast<const int*>(pu);
                uf[j][1] = *reinterpret_cast<const int*>(pu + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    gate_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        af[i], gf[j], gate_acc[i][j]);
                    up_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        af[i], uf[j], up_acc[i][j]);
                }
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 64 + i * 16 + kb8 + e;
                const int out_r = r0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_r >= kIntermediate) { continue; }
                const float g = gate_acc[i][j][e] * a_scales[out_t];
                const float u = up_acc[i][j][e] * a_scales[out_t];
                out[static_cast<std::int64_t>(out_t) * kIntermediate + out_r] =
                    float_to_bf16_rne(silu(g) * u);
            }
}


inline std::atomic<int>& q3_lut_dispatch_counter()
{
    static std::atomic<int> c{0};
    return c;
}
inline int q3_lut_dispatch_count() { return q3_lut_dispatch_counter().load(std::memory_order_relaxed); }

inline bool q3_bm256_lut_wanted()
{
    const char* v = std::getenv("STARLIGHT_HIP_Q3_BM256_LUT");
    return v == nullptr || v[0] != '0';
}

template <int Mut>
__device__ __forceinline__ void q3_lut_dequant32(unsigned c0, unsigned c1, unsigned c2, unsigned sc, unsigned (&v)[8])
{
#if defined(__HIP_DEVICE_COMPILE__)
    const float scale = __half2float(__ushort_as_half(static_cast<std::uint16_t>(sc)));
    unsigned t0, t1;
    q3_group_lut8(scale, t0, t1);
#ifdef STARLIGHT_Q3_LUT_MUTANTS
    if constexpr (Mut == 1) { t0 += 0x00010000u; }
    if constexpr (Mut == 2) { const unsigned t = t0; t0 = t1; t1 = t; }
#endif
    unsigned pk[4];
    pk[0] = c0 & 0xFFFFFFu;
    pk[1] = (c0 >> 24) | ((c1 & 0xFFFFu) << 8);
    pk[2] = (c1 >> 16) | ((c2 & 0xFFu) << 16);
    pk[3] = c2 >> 8;
#ifdef STARLIGHT_Q3_LUT_MUTANTS
    if constexpr (Mut == 3) { pk[2] = (c1 >> 16) | ((c2 & 0xFFu) << 8); }
#endif
#pragma unroll
    for (int p = 0; p < 4; ++p) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const unsigned x = pk[p] >> (12 * h);
#ifdef STARLIGHT_Q3_LUT_MUTANTS
            const int s3 = (Mut == 6) ? 16 : 24;
#else
            constexpr int s3 = 24;
#endif
            const unsigned sel = (x & 7u) | (((x >> 3) & 7u) << 8) | (((x >> 6) & 7u) << 16) | (((x >> 9) & 7u) << s3);
            v[2 * p + h] = __builtin_amdgcn_perm(t1, t0, sel);
        }
    }
#else
    (void)c0; (void)c1; (void)c2; (void)sc;
    for (int i = 0; i < 8; ++i) { v[i] = 0; }
#endif
}

template <int Mut>
__launch_bounds__(256, 1)
__global__ void q3_linear_swiglu_fp8_rad_bm256_lut_kernel(
    const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, int tokens) {
    constexpr int BM = 256, BN = 64, BK = 64, PAD = 8;
    constexpr int ASTR = BK + PAD, WSTR = BK + PAD;

    __shared__ __attribute__((aligned(16))) std::uint8_t sA[BM * ASTR];
    __shared__ __attribute__((aligned(16))) std::uint8_t sGate[BN * WSTR];
    __shared__ __attribute__((aligned(16))) std::uint8_t sUp[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int r0 = static_cast<int>(blockIdx.x) * BN;

    F32x8 gate_acc[4][2];
    F32x8 up_acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                gate_acc[i][j][e] = 0.f;
                up_acc[i][j][e] = 0.f;
            }

    const int a_live = tokens - t0;
    const int a_rc = a_live > 0 ? (tid < a_live ? tid : a_live - 1) : 0;
    const std::uint8_t* a_src = a_fp8 + static_cast<std::int64_t>(t0 + a_rc) * kK;

    const int plane = tid >> 7;
    const int wr = (tid >> 1) & 63;
    const int half = tid & 1;
    const int live_n = kIntermediate - r0;
    const int rc = live_n > 0 ? (wr < live_n ? wr : live_n - 1) : 0;
    const int out_row = r0 + rc + plane * kIntermediate;
#ifdef STARLIGHT_Q3_LUT_MUTANTS
    const int half_bytes = (Mut == 4) ? 8 : 12;
    const bool plane_up = (Mut == 5) ? (plane == 0) : (plane != 0);
#else
    constexpr int half_bytes = 12;
    const bool plane_up = plane != 0;
#endif
    const std::uint8_t* w_src = codes + static_cast<std::int64_t>(out_row) * kGroups * kCodeBytesPerGroup + half * half_bytes;
    const std::uint8_t* s_src = scales + static_cast<std::int64_t>(out_row) * kGroups * 2;
    std::uint8_t* sW = plane_up ? sUp : sGate;

    for (int k0 = 0; k0 < kK; k0 += BK) {
#ifdef STARLIGHT_Q3_LUT_MUTANTS
        if constexpr (Mut == 7) {
            if (k0 + BK >= kK) { break; }
        }
#endif
        U32x4 ar[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) { ar[i] = *reinterpret_cast<const U32x4*>(a_src + k0 + 16 * i); }
        const int g = k0 / kGroupK;
        const unsigned* wp = reinterpret_cast<const unsigned*>(w_src + g * kCodeBytesPerGroup);
        const unsigned c0 = wp[0], c1 = wp[1], c2 = wp[2];
        const unsigned sc = *reinterpret_cast<const unsigned short*>(s_src + g * 2);
#pragma unroll
        for (int i = 0; i < 4; ++i) { *reinterpret_cast<U32x4*>(&sA[tid * ASTR + 16 * i]) = ar[i]; }
        {
            unsigned v[8];
            q3_lut_dequant32<Mut>(c0, c1, c2, sc, v);
            std::uint8_t* dst = sW + wr * WSTR + half * 32;
#pragma unroll
            for (int i = 0; i < 8; ++i) { *reinterpret_cast<unsigned*>(dst + 4 * i) = v[i]; }
        }
        __syncthreads();

#pragma unroll
        for (int step = 0; step < BK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[4], gf[2], uf[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint8_t* pa = &sA[(wm * 64 + i * 16 + col) * ASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(pa);
                af[i][1] = *reinterpret_cast<const int*>(pa + 4);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* pg = &sGate[(wn * 32 + j * 16 + col) * WSTR + kk];
                const std::uint8_t* pu = &sUp[(wn * 32 + j * 16 + col) * WSTR + kk];
                gf[j][0] = *reinterpret_cast<const int*>(pg);
                gf[j][1] = *reinterpret_cast<const int*>(pg + 4);
                uf[j][0] = *reinterpret_cast<const int*>(pu);
                uf[j][1] = *reinterpret_cast<const int*>(pu + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    gate_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i], gf[j], gate_acc[i][j]);
                    up_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i], uf[j], up_acc[i][j]);
                }
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 64 + i * 16 + kb8 + e;
                const int out_r = r0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_r >= kIntermediate) { continue; }
                const float g = gate_acc[i][j][e] * a_scales[out_t];
                const float u = up_acc[i][j][e] * a_scales[out_t];
                out[static_cast<std::int64_t>(out_t) * kIntermediate + out_r] = float_to_bf16_rne(silu(g) * u);
            }
}

#ifdef STARLIGHT_Q3_LUT_MUTANTS
inline int q3_lut_mutant_env()
{
    const char* v = std::getenv("STARLIGHT_HIP_Q3_LUT_MUTANT");
    return (v == nullptr || v[0] == '\0') ? 0 : std::atoi(v);
}
#endif

inline void q3_launch_bm256_lut(const std::uint8_t* a, const float* a_scales, const std::uint8_t* codes,
                                const std::uint8_t* scales, std::uint16_t* out, int tokens, hipStream_t stream)
{
    constexpr int BN = 64;
    const dim3 grid((kIntermediate + BN - 1) / BN, (tokens + 255) / 256);
    q3_lut_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
#define STARLIGHT_Q3_LUT_LAUNCH(MUT)                                                                             \
    hipLaunchKernelGGL((q3_linear_swiglu_fp8_rad_bm256_lut_kernel<MUT>), grid, dim3(256), 0, stream, a,       \
                       a_scales, codes, scales, out, tokens)
#ifdef STARLIGHT_Q3_LUT_MUTANTS
    switch (q3_lut_mutant_env()) {
        case 1: STARLIGHT_Q3_LUT_LAUNCH(1); return;
        case 2: STARLIGHT_Q3_LUT_LAUNCH(2); return;
        case 3: STARLIGHT_Q3_LUT_LAUNCH(3); return;
        case 4: STARLIGHT_Q3_LUT_LAUNCH(4); return;
        case 5: STARLIGHT_Q3_LUT_LAUNCH(5); return;
        case 6: STARLIGHT_Q3_LUT_LAUNCH(6); return;
        case 7: STARLIGHT_Q3_LUT_LAUNCH(7); return;
        default: break;
    }
#endif
    STARLIGHT_Q3_LUT_LAUNCH(0);
#undef STARLIGHT_Q3_LUT_LAUNCH
}

inline std::atomic<int>& q3_atiled_dispatch_counter()
{
    static std::atomic<int> c{0};
    return c;
}
inline int q3_atiled_dispatch_count() { return q3_atiled_dispatch_counter().load(std::memory_order_relaxed); }

inline bool q3_atiled_wanted()
{
    const char* v = std::getenv("STARLIGHT_HIP_Q3_ATILED");
    return v == nullptr || v[0] != '0';
}

__device__ __forceinline__ void q3_lds_only_barrier()
{
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX11__) || defined(__gfx1100__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
#endif
}

template <int Mut>
__launch_bounds__(256, 1)
__global__ void q3_linear_swiglu_fp8_rad_bm256_atiled_lut_kernel(
    const std::uint8_t* __restrict__ a_frag, const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, int tokens) {
    constexpr int BM = 256, BN = 64, BK = 64, PAD = 8;
    constexpr int WSTR = BK + PAD;

    __shared__ __attribute__((aligned(16))) std::uint8_t sGate[BN * WSTR];
    __shared__ __attribute__((aligned(16))) std::uint8_t sUp[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int r0 = static_cast<int>(blockIdx.x) * BN;

    F32x8 gate_acc[4][2];
    F32x8 up_acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                gate_acc[i][j][e] = 0.f;
                up_acc[i][j][e] = 0.f;
            }

    constexpr int ksteps = kK / 16;
    const int mtiles = (tokens + 15) >> 4;
    const std::uint8_t* abase[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int mt = (t0 >> 4) + wm * 4 + i;
        mt = mt < mtiles - 1 ? mt : mtiles - 1;
        abase[i] = a_frag + static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(mt * ksteps * 256));
    }
    const unsigned aoff = static_cast<unsigned>(lane) * 8u;

    const int plane = tid >> 7;
    const int wr = (tid >> 1) & 63;
    const int half = tid & 1;
    const int live_n = kIntermediate - r0;
    const int rc = live_n > 0 ? (wr < live_n ? wr : live_n - 1) : 0;
    const int out_row = r0 + rc + plane * kIntermediate;
#ifdef STARLIGHT_Q3_LUT_MUTANTS
    const int half_bytes = (Mut == 4) ? 8 : 12;
    const bool plane_up = (Mut == 5) ? (plane == 0) : (plane != 0);
#else
    constexpr int half_bytes = 12;
    const bool plane_up = plane != 0;
#endif
    const std::uint8_t* w_src = codes + static_cast<std::int64_t>(out_row) * kGroups * kCodeBytesPerGroup + half * half_bytes;
    const std::uint8_t* s_src = scales + static_cast<std::int64_t>(out_row) * kGroups * 2;
    std::uint8_t* sW = plane_up ? sUp : sGate;

    for (int k0 = 0; k0 < kK; k0 += BK) {
#ifdef STARLIGHT_Q3_LUT_MUTANTS
        if constexpr (Mut == 7) {
            if (k0 + BK >= kK) { break; }
        }
#endif
        Fp8x8 af[4][BK / 16];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int st = 0; st < BK / 16; ++st)
                af[i][st] = *reinterpret_cast<const Fp8x8*>(
                    abase[i] + (aoff + static_cast<unsigned>(k0) * 16u + static_cast<unsigned>(st) * 256u));
        const int g = k0 / kGroupK;
        const unsigned* wp = reinterpret_cast<const unsigned*>(w_src + g * kCodeBytesPerGroup);
        const unsigned c0 = wp[0], c1 = wp[1], c2 = wp[2];
        const unsigned sc = *reinterpret_cast<const unsigned short*>(s_src + g * 2);
        {
            unsigned v[8];
            q3_lut_dequant32<Mut>(c0, c1, c2, sc, v);
            std::uint8_t* dst = sW + wr * WSTR + half * 32;
#pragma unroll
            for (int i = 0; i < 8; ++i) { *reinterpret_cast<unsigned*>(dst + 4 * i) = v[i]; }
        }
        q3_lds_only_barrier();

#pragma unroll
        for (int step = 0; step < BK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 gf[2], uf[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* pg = &sGate[(wn * 32 + j * 16 + col) * WSTR + kk];
                const std::uint8_t* pu = &sUp[(wn * 32 + j * 16 + col) * WSTR + kk];
                gf[j][0] = *reinterpret_cast<const int*>(pg);
                gf[j][1] = *reinterpret_cast<const int*>(pg + 4);
                uf[j][0] = *reinterpret_cast<const int*>(pu);
                uf[j][1] = *reinterpret_cast<const int*>(pu + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    gate_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i][step], gf[j], gate_acc[i][j]);
                    up_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i][step], uf[j], up_acc[i][j]);
                }
#endif
        }
        q3_lds_only_barrier();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 64 + i * 16 + kb8 + e;
                const int out_r = r0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_r >= kIntermediate) { continue; }
                const float g = gate_acc[i][j][e] * a_scales[out_t];
                const float u = up_acc[i][j][e] * a_scales[out_t];
                out[static_cast<std::int64_t>(out_t) * kIntermediate + out_r] = float_to_bf16_rne(silu(g) * u);
            }
}

inline void q3_launch_bm256_atiled_lut(const std::uint8_t* a_frag, const float* a_scales, const std::uint8_t* codes,
                                       const std::uint8_t* scales, std::uint16_t* out, int tokens, hipStream_t stream)
{
    constexpr int BN = 64;
    const dim3 grid((kIntermediate + BN - 1) / BN, (tokens + 255) / 256);
    q3_atiled_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
#define STARLIGHT_Q3_ATILED_LAUNCH(MUT)                                                                             \
    hipLaunchKernelGGL((q3_linear_swiglu_fp8_rad_bm256_atiled_lut_kernel<MUT>), grid, dim3(256), 0, stream,      \
                       a_frag, a_scales, codes, scales, out, tokens)
#ifdef STARLIGHT_Q3_LUT_MUTANTS
    switch (q3_lut_mutant_env()) {
        case 1: STARLIGHT_Q3_ATILED_LAUNCH(1); return;
        case 2: STARLIGHT_Q3_ATILED_LAUNCH(2); return;
        case 3: STARLIGHT_Q3_ATILED_LAUNCH(3); return;
        case 4: STARLIGHT_Q3_ATILED_LAUNCH(4); return;
        case 5: STARLIGHT_Q3_ATILED_LAUNCH(5); return;
        case 6: STARLIGHT_Q3_ATILED_LAUNCH(6); return;
        case 7: STARLIGHT_Q3_ATILED_LAUNCH(7); return;
        default: break;
    }
#endif
    STARLIGHT_Q3_ATILED_LAUNCH(0);
#undef STARLIGHT_Q3_ATILED_LAUNCH
}


__launch_bounds__(256, 2)
__global__ void q3_linear_swiglu_fp8_rad_kernel(
    const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, int tokens) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 8;
    constexpr int ASTR = BK + PAD, WSTR = BK + PAD, NTHREADS = 256;

    __shared__ std::uint8_t sA[BM * ASTR];
    __shared__ std::uint8_t sGate[BN * WSTR];
    __shared__ std::uint8_t sUp[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int r0 = static_cast<int>(blockIdx.x) * BN;

    F32x8 gate_acc[2][2];
    F32x8 up_acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                gate_acc[i][j][e] = 0.f;
                up_acc[i][j][e] = 0.f;
            }

    for (int k0 = 0; k0 < kK; k0 += BK) {
        {
            const int r = tid >> 1;
            const int off = (tid & 1) * 32;
            const int live_t = tokens - t0;
            const int rc = live_t > 0 ? (r < live_t ? r : live_t - 1) : 0;
            const auto* src =
                a_fp8 + static_cast<std::int64_t>(t0 + rc) * kK + k0 + off;
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + off]) =
                *reinterpret_cast<const U32x4*>(src);
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + off + 16]) =
                *reinterpret_cast<const U32x4*>(src + 16);
        }
        {
            const int r = tid >> 2;
            const int off = (tid & 3) * 16;
            const int live_n = kIntermediate - r0;
            const int rc = live_n > 0 ? (r < live_n ? r : live_n - 1) : 0;
            const int out_row = r0 + rc;
            const int g = k0 / kGroupK;
            const std::uint8_t* gc =
                codes + static_cast<std::int64_t>(out_row) * kGroups * kCodeBytesPerGroup +
                static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
            const std::uint8_t* uc =
                codes +
                static_cast<std::int64_t>(out_row + kIntermediate) * kGroups *
                    kCodeBytesPerGroup +
                static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
            const std::uint8_t* gs =
                scales + static_cast<std::int64_t>(out_row) * kGroups * 2 + g * 2;
            const std::uint8_t* us =
                scales +
                static_cast<std::int64_t>(out_row + kIntermediate) * kGroups * 2 + g * 2;
            const float gscale = __half2float(__ushort_as_half(
                static_cast<std::uint16_t>(gs[0]) | (static_cast<std::uint16_t>(gs[1]) << 8)));
            const float uscale = __half2float(__ushort_as_half(
                static_cast<std::uint16_t>(us[0]) | (static_cast<std::uint16_t>(us[1]) << 8)));
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const int kk = off + i;
                sGate[r * WSTR + kk] = q3_float_to_fp8(q3_decode_one(gc, kk, gscale));
                sUp[r * WSTR + kk] = q3_float_to_fp8(q3_decode_one(uc, kk, uscale));
            }
        }
        __syncthreads();

#pragma unroll
        for (int step = 0; step < BK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[2], gf[2], uf[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const std::uint8_t* pa =
                    &sA[(wm * 32 + i * 16 + col) * ASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(pa);
                af[i][1] = *reinterpret_cast<const int*>(pa + 4);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* pg =
                    &sGate[(wn * 32 + j * 16 + col) * WSTR + kk];
                const std::uint8_t* pu =
                    &sUp[(wn * 32 + j * 16 + col) * WSTR + kk];
                gf[j][0] = *reinterpret_cast<const int*>(pg);
                gf[j][1] = *reinterpret_cast<const int*>(pg + 4);
                uf[j][0] = *reinterpret_cast<const int*>(pu);
                uf[j][1] = *reinterpret_cast<const int*>(pu + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    gate_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        af[i], gf[j], gate_acc[i][j]);
                    up_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        af[i], uf[j], up_acc[i][j]);
                }
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 32 + i * 16 + kb8 + e;
                const int out_r = r0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_r >= kIntermediate) { continue; }
                const float g = gate_acc[i][j][e] * a_scales[out_t];
                const float u = up_acc[i][j][e] * a_scales[out_t];
                out[static_cast<std::int64_t>(out_t) * kIntermediate + out_r] =
                    float_to_bf16_rne(silu(g) * u);
            }
}


__launch_bounds__(256, 2)
__global__ void q3_linear_swiglu_fp8_rad_vperm_kernel(
    const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, int tokens) {
    constexpr int BM = 128, BN = 64, BK = 64, PAD = 8;
    constexpr int ASTR = BK + PAD, WSTR = BK + PAD, NTHREADS = 256;

    __shared__ std::uint8_t sA[BM * ASTR];
    __shared__ std::uint8_t sGate[BN * WSTR];
    __shared__ std::uint8_t sUp[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int r0 = static_cast<int>(blockIdx.x) * BN;

    F32x8 gate_acc[2][2];
    F32x8 up_acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                gate_acc[i][j][e] = 0.f;
                up_acc[i][j][e] = 0.f;
            }

    for (int k0 = 0; k0 < kK; k0 += BK) {
        {
            const int r = tid >> 1;
            const int off = (tid & 1) * 32;
            const int live_t = tokens - t0;
            const int rc = live_t > 0 ? (r < live_t ? r : live_t - 1) : 0;
            const auto* src =
                a_fp8 + static_cast<std::int64_t>(t0 + rc) * kK + k0 + off;
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + off]) =
                *reinterpret_cast<const U32x4*>(src);
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + off + 16]) =
                *reinterpret_cast<const U32x4*>(src + 16);
        }
        {
            const int r = tid >> 2;
            const int off = (tid & 3) * 16;
            const int live_n = kIntermediate - r0;
            const int rc = live_n > 0 ? (r < live_n ? r : live_n - 1) : 0;
            const int out_row = r0 + rc;
            const int g = k0 / kGroupK;
            const std::uint8_t* gc =
                codes + static_cast<std::int64_t>(out_row) * kGroups * kCodeBytesPerGroup +
                static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
            const std::uint8_t* uc =
                codes +
                static_cast<std::int64_t>(out_row + kIntermediate) * kGroups *
                    kCodeBytesPerGroup +
                static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
            const std::uint8_t* gs =
                scales + static_cast<std::int64_t>(out_row) * kGroups * 2 + g * 2;
            const std::uint8_t* us =
                scales +
                static_cast<std::int64_t>(out_row + kIntermediate) * kGroups * 2 + g * 2;
            const float gscale = __half2float(__ushort_as_half(
                static_cast<std::uint16_t>(gs[0]) | (static_cast<std::uint16_t>(gs[1]) << 8)));
            const float uscale = __half2float(__ushort_as_half(
                static_cast<std::uint16_t>(us[0]) | (static_cast<std::uint16_t>(us[1]) << 8)));
            unsigned gt0, gt1, ut0, ut1;
            q3_group_lut8(gscale, gt0, gt1);
            q3_group_lut8(uscale, ut0, ut1);
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int pb = (off >> 3) + p;
                const unsigned g24 = (static_cast<unsigned>(gc[pb * 3 + 2]) << 16) |
                                     (static_cast<unsigned>(gc[pb * 3 + 1]) << 8) |
                                     static_cast<unsigned>(gc[pb * 3]);
                const unsigned u24 = (static_cast<unsigned>(uc[pb * 3 + 2]) << 16) |
                                     (static_cast<unsigned>(uc[pb * 3 + 1]) << 8) |
                                     static_cast<unsigned>(uc[pb * 3]);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int sh = h * 12;
                    const unsigned gsel = ((g24 >> sh) & 7u) |
                                          (((g24 >> (sh + 3)) & 7u) << 8) |
                                          (((g24 >> (sh + 6)) & 7u) << 16) |
                                          (((g24 >> (sh + 9)) & 7u) << 24);
                    const unsigned usel = ((u24 >> sh) & 7u) |
                                          (((u24 >> (sh + 3)) & 7u) << 8) |
                                          (((u24 >> (sh + 6)) & 7u) << 16) |
                                          (((u24 >> (sh + 9)) & 7u) << 24);
                    *reinterpret_cast<unsigned*>(&sGate[r * WSTR + off + p * 8 + h * 4]) =
                        __builtin_amdgcn_perm(gt1, gt0, gsel);
                    *reinterpret_cast<unsigned*>(&sUp[r * WSTR + off + p * 8 + h * 4]) =
                        __builtin_amdgcn_perm(ut1, ut0, usel);
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int step = 0; step < BK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[2], gf[2], uf[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const std::uint8_t* pa =
                    &sA[(wm * 32 + i * 16 + col) * ASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(pa);
                af[i][1] = *reinterpret_cast<const int*>(pa + 4);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* pg =
                    &sGate[(wn * 32 + j * 16 + col) * WSTR + kk];
                const std::uint8_t* pu =
                    &sUp[(wn * 32 + j * 16 + col) * WSTR + kk];
                gf[j][0] = *reinterpret_cast<const int*>(pg);
                gf[j][1] = *reinterpret_cast<const int*>(pg + 4);
                uf[j][0] = *reinterpret_cast<const int*>(pu);
                uf[j][1] = *reinterpret_cast<const int*>(pu + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    gate_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        af[i], gf[j], gate_acc[i][j]);
                    up_acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        af[i], uf[j], up_acc[i][j]);
                }
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 32 + i * 16 + kb8 + e;
                const int out_r = r0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_r >= kIntermediate) { continue; }
                const float g = gate_acc[i][j][e] * a_scales[out_t];
                const float u = up_acc[i][j][e] * a_scales[out_t];
                out[static_cast<std::int64_t>(out_t) * kIntermediate + out_r] =
                    float_to_bf16_rne(silu(g) * u);
            }
}


template <int BlockRows, int BlockCols>
__launch_bounds__((BlockRows / 16) * (BlockCols / 16) * 32, 2)
__global__ void q3_linear_swiglu_wmma_kernel(const std::uint16_t* __restrict__ x,
                                             const std::uint8_t* __restrict__ codes,
                                             const std::uint8_t* __restrict__ scales,
                                             std::uint16_t* __restrict__ out, int tokens) {
    constexpr int kBlockK = 64;
    constexpr int kPad = 8;
    constexpr int kXStride = kBlockK + kPad;
    constexpr int kWStride = kBlockK + kPad;
    constexpr int kRowTiles = BlockRows / 16;
    constexpr int kColTiles = BlockCols / 16;
    constexpr int kThreads = kRowTiles * kColTiles * 32;

    __shared__ std::uint16_t sX[BlockCols * kXStride];
    __shared__ std::uint16_t sGate[BlockRows * kWStride];
    __shared__ std::uint16_t sUp[BlockRows * kWStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row_wave = wave / kColTiles;
    const int col_wave = wave - row_wave * kColTiles;
    const int r0 = static_cast<int>(blockIdx.x) * BlockRows;
    const int t0 = static_cast<int>(blockIdx.y) * BlockCols;

    F32x8 gate_acc{};
    F32x8 up_acc{};
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        gate_acc[e] = 0.f;
        up_acc[e] = 0.f;
    }

    for (int k0 = 0; k0 < kK; k0 += kBlockK) {
        for (int item = tid; item < BlockCols * (kBlockK / 8); item += kThreads) {
            const int col = item / (kBlockK / 8);
            const int vec = item - col * (kBlockK / 8);
            const int t = t0 + col;
            auto* dst = reinterpret_cast<U32x4*>(&sX[col * kXStride + vec * 8]);
            if (t < tokens) {
                *dst = *reinterpret_cast<const U32x4*>(
                    x + static_cast<std::int64_t>(t) * kK + k0 + vec * 8);
            } else {
                *dst = U32x4{0, 0, 0, 0};
            }
        }
        const int g = k0 / kGroupK;
        for (int row = tid; row < BlockRows; row += kThreads) {
            const int out_row = r0 + row;
            if (out_row < kIntermediate) {
                const std::uint8_t* gc =
                    codes + static_cast<std::int64_t>(out_row) * kGroups * kCodeBytesPerGroup +
                    static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
                const std::uint8_t* uc =
                    codes +
                    static_cast<std::int64_t>(out_row + kIntermediate) * kGroups *
                        kCodeBytesPerGroup +
                    static_cast<std::int64_t>(g) * kCodeBytesPerGroup;
                const std::uint8_t* gs =
                    scales + static_cast<std::int64_t>(out_row) * kGroups * 2 + g * 2;
                const std::uint8_t* us = scales +
                                        static_cast<std::int64_t>(out_row + kIntermediate) *
                                            kGroups * 2 +
                                        g * 2;
                const float gscale = __half2float(__ushort_as_half(
                    static_cast<std::uint16_t>(gs[0]) |
                    (static_cast<std::uint16_t>(gs[1]) << 8)));
                const float uscale = __half2float(__ushort_as_half(
                    static_cast<std::uint16_t>(us[0]) |
                    (static_cast<std::uint16_t>(us[1]) << 8)));
                for (int i = 0; i < kBlockK; ++i) {
                    sGate[row * kWStride + i] =
                        float_to_bf16_rne(q3_decode_one(gc, i, gscale));
                    sUp[row * kWStride + i] = float_to_bf16_rne(q3_decode_one(uc, i, uscale));
                }
            } else {
                for (int i = 0; i < kBlockK; ++i) {
                    sGate[row * kWStride + i] = 0;
                    sUp[row * kWStride + i] = 0;
                }
            }
        }
        __syncthreads();

        const int local_r = row_wave * 16 + (lane & 15);
        const int local_t = col_wave * 16 + (lane & 15);
        const int kb8 = (lane >> 4) * 8;

#pragma unroll
        for (int step = 0; step < kBlockK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Bf16x8 ax{};
            Bf16x8 gw{};
            Bf16x8 uw{};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                ax[i] = static_cast<short>(sX[local_t * kXStride + kk + i]);
                gw[i] = static_cast<short>(sGate[local_r * kWStride + kk + i]);
                uw[i] = static_cast<short>(sUp[local_r * kWStride + kk + i]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
            gate_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(gw, ax, gate_acc);
            up_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(uw, ax, up_acc);
#endif
        }
        __syncthreads();
    }

    const int out_t = t0 + col_wave * 16 + (lane & 15);
    const int out_r_base = r0 + row_wave * 16 + (lane >> 4) * 8;
    if (out_t < tokens) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_r = out_r_base + e;
            if (out_r >= kIntermediate) { continue; }
            out[static_cast<std::int64_t>(out_t) * kIntermediate + out_r] =
                float_to_bf16_rne(silu(gate_acc[e]) * up_acc[e]);
        }
    }
}

}

struct Q3Fp8ActScratch {
    std::uint8_t* a = nullptr;
    float* scales = nullptr;
    std::size_t cap_a = 0;
    std::size_t cap_s = 0;
};
inline Q3Fp8ActScratch& q3_fp8_act_scratch() {
    static Q3Fp8ActScratch s;
    return s;
}
inline void q3_fp8_ensure_act_scratch(std::size_t need_a, std::size_t need_s) {
    auto& s = q3_fp8_act_scratch();
    if (need_a > s.cap_a) {
        retire_device_buffer(s.a);
        s.a = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.a, need_a));
        s.cap_a = need_a;
    }
    if (need_s > s.cap_s) {
        retire_device_buffer(s.scales);
        s.scales = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.scales, need_s));
        s.cap_s = need_s;
    }
}

namespace {

bool q3_ttile_enabled() {
    const char* v = std::getenv("STARLIGHT_HIP_Q3_TTILE");
    if (v == nullptr) { return true; }
    return v[0] != '\0' && v[0] != '0';
}

bool q3_wmma_enabled() {
    const char* v = std::getenv("STARLIGHT_HIP_Q3_WMMA");
    if (v == nullptr) { return true; }
    return v[0] != '\0' && v[0] != '0';
}

}

void q3_linear_swiglu_dispatch(const Tensor& x, const Weight& w, Tensor& out,
                               WorkspaceArena&, GpuStream stream) {
    if (w.n != kN || w.k != kK || w.padded_shape[1] != kK || w.group_size != kGroupK ||
        w.group != kGroupK) {
        throw std::invalid_argument(
            "HIP q3 linear_swiglu requires Q3G64_F16S RowSplit [34816,5120]");
    }
    const int tokens = static_cast<int>(x.ne[1]);
    if (tokens <= 0) { return; }

    const auto* xp = static_cast<const std::uint16_t*>(x.data);
    const auto* codes = static_cast<const std::uint8_t*>(w.qdata);
    const auto* scales = static_cast<const std::uint8_t*>(w.scales);
    auto* op = static_cast<std::uint16_t*>(out.data);

    if (tokens <= 32 && detail::q3_dec_wanted()) {
        const bool dec_ok = detail::launch_q3_swiglu_decode(xp, codes, scales, op, tokens, stream);
        if (tokens == 8) {
            static int q3_dbg = 0;
            if (q3_dbg++ < 2) {
                std::fprintf(stderr, "[Q3-VERIFY] tokens=8 dec_ok=%d\n", (int)dec_ok);
            }
        }
        if (dec_ok) {
            return;
        }
    }

    if (tokens >= 32 && q3_wmma_enabled()) {
        const char* fp8e = std::getenv("STARLIGHT_HIP_Q3_FP8");
        const bool use_fp8 = (fp8e == nullptr) || (fp8e[0] != '0');
        if (use_fp8 && tokens >= 64) {
            const char* b256e = std::getenv("STARLIGHT_HIP_Q3_BM256");
#if defined(STARLIGHT_GFX1100) || defined(__GFX11__)
            const bool use_bm256 = (b256e != nullptr) && (b256e[0] != '0');
#else
            const bool use_bm256 = (b256e == nullptr) || (b256e[0] != '0');
#endif
            const bool lut_ok = q3_bm256_lut_wanted() &&
                                (reinterpret_cast<std::uintptr_t>(codes) & 3u) == 0 &&
                                (reinterpret_cast<std::uintptr_t>(scales) & 1u) == 0;
            const bool atiled = use_bm256 && tokens >= 256 && lut_ok && q3_atiled_wanted() &&
                                (reinterpret_cast<std::uintptr_t>(xp) & 15u) == 0;
            const std::size_t rows_a = atiled ? static_cast<std::size_t>((tokens + 15) & ~15) : static_cast<std::size_t>(tokens);
            const std::size_t need_a = rows_a * kK;
            const std::size_t need_s = static_cast<std::size_t>(tokens) * sizeof(float);
            q3_fp8_ensure_act_scratch(need_a, need_s);
            auto& scratch = q3_fp8_act_scratch();
            if (atiled) {
                mxfp4_bf16_row_quant_fp8_frag_launch(xp, scratch.a, scratch.scales, tokens, kK, stream);
                q3_launch_bm256_atiled_lut(scratch.a, scratch.scales, codes, scales, op, tokens, stream);
                STARLIGHT_GPU_CHECK(hipGetLastError());
                return;
            }
            hipLaunchKernelGGL((q3_bf16_row_quant_fp8_kernel<0>), dim3(tokens), dim3(256), 0,
                               stream, xp, scratch.a, scratch.scales, tokens);
            STARLIGHT_GPU_CHECK(hipGetLastError());
            constexpr int BM = 128, BN = 64;
            if (use_bm256 && tokens >= 256) {
                if (lut_ok) {
                    q3_launch_bm256_lut(scratch.a, scratch.scales, codes, scales, op, tokens, stream);
                } else {
                    hipLaunchKernelGGL((q3_linear_swiglu_fp8_rad_bm256_kernel),
                                       dim3((kIntermediate + BN - 1) / BN, (tokens + 255) / 256),
                                       dim3(256), 0, stream, scratch.a, scratch.scales, codes,
                                       scales, op, tokens);
                }
                STARLIGHT_GPU_CHECK(hipGetLastError());
                return;
            }
            const char* vpe = std::getenv("STARLIGHT_HIP_Q3_VPERM");
            if (vpe != nullptr && vpe[0] != '0') {
                hipLaunchKernelGGL((q3_linear_swiglu_fp8_rad_vperm_kernel),
                                   dim3((kIntermediate + BN - 1) / BN, (tokens + BM - 1) / BM),
                                   dim3(256), 0, stream, scratch.a, scratch.scales, codes, scales,
                                   op, tokens);
                STARLIGHT_GPU_CHECK(hipGetLastError());
                return;
            }
            hipLaunchKernelGGL((q3_linear_swiglu_fp8_rad_kernel),
                               dim3((kIntermediate + BN - 1) / BN, (tokens + BM - 1) / BM),
                               dim3(256), 0, stream, scratch.a, scratch.scales, codes, scales, op,
                               tokens);
            STARLIGHT_GPU_CHECK(hipGetLastError());
            return;
        }
        if (tokens <= 64) {
            hipLaunchKernelGGL((q3_linear_swiglu_wmma_kernel<64, 32>),
                               dim3(kIntermediate / 64, (tokens + 31) / 32), dim3(256), 0, stream,
                               xp, codes, scales, op, tokens);
        } else if (tokens <= 128) {
            hipLaunchKernelGGL((q3_linear_swiglu_wmma_kernel<32, 64>),
                               dim3(kIntermediate / 32, (tokens + 63) / 64), dim3(256), 0, stream,
                               xp, codes, scales, op, tokens);
        } else {
            hipLaunchKernelGGL((q3_linear_swiglu_wmma_kernel<16, 128>),
                               dim3(kIntermediate / 16, (tokens + 127) / 128), dim3(256), 0, stream,
                               xp, codes, scales, op, tokens);
        }
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    const int grid_rows = kIntermediate / kWarpsPerBlock;
    dim3 block(kBlockThreads);

    if (tokens > 1 && q3_ttile_enabled()) {
        dim3 grid(grid_rows, (tokens + kQ3TokenTile - 1) / kQ3TokenTile);
        hipLaunchKernelGGL(q3_linear_swiglu_ttile_kernel, grid, block, 0, stream, xp, codes, scales,
                           op, tokens);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    dim3 grid(grid_rows, tokens);
    hipLaunchKernelGGL(q3_linear_swiglu_hip_kernel, grid, block, 0, stream, xp, codes, scales, op,
                       tokens);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
