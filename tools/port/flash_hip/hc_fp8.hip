#if defined(STARLIGHT_FN_CUDA_HCFP8)
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <atomic>
#define hipGetLastError cudaGetLastError
#define hipSuccess cudaSuccess
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "hc_fp8.h"

namespace starlight::flash_next::k {
namespace {

#if defined(STARLIGHT_FN_CUDA_HCFP8)
struct f32x2_t {
    float v[2];
    __device__ __forceinline__ float operator[](int i) const { return v[i]; }
};
__device__ __forceinline__ f32x2_t cvt_pk_f32_fp8_cuda(uint32_t w, bool hi) {
    const __nv_fp8x2_storage_t pair = static_cast<__nv_fp8x2_storage_t>(hi ? (w >> 16) : (w & 0xffffu));
    const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(pair, __NV_E4M3)));
    return f32x2_t{{f.x, f.y}};
}
#define __builtin_amdgcn_cvt_pk_f32_fp8 cvt_pk_f32_fp8_cuda
#elif defined(STARLIGHT_FN_GFX1100)
typedef float f32x2_t __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float e4m3_to_f32_emu(uint8_t c) {
    const uint32_t u = c;
    const uint32_t s = (u & 0x80u) << 24;
    const uint32_t em = u & 0x7fu;
    const bool sub = em < 8u;
    const uint32_t bits = s | ((em + (sub ? 968u : 960u)) << 20);
    const float sub_bias = sub ? __uint_as_float(s | 0x3c800000u) : 0.0f;
    return __uint_as_float(bits) - sub_bias;
}

__device__ __forceinline__ f32x2_t cvt_pk_f32_fp8_emu(uint32_t w, bool hi) {
    const uint32_t pair = hi ? (w >> 16) : (w & 0xffffu);
    f32x2_t r;
    r[0] = e4m3_to_f32_emu(static_cast<uint8_t>(pair & 0xffu));
    r[1] = e4m3_to_f32_emu(static_cast<uint8_t>((pair >> 8) & 0xffu));
    return r;
}
#define __builtin_amdgcn_cvt_pk_f32_fp8 cvt_pk_f32_fp8_emu
#else
typedef float f32x2_t __attribute__((ext_vector_type(2)));
#endif

constexpr int kThreads = 256;
constexpr int kRowsDefault = 2;

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }
__device__ __forceinline__ float ue8m0(uint32_t e) { return __uint_as_float(e << 23); }

template <int ACT>
__device__ __forceinline__ float apply_act(float v) {
    if (ACT == 1) return v / (1.f + expf(-v));
    if (ACT == 2) return 1.f / (1.f + expf(-v));
    if (ACT == 3) return 2.f / (1.f + expf(-v));
    return v;
}

__device__ __forceinline__ void fp8x4(uint32_t w, float* o) {
    const f32x2_t a = __builtin_amdgcn_cvt_pk_f32_fp8(w, false);
    const f32x2_t b = __builtin_amdgcn_cvt_pk_f32_fp8(w, true);
    o[0] = a[0];
    o[1] = a[1];
    o[2] = b[0];
    o[3] = b[1];
}


template <int NCH, bool INJ, int kRows>
__device__ __forceinline__ void down_body(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const uint16_t* __restrict__ Wi, const float* __restrict__ x,
                                          const float* __restrict__ scale, float* __restrict__ out, int ostride, float* __restrict__ inv_out, int D, int blk, bool write_inv,
                                          float eps, float alpha, int tok0, int tok1) {
    const int S = 4 * D;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    uint2 wq[INJ ? 1 : kRows][INJ ? 1 : NCH];
    uint32_t sb[INJ ? 1 : kRows][INJ ? 1 : NCH];
    uint4 wb[INJ ? kRows : 1][INJ ? NCH : 1];
    if constexpr (!INJ) {
        const uint8_t* wbase = Wq + static_cast<size_t>(blk) * kRows * S;
        const uint8_t* sbase = Wsc + static_cast<size_t>(blk) * kRows * (S / 32);
#pragma unroll
        for (int r = 0; r < kRows; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) {
                const int e = (i * kThreads + tid) * 8;
                wq[r][i] = *reinterpret_cast<const uint2*>(wbase + static_cast<size_t>(r) * S + e);
                sb[r][i] = sbase[static_cast<size_t>(r) * (S / 32) + (e >> 5)];
            }
    } else {
        const uint16_t* wbase = Wi + static_cast<size_t>(blk) * kRows * S;
#pragma unroll
        for (int r = 0; r < kRows; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) wb[r][i] = *reinterpret_cast<const uint4*>(wbase + static_cast<size_t>(r) * S + static_cast<size_t>(i * kThreads + tid) * 8);
    }

    __shared__ float red[kThreads / 32][4];
    __shared__ float inv_s[4];
    __shared__ float red2[kThreads / 32][kRows];
#pragma unroll 1
    for (int tok = tok0; tok < tok1; ++tok) {
    const float* xt = x + static_cast<size_t>(tok) * S;
#if !defined(__gfx1100__)
    float xv[NCH][8];
#endif
    float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < NCH; ++i) {
        const int e = (i * kThreads + tid) * 8;
        const float4 a = *reinterpret_cast<const float4*>(xt + e);
        const float4 b = *reinterpret_cast<const float4*>(xt + e + 4);
#if defined(__gfx1100__)
        float q = 0.f;
        q = fmaf(a.x, a.x, q); q = fmaf(a.y, a.y, q); q = fmaf(a.z, a.z, q); q = fmaf(a.w, a.w, q);
        q = fmaf(b.x, b.x, q); q = fmaf(b.y, b.y, q); q = fmaf(b.z, b.z, q); q = fmaf(b.w, b.w, q);
#else
        xv[i][0] = a.x; xv[i][1] = a.y; xv[i][2] = a.z; xv[i][3] = a.w;
        xv[i][4] = b.x; xv[i][5] = b.y; xv[i][6] = b.z; xv[i][7] = b.w;
        float q = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) q = fmaf(xv[i][j], xv[i][j], q);
#endif
        const int g = e / D;
#pragma unroll
        for (int k = 0; k < 4; ++k) ss[k] += (g == k) ? q : 0.f;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float v = warp_sum32(ss[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (tid < 4) {
        float t = 0.f;
        for (int w = 0; w < kThreads / 32; ++w) t += red[w][tid];
        const float inv = 1.f / sqrtf(t / static_cast<float>(D) + eps);
        inv_s[tid] = inv;
        if (write_inv) inv_out[tok * 4 + tid] = inv;
    }
    __syncthreads();

    float part[kRows];
#pragma unroll
    for (int r = 0; r < kRows; ++r) part[r] = 0.f;
#pragma unroll
    for (int i = 0; i < NCH; ++i) {
        const int e = (i * kThreads + tid) * 8;
        const float inv = inv_s[e / D];
        const float4 sa = *reinterpret_cast<const float4*>(scale + e);
        const float4 sc4 = *reinterpret_cast<const float4*>(scale + e + 4);
#if defined(__gfx1100__)
        const float4 a = *reinterpret_cast<const float4*>(xt + e);
        const float4 b = *reinterpret_cast<const float4*>(xt + e + 4);
        const float n[8] = {a.x * inv * sa.x, a.y * inv * sa.y, a.z * inv * sa.z, a.w * inv * sa.w,
                            b.x * inv * sc4.x, b.y * inv * sc4.y, b.z * inv * sc4.z, b.w * inv * sc4.w};
#else
        const float n[8] = {xv[i][0] * inv * sa.x, xv[i][1] * inv * sa.y, xv[i][2] * inv * sa.z, xv[i][3] * inv * sa.w,
                            xv[i][4] * inv * sc4.x, xv[i][5] * inv * sc4.y, xv[i][6] * inv * sc4.z, xv[i][7] * inv * sc4.w};
#endif
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            float s = 0.f;
            if constexpr (!INJ) {
                float wf[8];
                fp8x4(wq[r][i].x, wf);
                fp8x4(wq[r][i].y, wf + 4);
#pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(wf[j], n[j], s);
                part[r] = fmaf(s, ue8m0(sb[r][i]), part[r]);
            } else {
                const uint4 w4 = wb[r][i];
                const float wf[8] = {bf_lo(w4.x), bf_hi(w4.x), bf_lo(w4.y), bf_hi(w4.y), bf_lo(w4.z), bf_hi(w4.z), bf_lo(w4.w), bf_hi(w4.w)};
                s = part[r];
#pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(wf[j], n[j], s);
                part[r] = s;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kRows; ++r) {
        const float v = warp_sum32(part[r]);
        if (lane == 0) red2[warp][r] = v;
    }
    __syncthreads();
    if (tid < kRows) {
        float t = 0.f;
        for (int w = 0; w < kThreads / 32; ++w) t += red2[w][tid];
        out[static_cast<size_t>(tok) * ostride + blk * kRows + tid] = INJ ? apply_act<3>(alpha * t) : apply_act<1>(alpha * t);
    }
    }
}

template <int NCH, int kRows>
__global__ void
#if defined(__gfx1100__)
__launch_bounds__(kThreads, 2)
#else
__launch_bounds__(kThreads)
#endif
hc_down_fp8_k(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const uint16_t* __restrict__ Wi, const float* __restrict__ x,
              const float* __restrict__ scale, float* __restrict__ a_out, float* __restrict__ inj_out, float* __restrict__ inv_out,
              int D, int R, float eps, float alpha_d, float alpha_i, int T, int par) {
    const int down_blocks = R / kRows;
    const int t0 = par ? static_cast<int>(blockIdx.y) : 0, t1 = par ? t0 + 1 : T;
    if (static_cast<int>(blockIdx.x) < down_blocks)
        down_body<NCH, false, kRows>(Wq, Wsc, nullptr, x, scale, a_out, R, inv_out, D, blockIdx.x, blockIdx.x == 0, eps, alpha_d, t0, t1);
    else
        down_body<NCH, true, kRows>(nullptr, nullptr, Wi, x, scale, inj_out, 4, inv_out, D, blockIdx.x - down_blocks, false, eps, alpha_i, t0, t1);
}

#if defined(STARLIGHT_FN_CUDA_HCFP8)
#if defined(STARLIGHT_FN_CUDA_HCFP8)
__device__ __forceinline__ void hc_pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }
__device__ __forceinline__ void hc_pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;" ::: "memory"); }
#else
__device__ __forceinline__ void hc_pdl_wait() {}
__device__ __forceinline__ void hc_pdl_trigger() {}
#endif

template <int NCH, bool INJ, int ROWS>
__device__ __forceinline__ void down_body_lean(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const uint16_t* __restrict__ Wi, const float* __restrict__ x,
                                               const float* __restrict__ scale, float* __restrict__ out, int ostride, float* __restrict__ inv_out, int D, int blk, bool write_inv,
                                               float eps, float alpha, int tok, int fault) {
    const int S = 4 * D;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    uint2 wq[INJ ? 1 : ROWS][INJ ? 1 : NCH];
    uint32_t sb[INJ ? 1 : ROWS][INJ ? 1 : NCH];
    uint4 wb[INJ ? ROWS : 1][INJ ? NCH : 1];
    if constexpr (!INJ) {
        const uint8_t* wbase = Wq + static_cast<size_t>(blk) * ROWS * S;
        const uint8_t* sbase = Wsc + static_cast<size_t>(blk) * ROWS * (S / 32);
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) {
                const int e = (i * kThreads + tid) * 8;
                wq[r][i] = *reinterpret_cast<const uint2*>(wbase + static_cast<size_t>(r) * S + e);
                sb[r][i] = sbase[static_cast<size_t>(r) * (S / 32) + (e >> 5)];
            }
    } else {
        const uint16_t* wbase = Wi + static_cast<size_t>(blk) * ROWS * S;
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) wb[r][i] = *reinterpret_cast<const uint4*>(wbase + static_cast<size_t>(r) * S + static_cast<size_t>(i * kThreads + tid) * 8);
    }

    __shared__ float red[kThreads / 32][4];
    __shared__ float inv_s[4];
    __shared__ float red2[kThreads / 32][ROWS];
#if defined(STARLIGHT_FN_CUDA_HCFP8) && !defined(STARLIGHT_HC_PDL_NO_LAUNDER)
    if constexpr (!INJ) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) asm volatile("" ::"r"(wq[r][i].x), "r"(wq[r][i].y), "r"(sb[r][i]));
    } else {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) asm volatile("" ::"r"(wb[r][i].x), "r"(wb[r][i].y), "r"(wb[r][i].z), "r"(wb[r][i].w));
    }
#endif
    if (fault != 4) hc_pdl_wait();
#if defined(STARLIGHT_FN_CUDA_HCFP8) && !defined(STARLIGHT_HC_PDL_NO_LAUNDER)
    asm volatile("" : "+l"(x));
#endif
    const float* xt = x + static_cast<size_t>(tok) * S;
    const float* xd = fault == 2 && tok > 0 ? x + static_cast<size_t>(tok - 1) * S : xt;
    float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < NCH; ++i) {
        const int e = (i * kThreads + tid) * 8;
        const float4 a = *reinterpret_cast<const float4*>(xt + e);
        const float4 b = *reinterpret_cast<const float4*>(xt + e + 4);
        float q = 0.f;
        q = fmaf(a.x, a.x, q); q = fmaf(a.y, a.y, q); q = fmaf(a.z, a.z, q); q = fmaf(a.w, a.w, q);
        q = fmaf(b.x, b.x, q); q = fmaf(b.y, b.y, q); q = fmaf(b.z, b.z, q); q = fmaf(b.w, b.w, q);
        const int g = e / D;
#pragma unroll
        for (int k = 0; k < 4; ++k) ss[k] += (g == k) ? q : 0.f;
    }
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float v = warp_sum32(ss[k]);
        if (lane == 0) red[warp][k] = v;
    }
    __syncthreads();
    if (tid < 4) {
        float t = 0.f;
        for (int w = 0; w < kThreads / 32; ++w) t += red[w][tid];
        const float inv = 1.f / sqrtf(t / static_cast<float>(D) + eps);
        inv_s[tid] = inv;
        if (write_inv) inv_out[tok * 4 + tid] = inv;
    }
    __syncthreads();

    float part[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) part[r] = 0.f;
#pragma unroll
    for (int i = 0; i < NCH; ++i) {
        const int e = (i * kThreads + tid) * 8;
        const float inv = inv_s[e / D];
        const float4 a = *reinterpret_cast<const float4*>(xd + e);
        const float4 b = *reinterpret_cast<const float4*>(xd + e + 4);
        const float4 sa = *reinterpret_cast<const float4*>(scale + e);
        const float4 sc4 = *reinterpret_cast<const float4*>(scale + e + 4);
        const float n[8] = {a.x * inv * sa.x, a.y * inv * sa.y, a.z * inv * sa.z, a.w * inv * sa.w, b.x * inv * sc4.x, b.y * inv * sc4.y, b.z * inv * sc4.z, b.w * inv * sc4.w};
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            float s = 0.f;
            if constexpr (!INJ) {
                float wf[8];
                fp8x4(wq[r][i].x, wf);
                fp8x4(wq[r][i].y, wf + 4);
#pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(wf[j], n[j], s);
                part[r] = fmaf(s, ue8m0(sb[r][i]), part[r]);
            } else {
                const uint4 w4 = wb[r][i];
                const float wf[8] = {bf_lo(w4.x), bf_hi(w4.x), bf_lo(w4.y), bf_hi(w4.y), bf_lo(w4.z), bf_hi(w4.z), bf_lo(w4.w), bf_hi(w4.w)};
                s = part[r];
#pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(wf[j], n[j], s);
                part[r] = s;
            }
        }
    }
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const float v = warp_sum32(part[r]);
        if (lane == 0) red2[warp][r] = v;
    }
    __syncthreads();
    if (tid < ROWS) {
        float t = 0.f;
        if (fault == 1) {
            for (int w = kThreads / 32 - 1; w >= 0; --w) t += red2[w][tid];
        } else {
            for (int w = 0; w < kThreads / 32; ++w) t += red2[w][tid];
        }
        out[static_cast<size_t>(tok) * ostride + blk * ROWS + tid] = INJ ? (fault == 3 ? apply_act<1>(alpha * t) : apply_act<3>(alpha * t)) : apply_act<1>(alpha * t);
    }
}

#if defined(STARLIGHT_FN_CUDA_HCFP8)
#define HC_DOWN2_BOUNDS __launch_bounds__(kThreads, 2)
#else
#ifndef HC_TUNE_DOWN_WAVES
#define HC_TUNE_DOWN_WAVES 8
#endif
#define HC_DOWN2_BOUNDS __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(HC_TUNE_DOWN_WAVES)))
#endif
template <int NCH, int kRows>
__global__ void HC_DOWN2_BOUNDS hc_down_fp8_v2_k(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const uint16_t* __restrict__ Wi, const float* __restrict__ x,
                                                                const float* __restrict__ scale, float* __restrict__ a_out, float* __restrict__ inj_out, float* __restrict__ inv_out,
                                                                int D, int R, float eps, float alpha_d, float alpha_i, int fault) {
    const int down_blocks = R / kRows;
    const int tok = static_cast<int>(blockIdx.y);
    hc_pdl_trigger();
    if (static_cast<int>(blockIdx.x) < down_blocks)
        down_body_lean<NCH, false, kRows>(Wq, Wsc, nullptr, x, scale, a_out, R, inv_out, D, blockIdx.x, blockIdx.x == 0, eps, alpha_d, tok, fault);
    else
        down_body_lean<NCH, true, 1>(nullptr, nullptr, Wi, x, scale, inj_out, 4, inv_out, D, blockIdx.x - down_blocks, false, eps, alpha_i, tok, fault);
}

template <int NCH, bool INJ, int ROWS>
__device__ __forceinline__ void down_body_tf(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const uint16_t* __restrict__ Wi, const float* __restrict__ x,
                                             const float* __restrict__ scale, float* __restrict__ out, int ostride, float* __restrict__ inv_out, int D, int blk, bool write_inv,
                                             float eps, float alpha, int tok0, int ntok, int fault) {
    const int S = 4 * D;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    uint2 wq[INJ ? 1 : ROWS][INJ ? 1 : NCH];
    uint32_t sb[INJ ? 1 : ROWS][INJ ? 1 : NCH];
    uint4 wb[INJ ? ROWS : 1][INJ ? NCH : 1];
    if constexpr (!INJ) {
        const uint8_t* wbase = Wq + static_cast<size_t>(blk) * ROWS * S;
        const uint8_t* sbase = Wsc + static_cast<size_t>(blk) * ROWS * (S / 32);
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) {
                const int e = (i * kThreads + tid) * 8;
                wq[r][i] = *reinterpret_cast<const uint2*>(wbase + static_cast<size_t>(r) * S + e);
                sb[r][i] = sbase[static_cast<size_t>(r) * (S / 32) + (e >> 5)];
            }
    } else {
        const uint16_t* wbase = Wi + static_cast<size_t>(blk) * ROWS * S;
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) wb[r][i] = *reinterpret_cast<const uint4*>(wbase + static_cast<size_t>(r) * S + static_cast<size_t>(i * kThreads + tid) * 8);
    }
    __shared__ float red[kThreads / 32][4];
    __shared__ float inv_s[4];
    __shared__ float red2[kThreads / 32][ROWS];
#if defined(STARLIGHT_FN_CUDA_HCFP8) && !defined(STARLIGHT_HC_PDL_NO_LAUNDER)
    if constexpr (!INJ) {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) asm volatile("" ::"r"(wq[r][i].x), "r"(wq[r][i].y), "r"(sb[r][i]));
    } else {
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int i = 0; i < NCH; ++i) asm volatile("" ::"r"(wb[r][i].x), "r"(wb[r][i].y), "r"(wb[r][i].z), "r"(wb[r][i].w));
    }
#endif
    if (fault != 4) hc_pdl_wait();
#if defined(STARLIGHT_FN_CUDA_HCFP8) && !defined(STARLIGHT_HC_PDL_NO_LAUNDER)
    asm volatile("" : "+l"(x));
#endif
    const int nt = (fault == 5 && ntok > 1) ? ntok - 1 : ntok;
#pragma unroll 1
    for (int tt = 0; tt < nt; ++tt) {
        const int tok = tok0 + tt;
        const float* xt = x + static_cast<size_t>(tok) * S;
        const float* xd = fault == 2 && tok > 0 ? x + static_cast<size_t>(tok - 1) * S : xt;
        float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < NCH; ++i) {
            const int e = (i * kThreads + tid) * 8;
            const float4 a = *reinterpret_cast<const float4*>(xt + e);
            const float4 b = *reinterpret_cast<const float4*>(xt + e + 4);
            float q = 0.f;
            q = fmaf(a.x, a.x, q); q = fmaf(a.y, a.y, q); q = fmaf(a.z, a.z, q); q = fmaf(a.w, a.w, q);
            q = fmaf(b.x, b.x, q); q = fmaf(b.y, b.y, q); q = fmaf(b.z, b.z, q); q = fmaf(b.w, b.w, q);
            const int g = e / D;
#pragma unroll
            for (int k = 0; k < 4; ++k) ss[k] += (g == k) ? q : 0.f;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = warp_sum32(ss[k]);
            if (lane == 0) red[warp][k] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float t = 0.f;
            for (int w = 0; w < kThreads / 32; ++w) t += red[w][tid];
            const float inv = 1.f / sqrtf(t / static_cast<float>(D) + eps);
            inv_s[tid] = inv;
            if (write_inv) inv_out[tok * 4 + tid] = inv;
        }
        __syncthreads();
        float part[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) part[r] = 0.f;
#pragma unroll
        for (int i = 0; i < NCH; ++i) {
            const int e = (i * kThreads + tid) * 8;
            const float inv = inv_s[e / D];
            const float4 a = *reinterpret_cast<const float4*>(xd + e);
            const float4 b = *reinterpret_cast<const float4*>(xd + e + 4);
            const float4 sa = *reinterpret_cast<const float4*>(scale + e);
            const float4 sc4 = *reinterpret_cast<const float4*>(scale + e + 4);
            const float n[8] = {a.x * inv * sa.x, a.y * inv * sa.y, a.z * inv * sa.z, a.w * inv * sa.w, b.x * inv * sc4.x, b.y * inv * sc4.y, b.z * inv * sc4.z, b.w * inv * sc4.w};
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                float s = 0.f;
                if constexpr (!INJ) {
                    float wf[8];
                    fp8x4(wq[r][i].x, wf);
                    fp8x4(wq[r][i].y, wf + 4);
#pragma unroll
                    for (int j = 0; j < 8; ++j) s = fmaf(wf[j], n[j], s);
                    part[r] = fmaf(s, ue8m0(sb[r][i]), part[r]);
                } else {
                    const uint4 w4 = wb[r][i];
                    const float wf[8] = {bf_lo(w4.x), bf_hi(w4.x), bf_lo(w4.y), bf_hi(w4.y), bf_lo(w4.z), bf_hi(w4.z), bf_lo(w4.w), bf_hi(w4.w)};
                    s = part[r];
#pragma unroll
                    for (int j = 0; j < 8; ++j) s = fmaf(wf[j], n[j], s);
                    part[r] = s;
                }
            }
        }
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float v = warp_sum32(part[r]);
            if (lane == 0) red2[warp][r] = v;
        }
        __syncthreads();
        if (tid < ROWS) {
            float t = 0.f;
            if (fault == 1) {
                for (int w = kThreads / 32 - 1; w >= 0; --w) t += red2[w][tid];
            } else {
                for (int w = 0; w < kThreads / 32; ++w) t += red2[w][tid];
            }
            out[static_cast<size_t>(tok) * ostride + blk * ROWS + tid] = INJ ? (fault == 3 ? apply_act<1>(alpha * t) : apply_act<3>(alpha * t)) : apply_act<1>(alpha * t);
        }
    }
}

template <int NCH, int kRows, int TT, int MINB = 2>
__global__ void __launch_bounds__(kThreads, MINB) hc_down_fp8_tf_k(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const uint16_t* __restrict__ Wi, const float* __restrict__ x,
                                                                const float* __restrict__ scale, float* __restrict__ a_out, float* __restrict__ inj_out, float* __restrict__ inv_out,
                                                                int D, int R, float eps, float alpha_d, float alpha_i, int T, int fault) {
    const int down_blocks = R / kRows;
    const int tok0 = static_cast<int>(blockIdx.y) * TT;
    const int ntok = min(TT, T - tok0);
    hc_pdl_trigger();
    if (static_cast<int>(blockIdx.x) < down_blocks)
        down_body_tf<NCH, false, kRows>(Wq, Wsc, nullptr, x, scale, a_out, R, inv_out, D, blockIdx.x, blockIdx.x == 0, eps, alpha_d, tok0, ntok, fault);
    else
        down_body_tf<NCH, true, 1>(nullptr, nullptr, Wi, x, scale, inj_out, 4, inv_out, D, blockIdx.x - down_blocks, false, eps, alpha_i, tok0, ntok, fault);
}
#endif


template <int RANK>
__global__ void __launch_bounds__(128) hc_up_fp8_k(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const float* __restrict__ a_in, const float* __restrict__ x,
                                                   const float* __restrict__ scale, const float* __restrict__ inv_in, float* __restrict__ mixed, int D, int T, int par) {
    static_assert(RANK % 64 == 0 && RANK <= 512, "hc_up_fp8_k: rank must be a multiple of 64 (8 lanes x 8-element chunks)");
    constexpr int PER = RANK / 8;
    constexpr int NQ = PER / 8;
    constexpr int NB = RANK / 32;
    extern __shared__ __align__(16) float a_sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + warp;
    const int s = lane >> 3, j = lane & 7;
    const size_t row = static_cast<size_t>(s) * D + c;
    const uint8_t* wp = Wq + row * RANK + static_cast<size_t>(j) * PER;
    const uint8_t* sp = Wsc + row * NB;
    uint2 wq[NQ];
    uint32_t sb[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        wq[q] = *reinterpret_cast<const uint2*>(wp + q * 8);
        sb[q] = sp[(j * PER + q * 8) >> 5];
    }
    const float sc = scale[row];
    const int t0 = par ? static_cast<int>(blockIdx.y) : 0, t1 = par ? t0 + 1 : T;
    for (int i = threadIdx.x; i < (t1 - t0) * (RANK / 4); i += blockDim.x) reinterpret_cast<float4*>(a_sm)[i] = reinterpret_cast<const float4*>(a_in + static_cast<size_t>(t0) * RANK)[i];
    __syncthreads();
#pragma unroll 1
    for (int tok = t0; tok < t1; ++tok) {
    const float xs = x[static_cast<size_t>(tok) * 4 * D + row], inv = inv_in[tok * 4 + s];
    const float* as = a_sm + (tok - t0) * RANK;
    float acc = 0.f;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const float4 a0 = *reinterpret_cast<const float4*>(as + j * PER + q * 8);
        const float4 a1 = *reinterpret_cast<const float4*>(as + j * PER + q * 8 + 4);
        float wf[8];
        fp8x4(wq[q].x, wf);
        fp8x4(wq[q].y, wf + 4);
        float d = 0.f;
        d = fmaf(wf[0], a0.x, d);
        d = fmaf(wf[1], a0.y, d);
        d = fmaf(wf[2], a0.z, d);
        d = fmaf(wf[3], a0.w, d);
        d = fmaf(wf[4], a1.x, d);
        d = fmaf(wf[5], a1.y, d);
        d = fmaf(wf[6], a1.z, d);
        d = fmaf(wf[7], a1.w, d);
        acc = fmaf(d, ue8m0(sb[q]), acc);
    }
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    float p = apply_act<2>(acc) * (xs * inv * sc);
    p += __shfl_xor_sync(0xffffffffu, p, 8);
    p += __shfl_xor_sync(0xffffffffu, p, 16);
    if (lane == 0) mixed[static_cast<size_t>(tok) * D + c] = 0.25f * p;
    }
}

struct Q81 {
    __half d;
    __half s;
    int8_t qs[32];
};
static_assert(sizeof(Q81) == 36, "Q8_1 block layout is half2 ds + 32 x int8 (kernels.cu Q81Block)");

__device__ __forceinline__ float q81_finite(float v) { return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v; }
__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

template <int RANK>
__global__ void __launch_bounds__(512) hc_up_fp8_q8_k(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const float* __restrict__ a_in, const float* __restrict__ x,
                                                      const float* __restrict__ scale, const float* __restrict__ inv_in, float* __restrict__ mixed, Q81* __restrict__ q8, int D, int T, int par) {
    static_assert(RANK % 64 == 0 && RANK <= 512, "hc_up_fp8_q8_k: rank must be a multiple of 64 (8 lanes x 8-element chunks)");
    constexpr int PER = RANK / 8;
    constexpr int NQ = PER / 8;
    constexpr int NB = RANK / 32;
    extern __shared__ __align__(16) float a_sm[];
    __shared__ float col_sm[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = lane >> 3, j = lane & 7;
    uint2 wq[2][NQ];
    uint32_t sb[2][NQ];
    float sc[2];
    size_t row[2];
#pragma unroll
    for (int cc = 0; cc < 2; ++cc) {
        const int c = blockIdx.x * 32 + cc * 16 + warp;
        row[cc] = static_cast<size_t>(s) * D + c;
        const uint8_t* wp = Wq + row[cc] * RANK + static_cast<size_t>(j) * PER;
        const uint8_t* sp = Wsc + row[cc] * NB;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            wq[cc][q] = *reinterpret_cast<const uint2*>(wp + q * 8);
            sb[cc][q] = sp[(j * PER + q * 8) >> 5];
        }
        sc[cc] = scale[row[cc]];
    }
    const int t0 = par ? static_cast<int>(blockIdx.y) : 0, t1 = par ? t0 + 1 : T;
    for (int i = threadIdx.x; i < (t1 - t0) * (RANK / 4); i += blockDim.x) reinterpret_cast<float4*>(a_sm)[i] = reinterpret_cast<const float4*>(a_in + static_cast<size_t>(t0) * RANK)[i];
    __syncthreads();
#pragma unroll 1
    for (int tok = t0; tok < t1; ++tok) {
        const float inv = inv_in[tok * 4 + s];
        const float* as = a_sm + (tok - t0) * RANK;
#pragma unroll
        for (int cc = 0; cc < 2; ++cc) {
            const float xs = x[static_cast<size_t>(tok) * 4 * D + row[cc]];
            float acc = 0.f;
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const float4 a0 = *reinterpret_cast<const float4*>(as + j * PER + q * 8);
                const float4 a1 = *reinterpret_cast<const float4*>(as + j * PER + q * 8 + 4);
                float wf[8];
                fp8x4(wq[cc][q].x, wf);
                fp8x4(wq[cc][q].y, wf + 4);
                float d = 0.f;
                d = fmaf(wf[0], a0.x, d);
                d = fmaf(wf[1], a0.y, d);
                d = fmaf(wf[2], a0.z, d);
                d = fmaf(wf[3], a0.w, d);
                d = fmaf(wf[4], a1.x, d);
                d = fmaf(wf[5], a1.y, d);
                d = fmaf(wf[6], a1.z, d);
                d = fmaf(wf[7], a1.w, d);
                acc = fmaf(d, ue8m0(sb[cc][q]), acc);
            }
            acc += __shfl_xor_sync(0xffffffffu, acc, 1);
            acc += __shfl_xor_sync(0xffffffffu, acc, 2);
            acc += __shfl_xor_sync(0xffffffffu, acc, 4);
            float p = apply_act<2>(acc) * (xs * inv * sc[cc]);
            p += __shfl_xor_sync(0xffffffffu, p, 8);
            p += __shfl_xor_sync(0xffffffffu, p, 16);
            if (lane == 0) col_sm[cc * 16 + warp] = 0.25f * p;
        }
        __syncthreads();
        if (warp == 0) {
            const float v = col_sm[lane];
            const size_t e = static_cast<size_t>(tok) * D + blockIdx.x * 32 + lane;
            mixed[e] = v;
            const float amax = warp_max32(fabsf(v));
            const float sum = warp_sum32(v);
            const float d = q81_finite(__fdiv_rn(amax, 127.0f));
            float q = 0.0f;
            if (amax != 0.0f) q = fminf(127.0f, fmaxf(-127.0f, roundf(__fdiv_rn(v, d))));
            Q81& b = q8[e >> 5];
            b.qs[e & 31] = static_cast<int8_t>(q);
            if (lane == 0) {
                b.d = __float2half(d);
                b.s = __float2half(q81_finite(sum));
            }
        }
        __syncthreads();
    }
}

#if defined(STARLIGHT_FN_CUDA_HCFP8)
constexpr int kHcUpPad = 4;
constexpr size_t hc_up_smem_bytes(int T) { return static_cast<size_t>(T) * 8 * (320 / 8 + kHcUpPad) * sizeof(float); }
#endif
#if defined(STARLIGHT_FN_CUDA_HCFP8)
template <int RANK, int NW, int CPW, bool Q8, bool NOWAIT = false, int TM = kMaxT, int MINB = ((NW == 8 && TM <= 4) ? 2 : 1)>
#else
template <int RANK, int NW, int CPW, bool Q8>
#endif
__global__ void
#if defined(STARLIGHT_FN_CUDA_HCFP8)
__launch_bounds__(NW * 32, MINB)
#else
__launch_bounds__(NW * 32)
#endif
hc_up_fp8_v2_k(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const float* __restrict__ a_in, const float* __restrict__ x,
                                                          const float* __restrict__ scale, const float* __restrict__ inv_in, float* __restrict__ mixed, Q81* __restrict__ q8, int D, int T) {
    static_assert(RANK % 64 == 0 && RANK <= 512, "hc_up_fp8_v2_k: rank must be a multiple of 64 (8 lanes x 8-element chunks)");
    static_assert(!Q8 || NW * CPW == 32, "hc_up_fp8_v2_k: a Q8_1 block is 32 columns");
#if !defined(STARLIGHT_FN_CUDA_HCFP8)
    constexpr int TM = kMaxT;
#endif
    static_assert(TM >= 1 && TM <= kMaxT, "hc_up_fp8_v2_k: TM is the widest window of this instantiation");
    constexpr int PER = RANK / 8;
    constexpr int NQ = PER / 8;
    constexpr int NB = RANK / 32;
    extern __shared__ __align__(16) float a_sm[];
    __shared__ float col_sm[Q8 ? TM : 1][Q8 ? 32 : 1];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int s = lane >> 3, j = lane & 7;
    uint2 wq[CPW][NQ];
    uint32_t sb[CPW][NQ];
    float sc[CPW];
    size_t row[CPW];
#pragma unroll
    for (int cc = 0; cc < CPW; ++cc) {
        const int c = blockIdx.x * (NW * CPW) + cc * NW + warp;
        row[cc] = static_cast<size_t>(s) * D + c;
        const uint8_t* wp = Wq + row[cc] * RANK + static_cast<size_t>(j) * PER;
        const uint8_t* sp = Wsc + row[cc] * NB;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            wq[cc][q] = *reinterpret_cast<const uint2*>(wp + q * 8);
            sb[cc][q] = sp[(j * PER + q * 8) >> 5];
        }
        sc[cc] = scale[row[cc]];
    }
#if defined(STARLIGHT_FN_CUDA_HCFP8)
    hc_pdl_trigger();
    if constexpr (!NOWAIT) hc_pdl_wait();
#if !defined(STARLIGHT_HC_PDL_NO_LAUNDER)
    asm volatile("" : "+l"(a_in), "+l"(x), "+l"(inv_in));
#endif
#endif
    float xsv[TM][CPW];
    float invv[TM];
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (i < T) {
            invv[i] = inv_in[i * 4 + s];
#pragma unroll
            for (int cc = 0; cc < CPW; ++cc) xsv[i][cc] = x[static_cast<size_t>(i) * 4 * D + row[cc]];
        }
    }
#if defined(STARLIGHT_FN_CUDA_HCFP8)
    constexpr int GS = PER + kHcUpPad;
    constexpr int TS = 8 * GS;
    for (int i = threadIdx.x; i < T * (RANK / 4); i += NW * 32) {
        const int tk = i / (RANK / 4), e = (i - tk * (RANK / 4)) * 4, g = e / PER;
        *reinterpret_cast<float4*>(a_sm + tk * TS + g * GS + (e - g * PER)) = reinterpret_cast<const float4*>(a_in)[i];
    }
#endif
#if !defined(STARLIGHT_FN_CUDA_HCFP8)
    for (int i = threadIdx.x; i < T * (RANK / 4); i += NW * 32) reinterpret_cast<float4*>(a_sm)[i] = reinterpret_cast<const float4*>(a_in)[i];
#endif
    __syncthreads();
    float acc[TM][CPW];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int cc = 0; cc < CPW; ++cc) acc[i][cc] = 0.f;
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        float wf[CPW][8];
#pragma unroll
        for (int cc = 0; cc < CPW; ++cc) {
            fp8x4(wq[cc][q].x, wf[cc]);
            fp8x4(wq[cc][q].y, wf[cc] + 4);
        }
#pragma unroll
        for (int i = 0; i < TM; ++i) {
            if (i < T) {
#if defined(STARLIGHT_FN_CUDA_HCFP8)
                const float* as = a_sm + i * TS;
                const float4 a0 = *reinterpret_cast<const float4*>(as + j * GS + q * 8);
                const float4 a1 = *reinterpret_cast<const float4*>(as + j * GS + q * 8 + 4);
#else
                const float* as = a_sm + i * RANK;
                const float4 a0 = *reinterpret_cast<const float4*>(as + j * PER + q * 8);
                const float4 a1 = *reinterpret_cast<const float4*>(as + j * PER + q * 8 + 4);
#endif
#pragma unroll
                for (int cc = 0; cc < CPW; ++cc) {
                    float d = 0.f;
                    d = fmaf(wf[cc][0], a0.x, d);
                    d = fmaf(wf[cc][1], a0.y, d);
                    d = fmaf(wf[cc][2], a0.z, d);
                    d = fmaf(wf[cc][3], a0.w, d);
                    d = fmaf(wf[cc][4], a1.x, d);
                    d = fmaf(wf[cc][5], a1.y, d);
                    d = fmaf(wf[cc][6], a1.z, d);
                    d = fmaf(wf[cc][7], a1.w, d);
                    acc[i][cc] = fmaf(d, ue8m0(sb[cc][q]), acc[i][cc]);
                }
            }
        }
    }
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        if (i < T) {
#pragma unroll
            for (int cc = 0; cc < CPW; ++cc) {
                float a = acc[i][cc];
                a += __shfl_xor_sync(0xffffffffu, a, 1);
                a += __shfl_xor_sync(0xffffffffu, a, 2);
                a += __shfl_xor_sync(0xffffffffu, a, 4);
                float p = apply_act<2>(a) * (xsv[i][cc] * invv[i] * sc[cc]);
#ifdef HC_UPV2_FALSIFIER
                p *= 1.0000002f;
#endif
                p += __shfl_xor_sync(0xffffffffu, p, 8);
                p += __shfl_xor_sync(0xffffffffu, p, 16);
                if (lane == 0) {
                    if constexpr (Q8) col_sm[i][cc * NW + warp] = 0.25f * p;
                    else mixed[static_cast<size_t>(i) * D + blockIdx.x * (NW * CPW) + cc * NW + warp] = 0.25f * p;
                }
            }
        }
    }
    if constexpr (Q8) {
        __syncthreads();
        for (int tok = warp; tok < T; tok += NW) {
            const float v = col_sm[tok][lane];
            const size_t e = static_cast<size_t>(tok) * D + blockIdx.x * 32 + lane;
            mixed[e] = v;
            const float amax = warp_max32(fabsf(v));
            const float sum = warp_sum32(v);
            const float d = q81_finite(__fdiv_rn(amax, 127.0f));
            float q = 0.0f;
            if (amax != 0.0f) q = fminf(127.0f, fmaxf(-127.0f, roundf(__fdiv_rn(v, d))));
            Q81& b = q8[e >> 5];
            b.qs[e & 31] = static_cast<int8_t>(q);
            if (lane == 0) {
                b.d = __float2half(d);
                b.s = __float2half(q81_finite(sum));
            }
        }
    }
}


template <int ACT>
__global__ void __launch_bounds__(128) gemv_fp8blk_k(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, const float* __restrict__ x, float* __restrict__ y, int n_in,
                                                     int n_out, int T, float alpha) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    float acc[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) acc[t] = 0.f;
    const uint8_t* wr = Wq + static_cast<size_t>(r) * n_in;
    const uint8_t* sr = Wsc + static_cast<size_t>(r) * (n_in >> 5);
    for (int i = lane * 16; i < n_in; i += 512) {
        const uint4 w4 = *reinterpret_cast<const uint4*>(wr + i);
        const float sc = ue8m0(sr[i >> 5]);
        float wf[16];
        fp8x4(w4.x, wf);
        fp8x4(w4.y, wf + 4);
        fp8x4(w4.z, wf + 8);
        fp8x4(w4.w, wf + 12);
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < T) {
                const float4* xp = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * n_in + i);
                const float4 a0 = xp[0], a1 = xp[1], a2 = xp[2], a3 = xp[3];
                float d = 0.f;
                d = fmaf(wf[0], a0.x, d);  d = fmaf(wf[1], a0.y, d);  d = fmaf(wf[2], a0.z, d);   d = fmaf(wf[3], a0.w, d);
                d = fmaf(wf[4], a1.x, d);  d = fmaf(wf[5], a1.y, d);  d = fmaf(wf[6], a1.z, d);   d = fmaf(wf[7], a1.w, d);
                d = fmaf(wf[8], a2.x, d);  d = fmaf(wf[9], a2.y, d);  d = fmaf(wf[10], a2.z, d);  d = fmaf(wf[11], a2.w, d);
                d = fmaf(wf[12], a3.x, d); d = fmaf(wf[13], a3.y, d); d = fmaf(wf[14], a3.z, d);  d = fmaf(wf[15], a3.w, d);
                acc[t] = fmaf(d, sc, acc[t]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        if (t < T) {
            const float v = warp_sum32(acc[t]);
            if (lane == 0) y[static_cast<size_t>(t) * n_out + r] = apply_act<ACT>(alpha * v);
        }
    }
}

__global__ void __launch_bounds__(256) dequant_fp8blk_bf16_k(const uint8_t* __restrict__ Wq, const uint8_t* __restrict__ Wsc, uint16_t* __restrict__ out, size_t n16) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n16) return;
    const size_t e = i * 16;
    const uint4 w4 = *reinterpret_cast<const uint4*>(Wq + e);
    const float sc = ue8m0(Wsc[e >> 5]);
    float wf[16];
    fp8x4(w4.x, wf);
    fp8x4(w4.y, wf + 4);
    fp8x4(w4.z, wf + 8);
    fp8x4(w4.w, wf + 12);
    uint32_t o[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) o[k] = (__float_as_uint(wf[2 * k] * sc) >> 16) | (__float_as_uint(wf[2 * k + 1] * sc) & 0xffff0000u);
    uint4* dst = reinterpret_cast<uint4*>(out + e);
    dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
    dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
}

__global__ void fp8_decode_table_k(float* out) {
    const uint32_t c = threadIdx.x;
    const f32x2_t a = __builtin_amdgcn_cvt_pk_f32_fp8(c, false);
    out[c] = a[0];
}

}

static int g_hc_rows_override = -1;
void hc_fp8_set_rows(int rows) { g_hc_rows_override = rows; }
static int hc_fp8_rows_mode() {
    if (g_hc_rows_override > 0) return g_hc_rows_override;
#if defined(STARLIGHT_FN_CUDA_HCFP8)
    static const int m = [] { const char* e = std::getenv("STARLIGHT_FN_HC_ROWS"); return (e && e[0] == '2') ? 2 : 4; }();
#else
    static const int m = [] { const char* e = std::getenv("STARLIGHT_FN_HC_ROWS"); return (e && e[0] == '4') ? 4 : 2; }();
#endif
    return m;
}
static int g_hc_par_override = -1;
void hc_fp8_set_par(int mode) { g_hc_par_override = mode; }
static int hc_fp8_par_mode() {
    if (g_hc_par_override >= 0) return g_hc_par_override;
    static const int m = [] { const char* e = std::getenv("STARLIGHT_FN_HC_PAR"); return (e && e[0] == '0') ? 0 : 1; }();
    return m;
}

#if defined(STARLIGHT_FN_CUDA_HCFP8)
static int g_hc_down2_override = -1;
void hc_fp8_set_down2(int mode) { g_hc_down2_override = mode; }
static int hc_fp8_down2_mode() {
    if (g_hc_down2_override >= 0) return g_hc_down2_override;
    static const int m = [] { const char* e = std::getenv("STARLIGHT_FN_HC_DOWN2"); return (e && e[0] == '0') ? 0 : 1; }();
    return m;
}
#endif
#if defined(STARLIGHT_FN_CUDA_HCFP8)
static int hc_fp8_fault() {
    static const int f = [] { const char* e = std::getenv("STARLIGHT_HC_FAULT"); return e ? std::atoi(e) : 0; }();
    return f;
}
#endif
#if defined(STARLIGHT_FN_CUDA_HCFP8)
static int g_hc_uptm_override = -1;
void hc_fp8_set_uptm(int mode) { g_hc_uptm_override = mode; }
static int hc_fp8_uptm_mode() {
    if (g_hc_uptm_override >= 0) return g_hc_uptm_override;
    static const int m = [] { const char* e = std::getenv("STARLIGHT_FN_HC_UPTM"); return (e && e[0] == '0') ? 0 : 1; }();
    return m;
}
#endif
#if defined(STARLIGHT_FN_CUDA_HCFP8)
static int g_hc_pdl_override = -1;
void hc_fp8_set_pdl(int mode) { g_hc_pdl_override = mode; }
static int hc_fp8_pdl_mode() {
    if (g_hc_pdl_override >= 0) return g_hc_pdl_override;
    static const int m = [] { const char* e = std::getenv("STARLIGHT_FN_HC_PDL"); return (e && e[0] == '0') ? 0 : (e && e[0] == '2') ? 2 : 1; }();
    return m;
}
template <typename... KArgs, typename... Args>
static void hc_launch(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, hipStream_t s, Args... args) {
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = s;
    cfg.attrs = at;
    cfg.numAttrs = hc_fp8_pdl_mode() > 0 ? 1 : 0;
    if (cudaLaunchKernelEx(&cfg, kern, args...) != cudaSuccess) std::abort();
}
#endif

#if defined(STARLIGHT_FN_CUDA_HCFP8)
static int hc_fp8_sms() {
    static std::atomic<int> cache[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        if (cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return 0;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v;
}
static int g_hc_tf_override = -1;
void hc_fp8_set_tf(int mode) { g_hc_tf_override = mode; }
static int hc_fp8_tf_mode() {
    if (g_hc_tf_override >= 0) return g_hc_tf_override;
    static const int m = [] { const char* e = std::getenv("STARLIGHT_FN_HC_TF"); return e && e[0] == '0' ? 0 : (e && e[0] == '1') ? 1 : -1; }();
    if (m >= 0) return m;
    const int sms = hc_fp8_sms();
    return sms > 0 && sms <= 40 ? 1 : 0;
}
static std::atomic<unsigned long long> g_hc_tf_down_launches{0}, g_hc_tf_up_launches{0};
unsigned long long hc_fp8_tf_launches(int which) { return (which == 0 ? g_hc_tf_down_launches : g_hc_tf_up_launches).load(std::memory_order_relaxed); }
static int hc_fp8_tf_fault() {
    static const int f = [] { const char* e = std::getenv("STARLIGHT_HC_TF_FAULT"); return e ? std::atoi(e) : 0; }();
    return f;
}
#endif

static int g_hc_upv2_override = -1;
void hc_fp8_set_upv2(int mode) { g_hc_upv2_override = mode; }
static int hc_fp8_upv2_mode() {
    if (g_hc_upv2_override >= 0) return g_hc_upv2_override;
    static const int m = [] { const char* e = std::getenv("STARLIGHT_FN_HC_UPV2"); return (e && e[0] == '0') ? 0 : 1; }();
    return m;
}


bool hc_pre_fused_fp8(const uint8_t* Wdq, const uint8_t* Wds, const uint8_t* Wuq, const uint8_t* Wus, const uint16_t* Wi, const float* scale, const float* x, float* mixed,
                      float* inj, float* a_scratch, float* inv_scratch, int T, int D, int R, float eps, float alpha_d, float alpha_i, hipStream_t s, void* q8, int part) {
    const int S = 4 * D;
    auto aligned = [](const void* p, unsigned a) { return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0; };
    const int rows = hc_fp8_rows_mode();
    if (T < 1 || T > kMaxT || D <= 0 || (D & 7) || (D % 4) || S % 2048 || S / 2048 != 5 || R != 320 || (R % rows) || (Wi && (4 % rows))) return false;
    if (!aligned(Wdq, 8) || !aligned(Wuq, 8) || !aligned(scale, 16) || !aligned(x, 16) || !aligned(a_scratch, 16) || (Wi && !aligned(Wi, 16))) return false;
    if (q8 && ((D & 31) || !aligned(q8, 4))) return false;
    const int blocks = R / rows + (Wi ? 4 / rows : 0);
    const int par = hc_fp8_par_mode() > 0 && T > 1 ? 1 : 0;
    const int par_down = g_hc_par_override >= 0 ? par : 0;
#if defined(STARLIGHT_FN_CUDA_HCFP8)
    const bool tf = hc_fp8_tf_mode() > 0 && hc_fp8_down2_mode() > 0 && hc_fp8_pdl_mode() != 2 && hc_fp8_upv2_mode() > 0 && (R % 5) == 0;
#endif
    if (part & 1) {
#if defined(STARLIGHT_FN_CUDA_HCFP8)
        if (tf) {
            hc_launch(hc_down_fp8_tf_k<5, 5, kMaxT>, dim3(R / 5 + (Wi ? 4 : 0), 1), dim3(kThreads), 0, s, Wdq, Wds, Wi, x, scale, a_scratch, inj, inv_scratch, D, R, eps, alpha_d, alpha_i, T, hc_fp8_tf_fault());
            g_hc_tf_down_launches.fetch_add(1, std::memory_order_relaxed);
            if (hipGetLastError() != hipSuccess) std::abort();
        } else if (hc_fp8_down2_mode() > 0) {
            hc_launch(hc_down_fp8_v2_k<5, 4>, dim3(R / 4 + (Wi ? 4 : 0), T), dim3(kThreads), 0, s, Wdq, Wds, Wi, x, scale, a_scratch, inj, inv_scratch, D, R, eps, alpha_d, alpha_i,
                      hc_fp8_pdl_mode() == 2 ? 4 : hc_fp8_fault());
            if (hipGetLastError() != hipSuccess) std::abort();
        } else
#endif
        {
        if (rows == 4) hc_down_fp8_k<5, 4><<<dim3(blocks, par_down ? T : 1), kThreads, 0, s>>>(Wdq, Wds, Wi, x, scale, a_scratch, inj, inv_scratch, D, R, eps, alpha_d, alpha_i, T, par_down);
        else hc_down_fp8_k<5, 2><<<dim3(blocks, par_down ? T : 1), kThreads, 0, s>>>(Wdq, Wds, Wi, x, scale, a_scratch, inj, inv_scratch, D, R, eps, alpha_d, alpha_i, T, par_down);
        if (hipGetLastError() != hipSuccess) std::abort();
        }
    }
    if (!(part & 2)) return true;
    if (hc_fp8_upv2_mode() > 0) {
#if defined(STARLIGHT_FN_CUDA_HCFP8)
        const size_t smem2 = hc_up_smem_bytes(T);
#else
        const size_t smem2 = static_cast<size_t>(T) * 320 * sizeof(float);
#endif
#if defined(STARLIGHT_FN_CUDA_HCFP8)
        if (hc_fp8_pdl_mode() == 2) {
            if (q8) hc_launch(hc_up_fp8_v2_k<320, 8, 4, true, true>, dim3(D / 32), dim3(256), smem2, s, Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(q8), D, T);
            else hc_launch(hc_up_fp8_v2_k<320, 4, 2, false, true>, dim3(D / 8), dim3(128), smem2, s, Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(nullptr), D, T);
        } else if (q8) {
            const int tm = hc_fp8_uptm_mode() > 0 ? (hc_fp8_fault() == 5 ? 2 : (T <= 2 ? 2 : (T <= 4 ? 4 : 8))) : 8;
            if (tm == 2) hc_launch(hc_up_fp8_v2_k<320, 8, 4, true, false, 2>, dim3(D / 32), dim3(256), smem2, s, Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(q8), D, T);
            else if (tm == 4) hc_launch(hc_up_fp8_v2_k<320, 8, 4, true, false, 4>, dim3(D / 32), dim3(256), smem2, s, Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(q8), D, T);
            else hc_launch(hc_up_fp8_v2_k<320, 8, 4, true>, dim3(D / 32), dim3(256), smem2, s, Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(q8), D, T);
        } else if (tf && (D % 16) == 0) {
            g_hc_tf_up_launches.fetch_add(1, std::memory_order_relaxed);
            if (T <= 2) hc_launch(hc_up_fp8_v2_k<320, 8, 2, false, false, 2, 2>, dim3(D / 16), dim3(256), smem2, s, Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(nullptr), D, T);
            else if (T <= 4) hc_launch(hc_up_fp8_v2_k<320, 8, 2, false, false, 4, 2>, dim3(D / 16), dim3(256), smem2, s, Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(nullptr), D, T);
            else hc_launch(hc_up_fp8_v2_k<320, 8, 2, false, false, 8, 2>, dim3(D / 16), dim3(256), smem2, s, Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(nullptr), D, T);
        } else hc_launch(hc_up_fp8_v2_k<320, 4, 2, false>, dim3(D / 8), dim3(128), smem2, s, Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(nullptr), D, T);
#else
        if (q8) hc_up_fp8_v2_k<320, 8, 4, true><<<D / 32, 256, smem2, s>>>(Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(q8), D, T);
        else hc_up_fp8_v2_k<320, 4, 2, false><<<D / 8, 128, smem2, s>>>(Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, nullptr, D, T);
#endif
        if (hipGetLastError() != hipSuccess) std::abort();
        return true;
    }
    const size_t smem = static_cast<size_t>(par ? 1 : T) * 320 * sizeof(float);
    if (q8) hc_up_fp8_q8_k<320><<<dim3(D / 32, par ? T : 1), 512, smem, s>>>(Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, static_cast<Q81*>(q8), D, T, par);
    else hc_up_fp8_k<320><<<dim3(D / 4, par ? T : 1), 128, smem, s>>>(Wuq, Wus, a_scratch, x, scale, inv_scratch, mixed, D, T, par);
    if (hipGetLastError() != hipSuccess) std::abort();
    return true;
}

void gemv_fp8blk(const uint8_t* Wq, const uint8_t* Wsc, const float* x, float* y, int n_in, int n_out, int T, float alpha, Act act, hipStream_t s) {
    if (T < 1 || T > kMaxT || (n_in & 31)) {
        std::fprintf(stderr, "gemv_fp8blk: bad shape T=%d n_in=%d\n", T, n_in);
        std::abort();
    }
    const dim3 grid((n_out + 3) / 4);
    switch (act) {
        case Act::None: gemv_fp8blk_k<0><<<grid, 128, 0, s>>>(Wq, Wsc, x, y, n_in, n_out, T, alpha); break;
        case Act::Silu: gemv_fp8blk_k<1><<<grid, 128, 0, s>>>(Wq, Wsc, x, y, n_in, n_out, T, alpha); break;
        case Act::Sigmoid: gemv_fp8blk_k<2><<<grid, 128, 0, s>>>(Wq, Wsc, x, y, n_in, n_out, T, alpha); break;
        case Act::TwoSigmoid: gemv_fp8blk_k<3><<<grid, 128, 0, s>>>(Wq, Wsc, x, y, n_in, n_out, T, alpha); break;
    }
    if (hipGetLastError() != hipSuccess) std::abort();
}

void dequant_fp8blk_to_bf16(const uint8_t* Wq, const uint8_t* Wsc, uint16_t* out, int n_out, int n_in, hipStream_t s) {
    if (n_in & 31) std::abort();
    const size_t n16 = static_cast<size_t>(n_out) * n_in / 16;
    dequant_fp8blk_bf16_k<<<static_cast<unsigned>((n16 + 255) / 256), 256, 0, s>>>(Wq, Wsc, out, n16);
    if (hipGetLastError() != hipSuccess) std::abort();
}

void fp8_decode_table(float* out_dev, hipStream_t s) { fp8_decode_table_k<<<1, 256, 0, s>>>(out_dev); }

}
