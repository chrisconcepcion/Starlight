#pragma once

#include "fp8_e4m3_emu.h"

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)

#if defined(__AMDGCN_WAVEFRONT_SIZE__) && __AMDGCN_WAVEFRONT_SIZE__ != 32
#error "gfx11 WMMA compat arm is wave32-only"
#endif

namespace starlight::gfx11 {

using u32x2 = unsigned __attribute__((ext_vector_type(2)));
using u32x4 = unsigned __attribute__((ext_vector_type(4)));
using u32x8 = unsigned __attribute__((ext_vector_type(8)));
using s16x8 = short __attribute__((ext_vector_type(8)));
using s16x16 = short __attribute__((ext_vector_type(16)));
using h16x16 = _Float16 __attribute__((ext_vector_type(16)));
using f32x8 = float __attribute__((ext_vector_type(8)));
using i32x2 = int __attribute__((ext_vector_type(2)));
using i32x4 = int __attribute__((ext_vector_type(4)));
using i32x8 = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ bool hi_half() { return __builtin_amdgcn_mbcnt_lo(~0u, 0u) >= 16u; }

__device__ __forceinline__ unsigned swap_rows(unsigned v) {
    return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false);
}
__device__ __forceinline__ float swap_rows(float v) { return __builtin_bit_cast(float, swap_rows(__builtin_bit_cast(unsigned, v))); }
__device__ __forceinline__ int swap_rows(int v) { return static_cast<int>(swap_rows(static_cast<unsigned>(v))); }

template <typename T> __device__ __forceinline__ T sel(bool p, T a, T b) { return p ? a : b; }

template <typename V, typename T>
__device__ __forceinline__ V acc12_to_acc11(V c, bool hi) {
    V out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const T x = swap_rows(static_cast<T>(c[2 * i + 1]));
        out[i] = sel(hi, x, static_cast<T>(c[2 * i]));
    }
#pragma unroll
    for (int i = 4; i < 8; ++i) {
        const int j = i - 4;
        const T x = swap_rows(static_cast<T>(c[2 * j]));
        out[i] = sel(hi, static_cast<T>(c[2 * j + 1]), x);
    }
    return out;
}
template <typename V, typename T>
__device__ __forceinline__ V acc11_to_acc12(V d, bool hi) {
    V out;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if ((j & 1) == 0) {
            const T x = swap_rows(static_cast<T>(d[4 + (j >> 1)]));
            out[j] = sel(hi, x, static_cast<T>(d[j >> 1]));
        } else {
            const T x = swap_rows(static_cast<T>(d[j >> 1]));
            out[j] = sel(hi, static_cast<T>(d[4 + (j >> 1)]), x);
        }
    }
    return out;
}

template <int NWORDS>
__device__ __forceinline__ void widen_operand(const unsigned (&own)[NWORDS], unsigned (&lo)[NWORDS], unsigned (&hi)[NWORDS], bool is_hi) {
#pragma unroll
    for (int e = 0; e < NWORDS; ++e) {
        const unsigned partner = swap_rows(own[e]);
        lo[e] = sel(is_hi, partner, own[e]);
        hi[e] = sel(is_hi, own[e], partner);
    }
}

template <typename T>
__device__ __forceinline__ f32x8 wmma_f32_16x16x16_bf16_gfx12(T a, T b, f32x8 c) {
    const bool hi = hi_half();
    const u32x4 au = __builtin_bit_cast(u32x4, a), bu = __builtin_bit_cast(u32x4, b);
    unsigned ao[4] = {au[0], au[1], au[2], au[3]}, bo[4] = {bu[0], bu[1], bu[2], bu[3]};
    unsigned alo[4], ahi[4], blo[4], bhi[4];
    widen_operand<4>(ao, alo, ahi, hi);
    widen_operand<4>(bo, blo, bhi, hi);
    const u32x8 A = {alo[0], alo[1], alo[2], alo[3], ahi[0], ahi[1], ahi[2], ahi[3]};
    const u32x8 B = {blo[0], blo[1], blo[2], blo[3], bhi[0], bhi[1], bhi[2], bhi[3]};
    const f32x8 c11 = acc12_to_acc11<f32x8, float>(c, hi);
    const f32x8 d11 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(__builtin_bit_cast(s16x16, A), __builtin_bit_cast(s16x16, B), c11);
    return acc11_to_acc12<f32x8, float>(d11, hi);
}

template <typename T>
__device__ __forceinline__ f32x8 wmma_f32_16x16x16_f16_gfx12(T a, T b, f32x8 c) {
    const bool hi = hi_half();
    const u32x4 au = __builtin_bit_cast(u32x4, a), bu = __builtin_bit_cast(u32x4, b);
    unsigned ao[4] = {au[0], au[1], au[2], au[3]}, bo[4] = {bu[0], bu[1], bu[2], bu[3]};
    unsigned alo[4], ahi[4], blo[4], bhi[4];
    widen_operand<4>(ao, alo, ahi, hi);
    widen_operand<4>(bo, blo, bhi, hi);
    const u32x8 A = {alo[0], alo[1], alo[2], alo[3], ahi[0], ahi[1], ahi[2], ahi[3]};
    const u32x8 B = {blo[0], blo[1], blo[2], blo[3], bhi[0], bhi[1], bhi[2], bhi[3]};
    const f32x8 c11 = acc12_to_acc11<f32x8, float>(c, hi);
    const f32x8 d11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(h16x16, A), __builtin_bit_cast(h16x16, B), c11);
    return acc11_to_acc12<f32x8, float>(d11, hi);
}

__device__ __forceinline__ void e4m3x4_to_f16x4(unsigned w, unsigned& d0, unsigned& d1) {
    unsigned m0 = ((w & 0x0000007fu) << 7) | ((w & 0x00000080u) << 8) | ((w & 0x00007f00u) << 15) | ((w & 0x00008000u) << 16);
    unsigned m1 = ((w & 0x007f0000u) >> 9) | ((w & 0x00800000u) >> 8) | ((w & 0x7f000000u) >> 1) | (w & 0x80000000u);
    const unsigned f0 = (((m0 & 0x7fff7fffu) + 0x00800080u) & 0x40004000u) >> 4;
    const unsigned f1 = (((m1 & 0x7fff7fffu) + 0x00800080u) & 0x40004000u) >> 4;
    m0 |= f0 * 31u;
    m1 |= f1 * 31u;
    typedef _Float16 h2 __attribute__((ext_vector_type(2)));
    const h2 k256 = {static_cast<_Float16>(256.0f), static_cast<_Float16>(256.0f)};
    d0 = __builtin_bit_cast(unsigned, __builtin_bit_cast(h2, m0) * k256);
    d1 = __builtin_bit_cast(unsigned, __builtin_bit_cast(h2, m1) * k256);
}

__device__ __forceinline__ f32x8 wmma_f32_16x16x16_fp8_fp8_gfx12(i32x2 a, i32x2 b, f32x8 c) {
    const bool hi = hi_half();
    unsigned ao[4], bo[4];
    e4m3x4_to_f16x4(static_cast<unsigned>(a[0]), ao[0], ao[1]);
    e4m3x4_to_f16x4(static_cast<unsigned>(a[1]), ao[2], ao[3]);
    e4m3x4_to_f16x4(static_cast<unsigned>(b[0]), bo[0], bo[1]);
    e4m3x4_to_f16x4(static_cast<unsigned>(b[1]), bo[2], bo[3]);
    unsigned alo[4], ahi[4], blo[4], bhi[4];
    widen_operand<4>(ao, alo, ahi, hi);
    widen_operand<4>(bo, blo, bhi, hi);
    const u32x8 A = {alo[0], alo[1], alo[2], alo[3], ahi[0], ahi[1], ahi[2], ahi[3]};
    const u32x8 B = {blo[0], blo[1], blo[2], blo[3], bhi[0], bhi[1], bhi[2], bhi[3]};
    const f32x8 c11 = acc12_to_acc11<f32x8, float>(c, hi);
    const f32x8 d11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(h16x16, A), __builtin_bit_cast(h16x16, B), c11);
    return acc11_to_acc12<f32x8, float>(d11, hi);
}

template <bool SA, bool SB, bool CLAMP>
__device__ __forceinline__ i32x8 wmma_i32_16x16x16_iu8_gfx12(i32x2 a, i32x2 b, i32x8 c) {
    const bool hi = hi_half();
    unsigned ao[2] = {static_cast<unsigned>(a[0]), static_cast<unsigned>(a[1])};
    unsigned bo[2] = {static_cast<unsigned>(b[0]), static_cast<unsigned>(b[1])};
    unsigned alo[2], ahi[2], blo[2], bhi[2];
    widen_operand<2>(ao, alo, ahi, hi);
    widen_operand<2>(bo, blo, bhi, hi);
    const i32x4 A = {static_cast<int>(alo[0]), static_cast<int>(alo[1]), static_cast<int>(ahi[0]), static_cast<int>(ahi[1])};
    const i32x4 B = {static_cast<int>(blo[0]), static_cast<int>(blo[1]), static_cast<int>(bhi[0]), static_cast<int>(bhi[1])};
    const i32x8 c11 = acc12_to_acc11<i32x8, int>(c, hi);
    const i32x8 d11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(SA, A, SB, B, c11, CLAMP);
    return acc11_to_acc12<i32x8, int>(d11, hi);
}

}

#define __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12 ::starlight::gfx11::wmma_f32_16x16x16_bf16_gfx12
#define __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12 ::starlight::gfx11::wmma_f32_16x16x16_f16_gfx12
#define __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12 ::starlight::gfx11::wmma_f32_16x16x16_fp8_fp8_gfx12
#define __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(SA, A, SB, B, C, CL) \
    ::starlight::gfx11::wmma_i32_16x16x16_iu8_gfx12<bool(SA), bool(SB), bool(CL)>((A), (B), (C))
#define __builtin_amdgcn_cvt_pk_fp8_f32 ::starlight::gfx11::cvt_pk_fp8_f32_emu

#endif
