#pragma once
#include "starlight/kernels/trellis_blocks.h"
#include "../../src/kernels/gguf/cuda/trellis_codebook.cuh"

#include <cuda_fp16.h>
#include <cmath>

__device__ __forceinline__ void tq_step_i8_f16(uint32_t s, const uint16_t* tab, float d, float* out4) {
    const uint32_t x = (s & TQ_STATE_MASK) * 0x9e3779b1u;
    const uint32_t pa = tab[x >> 21], pb = tab[(x >> 10) & 2047u];
    const int q = static_cast<int>((pa) | (pb << 16));
    const float ds = d * TRELLIS_LUT_I8_SCALE;
    out4[0] = ds * static_cast<float>(static_cast<int8_t>(q & 0xff));
    out4[1] = ds * static_cast<float>(static_cast<int8_t>((q >> 8) & 0xff));
    out4[2] = ds * static_cast<float>(static_cast<int8_t>((q >> 16) & 0xff));
    out4[3] = ds * static_cast<float>(static_cast<int8_t>((q >> 24) & 0xff));
}

__device__ __forceinline__ void tq_states4_144(const uint8_t* qs, int l, uint32_t s[4]) {
    const uint16_t* qs16 = (const uint16_t*)qs;
    const uint32_t w01 = qs16[2 * l], w23 = qs16[2 * l + 1];
    const uint32_t prev = qs[(4 * l + 31) & 31];
    const uint32_t b0 = w01 & 0xFF, b1 = w01 >> 8, b2 = w23 & 0xFF, b3 = w23 >> 8;
    s[0] = (prev << 8) | b0;
    s[1] = (b0 << 8) | b1;
    s[2] = (b1 << 8) | b2;
    s[3] = (b2 << 8) | b3;
}

template <> struct GuFmt<144> {
    static constexpr int kTabWords = 1024;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
        uint16_t* t16 = reinterpret_cast<uint16_t*>(t);
        for (int i = tid; i < 2048; i += nthr) t16[i] = trellis_lut_i8[i];
    }
    struct Raw {
        const uint8_t* row;
        int u0;
    };
    __device__ static Raw load(const uint8_t* row, int u0) {
        Raw r;
        r.row = row;
        r.u0 = u0;
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const int u = r.u0 + j;
        const int kbx = u >> 4;
        const int u_loc = u & 15;
        const int l = u_loc >> 1;
        const int half = u_loc & 1;
        const block_tq2_t* b = reinterpret_cast<const block_tq2_t*>(r.row + static_cast<size_t>(kbx) * sizeof(block_tq2_t));
        uint32_t st[4];
        tq_states4_144(b->qs, l, st);
        const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(b->d)));
        float f[8];
        const uint16_t* lut = reinterpret_cast<const uint16_t*>(tab);
        for (int i = 0; i < 2; ++i) tq_step_i8_f16(st[2 * half + i], lut, d, f + 4 * i);
        h8 o;
#pragma unroll
        for (int i = 0; i < 4; ++i) o.w[i] = pack_h2(f[2 * i], f[2 * i + 1]);
        return o;
    }
};

template <> struct DnFmt<144> {
    using Raw = GuFmt<144>::Raw;
    static constexpr int kTabWords = GuFmt<144>::kTabWords;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) { GuFmt<144>::fill_tab(t, tid, nthr); }
    __device__ static Raw load(const uint8_t* row, int kc, int t) {
        const int u0 = (kc >> 3) + 4 * t;
        return GuFmt<144>::load(row, u0);
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) { return GuFmt<144>::unit(r, j, tab); }
};

template <typename T>
__device__ __forceinline__ float ld_had_tq(const T* p) {
    return (float)*p;
}
template <>
__device__ __forceinline__ float ld_had_tq<__half>(const __half* p) {
    return __half2float(*p);
}
template <typename T>
__device__ __forceinline__ void st_had_tq(T* p, float v) {
    *p = v;
}
template <>
__device__ __forceinline__ void st_had_tq<__half>(__half* p, float v) {
    *p = __float2half(v);
}

__global__ void hadamard_rows_h16_tq_kernel(__half* __restrict__ x, __half* __restrict__ y, int width, const float* __restrict__ signs, float scale) {
    extern __shared__ float hbuf[];
    const int n = blockDim.x, i = threadIdx.x;
    const int64_t col = (int64_t)blockIdx.y * n + i, at = (int64_t)blockIdx.x * width + col;
    float v = ld_had_tq(x + at);
    if (signs) v *= signs[col];
    hbuf[i] = v;
    for (int len = 1; len < n; len <<= 1) {
        __syncthreads();
        if ((i & len) == 0) {
            const float a = hbuf[i], c = hbuf[i + len];
            hbuf[i] = a + c;
            hbuf[i + len] = a - c;
        }
    }
    __syncthreads();
    st_had_tq(y + at, hbuf[i] * scale);
}
