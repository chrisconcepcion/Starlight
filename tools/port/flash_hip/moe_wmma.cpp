#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "slgguf/ggml/ggml_common.h"
#include "iq1s_grid_dev.h"
#include "../../../src/kernels/gguf/cuda/trellis_codebook.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#ifndef MOE_ABL
#define MOE_ABL 0
#endif
#ifndef MOE_GU_WV
#define MOE_GU_WV 8
#endif
#ifndef MOE_LEAN
#define MOE_LEAN 1
#endif
#ifndef MOE_PIPE
#define MOE_PIPE 1
#endif

namespace starlight::flash_next {
namespace {

using h8 = _Float16 __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));

constexpr int kKC = 128;
constexpr int kLDB = kKC + 8;
#ifndef MOE_NS
#define MOE_NS 4
#endif
constexpr int kNS = MOE_NS;
constexpr int kTN = 16 * kNS;
constexpr int kThreads = 128;
#ifndef MOE_DN_WAVES
#define MOE_DN_WAVES 4
#endif
constexpr int kDnWaves = MOE_DN_WAVES;
constexpr int kDnThreads = 32 * kDnWaves;
constexpr int kDnM = kTN * 16 / kDnThreads;

#if (MOE_ABL & 2)
__device__ __forceinline__ f8 mma(h8 a, h8 b, f8 c) {
    c[0] += static_cast<float>(a[3]) * static_cast<float>(b[5]);
    c[1] += static_cast<float>(a[6]) * static_cast<float>(b[1]);
    return c;
}
#else
__device__ __forceinline__ f8 mma(h8 a, h8 b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }
#endif
template <class Raw> __device__ __forceinline__ h8 fake_unit(const Raw& r, int j) {
    const uint32_t* rp = reinterpret_cast<const uint32_t*>(&r);
    const uint32_t a = rp[j % (sizeof(Raw) / 4)] ^ (0x9e3779b1u * static_cast<uint32_t>(j + 1));
    const uint4 u = make_uint4(a, a + 1u, a + 2u, a + 3u);
    return __builtin_bit_cast(h8, u);
}
template <class Raw> __device__ __forceinline__ Raw fake_load(uint32_t salt) {
    Raw r;
    uint32_t* p = reinterpret_cast<uint32_t*>(&r);
#pragma unroll
    for (int i = 0; i < static_cast<int>(sizeof(Raw) / 4); ++i) p[i] = (salt + static_cast<uint32_t>(i)) * 0x9e3779b1u;
    return r;
}
__device__ __forceinline__ uint32_t h_bits(_Float16 v) { return static_cast<uint32_t>(__builtin_bit_cast(uint16_t, v)); }
__device__ __forceinline__ float h16_to_f(uint32_t v) { return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(v))); }

__device__ __forceinline__ h8 pack8(uint32_t lo, uint32_t hi, uint32_t sgb, float scale) {
    h8 w;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float a = static_cast<float>((lo >> (8 * t)) & 0xFFu) * scale;
        const float b = static_cast<float>((hi >> (8 * t)) & 0xFFu) * scale;
        w[t] = static_cast<_Float16>(((sgb >> t) & 1u) ? -a : a);
        w[t + 4] = static_cast<_Float16>(((sgb >> (t + 4)) & 1u) ? -b : b);
    }
    return w;
}

__device__ __forceinline__ uint32_t byte_at(const uint32_t* w, int i) { return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu; }
__device__ __forceinline__ uint32_t ld32(const uint16_t* p) { return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16); }

template <int TY> struct GuFmt;

#ifndef MOE_GU_LEAN
#define MOE_GU_LEAN 1
#endif
template <> struct GuFmt<22> {
#if MOE_GU_LEAN
    static constexpr int kTabWords = 4096 + 1024;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        for (int i = tid; i < 1024; i += nthr) {
            const uint64_t x = iq2s_grid[i];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t c0 = (static_cast<uint32_t>(x >> (16 * p)) & 0xFFu) >> 4, c1 = (static_cast<uint32_t>(x >> (16 * p + 8)) & 0xFFu) >> 4;
                t[4 * i + p] = (2 * c0) | ((2 * c0 + 1) << 8) | ((2 * c1) << 16) | ((2 * c1 + 1) << 24);
            }
        }
        for (int sb = tid; sb < 256; sb += nthr) {
#pragma unroll
            for (int p = 0; p < 4; ++p) t[4096 + 4 * sb + p] = (((static_cast<uint32_t>(sb) >> (2 * p)) & 1u) << 15) | (((static_cast<uint32_t>(sb) >> (2 * p + 1)) & 1u) << 31);
        }
    }
#else
    static constexpr int kTabWords = 2048;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        for (int i = tid; i < 1024; i += nthr) reinterpret_cast<uint64_t*>(t)[i] = iq2s_grid[i];
    }
#endif
    struct Raw { uint32_t qs[2], sg[2], qh, sc, d; };
    __device__ static Raw load(const uint8_t* row, int u0) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(u0 >> 5) * 82);
        const int ui = u0 & 31, h = ui >> 1;
        Raw r;
        r.d = p[0];
        r.qs[0] = ld32(p + 1 + h);
        r.qs[1] = ld32(p + 3 + h);
        r.sg[0] = ld32(p + 17 + h);
        r.sg[1] = ld32(p + 19 + h);
        r.qh = p[33 + (ui >> 3)];
        r.sc = p[37 + (ui >> 3)];
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const uint32_t qsb = byte_at(r.qs, j);
        const int l = j & 3, hb = j >> 2;
        const uint32_t qhb = (r.qh >> (8 * hb)) & 0xFFu;
        const uint32_t idx = qsb | ((qhb << (8 - 2 * l)) & 0x300u);
        const uint32_t scb = (r.sc >> (8 * hb)) & 0xFFu;
        const float ls = static_cast<float>((scb >> (4 * (l >> 1))) & 0xFu);
        const uint32_t sgb = byte_at(r.sg, j);
#if MOE_GU_LEAN
        const float scale = h16_to_f(r.d) * (0.5f + ls) * 0.25f;
        const uint32_t p0 = h_bits(static_cast<_Float16>(8.0f * scale)) | (h_bits(static_cast<_Float16>(25.0f * scale)) << 16);
        const uint32_t p1 = h_bits(static_cast<_Float16>(43.0f * scale));
        const uint4 sel = reinterpret_cast<const uint4*>(tab)[idx];
        const uint4 sg = reinterpret_cast<const uint4*>(tab + 4096)[sgb];
        const uint4 o = make_uint4(__builtin_amdgcn_perm(p1, p0, sel.x) ^ sg.x, __builtin_amdgcn_perm(p1, p0, sel.y) ^ sg.y, __builtin_amdgcn_perm(p1, p0, sel.z) ^ sg.z, __builtin_amdgcn_perm(p1, p0, sel.w) ^ sg.w);
        return __builtin_bit_cast(h8, o);
#else
        const uint2 g = reinterpret_cast<const uint2*>(tab)[idx];
        return pack8(g.x, g.y, sgb, h16_to_f(r.d) * (0.5f + ls) * 0.25f);
#endif
    }
};

template <> struct GuFmt<16> {
    static constexpr int kTabWords = 512;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        for (int i = tid; i < 256; i += nthr) reinterpret_cast<uint64_t*>(t)[i] = iq2xxs_grid[i];
    }
    struct Raw { uint32_t qi[2], ax[2], d; };
    __device__ static Raw load(const uint8_t* row, int u0) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(u0 >> 5) * 66);
        const int ib = (u0 & 31) >> 2;
        Raw r;
        r.d = p[0];
        r.qi[0] = ld32(p + 1 + 4 * ib);
        r.ax[0] = ld32(p + 3 + 4 * ib);
        r.qi[1] = ld32(p + 5 + 4 * ib);
        r.ax[1] = ld32(p + 7 + 4 * ib);
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const int g = j >> 2, l = j & 3;
        const uint32_t s7 = (r.ax[g] >> (7 * l)) & 127u;
        const uint32_t sgb = s7 | ((__popc(s7) & 1u) << 7);
        const float ls = static_cast<float>(r.ax[g] >> 28);
        const uint2 gr = reinterpret_cast<const uint2*>(tab)[(r.qi[g] >> (8 * l)) & 0xFFu];
        return pack8(gr.x, gr.y, sgb, h16_to_f(r.d) * (0.5f + ls) * 0.25f);
    }
};

template <> struct GuFmt<17> {
    static constexpr int kTabWords = 1024;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        for (int i = tid; i < 512; i += nthr) reinterpret_cast<uint64_t*>(t)[i] = iq2xs_grid[i];
    }
    struct Raw { uint32_t qs[4], sc, d; };
    __device__ static Raw load(const uint8_t* row, int u0) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(u0 >> 5) * 74);
        const int ui = u0 & 31;
        Raw r;
        r.d = p[0];
#pragma unroll
        for (int k = 0; k < 4; ++k) r.qs[k] = ld32(p + 1 + ui + 2 * k);
        r.sc = p[33 + (ui >> 3)];
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const uint32_t q = (r.qs[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
        const int l = j & 3, hb = j >> 2;
        const uint32_t s7 = q >> 9;
        const uint32_t sgb = s7 | ((__popc(s7) & 1u) << 7);
        const float nib = static_cast<float>((r.sc >> (8 * hb + 4 * (l >> 1))) & 0xFu);
        const uint2 gr = reinterpret_cast<const uint2*>(tab)[q & 511u];
        return pack8(gr.x, gr.y, sgb, h16_to_f(r.d) * (0.5f + nib) * 0.25f);
    }
};

template <> struct GuFmt<29> {
    static constexpr int kTabWords = 4096;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        for (int i = tid; i < 2048; i += nthr) reinterpret_cast<uint64_t*>(t)[i] = iq1s_grid_dev[i];
    }
    struct Raw { uint32_t qs[2], qh, sc, d; };
    __device__ static Raw load(const uint8_t* row, int u0) {
        const uint8_t* p = row + static_cast<size_t>(u0 >> 5) * 56;
        const int ui = u0 & 31;
        Raw r;
        const uint2 q = *reinterpret_cast<const uint2*>(p + ui);
        r.qs[0] = q.x;
        r.qs[1] = q.y;
        r.qh = *reinterpret_cast<const uint32_t*>(p + 32 + (ui >> 1));
        const uint2 s = *reinterpret_cast<const uint2*>(p + 48);
        const uint32_t sc0 = s.x & 0xFFFFu, sc1 = s.x >> 16, sc2 = s.y & 0xFFFFu, sc3 = s.y >> 16;
        r.d = (sc0 >> 12) | ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u);
        const int k = ui >> 3;
        r.sc = k == 0 ? sc0 : k == 1 ? sc1 : k == 2 ? sc2 : sc3;
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const int g = j >> 2, l = j & 3;
        const uint32_t qhb = (r.qh >> (16 * g + 8 * (l >> 1))) & 0xFFu;
        const uint32_t idx = byte_at(r.qs, j) | ((qhb << ((l & 1) ? 4 : 8)) & 0x700u);
        const float delta = (qhb & ((l & 1) ? 0x80u : 0x08u)) ? -0.125f : 0.125f;
        const float dl = h16_to_f(r.d) * static_cast<float>(2u * ((r.sc >> (6 * g + 3 * (l >> 1))) & 7u) + 1u);
        const uint2 gr = reinterpret_cast<const uint2*>(tab)[idx];
        h8 w;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            w[t] = static_cast<_Float16>(dl * (static_cast<float>(static_cast<int8_t>((gr.x >> (8 * t)) & 0xFFu)) + delta));
            w[t + 4] = static_cast<_Float16>(dl * (static_cast<float>(static_cast<int8_t>((gr.y >> (8 * t)) & 0xFFu)) + delta));
        }
        return w;
    }
};

template <> struct GuFmt<18> {
    static constexpr int kTabWords = 256;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        for (int i = tid; i < 256; i += nthr) t[i] = iq3xxs_grid[i];
    }
    struct Raw { uint32_t qs[4], ax[2], d; };
    __device__ static Raw load(const uint8_t* row, int u0) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(u0 >> 5) * 98);
        const int ui = u0 & 31, ib = ui >> 2;
        Raw r;
        r.d = p[0];
#pragma unroll
        for (int k = 0; k < 4; ++k) r.qs[k] = ld32(p + 1 + ui + 2 * k);
        r.ax[0] = ld32(p + 33 + 2 * ib);
        r.ax[1] = ld32(p + 33 + 2 * (ib + 1));
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const uint32_t qa = byte_at(r.qs, 2 * j), qb = byte_at(r.qs, 2 * j + 1);
        const uint32_t aux = r.ax[j >> 2];
        const int l = j & 3;
        const uint32_t s7 = (aux >> (7 * l)) & 127u;
        const uint32_t sgb = s7 | ((__popc(s7) & 1u) << 7);
        const float ls = static_cast<float>(aux >> 28);
        return pack8(tab[qa], tab[qb], sgb, h16_to_f(r.d) * (0.5f + ls) * 0.5f);
    }
};

template <> struct GuFmt<21> {
    static constexpr int kTabWords = 512;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        for (int i = tid; i < 512; i += nthr) t[i] = iq3s_grid[i];
    }
    struct Raw { uint32_t qs[4], sg[2], qh, sc, d; };
    __device__ static Raw load(const uint8_t* row, int u0) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(u0 >> 5) * 110);
        const int ui = u0 & 31;
        Raw r;
        r.d = p[0];
#pragma unroll
        for (int k = 0; k < 4; ++k) r.qs[k] = ld32(p + 1 + ui + 2 * k);
        r.qh = p[33 + (ui >> 3)];
        r.sg[0] = ld32(p + 37 + (ui >> 1));
        r.sg[1] = ld32(p + 39 + (ui >> 1));
        r.sc = static_cast<uint32_t>(p[53 + (ui >> 4)]) >> (8 * ((ui >> 3) & 1));
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const int l = j & 3, hb = j >> 2;
        const uint32_t qhb = (r.qh >> (8 * hb)) & 0xFFu;
        const uint32_t qa = byte_at(r.qs, 2 * j) | ((qhb << (8 - 2 * l)) & 0x100u);
        const uint32_t qb = byte_at(r.qs, 2 * j + 1) | ((qhb << (7 - 2 * l)) & 0x100u);
        const uint32_t sgb = byte_at(r.sg, j);
        const float nib = static_cast<float>((r.sc >> (4 * hb)) & 0xFu);
        return pack8(tab[qa], tab[qb], sgb, h16_to_f(r.d) * (1.0f + 2.0f * nib));
    }
};

template <> struct GuFmt<23> {
    static constexpr int kTabWords = 16;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        if (tid < 16) reinterpret_cast<float*>(t)[tid] = static_cast<float>(kvalues_iq4nl[tid]);
    }
    struct Raw { uint32_t qs[8], sc, d; };
    __device__ static Raw load(const uint8_t* row, int u0) {
        const uint8_t* b = row + static_cast<size_t>(u0 >> 5) * 136;
        const int ib = (u0 & 31) >> 2;
        const uint16_t* p = reinterpret_cast<const uint16_t*>(b);
        const uint32_t sh = static_cast<uint32_t>(p[1]) >> (2 * ib), sl = b[4 + (ib >> 1)];
        Raw r;
        r.d = p[0];
        r.sc = ((sl & 0xFu) | ((sh & 3u) << 4)) | ((((sl >> 4) & 0xFu) | (((sh >> 2) & 3u) << 4)) << 8);
        const uint2* q = reinterpret_cast<const uint2*>(b + 8 + 16 * ib);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2 v = q[k];
            r.qs[2 * k] = v.x;
            r.qs[2 * k + 1] = v.y;
        }
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const float* kv = reinterpret_cast<const float*>(tab);
        const int s = j >> 2, p = j & 3, wb = 4 * s + 2 * (p & 1), sh = 4 * (p >> 1);
        const float dl = h16_to_f(r.d) * static_cast<float>(static_cast<int>((r.sc >> (8 * s)) & 0xFFu) - 32);
        h8 w;
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = static_cast<_Float16>(dl * kv[(r.qs[wb + (t >> 2)] >> (8 * (t & 3) + sh)) & 0xFu]);
        return w;
    }
};

struct TqRaw { uint32_t qs[4], prev, d; };
__device__ __forceinline__ TqRaw tq_load_half(const uint8_t* row, int blk, int half) {
    const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>(blk) * 34);
    TqRaw r;
    r.d = p[0];
    const uint16_t* q = p + 1 + 8 * half;
#pragma unroll
    for (int k = 0; k < 4; ++k) r.qs[k] = ld32(q + 2 * k);
    r.prev = static_cast<uint32_t>(p[half ? 8 : 16]) >> 8;
    return r;
}
#ifndef MOE_TQ_PAIRTAB
#define MOE_TQ_PAIRTAB 1
#endif
using h2 = _Float16 __attribute__((ext_vector_type(2)));
#if MOE_TQ_PAIRTAB
__device__ __forceinline__ h8 tq_unit(const TqRaw& r, int j, const uint32_t* tab) {
    const uint32_t b0 = (j == 0) ? r.prev : byte_at(r.qs, 2 * j - 1), b1 = byte_at(r.qs, 2 * j), b2 = byte_at(r.qs, 2 * j + 1);
    const _Float16 dsh = static_cast<_Float16>(h16_to_f(r.d) * TRELLIS_LUT_I8_SCALE);
    const h2 ds2 = {dsh, dsh};
    h8 w;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t st = (i == 0) ? ((b0 << 8) | b1) : ((b1 << 8) | b2);
        const uint32_t x = (st & 0x7FFFu) * 0x9e3779b1u;
        const h2 p = __builtin_bit_cast(h2, tab[x >> 21]) * ds2, q = __builtin_bit_cast(h2, tab[(x >> 10) & 2047u]) * ds2;
        w[4 * i] = p[0]; w[4 * i + 1] = p[1]; w[4 * i + 2] = q[0]; w[4 * i + 3] = q[1];
    }
    return w;
}
#else
__device__ __forceinline__ h8 tq_unit(const TqRaw& r, int j, const uint32_t* tab) {
    const uint16_t* lut = reinterpret_cast<const uint16_t*>(tab);
    const uint32_t b0 = (j == 0) ? r.prev : byte_at(r.qs, 2 * j - 1), b1 = byte_at(r.qs, 2 * j), b2 = byte_at(r.qs, 2 * j + 1);
    const float ds = h16_to_f(r.d) * TRELLIS_LUT_I8_SCALE;
    h8 w;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t st = (i == 0) ? ((b0 << 8) | b1) : ((b1 << 8) | b2);
        const uint32_t x = (st & 0x7FFFu) * 0x9e3779b1u;
        const uint32_t q = static_cast<uint32_t>(lut[x >> 21]) | (static_cast<uint32_t>(lut[(x >> 10) & 2047u]) << 16);
#pragma unroll
        for (int v = 0; v < 4; ++v) w[4 * i + v] = static_cast<_Float16>(ds * static_cast<float>(static_cast<int8_t>((q >> (8 * v)) & 0xFFu)));
    }
    return w;
}
#endif
template <> struct GuFmt<144> {
#if MOE_TQ_PAIRTAB
    static constexpr int kTabWords = 2048;
#else
    static constexpr int kTabWords = 1024;
#endif
    using Raw = TqRaw;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
#if MOE_TQ_PAIRTAB
        for (int i = tid; i < 2048; i += nthr) {
            const uint32_t e = trellis_lut_i8[i];
            const h2 pr = {static_cast<_Float16>(static_cast<float>(static_cast<int8_t>(e & 0xFFu))), static_cast<_Float16>(static_cast<float>(static_cast<int8_t>((e >> 8) & 0xFFu)))};
            t[i] = __builtin_bit_cast(uint32_t, pr);
        }
#else
        uint16_t* t16 = reinterpret_cast<uint16_t*>(t);
        for (int i = tid; i < 2048; i += nthr) t16[i] = trellis_lut_i8[i];
#endif
    }
    __device__ static Raw load(const uint8_t* row, int u0) { return tq_load_half(row, u0 >> 4, (u0 >> 3) & 1); }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) { return tq_unit(r, j, tab); }
};

template <int TY>
__global__ void __launch_bounds__(kThreads) gu_wmma(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_tok,
                                                    const _Float16* __restrict__ xh, int n_embd, int n_ff, size_t gu_row, size_t up_off, _Float16* __restrict__ H,
                                                    const int32_t* __restrict__ tasks, int tile_span) {
    using F = GuFmt<TY>;
    __shared__ __attribute__((aligned(16))) _Float16 sB[kTN * kLDB];
    __shared__ __attribute__((aligned(16))) uint32_t sTab[F::kTabWords];
    const int g = tasks[2 * blockIdx.y], t_begin = tasks[2 * blockIdx.y + 1];
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    if (t_begin >= cnt) return;
    const int t_end = min(cnt, t_begin + tile_span);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int tid = threadIdx.x, wave = tid >> 5, L = tid & 31, hh = L >> 4, lr = L & 15;
    const int row0 = blockIdx.x * 64 + wave * 16;
    const uint8_t* grow = blob + static_cast<size_t>(row0 + lr) * gu_row;
    const uint8_t* urow = blob + up_off + static_cast<size_t>(row0 + lr) * gu_row;
    F::fill_tab(sTab, tid);
#if (MOE_ABL & 4)
    for (int i = tid; i < kTN * kLDB; i += kThreads) sB[i] = static_cast<_Float16>(0.5f);
    __syncthreads();
#endif

    for (int t0 = t_begin; t0 < t_end; t0 += kTN) {
        const _Float16* xrow[kTN / 8];
#pragma unroll
        for (int m = 0; m < kTN / 8; ++m) {
            const int t = t0 + (tid >> 4) + 8 * m;
            xrow[m] = (t < cnt) ? xh + static_cast<size_t>(ent_tok[e0 + t]) * n_embd + (tid & 15) * 8 : nullptr;
        }
        f8 ag[kNS], au[kNS];
#pragma unroll
        for (int q = 0; q < kNS; ++q) { ag[q] = f8{0, 0, 0, 0, 0, 0, 0, 0}; au[q] = f8{0, 0, 0, 0, 0, 0, 0, 0}; }

        for (int kc = 0; kc < n_embd; kc += kKC) {
            const int u0 = (kc >> 3) + hh * 8;
#if (MOE_ABL & 8)
            const typename F::Raw rg = fake_load<typename F::Raw>(static_cast<uint32_t>(u0 * 7 + tid)), ru = fake_load<typename F::Raw>(static_cast<uint32_t>(u0 * 13 + tid + 1));
#else
            const typename F::Raw rg = F::load(grow, u0), ru = F::load(urow, u0);
#endif
#if !(MOE_ABL & 4)
            __syncthreads();
#pragma unroll
            for (int m = 0; m < kTN / 8; ++m) {
                h8 v = h8{0, 0, 0, 0, 0, 0, 0, 0};
                if (xrow[m]) v = *reinterpret_cast<const h8*>(xrow[m] + kc);
                *reinterpret_cast<h8*>(&sB[((tid >> 4) + 8 * m) * kLDB + (tid & 15) * 8]) = v;
            }
            __syncthreads();
#endif
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#if (MOE_ABL & 1)
                const h8 wg = fake_unit(rg, j), wu = fake_unit(ru, j);
#else
                const h8 wg = F::unit(rg, j, sTab), wu = F::unit(ru, j, sTab);
#endif
#pragma unroll
                for (int q = 0; q < kNS; ++q) {
                    if (t0 + q * 16 < cnt) {
                        const h8 b = *reinterpret_cast<const h8*>(&sB[(q * 16 + lr) * kLDB + (hh * 8 + j) * 8]);
                        ag[q] = mma(wg, b, ag[q]);
                        au[q] = mma(wu, b, au[q]);
                    }
                }
            }
        }
#pragma unroll
        for (int q = 0; q < kNS; ++q) {
            const int t = t0 + q * 16 + lr;
            if (t < cnt) {
                h8 o;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float gv = ag[q][i];
                    o[i] = static_cast<_Float16>((gv / (1.0f + __expf(-gv))) * au[q][i]);
                }
                *reinterpret_cast<h8*>(H + static_cast<size_t>(e0 + t) * n_ff + row0 + 8 * hh) = o;
            }
        }
    }
}

template <int TY, int WV, int NQ>
__device__ __forceinline__ void gu_tile2(const uint8_t* __restrict__ grow, const uint8_t* __restrict__ urow, const int32_t* __restrict__ ent_tok, const _Float16* __restrict__ xh,
                                         _Float16* __restrict__ H, int n_embd, int n_ff, int e0, int cnt, int t0, int row0, _Float16 (*sB2)[kTN * kLDB], const uint32_t* sTab, int& cc) {
    using F = GuFmt<TY>;
    constexpr int NT = 32 * WV;
    constexpr int kM = kTN * 16 / NT;
    const int tid = threadIdx.x, L = tid & 31, hh = L >> 4, lr = L & 15;
    const _Float16* xrow[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) {
        const int t = t0 + (tid >> 4) + (NT / 16) * m;
        xrow[m] = (t < cnt) ? xh + static_cast<size_t>(ent_tok[e0 + t]) * n_embd + (tid & 15) * 8 : nullptr;
    }
    f8 ag[NQ], au[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) { ag[q] = f8{0, 0, 0, 0, 0, 0, 0, 0}; au[q] = f8{0, 0, 0, 0, 0, 0, 0, 0}; }
#if (MOE_ABL & 8)
    typename F::Raw rg = fake_load<typename F::Raw>(static_cast<uint32_t>(tid)), ru = fake_load<typename F::Raw>(static_cast<uint32_t>(tid + 1));
#else
    typename F::Raw rg = F::load(grow, hh * 8), ru = F::load(urow, hh * 8);
#endif
    h8 tv[kM];
#pragma unroll
    for (int m = 0; m < kM; ++m) tv[m] = xrow[m] ? *reinterpret_cast<const h8*>(xrow[m]) : h8{0, 0, 0, 0, 0, 0, 0, 0};
    for (int kc = 0; kc < n_embd; kc += kKC, ++cc) {
        _Float16* const sBc = sB2[cc & 1];
#if !(MOE_ABL & 4)
#pragma unroll
        for (int m = 0; m < kM; ++m) *reinterpret_cast<h8*>(&sBc[((tid >> 4) + (NT / 16) * m) * kLDB + (tid & 15) * 8]) = tv[m];
        __syncthreads();
#endif
        typename F::Raw rgn = rg, run = ru;
        if (kc + kKC < n_embd) {
            const int u0 = ((kc + kKC) >> 3) + hh * 8;
#if (MOE_ABL & 8)
            rgn = fake_load<typename F::Raw>(static_cast<uint32_t>(u0 * 7 + tid));
            run = fake_load<typename F::Raw>(static_cast<uint32_t>(u0 * 13 + tid + 1));
#else
            rgn = F::load(grow, u0);
            run = F::load(urow, u0);
#endif
#if !(MOE_ABL & 4)
#pragma unroll
            for (int m = 0; m < kM; ++m) tv[m] = xrow[m] ? *reinterpret_cast<const h8*>(xrow[m] + kc + kKC) : h8{0, 0, 0, 0, 0, 0, 0, 0};
#endif
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
#if (MOE_ABL & 1)
            const h8 wg = fake_unit(rg, j), wu = fake_unit(ru, j);
#else
            const h8 wg = F::unit(rg, j, sTab), wu = F::unit(ru, j, sTab);
#endif
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const h8 b = *reinterpret_cast<const h8*>(&sBc[(q * 16 + lr) * kLDB + (hh * 8 + j) * 8]);
                ag[q] = mma(wg, b, ag[q]);
                au[q] = mma(wu, b, au[q]);
            }
        }
        rg = rgn;
        ru = run;
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
        const int t = t0 + q * 16 + lr;
        if (t < cnt) {
            h8 o;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float gv = ag[q][i];
                o[i] = static_cast<_Float16>((gv / (1.0f + __expf(-gv))) * au[q][i]);
            }
            *reinterpret_cast<h8*>(H + static_cast<size_t>(e0 + t) * n_ff + row0 + 8 * hh) = o;
        }
    }
}

#ifndef MOE_GU_MINW
#define MOE_GU_MINW 1
#endif
template <int TY, int WV>
__global__ void __launch_bounds__(32 * WV, MOE_GU_MINW) gu_wmma2(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_tok,
                                                  const _Float16* __restrict__ xh, int n_embd, int n_ff, size_t gu_row, size_t up_off, _Float16* __restrict__ H,
                                                  const int32_t* __restrict__ tasks, int tile_span) {
    using F = GuFmt<TY>;
    static_assert(kNS == 4, "gu_tile2 dispatches 1..4 slices");
    constexpr int NT = 32 * WV;
    static_assert(kTN * 16 % NT == 0, "tile staging must divide over the threads");
    __shared__ __attribute__((aligned(16))) _Float16 sB2[2][kTN * kLDB];
    __shared__ __attribute__((aligned(16))) uint32_t sTab[F::kTabWords];
    const int g = tasks[2 * blockIdx.y], t_begin = tasks[2 * blockIdx.y + 1];
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    if (t_begin >= cnt) return;
    const int t_end = min(cnt, t_begin + tile_span);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int tid = threadIdx.x, wave = tid >> 5, lr = tid & 15;
    const int row0 = blockIdx.x * (16 * WV) + wave * 16;
    const uint8_t* grow = blob + static_cast<size_t>(row0 + lr) * gu_row;
    const uint8_t* urow = blob + up_off + static_cast<size_t>(row0 + lr) * gu_row;
    F::fill_tab(sTab, tid, NT);
#if (MOE_ABL & 4)
    for (int i = tid; i < 2 * kTN * kLDB; i += NT) (&sB2[0][0])[i] = static_cast<_Float16>(0.5f);
    __syncthreads();
#endif
    int cc = 0;
    for (int t0 = t_begin; t0 < t_end; t0 += kTN) {
        const int nq = min(kNS, (cnt - t0 + 15) >> 4);
        switch (nq) {
            case 4: gu_tile2<TY, WV, 4>(grow, urow, ent_tok, xh, H, n_embd, n_ff, e0, cnt, t0, row0, sB2, sTab, cc); break;
            case 3: gu_tile2<TY, WV, 3>(grow, urow, ent_tok, xh, H, n_embd, n_ff, e0, cnt, t0, row0, sB2, sTab, cc); break;
            case 2: gu_tile2<TY, WV, 2>(grow, urow, ent_tok, xh, H, n_embd, n_ff, e0, cnt, t0, row0, sB2, sTab, cc); break;
            default: gu_tile2<TY, WV, 1>(grow, urow, ent_tok, xh, H, n_embd, n_ff, e0, cnt, t0, row0, sB2, sTab, cc); break;
        }
    }
}

template <int TD> struct DnFmt;

__device__ __forceinline__ h8 dh_of(uint32_t d_bits) {
    const _Float16 dv = __builtin_bit_cast(_Float16, static_cast<uint16_t>(d_bits));
    return h8{dv, dv, dv, dv, dv, dv, dv, dv};
}

template <> struct DnFmt<20> {
    struct Raw { uint32_t qs[2][4], d[2]; };
#if MOE_LEAN
    static constexpr int kTabWords = 256;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        for (int i = tid; i < 256; i += nthr)
            t[i] = h_bits(static_cast<_Float16>(static_cast<float>(kvalues_iq4nl[i & 15]))) | (h_bits(static_cast<_Float16>(static_cast<float>(kvalues_iq4nl[i >> 4]))) << 16);
    }
#else
    static constexpr int kTabWords = 16;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        if (tid < 16) reinterpret_cast<float*>(t)[tid] = static_cast<float>(kvalues_iq4nl[tid]);
    }
#endif
    __device__ static Raw load(const uint8_t* row, int kc, int hh) {
        Raw r;
#pragma unroll
        for (int qb = 0; qb < 2; ++qb) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>((kc >> 5) + 2 * hh + qb) * 18);
            r.d[qb] = p[0];
#pragma unroll
            for (int w = 0; w < 4; ++w) r.qs[qb][w] = ld32(p + 1 + 2 * w);
        }
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const int qb = j >> 2, k = j & 3, wb = 2 * (k & 1), sh = 4 * (k >> 1);
#if MOE_LEAN
        const uint32_t w0 = r.qs[qb][wb], w1 = r.qs[qb][wb + 1];
        uint4 o;
        o.x = tab[((w0 >> sh) & 0xFu) | (((w0 >> (sh + 8)) & 0xFu) << 4)];
        o.y = tab[((w0 >> (sh + 16)) & 0xFu) | (((w0 >> (sh + 24)) & 0xFu) << 4)];
        o.z = tab[((w1 >> sh) & 0xFu) | (((w1 >> (sh + 8)) & 0xFu) << 4)];
        o.w = tab[((w1 >> (sh + 16)) & 0xFu) | (((w1 >> (sh + 24)) & 0xFu) << 4)];
        return __builtin_bit_cast(h8, o) * dh_of(r.d[qb]);
#else
        const float* kv = reinterpret_cast<const float*>(tab);
        const float d = h16_to_f(r.d[qb]);
        h8 w;
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = static_cast<_Float16>(d * kv[(r.qs[qb][wb + (t >> 2)] >> (8 * (t & 3) + sh)) & 0xFu]);
        return w;
#endif
    }
};

template <> struct DnFmt<42> {
    struct Raw { uint32_t qs[4], d; };
#if MOE_LEAN
    static constexpr int kTabWords = 512;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) {
        auto kv = [](int c) -> uint32_t { return c == 0 ? 0xBC00u : c == 1 ? 0x0000u : c == 2 ? 0x3C00u : 0x4000u; };
        for (int i = tid; i < 256; i += nthr) {
            t[2 * i] = kv(i & 3) | (kv((i >> 2) & 3) << 16);
            t[2 * i + 1] = kv((i >> 4) & 3) | (kv((i >> 6) & 3) << 16);
        }
    }
#else
    static constexpr int kTabWords = 16;
    __device__ static void fill_tab(uint32_t*, int, int = 0) {}
#endif
    __device__ static Raw load(const uint8_t* row, int kc, int hh) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>((kc >> 6) + hh) * 18);
        Raw r;
        r.d = p[0];
#pragma unroll
        for (int w = 0; w < 4; ++w) r.qs[w] = ld32(p + 1 + 2 * w);
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const uint32_t v = (r.qs[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
#if MOE_LEAN
        const uint2 e0 = reinterpret_cast<const uint2*>(tab)[v & 0xFFu], e1 = reinterpret_cast<const uint2*>(tab)[v >> 8];
        return __builtin_bit_cast(h8, make_uint4(e0.x, e0.y, e1.x, e1.y)) * dh_of(r.d);
#else
        const float d = h16_to_f(r.d);
        h8 w;
#pragma unroll
        for (int t = 0; t < 8; ++t) w[t] = static_cast<_Float16>(d * static_cast<float>(static_cast<int>((v >> (2 * t)) & 3u) - 1));
        return w;
#endif
    }
};

template <> struct DnFmt<144> {
    static constexpr int kTabWords = GuFmt<144>::kTabWords;
    using Raw = TqRaw;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr = kThreads) { GuFmt<144>::fill_tab(t, tid, nthr); }
    __device__ static Raw load(const uint8_t* row, int kc, int hh) { return tq_load_half(row, kc >> 7, hh); }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) { return tq_unit(r, j, tab); }
};

template <int TD>
__global__ void __launch_bounds__(kDnThreads) down_wmma(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_dst,
                                                      const _Float16* __restrict__ H, int n_embd, int n_ff, size_t d_row, size_t down_off, float* __restrict__ out,
                                                      const int32_t* __restrict__ tasks, int tile_span) {
    using F = DnFmt<TD>;
#if MOE_PIPE
    __shared__ __attribute__((aligned(16))) _Float16 sB2[2][kTN * kLDB];
#else
    __shared__ __attribute__((aligned(16))) _Float16 sB[kTN * kLDB];
#endif
    __shared__ __attribute__((aligned(16))) uint32_t sTab[F::kTabWords];
    const int g = tasks[2 * blockIdx.y], t_begin = tasks[2 * blockIdx.y + 1];
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    if (t_begin >= cnt) return;
    const int t_end = min(cnt, t_begin + tile_span);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int tid = threadIdx.x, wave = tid >> 5, L = tid & 31, hh = L >> 4, lr = L & 15;
    const int row0 = blockIdx.x * (16 * kDnWaves) + wave * 16;
    const uint8_t* wrow = blob + down_off + static_cast<size_t>(row0 + lr) * d_row;
    F::fill_tab(sTab, tid, kDnThreads);
#if (MOE_ABL & 4)
#if MOE_PIPE
    for (int i = tid; i < 2 * kTN * kLDB; i += kDnThreads) (&sB2[0][0])[i] = static_cast<_Float16>(0.5f);
#else
    for (int i = tid; i < kTN * kLDB; i += kDnThreads) sB[i] = static_cast<_Float16>(0.5f);
#endif
    __syncthreads();
#endif

    int cc = 0;
    for (int t0 = t_begin; t0 < t_end; t0 += kTN) {
        const _Float16* hrow[kDnM];
#pragma unroll
        for (int m = 0; m < kDnM; ++m) {
            const int t = t0 + (tid >> 4) + (kDnThreads / 16) * m;
            hrow[m] = (t < cnt) ? H + static_cast<size_t>(e0 + t) * n_ff + (tid & 15) * 8 : nullptr;
        }
        f8 ac[kNS];
#pragma unroll
        for (int q = 0; q < kNS; ++q) ac[q] = f8{0, 0, 0, 0, 0, 0, 0, 0};

#if MOE_PIPE
        {
            typename F::Raw rw = F::load(wrow, 0, hh);
            h8 tv[kDnM];
#pragma unroll
            for (int m = 0; m < kDnM; ++m) tv[m] = hrow[m] ? *reinterpret_cast<const h8*>(hrow[m]) : h8{0, 0, 0, 0, 0, 0, 0, 0};
            for (int kc = 0; kc < n_ff; kc += kKC, ++cc) {
                _Float16* const sBc = sB2[cc & 1];
#pragma unroll
                for (int m = 0; m < kDnM; ++m) *reinterpret_cast<h8*>(&sBc[((tid >> 4) + (kDnThreads / 16) * m) * kLDB + (tid & 15) * 8]) = tv[m];
                __syncthreads();
                typename F::Raw rn = rw;
                if (kc + kKC < n_ff) {
                    rn = F::load(wrow, kc + kKC, hh);
#pragma unroll
                    for (int m = 0; m < kDnM; ++m) tv[m] = hrow[m] ? *reinterpret_cast<const h8*>(hrow[m] + kc + kKC) : h8{0, 0, 0, 0, 0, 0, 0, 0};
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const h8 w = F::unit(rw, j, sTab);
#pragma unroll
                    for (int q = 0; q < kNS; ++q) {
                        if (t0 + q * 16 < cnt) {
                            const h8 b = *reinterpret_cast<const h8*>(&sBc[(q * 16 + lr) * kLDB + (hh * 8 + j) * 8]);
                            ac[q] = mma(w, b, ac[q]);
                        }
                    }
                }
                rw = rn;
            }
        }
#else
        for (int kc = 0; kc < n_ff; kc += kKC) {
#if (MOE_ABL & 8)
            const typename F::Raw rw = fake_load<typename F::Raw>(static_cast<uint32_t>(kc * 7 + tid));
#else
            const typename F::Raw rw = F::load(wrow, kc, hh);
#endif
#if !(MOE_ABL & 4)
            __syncthreads();
#pragma unroll
            for (int m = 0; m < kDnM; ++m) {
                h8 v = h8{0, 0, 0, 0, 0, 0, 0, 0};
                if (hrow[m]) v = *reinterpret_cast<const h8*>(hrow[m] + kc);
                *reinterpret_cast<h8*>(&sB[((tid >> 4) + (kDnThreads / 16) * m) * kLDB + (tid & 15) * 8]) = v;
            }
            __syncthreads();
#endif
#pragma unroll
            for (int j = 0; j < 8; ++j) {
#if (MOE_ABL & 1)
                const h8 w = fake_unit(rw, j);
#else
                const h8 w = F::unit(rw, j, sTab);
#endif
#pragma unroll
                for (int q = 0; q < kNS; ++q) {
                    if (t0 + q * 16 < cnt) {
                        const h8 b = *reinterpret_cast<const h8*>(&sB[(q * 16 + lr) * kLDB + (hh * 8 + j) * 8]);
                        ac[q] = mma(w, b, ac[q]);
                    }
                }
            }
        }
#endif
#pragma unroll
        for (int q = 0; q < kNS; ++q) {
            const int t = t0 + q * 16 + lr;
            if (t < cnt) {
                float* dst = out + static_cast<size_t>(ent_dst[e0 + t]) * n_embd + row0 + 8 * hh;
#if (MOE_ABL & 16)
                if (ac[q][0] + ac[q][1] + ac[q][2] + ac[q][3] + ac[q][4] + ac[q][5] + ac[q][6] + ac[q][7] == 123456.789f) dst[0] = 1.f;
#else
                reinterpret_cast<float4*>(dst)[0] = make_float4(ac[q][0], ac[q][1], ac[q][2], ac[q][3]);
                reinterpret_cast<float4*>(dst)[1] = make_float4(ac[q][4], ac[q][5], ac[q][6], ac[q][7]);
#endif
            }
        }
    }
}

#ifndef MOE_MINW
#define MOE_MINW 1
#endif
template <int TD, int RB, int WV>
__global__ void __launch_bounds__(32 * WV, MOE_MINW) down_wmma2(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_dst,
                                                    const _Float16* __restrict__ H, int n_embd, int n_ff, size_t d_row, size_t down_off, float* __restrict__ out,
                                                    const int32_t* __restrict__ tasks, int tile_span) {
    using F = DnFmt<TD>;
    constexpr int NT = 32 * WV;
    constexpr int kM = kTN * 16 / NT;
    static_assert(kTN * 16 % NT == 0, "tile staging must divide over the threads");
    __shared__ __attribute__((aligned(16))) _Float16 sB2[2][kTN * kLDB];
    __shared__ __attribute__((aligned(16))) uint32_t sTab[F::kTabWords];
    const int g = tasks[2 * blockIdx.y], t_begin = tasks[2 * blockIdx.y + 1];
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    if (t_begin >= cnt) return;
    const int t_end = min(cnt, t_begin + tile_span);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int tid = threadIdx.x, wave = tid >> 5, L = tid & 31, hh = L >> 4, lr = L & 15;
    const int row0 = blockIdx.x * (16 * RB * WV) + wave * (16 * RB);
    const uint8_t* wrow[RB];
#pragma unroll
    for (int rb = 0; rb < RB; ++rb) wrow[rb] = blob + down_off + static_cast<size_t>(row0 + 16 * rb + lr) * d_row;
    F::fill_tab(sTab, tid, NT);
#if (MOE_ABL & 4)
    for (int i = tid; i < 2 * kTN * kLDB; i += NT) (&sB2[0][0])[i] = static_cast<_Float16>(0.5f);
    __syncthreads();
#endif

    int cc = 0;
    for (int t0 = t_begin; t0 < t_end; t0 += kTN) {
        const _Float16* hrow[kM];
#pragma unroll
        for (int m = 0; m < kM; ++m) {
            const int t = t0 + (tid >> 4) + (NT / 16) * m;
            hrow[m] = (t < cnt) ? H + static_cast<size_t>(e0 + t) * n_ff + (tid & 15) * 8 : nullptr;
        }
        f8 ac[RB][kNS];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb)
#pragma unroll
            for (int q = 0; q < kNS; ++q) ac[rb][q] = f8{0, 0, 0, 0, 0, 0, 0, 0};
        typename F::Raw rw[RB];
#pragma unroll
        for (int rb = 0; rb < RB; ++rb) {
#if (MOE_ABL & 8)
            rw[rb] = fake_load<typename F::Raw>(static_cast<uint32_t>(tid + rb));
#else
            rw[rb] = F::load(wrow[rb], 0, hh);
#endif
        }
        h8 tv[kM];
#pragma unroll
        for (int m = 0; m < kM; ++m) tv[m] = hrow[m] ? *reinterpret_cast<const h8*>(hrow[m]) : h8{0, 0, 0, 0, 0, 0, 0, 0};
        for (int kc = 0; kc < n_ff; kc += kKC, ++cc) {
            _Float16* const sBc = sB2[cc & 1];
#if !(MOE_ABL & 4)
#pragma unroll
            for (int m = 0; m < kM; ++m) *reinterpret_cast<h8*>(&sBc[((tid >> 4) + (NT / 16) * m) * kLDB + (tid & 15) * 8]) = tv[m];
            __syncthreads();
#endif
            typename F::Raw rn[RB];
            if (kc + kKC < n_ff) {
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
#if (MOE_ABL & 8)
                    rn[rb] = fake_load<typename F::Raw>(static_cast<uint32_t>(kc * 7 + tid + rb));
#else
                    rn[rb] = F::load(wrow[rb], kc + kKC, hh);
#endif
                }
#if !(MOE_ABL & 4)
#pragma unroll
                for (int m = 0; m < kM; ++m) tv[m] = hrow[m] ? *reinterpret_cast<const h8*>(hrow[m] + kc + kKC) : h8{0, 0, 0, 0, 0, 0, 0, 0};
#endif
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                h8 w[RB];
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
#if (MOE_ABL & 1)
                    w[rb] = fake_unit(rw[rb], j);
#else
                    w[rb] = F::unit(rw[rb], j, sTab);
#endif
                }
#pragma unroll
                for (int q = 0; q < kNS; ++q) {
                    if (t0 + q * 16 < cnt) {
                        const h8 b = *reinterpret_cast<const h8*>(&sBc[(q * 16 + lr) * kLDB + (hh * 8 + j) * 8]);
#pragma unroll
                        for (int rb = 0; rb < RB; ++rb) ac[rb][q] = mma(w[rb], b, ac[rb][q]);
                    }
                }
            }
            if (kc + kKC < n_ff) {
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) rw[rb] = rn[rb];
            }
        }
#pragma unroll
        for (int q = 0; q < kNS; ++q) {
            const int t = t0 + q * 16 + lr;
            if (t < cnt) {
                float* dst = out + static_cast<size_t>(ent_dst[e0 + t]) * n_embd + row0 + 8 * hh;
#pragma unroll
                for (int rb = 0; rb < RB; ++rb) {
#if (MOE_ABL & 16)
                    if (ac[rb][q][0] + ac[rb][q][1] + ac[rb][q][2] + ac[rb][q][3] + ac[rb][q][4] + ac[rb][q][5] + ac[rb][q][6] + ac[rb][q][7] == 123456.789f) dst[16 * rb] = 1.f;
#else
                    reinterpret_cast<float4*>(dst + 16 * rb)[0] = make_float4(ac[rb][q][0], ac[rb][q][1], ac[rb][q][2], ac[rb][q][3]);
                    reinterpret_cast<float4*>(dst + 16 * rb)[1] = make_float4(ac[rb][q][4], ac[rb][q][5], ac[rb][q][6], ac[rb][q][7]);
#endif
                }
            }
        }
    }
}

__global__ void pack_x_kernel(const float* __restrict__ h, _Float16* __restrict__ xh, size_t n8) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const float4 a = reinterpret_cast<const float4*>(h)[2 * i], b = reinterpret_cast<const float4*>(h)[2 * i + 1];
    h8 o;
    o[0] = static_cast<_Float16>(a.x); o[1] = static_cast<_Float16>(a.y); o[2] = static_cast<_Float16>(a.z); o[3] = static_cast<_Float16>(a.w);
    o[4] = static_cast<_Float16>(b.x); o[5] = static_cast<_Float16>(b.y); o[6] = static_cast<_Float16>(b.z); o[7] = static_cast<_Float16>(b.w);
    reinterpret_cast<h8*>(xh)[i] = o;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_wmma: %s: %s\n", what, cudaGetErrorString(e));
        std::abort();
    }
}

}

static bool tq_mma_on() {
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_MMA_TQ"); return !(e && (e[0] == '0' || (e[0] == 'n' && e[1] == '\0'))); }();
    return on;
}

bool moe_wmma_supported(int gu_type, int d_type, std::int64_t n_embd, std::int64_t n_ff) {
    const bool tq = gu_type == 144 && d_type == 144 && tq_mma_on();
    const bool gu = gu_type == 22 || gu_type == 18 || gu_type == 21 || gu_type == 23 || gu_type == 16 || gu_type == 17 || gu_type == 29 || tq;
    const bool dn = d_type == 20 || d_type == 42 || tq;
    return gu && dn && n_embd % 256 == 0 && n_embd % (16 * kDnWaves) == 0 && n_embd % 64 == 0 && n_ff % 128 == 0 && n_ff % 64 == 0;
}

void moe_wmma_pack_x(const float* h, std::uint16_t* xh, std::size_t n, void* stream) {
    if (n % 8 != 0) std::abort();
    const std::size_t n8 = n / 8;
    pack_x_kernel<<<static_cast<unsigned>((n8 + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(h, reinterpret_cast<_Float16*>(xh), n8);
    check("pack_x");
}

int moe_wmma_make_tasks(const std::int32_t* gstart, int n_groups, int tpt, bool biggest_first, std::int32_t* out) {
    struct T { int g, t0, n; };
    std::vector<T> ts;
    const int span = tpt <= 0 ? (1 << 28) : tpt * kTN;
    for (int g = 0; g < n_groups; ++g) {
        const int cnt = gstart[g + 1] - gstart[g];
        for (int t0 = 0; t0 < cnt; t0 += span) ts.push_back({g, t0, std::min(span, cnt - t0)});
    }
    if (biggest_first) std::stable_sort(ts.begin(), ts.end(), [](const T& a, const T& b) { return a.n > b.n; });
    for (std::size_t i = 0; i < ts.size(); ++i) { out[2 * i] = ts[i].g; out[2 * i + 1] = ts[i].t0; }
    return static_cast<int>(ts.size());
}

void moe_wmma_gate_up(int gu_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t gu_row, std::size_t up_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                      const std::int32_t* ent_tok, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* xh, std::uint16_t* hbuf, void* stream) {
    if (n_tasks <= 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const _Float16* X = reinterpret_cast<const _Float16*>(xh);
    _Float16* H = reinterpret_cast<_Float16*>(hbuf);
    const int span = tpt <= 0 ? (1 << 28) : tpt * kTN;
    static const int gu2 = [] { const char* e = std::getenv("STARLIGHT_FN_WMMA_GU2"); return e ? std::atoi(e) : 1; }();
    if (gu2 >= 1 && n_ff % (16 * MOE_GU_WV) == 0) {
        const dim3 g2(static_cast<unsigned>(n_ff / (16 * MOE_GU_WV)), static_cast<unsigned>(n_tasks));
#define GU2_CASE(TY_) case TY_: gu_wmma2<TY_, MOE_GU_WV><<<g2, 32 * MOE_GU_WV, 0, s>>>(grp_ptr, grp_start, ent_tok, X, static_cast<int>(n_embd), static_cast<int>(n_ff), gu_row, up_off, H, tasks, span); check("gu_wmma2"); return;
        switch (gu_type) {
            GU2_CASE(22) GU2_CASE(18) GU2_CASE(21) GU2_CASE(23) GU2_CASE(16) GU2_CASE(17) GU2_CASE(29) GU2_CASE(144)
            default: break;
        }
#undef GU2_CASE
    }
    const dim3 ggu(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(n_tasks));
    switch (gu_type) {
        case 22: gu_wmma<22><<<ggu, kThreads, 0, s>>>(grp_ptr, grp_start, ent_tok, X, static_cast<int>(n_embd), static_cast<int>(n_ff), gu_row, up_off, H, tasks, span); break;
        case 18: gu_wmma<18><<<ggu, kThreads, 0, s>>>(grp_ptr, grp_start, ent_tok, X, static_cast<int>(n_embd), static_cast<int>(n_ff), gu_row, up_off, H, tasks, span); break;
        case 21: gu_wmma<21><<<ggu, kThreads, 0, s>>>(grp_ptr, grp_start, ent_tok, X, static_cast<int>(n_embd), static_cast<int>(n_ff), gu_row, up_off, H, tasks, span); break;
        case 23: gu_wmma<23><<<ggu, kThreads, 0, s>>>(grp_ptr, grp_start, ent_tok, X, static_cast<int>(n_embd), static_cast<int>(n_ff), gu_row, up_off, H, tasks, span); break;
        case 16: gu_wmma<16><<<ggu, kThreads, 0, s>>>(grp_ptr, grp_start, ent_tok, X, static_cast<int>(n_embd), static_cast<int>(n_ff), gu_row, up_off, H, tasks, span); break;
        case 17: gu_wmma<17><<<ggu, kThreads, 0, s>>>(grp_ptr, grp_start, ent_tok, X, static_cast<int>(n_embd), static_cast<int>(n_ff), gu_row, up_off, H, tasks, span); break;
        case 29: gu_wmma<29><<<ggu, kThreads, 0, s>>>(grp_ptr, grp_start, ent_tok, X, static_cast<int>(n_embd), static_cast<int>(n_ff), gu_row, up_off, H, tasks, span); break;
        case 144: gu_wmma<144><<<ggu, kThreads, 0, s>>>(grp_ptr, grp_start, ent_tok, X, static_cast<int>(n_embd), static_cast<int>(n_ff), gu_row, up_off, H, tasks, span); break;
        default: std::fprintf(stderr, "moe_wmma: gate/up type %d\n", gu_type); std::abort();
    }
    check("gu_wmma");
}

void moe_wmma_down(int d_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t d_row, std::size_t down_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                   const std::int32_t* ent_dst, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* hbuf, float* out, void* stream) {
    if (n_tasks <= 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const _Float16* H = reinterpret_cast<const _Float16*>(hbuf);
    const int span = tpt <= 0 ? (1 << 28) : tpt * kTN;
    static const int v2 = [] { const char* e = std::getenv("STARLIGHT_FN_WMMA_V2"); return e ? std::atoi(e) : 1; }();
    if (v2 >= 1 && n_embd % 256 == 0) {
        const dim3 g2(static_cast<unsigned>(n_embd / 256), static_cast<unsigned>(n_tasks));
        switch (d_type) {
            case 20: down_wmma2<20, 1, 16><<<g2, 32 * 16, 0, s>>>(grp_ptr, grp_start, ent_dst, H, static_cast<int>(n_embd), static_cast<int>(n_ff), d_row, down_off, out, tasks, span); check("down_wmma2"); return;
            case 42: down_wmma2<42, 2, 8><<<g2, 32 * 8, 0, s>>>(grp_ptr, grp_start, ent_dst, H, static_cast<int>(n_embd), static_cast<int>(n_ff), d_row, down_off, out, tasks, span); check("down_wmma2"); return;
            case 144: down_wmma2<144, 2, 8><<<g2, 32 * 8, 0, s>>>(grp_ptr, grp_start, ent_dst, H, static_cast<int>(n_embd), static_cast<int>(n_ff), d_row, down_off, out, tasks, span); check("down_wmma2"); return;
            default: break;
        }
    }
    const dim3 gd(static_cast<unsigned>(n_embd / (16 * kDnWaves)), static_cast<unsigned>(n_tasks));
    switch (d_type) {
        case 20: down_wmma<20><<<gd, kDnThreads, 0, s>>>(grp_ptr, grp_start, ent_dst, H, static_cast<int>(n_embd), static_cast<int>(n_ff), d_row, down_off, out, tasks, span); break;
        case 42: down_wmma<42><<<gd, kDnThreads, 0, s>>>(grp_ptr, grp_start, ent_dst, H, static_cast<int>(n_embd), static_cast<int>(n_ff), d_row, down_off, out, tasks, span); break;
        case 144: down_wmma<144><<<gd, kDnThreads, 0, s>>>(grp_ptr, grp_start, ent_dst, H, static_cast<int>(n_embd), static_cast<int>(n_ff), d_row, down_off, out, tasks, span); break;
        default: std::fprintf(stderr, "moe_wmma: down type %d\n", d_type); std::abort();
    }
    check("down_wmma");
}

#include <cmath>

namespace {
__global__ void hadamard_rows_h16_tq_kernel(__half* __restrict__ x, __half* __restrict__ y, int width, const float* __restrict__ signs, float scale) {
    extern __shared__ float hbuf[];
    const int n = blockDim.x, i = threadIdx.x;
    const int64_t col = static_cast<int64_t>(blockIdx.y) * n + i, at = static_cast<int64_t>(blockIdx.x) * width + col;
    float v = __half2float(x[at]);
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
    y[at] = __float2half(hbuf[i] * scale);
}
}

void moe_wmma_tq_rotate_h(std::uint16_t* hbuf, int n_ent, int n_ff, const float* signs_640, void* stream) {
    if (n_ent <= 0 || n_ff != 640 || signs_640 == nullptr) return;
    constexpr int block = 128;
    const float scale = 1.0f / std::sqrt(128.f);
    __half* h = reinterpret_cast<__half*>(hbuf);
    hadamard_rows_h16_tq_kernel<<<dim3(static_cast<unsigned>(n_ent), static_cast<unsigned>(n_ff / block)), block, block * sizeof(float), static_cast<cudaStream_t>(stream)>>>(h, h, n_ff,
                                                                                                                                                                          signs_640, scale);
    check("tq_rotate_h");
}

}
