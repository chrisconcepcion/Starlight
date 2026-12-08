#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "slgguf/ggml/ggml_common.h"
#include "../port/flash_hip/iq1s_grid_dev.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifndef MOE_GU_LEAN
#define MOE_GU_LEAN 1
#endif
#ifndef MOE_GU_WV
#define MOE_GU_WV 8
#endif
#ifndef MOE_DN_WV
#define MOE_DN_WV 8
#endif
#ifndef MOE_ABL_NODEC
#define MOE_ABL_NODEC 0
#endif
#ifndef MOE_ABL_NOMMA
#define MOE_ABL_NOMMA 0
#endif
#ifndef MOE_ABL_NOLDB
#define MOE_ABL_NOLDB 0
#endif
#ifndef MOE_ABL_NOWLD
#define MOE_ABL_NOWLD 0
#endif
#ifndef MOE_ABL_WLDONCE
#define MOE_ABL_WLDONCE 0
#endif
#ifndef MOE_ABL_NOTAB
#define MOE_ABL_NOTAB 0
#endif
#ifndef MOE_GU_TAB32
#define MOE_GU_TAB32 1
#endif

namespace starlight::flash_next {
namespace {

struct h8 { uint32_t w[4]; };

constexpr int kTN = 64;
constexpr int kKC = 256;
constexpr int kRowStride = (kKC / 8 + 1) * 16;
constexpr int kBufBytes = kTN * kRowStride;
constexpr int kDnKC = 128;
constexpr int kDnRowStride = (kDnKC / 8 + 2) * 16;
constexpr int kDnBufBytes = kTN * kDnRowStride;

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    union { __half2 h; uint32_t u; } c;
    c.h = __floats2half2_rn(lo, hi);
    return c.u;
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
    union { __half2 h; uint32_t u; } x, y, r;
    x.u = a;
    y.u = b;
    r.h = __hmul2(x.h, y.h);
    return r.u;
}
__device__ __forceinline__ uint32_t h_bits(float f) { return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(f))); }
__device__ __forceinline__ float h16_to_f(uint32_t v) { return __half2float(__ushort_as_half(static_cast<unsigned short>(v))); }

__device__ __forceinline__ h8 pack8(uint32_t lo, uint32_t hi, uint32_t sgb, float scale) {
    float f[8];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const float a = static_cast<float>((lo >> (8 * t)) & 0xFFu) * scale;
        const float b = static_cast<float>((hi >> (8 * t)) & 0xFFu) * scale;
        f[t] = ((sgb >> t) & 1u) ? -a : a;
        f[t + 4] = ((sgb >> (t + 4)) & 1u) ? -b : b;
    }
    h8 w;
#pragma unroll
    for (int i = 0; i < 4; ++i) w.w[i] = pack_h2(f[2 * i], f[2 * i + 1]);
    return w;
}

__device__ __forceinline__ uint32_t byte_at(const uint32_t* w, int i) { return (w[i >> 2] >> (8 * (i & 3))) & 0xFFu; }
__device__ __forceinline__ uint32_t ld32(const uint16_t* p) { return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16); }

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma16816h(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if MOE_ABL_NOMMA
    c[0] ^= a0 ^ a1 ^ b0;
    c[1] ^= a2 ^ a3 ^ b1;
#else
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(c[0]), "+r"(c[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void mma16816h_first(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if MOE_ABL_NOMMA
    c[0] = a0 ^ a1 ^ b0;
    c[1] = a2 ^ a3 ^ b1;
#else
    asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%8};\n"
        : "=r"(c[0]), "=r"(c[1])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0u));
#endif
}
__device__ __forceinline__ void flush_h(float* c, const uint32_t* h) {
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h[0]));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h[1]));
    c[0] += lo.x; c[1] += lo.y; c[2] += hi.x; c[3] += hi.y;
}
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gsrc, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(d), "l"(gsrc), "r"(sz));
}
__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gsrc, bool valid) {
    const uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const int sz = valid ? 4 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" ::"r"(d), "l"(gsrc), "r"(sz));
}
__device__ __forceinline__ void mma_s8k32(uint32_t* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }

#if MOE_ABL_NOWLD
template <class R> __device__ __forceinline__ R fake_raw(int salt) {
    R r;
    uint32_t* w = reinterpret_cast<uint32_t*>(&r);
#pragma unroll
    for (int i = 0; i < static_cast<int>(sizeof(R) / 4); ++i) w[i] = static_cast<uint32_t>(salt + 31 * threadIdx.x + i) * 0x9E3779B1u;
    return r;
}
#define WLD_GU(F_, ptr_, u_) fake_raw<typename F_::Raw>(u_)
#define WLD_DN(F_, ptr_, kc_, t_) fake_raw<typename F_::Raw>(kc_)
#else
#define WLD_GU(F_, ptr_, u_) F_::load(ptr_, u_)
#define WLD_DN(F_, ptr_, kc_, t_) F_::load(ptr_, kc_, t_)
#endif
#if MOE_ABL_WLDONCE
#define WLD_NEXT_GU(F_, ptr_, u_, prev_) (prev_)
#define WLD_NEXT_DN(F_, ptr_, kc_, t_, prev_) (prev_)
#else
#define WLD_NEXT_GU(F_, ptr_, u_, prev_) WLD_GU(F_, ptr_, u_)
#define WLD_NEXT_DN(F_, ptr_, kc_, t_, prev_) WLD_DN(F_, ptr_, kc_, t_)
#endif

template <int TY> struct GuFmt;

template <> struct GuFmt<22> {
#if MOE_GU_LEAN
#if MOE_GU_TAB32
    static constexpr int kTabWords = 1024;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
        for (int i = tid; i < 1024; i += nthr) {
            const uint64_t x = iq2s_grid[i];
            uint32_t c = 0;
#pragma unroll
            for (int v = 0; v < 8; ++v) c |= (((static_cast<uint32_t>(x >> (8 * v)) & 0xFFu) >> 4) & 3u) << (4 * v);
            t[i] = c;
        }
    }
#else
    static constexpr int kTabWords = 4096 + 1024;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
        for (int i = tid; i < 1024; i += nthr) {
            const uint64_t x = iq2s_grid[i];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t c0 = (static_cast<uint32_t>(x >> (16 * p)) & 0xFFu) >> 4, c1 = (static_cast<uint32_t>(x >> (16 * p + 8)) & 0xFFu) >> 4;
                t[4 * i + p] = (2 * c0) | ((2 * c0 + 1) << 4) | ((2 * c1) << 8) | ((2 * c1 + 1) << 12);
            }
        }
        for (int sb = tid; sb < 256; sb += nthr) {
#pragma unroll
            for (int p = 0; p < 4; ++p) t[4096 + 4 * sb + p] = (((static_cast<uint32_t>(sb) >> (2 * p)) & 1u) << 15) | (((static_cast<uint32_t>(sb) >> (2 * p + 1)) & 1u) << 31);
        }
    }
#endif
#else
    static constexpr int kTabWords = 2048;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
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
        const uint32_t p0 = h_bits(8.0f * scale) | (h_bits(25.0f * scale) << 16);
        const uint32_t p1 = h_bits(43.0f * scale);
        h8 o;
#if MOE_GU_TAB32
        const uint32_t sg0 = (sgb * 0x40008000u) & 0x80008000u, sg1 = (sgb * 0x10002000u) & 0x80008000u, sg2 = (sgb * 0x04000800u) & 0x80008000u, sg3 = (sgb * 0x01000200u) & 0x80008000u;
#endif
#if MOE_GU_TAB32
        const uint32_t c32 = tab[idx];
        const uint32_t sA = __byte_perm(0x00543210u, 0u, c32);
        const uint32_t sB = __byte_perm(0x00543210u, 0u, c32 >> 16);
        o.w[0] = __byte_perm(p0, p1, sA) ^ sg0;
        o.w[1] = __byte_perm(p0, p1, sA >> 16) ^ sg1;
        o.w[2] = __byte_perm(p0, p1, sB) ^ sg2;
        o.w[3] = __byte_perm(p0, p1, sB >> 16) ^ sg3;
#else
#if MOE_ABL_NOTAB
        const uint4 sel = make_uint4(idx * 0x9E3779B1u, idx * 0x85EBCA6Bu, idx ^ 0x1234u, idx + 0x5555u);
        const uint4 sg = make_uint4(sgb * 0x80008000u, sgb * 0x40008000u, sgb * 0x10002000u, sgb * 0x04000800u);
#else
        const uint4 sel = reinterpret_cast<const uint4*>(tab)[idx];
        const uint4 sg = reinterpret_cast<const uint4*>(tab + 4096)[sgb];
#endif
        o.w[0] = __byte_perm(p0, p1, sel.x) ^ sg.x;
        o.w[1] = __byte_perm(p0, p1, sel.y) ^ sg.y;
        o.w[2] = __byte_perm(p0, p1, sel.z) ^ sg.z;
        o.w[3] = __byte_perm(p0, p1, sel.w) ^ sg.w;
#endif
        return o;
#else
        const uint2 g = reinterpret_cast<const uint2*>(tab)[idx];
        return pack8(g.x, g.y, sgb, h16_to_f(r.d) * (0.5f + ls) * 0.25f);
#endif
    }
};

template <> struct GuFmt<16> {
    static constexpr int kTabWords = 512;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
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
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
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

template <> struct GuFmt<18> {
    static constexpr int kTabWords = 256;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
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
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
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
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
        (void)nthr;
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
        const uint16_t* q = reinterpret_cast<const uint16_t*>(b + 8 + 16 * ib);
#pragma unroll
        for (int k = 0; k < 8; ++k) r.qs[k] = ld32(q + 2 * k);
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const float* kv = reinterpret_cast<const float*>(tab);
        const int s = j >> 2, p = j & 3, wb = 4 * s + 2 * (p & 1), sh = 4 * (p >> 1);
        const float dl = h16_to_f(r.d) * static_cast<float>(static_cast<int>((r.sc >> (8 * s)) & 0xFFu) - 32);
        float f[8];
#pragma unroll
        for (int t = 0; t < 8; ++t) f[t] = dl * kv[(r.qs[wb + (t >> 2)] >> (8 * (t & 3) + sh)) & 0xFu];
        h8 w;
#pragma unroll
        for (int i = 0; i < 4; ++i) w.w[i] = pack_h2(f[2 * i], f[2 * i + 1]);
        return w;
    }
};

template <> struct GuFmt<29> {
    static constexpr int kTabWords = 4096;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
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
        float f[8];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            f[t] = dl * (static_cast<float>(static_cast<int8_t>((gr.x >> (8 * t)) & 0xFFu)) + delta);
            f[t + 4] = dl * (static_cast<float>(static_cast<int8_t>((gr.y >> (8 * t)) & 0xFFu)) + delta);
        }
        h8 w;
#pragma unroll
        for (int i = 0; i < 4; ++i) w.w[i] = pack_h2(f[2 * i], f[2 * i + 1]);
        return w;
    }
};

template <int TD> struct DnFmt;

template <> struct DnFmt<20> {
    struct Raw { uint32_t qs[4], d; };
    static constexpr int kTabWords = 256;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
        for (int i = tid; i < 256; i += nthr) t[i] = h_bits(static_cast<float>(kvalues_iq4nl[i & 15])) | (h_bits(static_cast<float>(kvalues_iq4nl[i >> 4])) << 16);
    }
    __device__ static Raw load(const uint8_t* row, int kc, int t) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>((kc >> 5) + t) * 18);
        Raw r;
        r.d = p[0];
#pragma unroll
        for (int w = 0; w < 4; ++w) r.qs[w] = ld32(p + 1 + 2 * w);
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const int wb = 2 * (j & 1), sh = 4 * (j >> 1);
        const uint32_t w0 = r.qs[wb], w1 = r.qs[wb + 1];
        const uint32_t dd = (r.d & 0xFFFFu) | (r.d << 16);
        h8 o;
        o.w[0] = hmul2u(tab[((w0 >> sh) & 0xFu) | (((w0 >> (sh + 8)) & 0xFu) << 4)], dd);
        o.w[1] = hmul2u(tab[((w0 >> (sh + 16)) & 0xFu) | (((w0 >> (sh + 24)) & 0xFu) << 4)], dd);
        o.w[2] = hmul2u(tab[((w1 >> sh) & 0xFu) | (((w1 >> (sh + 8)) & 0xFu) << 4)], dd);
        o.w[3] = hmul2u(tab[((w1 >> (sh + 16)) & 0xFu) | (((w1 >> (sh + 24)) & 0xFu) << 4)], dd);
        return o;
    }
};

template <> struct DnFmt<42> {
    struct Raw { uint32_t qs[2], d; };
    static constexpr int kTabWords = 512;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
        auto kv = [](int c) -> uint32_t { return c == 0 ? 0xBC00u : c == 1 ? 0x0000u : c == 2 ? 0x3C00u : 0x4000u; };
        for (int i = tid; i < 256; i += nthr) {
            t[2 * i] = kv(i & 3) | (kv((i >> 2) & 3) << 16);
            t[2 * i + 1] = kv((i >> 4) & 3) | (kv((i >> 6) & 3) << 16);
        }
    }
    __device__ static Raw load(const uint8_t* row, int kc, int t) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>((kc >> 6) + (t >> 1)) * 18);
        Raw r;
        r.d = p[0];
        r.qs[0] = ld32(p + 1 + 4 * (t & 1));
        r.qs[1] = ld32(p + 3 + 4 * (t & 1));
        return r;
    }
    __device__ static h8 unit(const Raw& r, int j, const uint32_t* tab) {
        const uint32_t v = (r.qs[j >> 1] >> (16 * (j & 1))) & 0xFFFFu;
        const uint2 e0 = reinterpret_cast<const uint2*>(tab)[v & 0xFFu], e1 = reinterpret_cast<const uint2*>(tab)[v >> 8];
        const uint32_t dd = (r.d & 0xFFFFu) | (r.d << 16);
        h8 o;
        o.w[0] = hmul2u(e0.x, dd);
        o.w[1] = hmul2u(e0.y, dd);
        o.w[2] = hmul2u(e1.x, dd);
        o.w[3] = hmul2u(e1.y, dd);
        return o;
    }
};

#include "moe_mma_tq.cuh"

template <int TY, int WV, int NQ, int FL>
__device__ __forceinline__ void gu_tile(const uint8_t* __restrict__ gr0, const uint8_t* __restrict__ gr1, const uint8_t* __restrict__ ur0, const uint8_t* __restrict__ ur1,
                                        const int32_t* __restrict__ ent_tok, const __half* __restrict__ xh, __half* __restrict__ H, int n_embd, int n_ff, int e0, int cnt, int t0, int row0,
                                        unsigned char* sbuf, const uint32_t* tab, int& cc) {
    using F = GuFmt<TY>;
    constexpr int NT = 32 * WV;
    constexpr int kPass = kTN * 32 / NT;
#ifdef MOE_GU_UPAT
    constexpr int kUpAt = MOE_GU_UPAT;
#else
    constexpr int kUpAt = (TY == 22 || TY == 21 || TY == 29 || TY == 18) ? 4 : 0;
#endif
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int c16 = tid & 31;
    const __half* xrow[kPass];
#pragma unroll
    for (int m = 0; m < kPass; ++m) {
        const int tt = t0 + (tid >> 5) + (NT / 32) * m;
        xrow[m] = (tt < cnt) ? xh + static_cast<size_t>(ent_tok[e0 + tt]) * n_embd : nullptr;
    }
    auto stage = [&](int kc, unsigned char* buf) {
#pragma unroll
        for (int m = 0; m < kPass; ++m) {
            const int r = (tid >> 5) + (NT / 32) * m;
            unsigned char* dst = buf + r * kRowStride + ((c16 ^ ((c16 >> 3) << 1)) << 4);
            cp_async16(dst, xrow[m] ? xrow[m] + kc + c16 * 8 : xh, xrow[m] != nullptr);
        }
    };
    float cg[NQ][4], cu[NQ][4];
    uint32_t hg[FL ? NQ : 1][2], hu[FL ? NQ : 1][2];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { cg[q][i] = 0.f; cu[q][i] = 0.f; }
    }
    typename F::Raw rg0 = WLD_GU(F, gr0, 8 * t), rg1 = WLD_GU(F, gr1, 8 * t), ru0 = WLD_GU(F, ur0, 8 * t), ru1 = WLD_GU(F, ur1, 8 * t);
    stage(0, sbuf + (cc & 1) * kBufBytes);
    cp_async_commit();
    for (int kc = 0; kc < n_embd; kc += kKC, ++cc) {
        cp_async_wait0();
        __syncthreads();
        typename F::Raw ng0 = rg0, ng1 = rg1, nu0 = ru0, nu1 = ru1;
        const bool more = kc + kKC < n_embd;
        const int u0 = ((kc + kKC) >> 3) + 8 * t;
        if (more) {
            ng0 = WLD_NEXT_GU(F, gr0, u0, rg0);
            ng1 = WLD_NEXT_GU(F, gr1, u0, rg1);
            if (kUpAt == 0) {
                nu0 = WLD_NEXT_GU(F, ur0, u0, ru0);
                nu1 = WLD_NEXT_GU(F, ur1, u0, ru1);
            }
            stage(kc + kKC, sbuf + ((cc + 1) & 1) * kBufBytes);
        }
        cp_async_commit();
        const unsigned char* cur = sbuf + (cc & 1) * kBufBytes;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (kUpAt > 0 && j == kUpAt && more) {
                nu0 = WLD_NEXT_GU(F, ur0, u0, ru0);
                nu1 = WLD_NEXT_GU(F, ur1, u0, ru1);
            }
#if MOE_ABL_NODEC
            auto U = [&](const typename F::Raw& r, int jj) { const uint32_t* w = reinterpret_cast<const uint32_t*>(&r); h8 o; o.w[0] = w[jj & 1] ^ (static_cast<uint32_t>(jj) * 0x01000100u); o.w[1] = w[(jj + 1) & 1]; o.w[2] = w[jj & 1] + 3u; o.w[3] = w[(jj + 1) & 1] ^ 5u; return o; };
            const h8 wg0 = U(rg0, j), wg1 = U(rg1, j), wu0 = U(ru0, j), wu1 = U(ru1, j);
#else
            const h8 wg0 = F::unit(rg0, j, tab), wg1 = F::unit(rg1, j, tab), wu0 = F::unit(ru0, j, tab), wu1 = F::unit(ru1, j, tab);
#endif
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
#if MOE_ABL_NOLDB
                const uint4 b = make_uint4(0x3c00u + j, 0x3c00u + q, 0x3c00u, 0x3c00u + j + q);
#else
                const uint4 b = *reinterpret_cast<const uint4*>(cur + (8 * q + g) * kRowStride + (((8 * t + j) ^ (2 * t)) << 4));
#endif
                if constexpr (FL == 0) {
                    mma16816(cg[q], wg0.w[0], wg1.w[0], wg0.w[1], wg1.w[1], b.x, b.y);
                    mma16816(cu[q], wu0.w[0], wu1.w[0], wu0.w[1], wu1.w[1], b.x, b.y);
                    mma16816(cg[q], wg0.w[2], wg1.w[2], wg0.w[3], wg1.w[3], b.z, b.w);
                    mma16816(cu[q], wu0.w[2], wu1.w[2], wu0.w[3], wu1.w[3], b.z, b.w);
                } else {
                    if (j % FL == 0) {
                        mma16816h_first(hg[q], wg0.w[0], wg1.w[0], wg0.w[1], wg1.w[1], b.x, b.y);
                        mma16816h_first(hu[q], wu0.w[0], wu1.w[0], wu0.w[1], wu1.w[1], b.x, b.y);
                    } else {
                        mma16816h(hg[q], wg0.w[0], wg1.w[0], wg0.w[1], wg1.w[1], b.x, b.y);
                        mma16816h(hu[q], wu0.w[0], wu1.w[0], wu0.w[1], wu1.w[1], b.x, b.y);
                    }
                    mma16816h(hg[q], wg0.w[2], wg1.w[2], wg0.w[3], wg1.w[3], b.z, b.w);
                    mma16816h(hu[q], wu0.w[2], wu1.w[2], wu0.w[3], wu1.w[3], b.z, b.w);
                    if (j % FL == FL - 1) { flush_h(cg[q], hg[q]); flush_h(cu[q], hu[q]); }
                }
            }
        }
        rg0 = ng0; rg1 = ng1; ru0 = nu0; ru1 = nu1;
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = t0 + 8 * q + 2 * t + (i & 1);
            if (tok < cnt) {
                const float gv = cg[q][i];
                H[static_cast<size_t>(e0 + tok) * n_ff + row0 + g + 8 * (i >> 1)] = __float2half_rn((gv / (1.0f + __expf(-gv))) * cu[q][i]);
            }
        }
    }
}

template <int TY, int WV, int FL>
__global__ void __launch_bounds__(32 * WV, 1) gu_mma(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_tok,
                                                       const __half* __restrict__ xh, int n_embd, int n_ff, size_t gu_row, size_t up_off, __half* __restrict__ H,
                                                       const int32_t* __restrict__ tasks, int tile_span) {
    using F = GuFmt<TY>;
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* sbuf = smem;
    uint32_t* tab = reinterpret_cast<uint32_t*>(smem + 2 * kBufBytes);
    const int g = tasks[2 * blockIdx.y], t_begin = tasks[2 * blockIdx.y + 1];
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    if (t_begin >= cnt) return;
    const int t_end = min(cnt, t_begin + tile_span);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, gg = lane >> 2;
    const int row0 = blockIdx.x * (16 * WV) + wave * 16;
    const uint8_t* gr0 = blob + static_cast<size_t>(row0 + gg) * gu_row;
    const uint8_t* gr1 = blob + static_cast<size_t>(row0 + gg + 8) * gu_row;
    const uint8_t* ur0 = blob + up_off + static_cast<size_t>(row0 + gg) * gu_row;
    const uint8_t* ur1 = blob + up_off + static_cast<size_t>(row0 + gg + 8) * gu_row;
    F::fill_tab(tab, tid, 32 * WV);
    int cc = 0;
    for (int t0 = t_begin; t0 < t_end; t0 += kTN) {
        const int nq8 = min(8, (cnt - t0 + 7) >> 3);
        if (nq8 >= 7) gu_tile<TY, WV, 8, FL>(gr0, gr1, ur0, ur1, ent_tok, xh, H, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
        else if (nq8 >= 5) gu_tile<TY, WV, 6, FL>(gr0, gr1, ur0, ur1, ent_tok, xh, H, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
        else if (nq8 >= 3) gu_tile<TY, WV, 4, FL>(gr0, gr1, ur0, ur1, ent_tok, xh, H, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
        else gu_tile<TY, WV, 2, FL>(gr0, gr1, ur0, ur1, ent_tok, xh, H, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
    }
}

template <int TD, int WV, int NQ, int FL>
__device__ __forceinline__ void dn_tile(const uint8_t* __restrict__ wr0, const uint8_t* __restrict__ wr1, const int32_t* __restrict__ ent_dst, const __half* __restrict__ H, float* __restrict__ out,
                                        int n_embd, int n_ff, int e0, int cnt, int t0, int row0, unsigned char* sbuf, const uint32_t* tab, int& cc) {
    using F = DnFmt<TD>;
    constexpr int NT = 32 * WV;
    constexpr int kPass = kTN * 16 / NT;
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int c16 = tid & 15;
    const __half* hrow[kPass];
#pragma unroll
    for (int m = 0; m < kPass; ++m) {
        const int tt = t0 + (tid >> 4) + (NT / 16) * m;
        hrow[m] = (tt < cnt) ? H + static_cast<size_t>(e0 + tt) * n_ff : nullptr;
    }
    auto stage = [&](int kc, unsigned char* buf) {
#pragma unroll
        for (int m = 0; m < kPass; ++m) {
            const int r = (tid >> 4) + (NT / 16) * m;
            unsigned char* dst = buf + r * kDnRowStride + ((c16 ^ ((c16 >> 3) & 1)) << 4);
            cp_async16(dst, hrow[m] ? hrow[m] + kc + c16 * 8 : H, hrow[m] != nullptr);
        }
    };
    float acc[NQ][4];
    uint32_t hh[FL ? NQ : 1][2];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[q][i] = 0.f;
    }
    typename F::Raw r0 = F::load(wr0, 0, t), r1 = F::load(wr1, 0, t);
    stage(0, sbuf + (cc & 1) * kDnBufBytes);
    cp_async_commit();
    for (int kc = 0; kc < n_ff; kc += kDnKC, ++cc) {
        cp_async_wait0();
        __syncthreads();
        typename F::Raw n0 = r0, n1 = r1;
        if (kc + kDnKC < n_ff) {
            n0 = F::load(wr0, kc + kDnKC, t);
            n1 = F::load(wr1, kc + kDnKC, t);
            stage(kc + kDnKC, sbuf + ((cc + 1) & 1) * kDnBufBytes);
        }
        cp_async_commit();
        const unsigned char* cur = sbuf + (cc & 1) * kDnBufBytes;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const h8 w0 = F::unit(r0, j, tab), w1 = F::unit(r1, j, tab);
            const int cj = (4 * t + j) ^ (t >> 1);
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const uint4 b = *reinterpret_cast<const uint4*>(cur + (8 * q + g) * kDnRowStride + (cj << 4));
                if constexpr (FL == 0) {
                    mma16816(acc[q], w0.w[0], w1.w[0], w0.w[1], w1.w[1], b.x, b.y);
                    mma16816(acc[q], w0.w[2], w1.w[2], w0.w[3], w1.w[3], b.z, b.w);
                } else {
                    if (j % FL == 0) mma16816h_first(hh[q], w0.w[0], w1.w[0], w0.w[1], w1.w[1], b.x, b.y);
                    else mma16816h(hh[q], w0.w[0], w1.w[0], w0.w[1], w1.w[1], b.x, b.y);
                    mma16816h(hh[q], w0.w[2], w1.w[2], w0.w[3], w1.w[3], b.z, b.w);
                    if (j % FL == FL - 1) flush_h(acc[q], hh[q]);
                }
            }
        }
        r0 = n0; r1 = n1;
    }
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = t0 + 8 * q + 2 * t + (i & 1);
            if (tok < cnt) out[static_cast<size_t>(ent_dst[e0 + tok]) * n_embd + row0 + g + 8 * (i >> 1)] = acc[q][i];
        }
    }
}

template <int TD, int WV, int FL>
__global__ void __launch_bounds__(32 * WV, 1) dn_mma(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_dst,
                                                       const __half* __restrict__ H, int n_embd, int n_ff, size_t d_row, size_t down_off, float* __restrict__ out,
                                                       const int32_t* __restrict__ tasks, int tile_span) {
    using F = DnFmt<TD>;
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* sbuf = smem;
    uint32_t* tab = reinterpret_cast<uint32_t*>(smem + 2 * kDnBufBytes);
    const int g = tasks[2 * blockIdx.y], t_begin = tasks[2 * blockIdx.y + 1];
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    if (t_begin >= cnt) return;
    const int t_end = min(cnt, t_begin + tile_span);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, gg = lane >> 2;
    const int row0 = blockIdx.x * (16 * WV) + wave * 16;
    const uint8_t* wr0 = blob + down_off + static_cast<size_t>(row0 + gg) * d_row;
    const uint8_t* wr1 = blob + down_off + static_cast<size_t>(row0 + gg + 8) * d_row;
    F::fill_tab(tab, tid, 32 * WV);
    int cc = 0;
    for (int t0 = t_begin; t0 < t_end; t0 += kTN) {
        const int nq8 = min(8, (cnt - t0 + 7) >> 3);
        if (nq8 >= 7) dn_tile<TD, WV, 8, FL>(wr0, wr1, ent_dst, H, out, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
        else if (nq8 >= 5) dn_tile<TD, WV, 6, FL>(wr0, wr1, ent_dst, H, out, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
        else if (nq8 >= 3) dn_tile<TD, WV, 4, FL>(wr0, wr1, ent_dst, H, out, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
        else dn_tile<TD, WV, 2, FL>(wr0, wr1, ent_dst, H, out, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
    }
}

constexpr int kI8Stride = 160;
constexpr int kI8ScaleOff = kTN * kI8Stride;
constexpr int kI8BufBytes = kI8ScaleOff + 4 * kTN * 4;

__device__ unsigned g_rows16_st[4];

__global__ void h8_quant_k(const __half* __restrict__ H, int8_t* __restrict__ H8, float* __restrict__ HS, int n_ent, int n_ff) {
    const int ppr = n_ff >> 3;
    const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const bool live = i < static_cast<long long>(n_ent) * ppr;
    const int e = live ? static_cast<int>(i / ppr) : 0, pr = live ? static_cast<int>(i % ppr) : 0;
    float v[8];
    float m = 0.f;
    if (live) {
        const uint4 raw = *reinterpret_cast<const uint4*>(H + static_cast<size_t>(e) * n_ff + 8 * pr);
        const uint32_t w[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            v[2 * k] = h16_to_f(w[k] & 0xFFFFu);
            v[2 * k + 1] = h16_to_f(w[k] >> 16);
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) m = fmaxf(m, fabsf(v[k]));
    }
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    if (!live) return;
    const float inv = m > 0.f ? 127.0f / m : 0.f;
    uint32_t q[2] = {0u, 0u};
#pragma unroll
    for (int k = 0; k < 8; ++k) q[k >> 2] |= (static_cast<uint32_t>(__float2int_rn(v[k] * inv)) & 0xFFu) << (8 * (k & 3));
    const int b = pr >> 2, j = pr & 3;
    uint32_t* dst = reinterpret_cast<uint32_t*>(H8 + static_cast<size_t>(e) * n_ff + 32 * b);
    dst[2 * ((2 * j) & 3) + (j >> 1)] = q[0];
    dst[2 * ((2 * j + 1) & 3) + (j >> 1)] = q[1];
    if (j == 0) HS[static_cast<size_t>(b) * n_ent + e] = m * (1.0f / 127.0f);
}

__device__ __forceinline__ uint2 iq4nl_lut8(uint32_t q4) {
    constexpr uint32_t T0 = 0xBFAD9881u, T1 = 0xF6EADDCFu, T2 = 0x26190D01u, T3 = 0x71594535u;
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    uint32_t tmp[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t low = __byte_perm(T0, T1, q4 >> (16 * i));
        const uint32_t high = __byte_perm(T2, T3, q4 >> (16 * i));
        tmp[i] = __byte_perm(low, high, sel >> (16 * i));
    }
    return make_uint2(__byte_perm(tmp[0], tmp[1], 0x6420), __byte_perm(tmp[0], tmp[1], 0x7531));
}

template <int TD> struct Dn8Fmt;

template <> struct Dn8Fmt<20> {
    struct Raw { uint32_t qs[4], d[4]; };
    static constexpr int kTabWords = 0;
    __device__ static void fill_tab(uint32_t*, int, int) {}
    __device__ static Raw load(const uint8_t* row, int kc, int t) {
        Raw r;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const uint16_t* p = reinterpret_cast<const uint16_t*>(row + static_cast<size_t>((kc >> 5) + s) * 18);
            r.d[s] = p[0];
            r.qs[s] = ld32(p + 1 + 2 * t);
        }
        return r;
    }
    __device__ static void step(const Raw& r, int s, const uint32_t*, uint32_t& lo, uint32_t& hi, float& ws) {
        const uint2 v = iq4nl_lut8(r.qs[s]);
        lo = v.x;
        hi = v.y;
        ws = h16_to_f(r.d[s]);
    }
};

template <> struct Dn8Fmt<42> {
    struct Raw { uint32_t b[2], d[2]; };
    static constexpr int kTabWords = 256;
    __device__ static void fill_tab(uint32_t* t, int tid, int nthr) {
        for (int i = tid; i < 256; i += nthr) {
            uint32_t w = 0;
            for (int j = 0; j < 4; ++j) w |= static_cast<uint32_t>((((i >> (2 * j)) & 3) - 1) & 0xFF) << (8 * j);
            t[i] = w;
        }
    }
    __device__ static Raw load(const uint8_t* row, int kc, int t) {
        Raw r;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const uint8_t* p = row + static_cast<size_t>((kc >> 6) + bi) * 18;
            r.d[bi] = *reinterpret_cast<const uint16_t*>(p);
            r.b[bi] = static_cast<uint32_t>(p[2 + t]) | (static_cast<uint32_t>(p[6 + t]) << 8) | (static_cast<uint32_t>(p[10 + t]) << 16) | (static_cast<uint32_t>(p[14 + t]) << 24);
        }
        return r;
    }
    __device__ static void step(const Raw& r, int s, const uint32_t* tab, uint32_t& lo, uint32_t& hi, float& ws) {
        const uint32_t b = r.b[s >> 1] >> (16 * (s & 1));
        lo = tab[b & 0xFFu];
        hi = tab[(b >> 8) & 0xFFu];
        ws = h16_to_f(r.d[s >> 1]);
    }
};

template <int TD, int WV, int NQ, bool OUT16>
__device__ __forceinline__ void dn8_tile(const uint8_t* __restrict__ wr0, const uint8_t* __restrict__ wr1, const int32_t* __restrict__ ent_dst, const int8_t* __restrict__ H8, const float* __restrict__ HS,
                                         int n_ent, float* __restrict__ out, int n_embd, int n_ff, int e0, int cnt, int t0, int row0, unsigned char* sbuf, const uint32_t* tab, int& cc) {
    using F = Dn8Fmt<TD>;
    static_assert(WV == 8, "the staging maps below assume 256 threads");
    const int tid = threadIdx.x, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int sr = tid >> 3, sc = tid & 7;
    const int8_t* hrow0 = (t0 + sr < cnt) ? H8 + static_cast<size_t>(e0 + t0 + sr) * n_ff : nullptr;
    const int8_t* hrow1 = (t0 + sr + 32 < cnt) ? H8 + static_cast<size_t>(e0 + t0 + sr + 32) * n_ff : nullptr;
    const bool sv = t0 + (tid & 63) < cnt;
    const float* hs_src = HS + static_cast<size_t>(tid >> 6) * n_ent + e0 + t0 + (tid & 63);
    auto stage = [&](int kc, unsigned char* buf) {
        cp_async16(buf + sr * kI8Stride + sc * 16, hrow0 ? hrow0 + kc + sc * 16 : H8, hrow0 != nullptr);
        cp_async16(buf + (sr + 32) * kI8Stride + sc * 16, hrow1 ? hrow1 + kc + sc * 16 : H8, hrow1 != nullptr);
        cp_async4(buf + kI8ScaleOff + tid * 4, sv ? hs_src + static_cast<size_t>(kc >> 5) * n_ent : HS, sv);
    };
    float acc[NQ][4];
#pragma unroll
    for (int q = 0; q < NQ; ++q) {
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[q][i] = 0.f;
    }
    typename F::Raw r0 = WLD_DN(F, wr0, 0, t), r1 = WLD_DN(F, wr1, 0, t);
    stage(0, sbuf + (cc & 1) * kI8BufBytes);
    cp_async_commit();
    for (int kc = 0; kc < n_ff; kc += kDnKC, ++cc) {
        cp_async_wait0();
        __syncthreads();
        typename F::Raw n0 = r0, n1 = r1;
        if (kc + kDnKC < n_ff) {
            n0 = WLD_NEXT_DN(F, wr0, kc + kDnKC, t, r0);
            n1 = WLD_NEXT_DN(F, wr1, kc + kDnKC, t, r1);
            stage(kc + kDnKC, sbuf + ((cc + 1) & 1) * kI8BufBytes);
        }
        cp_async_commit();
        const unsigned char* cur = sbuf + (cc & 1) * kI8BufBytes;
        const float* csc = reinterpret_cast<const float*>(cur + kI8ScaleOff);
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            uint32_t a0, a1, a2, a3;
            float ws0, ws1;
            F::step(r0, s, tab, a0, a2, ws0);
            F::step(r1, s, tab, a1, a3, ws1);
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                const uint2 b = *reinterpret_cast<const uint2*>(cur + (8 * q + g) * kI8Stride + 32 * s + 8 * t);
                const float2 as = *reinterpret_cast<const float2*>(csc + s * kTN + 8 * q + 2 * t);
                uint32_t c[4] = {0u, 0u, 0u, 0u};
                mma_s8k32(c, a0, a1, a2, a3, b.x, b.y);
                acc[q][0] = fmaf(as.x * ws0, __int2float_rn(static_cast<int>(c[0])), acc[q][0]);
                acc[q][1] = fmaf(as.y * ws0, __int2float_rn(static_cast<int>(c[1])), acc[q][1]);
                acc[q][2] = fmaf(as.x * ws1, __int2float_rn(static_cast<int>(c[2])), acc[q][2]);
                acc[q][3] = fmaf(as.y * ws1, __int2float_rn(static_cast<int>(c[3])), acc[q][3]);
            }
        }
        r0 = n0; r1 = n1;
    }
    if constexpr (OUT16) {
        unsigned short* o16 = reinterpret_cast<unsigned short*>(out);
        unsigned bad = 0, sat = 0, mx = 0;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = t0 + 8 * q + 2 * t + (i & 1);
                if (tok < cnt) {
                    const float x = acc[q][i];
                    unsigned short hb;
                    asm("cvt.rn.satfinite.f16.f32 %0, %1;" : "=h"(hb) : "f"(x));
                    o16[static_cast<size_t>(ent_dst[e0 + tok]) * n_embd + row0 + g + 8 * (i >> 1)] = hb;
                    const unsigned a = __float_as_uint(x) & 0x7FFFFFFFu;
                    const bool fin = a < 0x7F800000u;
                    bad += fin ? 0u : 1u;
                    sat += (fin && a > 0x477FE000u) ? 1u : 0u;
                    mx = max(mx, fin ? a : 0u);
                }
            }
        }
        bad = __reduce_add_sync(0xffffffffu, bad);
        sat = __reduce_add_sync(0xffffffffu, sat);
        mx = __reduce_max_sync(0xffffffffu, mx);
        if (lane == 0) {
            if (bad) atomicAdd(&g_rows16_st[0], bad);
            if (sat) atomicAdd(&g_rows16_st[1], sat);
            if (mx > *reinterpret_cast<volatile unsigned*>(&g_rows16_st[2])) atomicMax(&g_rows16_st[2], mx);
        }
    } else {
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int tok = t0 + 8 * q + 2 * t + (i & 1);
                if (tok < cnt) out[static_cast<size_t>(ent_dst[e0 + tok]) * n_embd + row0 + g + 8 * (i >> 1)] = acc[q][i];
            }
        }
    }
}

template <int TD, int WV, bool OUT16>
__global__ void __launch_bounds__(32 * WV, 2) dn8_mma(const unsigned long long* __restrict__ grp_ptr, const int32_t* __restrict__ grp_start, const int32_t* __restrict__ ent_dst,
                                                        const int8_t* __restrict__ H8, const float* __restrict__ HS, int n_ent, int n_embd, int n_ff, size_t d_row, size_t down_off,
                                                        float* __restrict__ out, const int32_t* __restrict__ tasks, int tile_span) {
    using F = Dn8Fmt<TD>;
    extern __shared__ __align__(16) unsigned char smem[];
    unsigned char* sbuf = smem;
    uint32_t* tab = reinterpret_cast<uint32_t*>(smem + 2 * kI8BufBytes);
    const int g = tasks[2 * blockIdx.y], t_begin = tasks[2 * blockIdx.y + 1];
    const int e0 = grp_start[g], cnt = grp_start[g + 1] - e0;
    if (t_begin >= cnt) return;
    const int t_end = min(cnt, t_begin + tile_span);
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, gg = lane >> 2;
    const int row0 = blockIdx.x * (16 * WV) + wave * 16;
    const uint8_t* wr0 = blob + down_off + static_cast<size_t>(row0 + gg) * d_row;
    const uint8_t* wr1 = blob + down_off + static_cast<size_t>(row0 + gg + 8) * d_row;
    F::fill_tab(tab, tid, 32 * WV);
    int cc = 0;
    for (int t0 = t_begin; t0 < t_end; t0 += kTN) {
        const int nq8 = min(8, (cnt - t0 + 7) >> 3);
        if (nq8 >= 7) dn8_tile<TD, WV, 8, OUT16>(wr0, wr1, ent_dst, H8, HS, n_ent, out, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
        else if (nq8 >= 5) dn8_tile<TD, WV, 6, OUT16>(wr0, wr1, ent_dst, H8, HS, n_ent, out, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
        else if (nq8 >= 3) dn8_tile<TD, WV, 4, OUT16>(wr0, wr1, ent_dst, H8, HS, n_ent, out, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
        else dn8_tile<TD, WV, 2, OUT16>(wr0, wr1, ent_dst, H8, HS, n_ent, out, n_embd, n_ff, e0, cnt, t0, row0, sbuf, tab, cc);
    }
}

template <int TY>
__global__ void probe_gu(const uint8_t* __restrict__ blob, int n_k, size_t row_bytes, __half* __restrict__ out) {
    using F = GuFmt<TY>;
    extern __shared__ __align__(16) unsigned char smem[];
    uint32_t* tab = reinterpret_cast<uint32_t*>(smem);
    F::fill_tab(tab, threadIdx.x, blockDim.x);
    __syncthreads();
    const uint8_t* row = blob + static_cast<size_t>(blockIdx.x) * row_bytes;
    for (int u = threadIdx.x; u < n_k / 8; u += blockDim.x) {
        const typename F::Raw r = F::load(row, u & ~7);
        const h8 w = F::unit(r, u & 7, tab);
        uint4* o = reinterpret_cast<uint4*>(out + static_cast<size_t>(blockIdx.x) * n_k + 8 * u);
        *o = make_uint4(w.w[0], w.w[1], w.w[2], w.w[3]);
    }
}
template <int TD>
__global__ void probe_dn(const uint8_t* __restrict__ blob, int n_k, size_t row_bytes, __half* __restrict__ out) {
    using F = DnFmt<TD>;
    extern __shared__ __align__(16) unsigned char smem[];
    uint32_t* tab = reinterpret_cast<uint32_t*>(smem);
    F::fill_tab(tab, threadIdx.x, blockDim.x);
    __syncthreads();
    const uint8_t* row = blob + static_cast<size_t>(blockIdx.x) * row_bytes;
    for (int u = threadIdx.x; u < n_k / 8; u += blockDim.x) {
        const int kc = 128 * (u / 16), t = (u >> 2) & 3;
        const typename F::Raw r = F::load(row, kc, t);
        const h8 w = F::unit(r, u & 3, tab);
        uint4* o = reinterpret_cast<uint4*>(out + static_cast<size_t>(blockIdx.x) * n_k + 8 * u);
        *o = make_uint4(w.w[0], w.w[1], w.w[2], w.w[3]);
    }
}

__global__ void pack_x_kernel(const float* __restrict__ h, __half* __restrict__ xh, size_t n8) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const float4 a = reinterpret_cast<const float4*>(h)[2 * i], b = reinterpret_cast<const float4*>(h)[2 * i + 1];
    uint4 o;
    o.x = pack_h2(a.x, a.y);
    o.y = pack_h2(a.z, a.w);
    o.z = pack_h2(b.x, b.y);
    o.w = pack_h2(b.z, b.w);
    reinterpret_cast<uint4*>(xh)[i] = o;
}

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "moe_mma: %s: %s\n", what, cudaGetErrorString(e));
        std::abort();
    }
}

bool sabotage_token(const char* want) {
    const char* e = std::getenv("STARLIGHT_FN_SABOTAGE");
    if (!e) return false;
    std::string tok;
    for (const char* q = e;; ++q) {
        if (*q == ',' || *q == '\0') {
            if (tok == want) return true;
            tok.clear();
            if (*q == '\0') return false;
        } else tok += *q;
    }
}

template <class K> void opt_in_smem(K kernel, size_t bytes) {
    if (bytes > 48 * 1024 && cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) != cudaSuccess) {
        std::fprintf(stderr, "moe_mma: cannot raise the dynamic shared memory of a kernel to %zu bytes\n", bytes);
        std::abort();
    }
}

template <class K> void opt_in_smem_per_device(K kernel, size_t bytes, std::once_flag (&flags)[64]) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void)cudaGetLastError();
        opt_in_smem(kernel, bytes);
        return;
    }
    static const bool shared = sabotage_token("mma_smem_once");
    std::call_once(flags[shared ? 0 : dev], [&] { opt_in_smem(kernel, bytes); });
}

int f16acc_fl() {
    static const int fl = [] {
        const char* e = std::getenv("STARLIGHT_FN_MMA_F16ACC");
        if (!e || e[0] == '\0') return 4;
        if (e[0] == '0') return 0;
        const int n = std::atoi(e);
        return (n == 1 || n == 2 || n == 4) ? n : 2;
    }();
    return fl;
}
int fl_for(bool sabotaged_type) {
    static const bool lost = sabotage_token("mma_f16_tail_lost");
    const int fl = f16acc_fl();
    return (fl != 0 && lost && sabotaged_type) ? 3 : fl;
}

template <int TY, int FL>
void launch_gu_fl(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* ent_tok, const __half* X, int n_embd, int n_ff, size_t gu_row, size_t up_off, __half* H,
                  const int32_t* tasks, int n_tasks, int span, cudaStream_t s) {
    constexpr size_t smem = 2 * kBufBytes + sizeof(uint32_t) * GuFmt<TY>::kTabWords;
    static std::once_flag opt_in[64];
    opt_in_smem_per_device(gu_mma<TY, MOE_GU_WV, FL>, smem, opt_in);
    const dim3 grid(static_cast<unsigned>(n_ff / (16 * MOE_GU_WV)), static_cast<unsigned>(n_tasks));
    gu_mma<TY, MOE_GU_WV, FL><<<grid, 32 * MOE_GU_WV, smem, s>>>(grp_ptr, grp_start, ent_tok, X, n_embd, n_ff, gu_row, up_off, H, tasks, span);
    check("gu_mma");
}
template <int TY>
void launch_gu(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* ent_tok, const __half* X, int n_embd, int n_ff, size_t gu_row, size_t up_off, __half* H,
               const int32_t* tasks, int n_tasks, int span, cudaStream_t s) {
    switch (fl_for(TY == 17)) {
        case 1: launch_gu_fl<TY, 1>(grp_ptr, grp_start, ent_tok, X, n_embd, n_ff, gu_row, up_off, H, tasks, n_tasks, span, s); return;
        case 2: launch_gu_fl<TY, 2>(grp_ptr, grp_start, ent_tok, X, n_embd, n_ff, gu_row, up_off, H, tasks, n_tasks, span, s); return;
        case 4: launch_gu_fl<TY, 4>(grp_ptr, grp_start, ent_tok, X, n_embd, n_ff, gu_row, up_off, H, tasks, n_tasks, span, s); return;
        case 3:
            if constexpr (TY == 17) { launch_gu_fl<TY, 3>(grp_ptr, grp_start, ent_tok, X, n_embd, n_ff, gu_row, up_off, H, tasks, n_tasks, span, s); return; }
            else std::abort();
        default: launch_gu_fl<TY, 0>(grp_ptr, grp_start, ent_tok, X, n_embd, n_ff, gu_row, up_off, H, tasks, n_tasks, span, s); return;
    }
}
template <int TD, int FL>
void launch_dn_fl(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* ent_dst, const __half* H, int n_embd, int n_ff, size_t d_row, size_t down_off, float* out,
                  const int32_t* tasks, int n_tasks, int span, cudaStream_t s) {
    constexpr size_t smem = 2 * kDnBufBytes + sizeof(uint32_t) * DnFmt<TD>::kTabWords;
    static std::once_flag opt_in[64];
    opt_in_smem_per_device(dn_mma<TD, MOE_DN_WV, FL>, smem, opt_in);
    const dim3 grid(static_cast<unsigned>(n_embd / (16 * MOE_DN_WV)), static_cast<unsigned>(n_tasks));
    dn_mma<TD, MOE_DN_WV, FL><<<grid, 32 * MOE_DN_WV, smem, s>>>(grp_ptr, grp_start, ent_dst, H, n_embd, n_ff, d_row, down_off, out, tasks, span);
    check("dn_mma");
}
template <int TD>
void launch_dn(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* ent_dst, const __half* H, int n_embd, int n_ff, size_t d_row, size_t down_off, float* out,
               const int32_t* tasks, int n_tasks, int span, cudaStream_t s) {
    switch (fl_for(TD == 20)) {
        case 1: launch_dn_fl<TD, 1>(grp_ptr, grp_start, ent_dst, H, n_embd, n_ff, d_row, down_off, out, tasks, n_tasks, span, s); return;
        case 2: launch_dn_fl<TD, 2>(grp_ptr, grp_start, ent_dst, H, n_embd, n_ff, d_row, down_off, out, tasks, n_tasks, span, s); return;
        case 4: launch_dn_fl<TD, 4>(grp_ptr, grp_start, ent_dst, H, n_embd, n_ff, d_row, down_off, out, tasks, n_tasks, span, s); return;
        case 3:
            if constexpr (TD == 20) { launch_dn_fl<TD, 3>(grp_ptr, grp_start, ent_dst, H, n_embd, n_ff, d_row, down_off, out, tasks, n_tasks, span, s); return; }
            else std::abort();
        default: launch_dn_fl<TD, 0>(grp_ptr, grp_start, ent_dst, H, n_embd, n_ff, d_row, down_off, out, tasks, n_tasks, span, s); return;
    }
}

template <int TD, bool OUT16>
void launch_dn8(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* ent_dst, const int8_t* H8, const float* HS, int n_ent, int n_embd, int n_ff, size_t d_row, size_t down_off,
                float* out, const int32_t* tasks, int n_tasks, int span, cudaStream_t s) {
    constexpr size_t smem = 2 * kI8BufBytes + sizeof(uint32_t) * Dn8Fmt<TD>::kTabWords;
    static std::once_flag opt_in[64];
    opt_in_smem_per_device(dn8_mma<TD, MOE_DN_WV, OUT16>, smem, opt_in);
    const dim3 grid(static_cast<unsigned>(n_embd / (16 * MOE_DN_WV)), static_cast<unsigned>(n_tasks));
    dn8_mma<TD, MOE_DN_WV, OUT16><<<grid, 32 * MOE_DN_WV, smem, s>>>(grp_ptr, grp_start, ent_dst, H8, HS, n_ent, n_embd, n_ff, d_row, down_off, out, tasks, span);
    check("dn8_mma");
}

constexpr int kCombineKMax = 16;

template <int KMAX>
__global__ void __launch_bounds__(128) combine_v4_k(const float4* __restrict__ rows, const float* __restrict__ w, const float* __restrict__ sgl, const float4* __restrict__ shared,
                                                     float4* __restrict__ out, int K, int D4) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D4) return;
    const float4* rp = rows + static_cast<size_t>(t) * K * D4 + c;
    float4 v[KMAX];
#pragma unroll
    for (int k = 0; k < KMAX; ++k)
        if (k < K) v[k] = rp[static_cast<size_t>(k) * D4];
    const float4 sh = shared[static_cast<size_t>(t) * D4 + c];
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
    for (int k = 0; k < KMAX; ++k) {
        if (k < K) {
            const float wk = w[t * K + k];
            a0 = fmaf(wk, v[k].x, a0);
            a1 = fmaf(wk, v[k].y, a1);
            a2 = fmaf(wk, v[k].z, a2);
            a3 = fmaf(wk, v[k].w, a3);
        }
    }
    const float sg = 1.f / (1.f + expf(-sgl[t]));
    out[static_cast<size_t>(t) * D4 + c] = make_float4(fmaf(sg, sh.x, a0), fmaf(sg, sh.y, a1), fmaf(sg, sh.z, a2), fmaf(sg, sh.w, a3));
}

template <int KMAX, bool SH16 = false>
__global__ void __launch_bounds__(64) combine_h8_k(const uint4* __restrict__ rows, const float* __restrict__ w, const float* __restrict__ sgl, const void* __restrict__ shared_p,
                                                    float4* __restrict__ out, int K, int D8) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D8) return;
    const uint4* rp = rows + static_cast<size_t>(t) * K * D8 + c;
    uint4 v[KMAX];
#pragma unroll
    for (int k = 0; k < KMAX; ++k)
        if (k < K) v[k] = rp[static_cast<size_t>(k) * D8];
    float4 sh0, sh1;
    if constexpr (SH16) {
        const uint4 sr = reinterpret_cast<const uint4*>(shared_p)[static_cast<size_t>(t) * D8 + c];
        {
            const unsigned wd[4] = {sr.x, sr.y, sr.z, sr.w};
            unsigned bad = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) bad += ((wd[j] & 0x7FFFu) >= 0x7C00u) + (((wd[j] >> 16) & 0x7FFFu) >= 0x7C00u);
            if (bad) atomicAdd(&g_rows16_st[0], bad);
        }
        const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sr.x)), s23 = __half22float2(*reinterpret_cast<const __half2*>(&sr.y));
        const float2 s45 = __half22float2(*reinterpret_cast<const __half2*>(&sr.z)), s67 = __half22float2(*reinterpret_cast<const __half2*>(&sr.w));
        sh0 = make_float4(s01.x, s01.y, s23.x, s23.y);
        sh1 = make_float4(s45.x, s45.y, s67.x, s67.y);
    } else {
        const float4* shared = reinterpret_cast<const float4*>(shared_p);
        sh0 = shared[(static_cast<size_t>(t) * D8 + c) * 2];
        sh1 = shared[(static_cast<size_t>(t) * D8 + c) * 2 + 1];
    }
    float a[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) a[j] = 0.f;
#pragma unroll
    for (int k = 0; k < KMAX; ++k) {
        if (k < K) {
            const float wk = w[t * K + k];
            const uint32_t u[4] = {v[k].x, v[k].y, v[k].z, v[k].w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&u[j]));
                a[2 * j] = fmaf(wk, f.x, a[2 * j]);
                a[2 * j + 1] = fmaf(wk, f.y, a[2 * j + 1]);
            }
        }
    }
    const float sg = 1.f / (1.f + expf(-sgl[t]));
    out[(static_cast<size_t>(t) * D8 + c) * 2] = make_float4(fmaf(sg, sh0.x, a[0]), fmaf(sg, sh0.y, a[1]), fmaf(sg, sh0.z, a[2]), fmaf(sg, sh0.w, a[3]));
    out[(static_cast<size_t>(t) * D8 + c) * 2 + 1] = make_float4(fmaf(sg, sh1.x, a[4]), fmaf(sg, sh1.y, a[5]), fmaf(sg, sh1.z, a[6]), fmaf(sg, sh1.w, a[7]));
}

bool iq1m_on() {
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_MMA_IQ1M"); return !(e && e[0] == '0'); }();
    return on;
}

bool tq_mma_on() {
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_MMA_TQ"); return !(e && (e[0] == '0' || (e[0] == 'n' && e[1] == '\0'))); }();
    return on;
}

}

int moe_wmma_f16acc_fl() { return f16acc_fl(); }

bool moe_wmma_supported(int gu_type, int d_type, std::int64_t n_embd, std::int64_t n_ff) {
    const bool tq = gu_type == 144 && d_type == 144 && tq_mma_on();
    const bool gu = gu_type == 22 || gu_type == 18 || gu_type == 21 || gu_type == 23 || gu_type == 16 || gu_type == 17 || (gu_type == 29 && iq1m_on()) || tq;
    const bool dn = d_type == 20 || d_type == 42 || tq;
    return gu && dn && n_embd % kKC == 0 && n_embd % (16 * MOE_GU_WV) == 0 && n_embd % (16 * MOE_DN_WV) == 0 && n_ff % kDnKC == 0 && n_ff % (16 * MOE_GU_WV) == 0;
}

void moe_wmma_pack_x(const float* h, std::uint16_t* xh, std::size_t n, void* stream) {
    if (n % 8 != 0) std::abort();
    const std::size_t n8 = n / 8;
    pack_x_kernel<<<static_cast<unsigned>((n8 + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(h, reinterpret_cast<__half*>(xh), n8);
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
    const __half* X = reinterpret_cast<const __half*>(xh);
    __half* H = reinterpret_cast<__half*>(hbuf);
    const int span = tpt <= 0 ? (1 << 28) : tpt * kTN;
    const int ne = static_cast<int>(n_embd), nf = static_cast<int>(n_ff);
    static const bool up_is_gate = sabotage_token("mma_up_is_gate");
    if (up_is_gate) up_off = 0;
#define GU_CASE(TY_) case TY_: launch_gu<TY_>(grp_ptr, grp_start, ent_tok, X, ne, nf, gu_row, up_off, H, tasks, n_tasks, span, s); return;
    switch (gu_type) {
        GU_CASE(22) GU_CASE(18) GU_CASE(21) GU_CASE(23) GU_CASE(16) GU_CASE(17) GU_CASE(29) GU_CASE(144)
        default: std::fprintf(stderr, "moe_mma: gate/up type %d\n", gu_type); std::abort();
    }
#undef GU_CASE
}

void moe_wmma_down(int d_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t d_row, std::size_t down_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                   const std::int32_t* ent_dst, const std::int32_t* tasks, int n_tasks, int tpt, const std::uint16_t* hbuf, float* out, void* stream) {
    if (n_tasks <= 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const __half* H = reinterpret_cast<const __half*>(hbuf);
    const int span = tpt <= 0 ? (1 << 28) : tpt * kTN;
    const int ne = static_cast<int>(n_embd), nf = static_cast<int>(n_ff);
    switch (d_type) {
        case 20: launch_dn<20>(grp_ptr, grp_start, ent_dst, H, ne, nf, d_row, down_off, out, tasks, n_tasks, span, s); return;
        case 42: launch_dn<42>(grp_ptr, grp_start, ent_dst, H, ne, nf, d_row, down_off, out, tasks, n_tasks, span, s); return;
        case 144: launch_dn<144>(grp_ptr, grp_start, ent_dst, H, ne, nf, d_row, down_off, out, tasks, n_tasks, span, s); return;
        default: std::fprintf(stderr, "moe_mma: down type %d\n", d_type); std::abort();
    }
}

bool moe_wmma_down_i8_supported(int d_type, std::int64_t n_embd, std::int64_t n_ff) {
    return (d_type == 20 || d_type == 42) && n_embd % (16 * MOE_DN_WV) == 0 && n_ff % kDnKC == 0;
}

void moe_i8_quant_h(const std::uint16_t* hbuf, std::int8_t* h8, float* hs, int n_ent, std::int64_t n_ff, void* stream) {
    if (n_ent <= 0) return;
    const long long n_threads = static_cast<long long>(n_ent) * (n_ff / 8);
    h8_quant_k<<<static_cast<unsigned>((n_threads + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const __half*>(hbuf), h8, hs, n_ent, static_cast<int>(n_ff));
    check("h8_quant");
}

void moe_wmma_down_i8(int d_type, std::int64_t n_embd, std::int64_t n_ff, std::size_t d_row, std::size_t down_off, const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                      const std::int32_t* ent_dst, const std::int32_t* tasks, int n_tasks, int tpt, const std::int8_t* h8, const float* hs, int n_ent, float* out, void* stream, bool out16) {
    if (n_tasks <= 0) return;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int span = tpt <= 0 ? (1 << 28) : tpt * kTN;
    const int ne = static_cast<int>(n_embd), nf = static_cast<int>(n_ff);
    static const bool hs_stride = sabotage_token("mma_i8_hs_stride");
    if (hs_stride) n_ent += 1;
    switch (d_type) {
        case 20: if (out16) launch_dn8<20, true>(grp_ptr, grp_start, ent_dst, h8, hs, n_ent, ne, nf, d_row, down_off, out, tasks, n_tasks, span, s); else launch_dn8<20, false>(grp_ptr, grp_start, ent_dst, h8, hs, n_ent, ne, nf, d_row, down_off, out, tasks, n_tasks, span, s); return;
        case 42: if (out16) launch_dn8<42, true>(grp_ptr, grp_start, ent_dst, h8, hs, n_ent, ne, nf, d_row, down_off, out, tasks, n_tasks, span, s); else launch_dn8<42, false>(grp_ptr, grp_start, ent_dst, h8, hs, n_ent, ne, nf, d_row, down_off, out, tasks, n_tasks, span, s); return;
        default: std::fprintf(stderr, "moe_mma: i8 down type %d\n", d_type); std::abort();
    }
}

bool moe_combine_fast(const void* rows, const float* w, const float* sgate_logit, const float* shared, float* out, int T, int K, int D, bool rows16, void* stream) {
    if (T <= 0 || K < 1 || K > kCombineKMax || D % 8 != 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(rows) | reinterpret_cast<std::uintptr_t>(shared) | reinterpret_cast<std::uintptr_t>(out)) & 15u) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (rows16) {
        const int d8 = D / 8;
        combine_h8_k<kCombineKMax, false><<<dim3(static_cast<unsigned>((d8 + 63) / 64), static_cast<unsigned>(T)), 64, 0, s>>>(reinterpret_cast<const uint4*>(rows), w, sgate_logit, shared, reinterpret_cast<float4*>(out), K, d8);
    } else {
        const int d4 = D / 4;
        combine_v4_k<kCombineKMax><<<dim3(static_cast<unsigned>((d4 + 127) / 128), static_cast<unsigned>(T)), 128, 0, s>>>(reinterpret_cast<const float4*>(rows), w, sgate_logit, reinterpret_cast<const float4*>(shared),
                                                                                                                         reinterpret_cast<float4*>(out), K, d4);
    }
    check("moe_combine_fast");
    return true;
}

bool moe_combine_fast_sh16(const void* rows, const float* w, const float* sgate_logit, const void* shared16, float* out, int T, int K, int D, void* stream) {
    if (T <= 0 || K < 1 || K > kCombineKMax || D % 8 != 0) return false;
    if ((reinterpret_cast<std::uintptr_t>(rows) | reinterpret_cast<std::uintptr_t>(shared16) | reinterpret_cast<std::uintptr_t>(out)) & 15u) return false;
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    const int d8 = D / 8;
    combine_h8_k<kCombineKMax, true><<<dim3(static_cast<unsigned>((d8 + 63) / 64), static_cast<unsigned>(T)), 64, 0, s>>>(reinterpret_cast<const uint4*>(rows), w, sgate_logit, shared16, reinterpret_cast<float4*>(out), K, d8);
    check("moe_combine_fast_sh16");
    return true;
}

bool moe_rows16_report(unsigned long long* nonfinite, unsigned long long* clamped, float* max_abs) {
    unsigned st[4] = {0, 0, 0, 0};
    if (cudaMemcpyFromSymbol(st, g_rows16_st, sizeof st) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    *nonfinite = st[0];
    *clamped = st[1];
    std::memcpy(max_abs, &st[2], sizeof(float));
    return true;
}
void moe_rows16_reset() {
    const unsigned zero[4] = {0, 0, 0, 0};
    if (cudaMemcpyToSymbol(g_rows16_st, zero, sizeof zero) != cudaSuccess) (void)cudaGetLastError();
}

void moe_mma_probe_decode(int type, bool down, const std::uint8_t* blob, int rows, int n_k, std::size_t row_bytes, std::uint16_t* out, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    __half* o = reinterpret_cast<__half*>(out);
#define PR_GU(TY_) case TY_: { constexpr size_t sm = sizeof(uint32_t) * GuFmt<TY_>::kTabWords; opt_in_smem(probe_gu<TY_>, sm); probe_gu<TY_><<<rows, 256, sm, s>>>(blob, n_k, row_bytes, o); break; }
#define PR_DN(TY_) case TY_: { constexpr size_t sm = sizeof(uint32_t) * DnFmt<TY_>::kTabWords; opt_in_smem(probe_dn<TY_>, sm); probe_dn<TY_><<<rows, 256, sm, s>>>(blob, n_k, row_bytes, o); break; }
    if (!down) {
        switch (type) { PR_GU(22) PR_GU(18) PR_GU(21) PR_GU(23) PR_GU(16) PR_GU(17) PR_GU(29) PR_GU(144) default: std::fprintf(stderr, "moe_mma: probe gate/up type %d\n", type); std::abort(); }
    } else {
        switch (type) { PR_DN(20) PR_DN(42) PR_DN(144) default: std::fprintf(stderr, "moe_mma: probe down type %d\n", type); std::abort(); }
    }
#undef PR_GU
#undef PR_DN
    check("probe_decode");
}

void moe_wmma_tq_rotate_h(std::uint16_t* hbuf, int n_ent, int n_ff, const float* signs_640, void* stream) {
    if (n_ent <= 0 || n_ff != 640 || signs_640 == nullptr) return;
    constexpr int block = 128;
    const float scale = 1.0f / std::sqrt(128.f);
    __half* h = reinterpret_cast<__half*>(hbuf);
    hadamard_rows_h16_tq_kernel<<<dim3((unsigned)n_ent, (unsigned)(n_ff / block)), block, block * sizeof(float), static_cast<cudaStream_t>(stream)>>>(h, h,
                                                                                                                                    n_ff, signs_640, scale);
    check("tq_rotate_h");
}

}
