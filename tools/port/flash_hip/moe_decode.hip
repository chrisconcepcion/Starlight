#include "moe_decode.h"
#if defined(STARLIGHT_FN_CUDA_TQDEC)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
typedef cudaStream_t hipStream_t;
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif
#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "slgguf/ggml/ggml_common.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#if defined(STARLIGHT_FN_CUDA_TQDEC)
#include <cstdio>
#endif
#include "starlight/kernels/trellis_internal.hpp"
#include "../../../src/kernels/gguf/cuda/trellis_codebook.cuh"
#if defined(STARLIGHT_FN_CUDA_TQDEC)
#define __shfl(v, s) __shfl_sync(0xffffffffu, (v), (s))
#endif

namespace starlight::flash_next::k {
namespace {

constexpr int kGrpNc = 1;



__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return __dp4a(a, b, c);
#endif
}

__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) { uint32_t v; __builtin_memcpy(&v, p, 4); return v; }
__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) { uint16_t v; __builtin_memcpy(&v, p, 2); return v; }
__device__ __forceinline__ float h2f(uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); }

#if !defined(STARLIGHT_FN_CUDA_TQDEC)
__device__ __forceinline__ int neg_b4(uint32_t g, uint32_t s4) {
    const uint32_t m = ((s4 & 1u) ? 0xffu : 0u) | ((s4 & 2u) ? 0xff00u : 0u) |
                       ((s4 & 4u) ? 0xff0000u : 0u) | ((s4 & 8u) ? 0xff000000u : 0u);
    return static_cast<int>((g ^ m) + (m & 0x01010101u));
}

__device__ __forceinline__ void iq4_perm_pair(uint32_t w, int& lo_p, int& hi_p) {
    constexpr uint32_t t0 = 0xbfad9881u, t1 = 0xf6eaddcfu, t2 = 0x26190d01u, t3 = 0x71594535u;
    const uint32_t qe = w, qo = w >> 4;
    const uint32_t se = qe & 0x07070707u, so = qo & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, se), eh = __builtin_amdgcn_perm(t3, t2, se);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, so), oh = __builtin_amdgcn_perm(t3, t2, so);
    lo_p = static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((qe & 0x08080808u) >> 1)));
    hi_p = static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((qo & 0x08080808u) >> 1)));
}

__device__ __forceinline__ int unpack_q2_b(uint8_t b) {
    const uint32_t w = (b & 0x03u) | ((b & 0x0cu) << 6) | ((b & 0x30u) << 12) | ((b & 0xc0u) << 18);
    return static_cast<int>(__vsub4(w, 0x01010101u));
}

__device__ __forceinline__ uint16_t ld_u16a(const void* p) { return *reinterpret_cast<const uint16_t*>(p); }

__device__ __forceinline__ void q2_ld(const block_q2_0* wr, int k, uint32_t& w0, uint32_t& w1, float& dw) {
    const block_q2_0& b = wr[k >> 1];
    const uint8_t* qb = b.qs + 8 * (k & 1);
    w0 = uint32_t(ld_u16a(qb)) | (uint32_t(ld_u16a(qb + 2)) << 16);
    w1 = uint32_t(ld_u16a(qb + 4)) | (uint32_t(ld_u16a(qb + 6)) << 16);
    dw = __half2float(b.d);
}

__device__ __forceinline__ float q2_term(const block_q8_1& x, uint32_t w0, uint32_t w1, float dw) {
    const int* q8 = reinterpret_cast<const int*>(x.qs);
    constexpr uint32_t M = 0x03030303u;
    int dot = dp4a_s8(q8[0], static_cast<int>(w0 & M), 0);
    dot = dp4a_s8(q8[1], static_cast<int>((w0 >> 2) & M), dot);
    dot = dp4a_s8(q8[2], static_cast<int>((w0 >> 4) & M), dot);
    dot = dp4a_s8(q8[3], static_cast<int>((w0 >> 6) & M), dot);
    dot = dp4a_s8(q8[4], static_cast<int>(w1 & M), dot);
    dot = dp4a_s8(q8[5], static_cast<int>((w1 >> 2) & M), dot);
    dot = dp4a_s8(q8[6], static_cast<int>((w1 >> 4) & M), dot);
    dot = dp4a_s8(q8[7], static_cast<int>((w1 >> 6) & M), dot);
    const uint32_t dsw = *reinterpret_cast<const uint32_t*>(&x.ds);
    const int sumi = dot - static_cast<int>(static_cast<int16_t>(dsw >> 16));
    return dw * h2f(static_cast<uint16_t>(dsw)) * float(sumi);
}

template <int TY> struct GuLut {
    static constexpr int n64 = TY == 22 ? 1024 : TY == 17 ? 512 : TY == 16 ? 256 : 0;
    static constexpr int n32 = TY == 29 ? 2048 : TY == 21 ? 512 : TY == 18 ? 256 : 0;
    static constexpr int nsg = (TY == 16 || TY == 17 || TY == 18) ? 128 : 0;
};
template <int TY> __device__ __forceinline__ uint64_t lut_g64(int i) {
    if constexpr (TY == 22) return iq2s_grid[i];
    else if constexpr (TY == 17) return iq2xs_grid[i];
    else return iq2xxs_grid[i];
}
template <int TY> __device__ __forceinline__ uint32_t lut_g32(int i) {
    if constexpr (TY == 29) return iq1s_grid_gpu[i];
    else if constexpr (TY == 21) return iq3s_grid[i];
    else return iq3xxs_grid[i];
}

template <int TY, bool LDS>
__device__ __forceinline__ void load_gu(const uint8_t* row, int k, int (&g)[8], int& ls0, int& ls1, float& dw, const uint64_t* t64, const uint32_t* t32, const uint8_t* tsg) {
    if constexpr (TY == 18) {
        const uint8_t* b = row + (k >> 3) * 98; const int sub = k & 7; const uint8_t* q3 = b + 2 + 8 * sub;
        const uint32_t aux = uint32_t(ld_u16(b + 66 + 4 * sub)) | (uint32_t(ld_u16(b + 68 + 4 * sub)) << 16);
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint8_t s8 = LDS ? tsg[(aux >> (7 * il)) & 127u] : ksigns_iq2xs[(aux >> (7 * il)) & 127u];
            g[2 * il + 0] = neg_b4(LDS ? t32[q3[2 * il + 0]] : iq3xxs_grid[q3[2 * il + 0]], s8 & 0xfu);
            g[2 * il + 1] = neg_b4(LDS ? t32[q3[2 * il + 1]] : iq3xxs_grid[q3[2 * il + 1]], s8 >> 4);
        }
        ls0 = ls1 = int(aux >> 28); dw = h2f(ld_u16(b));
    } else if constexpr (TY == 21) {
        const uint8_t* b = row + (k >> 3) * 110; const int sub = k & 7;
        const uint8_t* qs = b + 2 + 8 * sub, *sg = b + 74 + 4 * sub; const uint8_t qh = b[66 + sub];
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint8_t s8 = sg[il];
            g[2 * il + 0] = neg_b4(LDS ? t32[qs[2 * il + 0] | ((qh << (8 - 2 * il)) & 256)] : iq3s_grid[qs[2 * il + 0] | ((qh << (8 - 2 * il)) & 256)], s8 & 0xfu);
            g[2 * il + 1] = neg_b4(LDS ? t32[qs[2 * il + 1] | ((qh << (7 - 2 * il)) & 256)] : iq3s_grid[qs[2 * il + 1] | ((qh << (7 - 2 * il)) & 256)], s8 >> 4);
        }
        ls0 = ls1 = 1 + 2 * int((b[106 + (sub >> 1)] >> (4 * (sub & 1))) & 0xf); dw = h2f(ld_u16(b));
    } else if constexpr (TY == 22) {
        const uint8_t* b = row + (k >> 3) * 82; const int sub = k & 7;
        const uint8_t* qs = b + 2 + 4 * sub, *sg = b + 34 + 4 * sub; const uint8_t qh = b[66 + sub], sc = b[74 + sub];
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint64_t g64 = LDS ? t64[qs[il] | ((qh << (8 - 2 * il)) & 0x300)] : iq2s_grid[qs[il] | ((qh << (8 - 2 * il)) & 0x300)]; const uint8_t s8 = sg[il];
            g[2 * il + 0] = neg_b4(uint32_t(g64), s8 & 0xfu); g[2 * il + 1] = neg_b4(uint32_t(g64 >> 32), s8 >> 4);
        }
        ls0 = sc & 0xf; ls1 = sc >> 4; dw = h2f(ld_u16(b));
    } else if constexpr (TY == 16) {
        const uint8_t* b = row + (k >> 3) * 66; const int sub = k & 7; const uint8_t* q = b + 2 + 8 * sub;
        const uint32_t aux = uint32_t(ld_u16(q + 4)) | (uint32_t(ld_u16(q + 6)) << 16);
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint64_t g64 = LDS ? t64[q[il]] : iq2xxs_grid[q[il]]; const uint8_t s8 = LDS ? tsg[(aux >> (7 * il)) & 127u] : ksigns_iq2xs[(aux >> (7 * il)) & 127u];
            g[2 * il + 0] = neg_b4(uint32_t(g64), s8 & 0xfu); g[2 * il + 1] = neg_b4(uint32_t(g64 >> 32), s8 >> 4);
        }
        ls0 = ls1 = int(aux >> 27) | 1; dw = h2f(ld_u16(b));
    } else if constexpr (TY == 17) {
        const uint8_t* b = row + (k >> 3) * 74; const int sub = k & 7; const uint8_t sc = b[66 + sub];
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint16_t qv = ld_u16(b + 2 + 2 * (4 * sub + il));
            const uint64_t g64 = LDS ? t64[qv & 511u] : iq2xs_grid[qv & 511u]; const uint8_t s8 = LDS ? tsg[qv >> 9] : ksigns_iq2xs[qv >> 9];
            g[2 * il + 0] = neg_b4(uint32_t(g64), s8 & 0xfu); g[2 * il + 1] = neg_b4(uint32_t(g64 >> 32), s8 >> 4);
        }
        ls0 = sc & 0xf; ls1 = sc >> 4; dw = h2f(ld_u16(b));
    } else if constexpr (TY == 23) {
        const uint8_t* b = row + (k >> 3) * 136; const int sub = k & 7; const uint8_t* q = b + 8 + 16 * sub;
#pragma unroll
        for (int j = 0; j < 4; ++j) iq4_perm_pair(ld_u32(q + 4 * j), g[j], g[j + 4]);
        const uint16_t sh = ld_u16(b + 2);
        ls0 = ls1 = (((b[4 + (sub >> 1)] >> (4 * (sub & 1))) & 0xf) | (((sh >> (2 * sub)) & 3) << 4)) - 32;
        dw = h2f(ld_u16(b));
    } else if constexpr (TY == 29) {
        const uint8_t* b = row + (k >> 3) * 56; const int sub = k & 7;
        const uint32_t qs_packed = ld_u32(b + 4 * sub);
        const uint8_t* qs = reinterpret_cast<const uint8_t*>(&qs_packed);
        int dmask = 0;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const int qhl = b[32 + 2 * sub + (il >> 1)] >> (4 * (il & 1));
            const uint32_t grid = LDS ? t32[qs[il] | ((qhl & 0x07) << 8)] : iq1s_grid_gpu[qs[il] | ((qhl & 0x07) << 8)];
            g[2 * il + 0] = static_cast<int>(grid & 0x0F0F0F0Fu);
            g[2 * il + 1] = static_cast<int>((grid >> 4) & 0x0F0F0F0Fu);
            dmask |= (qhl & 0x08) << (4 * il);
        }
        const uint16_t sc0_w = ld_u16(b + 48), sc1_w = ld_u16(b + 50), sc2_w = ld_u16(b + 52), sc3_w = ld_u16(b + 54);
        const uint16_t du16 = (sc0_w >> 12) | ((sc1_w >> 8) & 0x00F0u) | ((sc2_w >> 4) & 0x0F00u) | (sc3_w & 0xF000u);
        dw = h2f(du16);
        const uint16_t sc_sub = ld_u16(b + 48 + 2 * (sub >> 1));
        const int tmp = sc_sub >> (6 * (sub & 1));
        ls0 = (2 * ((tmp >> 0) & 0x07) + 1) | (dmask << 16);
        ls1 = 2 * ((tmp >> 3) & 0x07) + 1;
    }
}

template <int TY>
__device__ __forceinline__ float apply_gu(const int (&g)[8], int ls0, int ls1, float dw, const block_q8_1& x) {
    const int* q8 = reinterpret_cast<const int*>(x.qs);
    if constexpr (TY == 22 || TY == 17) {
        int s0 = 0, s1 = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) s0 = dp4a_s8(g[j], q8[j], s0);
#pragma unroll
        for (int j = 4; j < 8; ++j) s1 = dp4a_s8(g[j], q8[j], s1);
        return __fmaf_rn(dw * __low2float(x.ds), float((s0 * ls0 + s1 * ls1 + (s0 + s1) / 2) / 4), 0.0f);
    } else if constexpr (TY == 29) {
        int sumi[2] = {0, 0};
        float sumf[2] = {0.0f, 0.0f};
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const int u0 = q8[2 * il + 0], u1 = q8[2 * il + 1];
            sumi[il >> 1] = dp4a_s8(g[2 * il + 0], u0, sumi[il >> 1]);
            sumi[il >> 1] = dp4a_s8(g[2 * il + 1], u1, sumi[il >> 1]);
            const int qhl8 = (ls0 >> (16 + 4 * il)) & 0x08;
            const float delta = -1.0f + IQ1M_DELTA - qhl8 * (2.0f * IQ1M_DELTA / 0x08);
            int sumy = dp4a_s8(u0, 0x01010101, 0);
            sumy = dp4a_s8(u1, 0x01010101, sumy);
            sumf[il >> 1] += delta * float(sumy);
        }
        const int sc0 = ls0 & 0xffff, sc1 = ls1;
        const float d = dw * __low2float(x.ds);
        return d * ((float(sumi[0]) + sumf[0]) * float(sc0) + (float(sumi[1]) + sumf[1]) * float(sc1));
    } else {
        int s = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) s = dp4a_s8(g[j], q8[j], s);
        if constexpr (TY == 18) s = (ls0 * s + s / 2) / 2;
        else if constexpr (TY == 16) s = s * ls0 / 8;
        else s *= ls0;
        return __fmaf_rn(dw * __low2float(x.ds), float(s), 0.0f);
    }
}

#endif

struct TblPtr {
    const unsigned long long* grp_ptr; const std::int32_t* grp_start; const std::int32_t* n_groups; const std::int32_t* ent_dst; const std::int32_t* ent_tok;
    int host_entries(std::int64_t cap) const { return static_cast<int>(cap); }
    __device__ __forceinline__ int ng() const { return *n_groups; }
    __device__ __forceinline__ int gs(int i) const { return grp_start[i]; }
    __device__ __forceinline__ const uint8_t* gp(int g) const { return reinterpret_cast<const uint8_t*>(grp_ptr[g]); }
    __device__ __forceinline__ int tok(int e) const { return ent_tok[e]; }
    __device__ __forceinline__ int dst(int e) const { return ent_dst[e]; }
};
struct TblVal {
    MoeTblV t;
    int host_entries(std::int64_t) const { return t.grp_start[t.n_groups] - t.grp_start[0]; }
    __device__ __forceinline__ int ng() const { return t.n_groups; }
    __device__ __forceinline__ int gs(int i) const { return t.grp_start[i]; }
    __device__ __forceinline__ const uint8_t* gp(int g) const { return reinterpret_cast<const uint8_t*>(t.grp_ptr[g]); }
    __device__ __forceinline__ int tok(int e) const { return t.ent_tok[e]; }
    __device__ __forceinline__ int dst(int e) const { return t.ent_dst[e]; }
};

#if !defined(STARLIGHT_FN_CUDA_TQDEC)
#define MOE_GU_BOUNDS __launch_bounds__(256)
template <int TG, bool LDS, class Tb>
__global__ void MOE_GU_BOUNDS moe_decode_gu_k(
    const Tb tb, const block_q8_1* __restrict__ xq, slgguf::kernels::NativeExpertLayout L,
    float* __restrict__ gate, float* __restrict__ up) {
    const int ng = tb.ng();
    if (int(blockIdx.y) >= ng) return;
    constexpr int N64 = GuLut<TG>::n64, N32 = GuLut<TG>::n32, NSG = GuLut<TG>::nsg;
    __shared__ __attribute__((aligned(16))) uint64_t s_t64[(LDS && N64) ? N64 : 1];
    __shared__ __attribute__((aligned(16))) uint32_t s_t32[(LDS && N32) ? N32 : 1];
    __shared__ __attribute__((aligned(16))) uint8_t s_tsg[(LDS && NSG) ? NSG : 1];
    if constexpr (LDS) {
        if constexpr (N64 > 0) for (int i = threadIdx.x; i < N64; i += 256) s_t64[i] = lut_g64<TG>(i);
        if constexpr (N32 > 0) for (int i = threadIdx.x; i < N32; i += 256) s_t32[i] = lut_g32<TG>(i);
        if constexpr (NSG > 0) for (int i = threadIdx.x; i < NSG; i += 256) s_tsg[i] = ksigns_iq2xs[i];
        __syncthreads();
    }
    const int e_base = tb.gs(0), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = int(blockIdx.x) * 16 + 2 * warp;
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff; const int r = is_up ? (row - int(L.n_ff)) : row;
    const size_t w_off = (is_up ? L.up_off : 0) + size_t(r) * L.gu_row;
    float* dst = is_up ? up : gate; const int n_ff = int(L.n_ff), rb = int(L.gu_row);

    for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
        const uint8_t* rowA = tb.gp(g) + w_off, *rowB = rowA + rb;
        const int e0 = tb.gs(g), e1 = tb.gs(g + 1);
        for (int e = e0; e < e1; e += kGrpNc) {
            const int n = std::min(kGrpNc, e1 - e);
            const block_q8_1* xc[kGrpNc]; float sA[kGrpNc] = {}, sB[kGrpNc] = {};
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) xc[c] = xq + size_t(tb.tok(e + std::min(c, n - 1))) * 80;
#pragma unroll
            for (int it = 0; it < 2; ++it) {
                const int k = lane + 32 * it;
                int ga[8], gb[8], la0, la1, lb0, lb1; float da, db;
                load_gu<TG, LDS>(rowA, k, ga, la0, la1, da, s_t64, s_t32, s_tsg); load_gu<TG, LDS>(rowB, k, gb, lb0, lb1, db, s_t64, s_t32, s_tsg);
#pragma unroll
                for (int c = 0; c < kGrpNc; ++c) if (c < n) {
                    sA[c] += apply_gu<TG>(ga, la0, la1, da, xc[c][k]);
                    sB[c] += apply_gu<TG>(gb, lb0, lb1, db, xc[c][k]);
                }
            }
            const int k2 = 64 + (lane & 15);
            int g2[8], l0, l1; float dw;
            load_gu<TG, LDS>(lane < 16 ? rowA : rowB, k2, g2, l0, l1, dw, s_t64, s_t32, s_tsg);
#pragma unroll
            for (int c = 0; c < kGrpNc; ++c) if (c < n) {
                const float v = apply_gu<TG>(g2, l0, l1, dw, xc[c][k2]), vB = __shfl_xor_sync(0xffffffffu, v, 16);
                if (lane < 16) { sA[c] += v; sB[c] += vB; }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) { sA[c] += __shfl_xor_sync(0xffffffffu, sA[c], o); sB[c] += __shfl_xor_sync(0xffffffffu, sB[c], o); }
                const size_t erow = size_t(e + c - e_base) * n_ff + r;
                if (lane == 2 * c) dst[erow] = sA[c];
                if (lane == 2 * c + 1) dst[erow + 1] = sB[c];
            }
        }
    }
}

#endif

__device__ __forceinline__ float q81_cap(float v) { return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v; }

#if !defined(STARLIGHT_FN_CUDA_TQDEC)
template <bool PERM, class Tb>
__global__ void __launch_bounds__(256) moe_decode_swiglu_q81_k(
    const float* __restrict__ gate, const float* __restrict__ up, const Tb tb,
    int n_ff, block_q8_1* __restrict__ hq) {
    const long long total = static_cast<long long>(tb.gs(tb.ng()) - tb.gs(0)) * n_ff;
    for (long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<long long>(gridDim.x) * blockDim.x) {
        const float g = gate[i], xi = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), up[i]);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o)); if (!PERM) sum += __shfl_xor_sync(0xffffffffu, sum, o); }
        const float d = q81_cap(__fdiv_rn(amax, 127.0f));
        const int8_t q = amax != 0.0f ? static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, roundf(__fdiv_rn(xi, d))))) : 0;
        if constexpr (!PERM) {
            hq[i >> 5].qs[i & 31] = q;
            if ((i & 31) == 0) hq[i >> 5].ds = __halves2half2(__float2half(d), __float2half(q81_cap(sum)));
        } else {
            int isum = q;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) isum += __shfl_xor_sync(0xffffffffu, isum, o);
            const int l = static_cast<int>(i & 31);
            hq[i >> 5].qs[(l & 16) | ((l & 3) << 2) | ((l >> 2) & 3)] = q;
            if (l == 0) hq[i >> 5].ds = __halves2half2(__float2half(d), __ushort_as_half(static_cast<unsigned short>(isum)));
        }
    }
}

template <int TD, class Tb>
__global__ void __launch_bounds__(256) moe_decode_down_k(
    const Tb tb,
    const block_q8_1* __restrict__ hq, slgguf::kernels::NativeExpertLayout L, float* __restrict__ out) {
    const int ng = tb.ng();
    if (int(blockIdx.y) >= ng) return;
    const int e_base = tb.gs(0);
    __shared__ uint32_t s_hq_buf[kGrpNc * 20 * 9];
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);

    if constexpr (TD == 20) {
        const int r = int(blockIdx.x) * 32 + (threadIdx.x >> 3), t = threadIdx.x & 7;
        const bool vr = r < L.n_embd; const size_t w_off = L.down_off + size_t(vr ? r : 0) * L.d_row;
        for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
            const block_iq4_nl* wr = reinterpret_cast<const block_iq4_nl*>(tb.gp(g) + w_off);
            const int e0 = tb.gs(g), e1 = tb.gs(g + 1);
            for (int e = e0; e < e1; e += kGrpNc) {
                const int n = std::min(kGrpNc, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + size_t(e - e_base) * 20);
                __syncthreads();
                for (int i = threadIdx.x; i < n * 180; i += 256) s_hq_buf[i] = src[i];
                __syncthreads();
                if (!vr) continue;
                constexpr int ks[5] = {0, 32, 16, 8, 24};
                int v0[5][2], v1[5][2]; float dw[5];
#pragma unroll
                for (int p = 0; p < 5; ++p) {
                    const int k = t + ks[p], kbx = k >> 1, iqs = 2 * (k & 1);
                    dw[p] = __half2float(wr[kbx].d);
                    iq4_perm_pair(ld_u32(wr[kbx].qs + 4 * iqs), v0[p][0], v1[p][0]);
                    iq4_perm_pair(ld_u32(wr[kbx].qs + 4 * iqs + 4), v0[p][1], v1[p][1]);
                }
                for (int c = 0; c < n; ++c) {
                    const block_q8_1* x = s_hq + c * 20;
                    auto term = [&](int p) -> float {
                        const int k = t + ks[p], kbx = k >> 1, iqs = 2 * (k & 1);
                        const int* q8 = reinterpret_cast<const int*>(x[kbx].qs) + iqs;
                        int sumi = dp4a_s8(v0[p][0], q8[0], 0);
                        sumi = dp4a_s8(v1[p][0], q8[4], sumi);
                        sumi = dp4a_s8(v0[p][1], q8[1], sumi);
                        sumi = dp4a_s8(v1[p][1], q8[5], sumi);
                        return dw[p] * __low2float(x[kbx].ds) * float(sumi);
                    };
                    float s = __fadd_rn(__fadd_rn(__fadd_rn(term(0), term(1)), term(2)), __fadd_rn(term(3), term(4)));
#pragma unroll
                    for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                    if (t == c) out[size_t(tb.dst(e + c)) * L.n_embd + r] = s;
                }
            }
        }
    } else if constexpr (TD == 42) {
        const int r = int(blockIdx.x) * 16 + (threadIdx.x >> 4), t = threadIdx.x & 15;
        const bool vr = r < L.n_embd; const size_t w_off = L.down_off + size_t(vr ? r : 0) * L.d_row;
        for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
            const block_q2_0* wr = reinterpret_cast<const block_q2_0*>(tb.gp(g) + w_off);
            const int e0 = tb.gs(g), e1 = tb.gs(g + 1);
            for (int e = e0; e < e1; e += kGrpNc) {
                const int n = std::min(kGrpNc, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + size_t(e - e_base) * 20);
                __syncthreads();
                for (int i = threadIdx.x; i < n * 180; i += 256) s_hq_buf[i] = src[i];
                __syncthreads();
                if (!vr) continue;
                for (int c = 0; c < n; ++c) {
                    const block_q8_1* x = s_hq + c * 20;
                    auto term = [&](int k) -> float {
                        const int kbx = k >> 1, iqs = k & 1; const uint8_t* qb = wr[kbx].qs + 8 * iqs;
                        const int* q8 = reinterpret_cast<const int*>(x[k].qs); int sumi = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            sumi = dp4a_s8(q8[2 * j + 0], unpack_q2_b(qb[2 * j + 0]), sumi);
                            sumi = dp4a_s8(q8[2 * j + 1], unpack_q2_b(qb[2 * j + 1]), sumi);
                        }
                        return __half2float(wr[kbx].d) * __low2float(x[k].ds) * float(sumi);
                    };
                    float s = __fadd_rn(term(t), (t < 4) ? term(t + 16) : 0.0f);
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                    if (t == c) out[size_t(tb.dst(e + c)) * L.n_embd + r] = s;
                }
            }
        }
    } else if constexpr (TD == 43) {
        const int r = int(blockIdx.x) * 16 + (threadIdx.x >> 4), t = threadIdx.x & 15;
        const bool vr = r < L.n_embd; const size_t w_off = L.down_off + size_t(vr ? r : 0) * L.d_row;
        for (int g = int(blockIdx.y); g < ng; g += int(gridDim.y)) {
            const block_q2_0* wr = reinterpret_cast<const block_q2_0*>(tb.gp(g) + w_off);
            const int e0 = tb.gs(g), e1 = tb.gs(g + 1);
            for (int e = e0; e < e1; e += kGrpNc) {
                const int n = std::min(kGrpNc, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + size_t(e - e_base) * 20);
                __syncthreads();
                for (int i = threadIdx.x; i < n * 180; i += 256) s_hq_buf[i] = src[i];
                __syncthreads();
                if (!vr) continue;
                const int ka = t, kb = t < 4 ? t + 16 : 19;
                uint32_t wa0, wa1, wb0, wb1; float da, db;
                q2_ld(wr, ka, wa0, wa1, da);
                q2_ld(wr, kb, wb0, wb1, db);
                for (int c = 0; c < n; ++c) {
                    const block_q8_1* x = s_hq + c * 20;
                    const float ta = q2_term(x[ka], wa0, wa1, da);
                    const float tbv = q2_term(x[kb], wb0, wb1, db);
                    float s = __fadd_rn(ta, (t < 4) ? tbv : 0.0f);
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
                    if (t == c) out[size_t(tb.dst(e + c)) * L.n_embd + r] = s;
                }
            }
        }
    }
}


#endif

constexpr float kTqScale = TRELLIS_LUT_I8_SCALE;

__device__ __forceinline__ void tq_codes(uint32_t w01, uint32_t w23, uint32_t prev, const uint16_t* __restrict__ lut, int (&q)[4]) {
    const uint32_t b0 = w01 & 0xffu, b1 = w01 >> 8, b2 = w23 & 0xffu, b3 = w23 >> 8;
    const uint32_t s[4] = {(prev << 8) | b0, (b0 << 8) | b1, (b1 << 8) | b2, (b2 << 8) | b3};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t x = (s[i] & 0x7fffu) * 0x9e3779b1u;
        q[i] = static_cast<int>(uint32_t(lut[x >> 21]) | (uint32_t(lut[(x >> 10) & 2047u]) << 16));
    }
}


template <class Tb>
__global__ void __launch_bounds__(256) moe_decode_gu_tq_k(
    const Tb tb, const block_q8_1* __restrict__ xq, slgguf::kernels::NativeExpertLayout L,
    float* __restrict__ gate, float* __restrict__ up) {
    const int ng = tb.ng();
    if (int(blockIdx.y) >= ng) return;
    __shared__ __attribute__((aligned(16))) uint32_t s_lut[1024];
    uint32_t lw[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) lw[k] = reinterpret_cast<const uint32_t*>(trellis_lut_i8)[threadIdx.x + 256 * k];
    const int e_base = tb.gs(0), warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = int(blockIdx.x) * 16 + 2 * warp;
    const bool rv = row < 2 * L.n_ff;
    const bool is_up = row >= L.n_ff; const int r = is_up ? (row - int(L.n_ff)) : row;
    const size_t w_off = (is_up ? L.up_off : 0) + size_t(r) * L.gu_row;
    float* dst = is_up ? up : gate; const int n_ff = int(L.n_ff), rb = int(L.gu_row);
    const int l8 = lane & 7, src = (lane & ~7) | ((lane - 1) & 7);
    uint32_t a01[5], a23[5], b01[5], b23[5]; float da[5], db[5];
    int e0 = 0, e1 = 0;
    const auto load_group = [&](int gi) {
        const uint8_t* rowA = tb.gp(gi) + w_off, *rowB = rowA + rb;
        e0 = tb.gs(gi); e1 = tb.gs(gi + 1);
#pragma unroll
        for (int it = 0; it < 5; ++it) {
            const int kb = (lane >> 3) + 4 * it;
            const uint8_t* pa = rowA + kb * 34, *pb = rowB + kb * 34;
            da[it] = h2f(ld_u16(pa)); db[it] = h2f(ld_u16(pb));
            a01[it] = ld_u16(pa + 2 + 4 * l8); a23[it] = ld_u16(pa + 4 + 4 * l8);
            b01[it] = ld_u16(pb + 2 + 4 * l8); b23[it] = ld_u16(pb + 4 + 4 * l8);
        }
    };
    int g = int(blockIdx.y);
    if (rv) load_group(g);
#pragma unroll
    for (int k = 0; k < 4; ++k) s_lut[threadIdx.x + 256 * k] = lw[k];
    __syncthreads();
    if (!rv) return;
    const uint16_t* lut = reinterpret_cast<const uint16_t*>(s_lut);
    for (;;) {
        int qa[5][4], qb[5][4];
#pragma unroll
        for (int it = 0; it < 5; ++it) {
            const uint32_t pva = __shfl(a23[it] >> 8, src), pvb = __shfl(b23[it] >> 8, src);
            tq_codes(a01[it], a23[it], pva, lut, qa[it]);
            tq_codes(b01[it], b23[it], pvb, lut, qb[it]);
        }
        for (int e = e0; e < e1; ++e) {
            const block_q8_1* x = xq + size_t(tb.tok(e)) * 80;
            float sA = 0.0f, sB = 0.0f;
#pragma unroll
            for (int it = 0; it < 5; ++it) {
                const block_q8_1& xb = x[(lane >> 1) + 16 * it];
                const int* q8 = reinterpret_cast<const int*>(xb.qs) + 4 * (lane & 1);
                int ia = 0, ib = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) { const int xv = q8[i]; ia = dp4a_s8(qa[it][i], xv, ia); ib = dp4a_s8(qb[it][i], xv, ib); }
                const float xd = __low2float(xb.ds) * kTqScale;
                sA += da[it] * xd * float(ia);
                sB += db[it] * xd * float(ib);
            }
            float mine = lane < 16 ? sA : sB; const float other = lane < 16 ? sB : sA;
            mine += __shfl_xor_sync(0xffffffffu, other, 16);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) mine += __shfl_xor_sync(0xffffffffu, mine, o);
            const size_t erow = size_t(e - e_base) * n_ff + r;
            if (lane == 0) dst[erow] = mine;
            if (lane == 16) dst[erow + 1] = mine;
        }
        g += int(gridDim.y);
        if (g >= ng) break;
        load_group(g);
    }
}



__device__ __forceinline__ void tq_wht128_q81(float (&v)[4], int lane, float scale, block_q8_1* __restrict__ ob) {
    float a, c;
    a = v[0]; c = v[1]; v[0] = a + c; v[1] = a - c;
    a = v[2]; c = v[3]; v[2] = a + c; v[3] = a - c;
    a = v[0]; c = v[2]; v[0] = a + c; v[2] = a - c;
    a = v[1]; c = v[3]; v[1] = a + c; v[3] = a - c;
#pragma unroll
    for (int st = 0; st < 5; ++st) {
        const bool hi = (lane >> st) & 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float p = __shfl_xor_sync(0xffffffffu, v[j], 1 << st);
            v[j] = hi ? (p - v[j]) : (v[j] + p);
        }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * scale;
    float amax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))), sum = (v[0] + v[1]) + (v[2] + v[3]);
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) { amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o)); sum += __shfl_xor_sync(0xffffffffu, sum, o); }
    const float d = q81_cap(__fdiv_rn(amax, 127.0f));
    uint32_t packed = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float q = amax == 0.0f ? 0.0f : roundf(__fdiv_rn(v[j], d));
        const int qi = static_cast<int>(q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
        packed |= (uint32_t(qi) & 0xffu) << (8 * j);
    }
    block_q8_1& o = ob[lane >> 3];
    *reinterpret_cast<uint32_t*>(o.qs + 4 * (lane & 7)) = packed;
    if ((lane & 7) == 0) o.ds = __halves2half2(__float2half(d), __float2half(q81_cap(sum)));
}

template <class Tb>
__global__ void __launch_bounds__(256) moe_decode_swiglu_rot_q81_k(
    const float* __restrict__ gate, const float* __restrict__ up, const Tb tb, const float* __restrict__ signs, float scale, block_q8_1* __restrict__ hq) {
    const int ne = tb.gs(tb.ng()) - tb.gs(0);
    const int w = (int(blockIdx.x) * 256 + int(threadIdx.x)) >> 5, lane = threadIdx.x & 31;
    if (w >= ne * 5) return;
    const int ent = w / 5, blk = w - ent * 5;
    const int col = blk * 128 + 4 * lane;
    const size_t i = size_t(ent) * 640 + col;
    const float4 g4 = *reinterpret_cast<const float4*>(gate + i), u4 = *reinterpret_cast<const float4*>(up + i), s4 = *reinterpret_cast<const float4*>(signs + col);
    const float gg[4] = {g4.x, g4.y, g4.z, g4.w}, uu[4] = {u4.x, u4.y, u4.z, u4.w}, ss[4] = {s4.x, s4.y, s4.z, s4.w};
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = __fmul_rn(gg[j] / (1.0f + __expf(-gg[j])), uu[j]) * ss[j];
    tq_wht128_q81(v, lane, scale, hq + size_t(ent) * 20 + blk * 4);
}

__global__ void __launch_bounds__(256) tq_rot_q81_k(const float* __restrict__ h, const float* __restrict__ signs, float scale, block_q8_1* __restrict__ out, unsigned nw) {
    const unsigned w = (blockIdx.x * 256u + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= nw) return;
    const unsigned row = w / 20u, blk = w - row * 20u;
    const int col = int(blk) * 128 + 4 * lane;
    const float4 x4 = *reinterpret_cast<const float4*>(h + size_t(row) * 2560 + col), s4 = *reinterpret_cast<const float4*>(signs + col);
    float v[4] = {x4.x * s4.x, x4.y * s4.y, x4.z * s4.z, x4.w * s4.w};
    tq_wht128_q81(v, lane, scale, out + size_t(row) * 80 + size_t(blk) * 4);
}

template <class Tb>
__global__ void __launch_bounds__(256) moe_decode_down_tq_k(
    const Tb tb, const block_q8_1* __restrict__ hq, slgguf::kernels::NativeExpertLayout L, float* __restrict__ out) {
    const int ng = tb.ng();
    if (int(blockIdx.y) >= ng) return;
    __shared__ __attribute__((aligned(16))) uint32_t s_lut[1024];
    __shared__ uint32_t s_hq_buf[20 * 9];
    uint32_t lw[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) lw[k] = reinterpret_cast<const uint32_t*>(trellis_lut_i8)[threadIdx.x + 256 * k];
    const uint16_t* lut = reinterpret_cast<const uint16_t*>(s_lut);
    const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
    const int e_base = tb.gs(0), lane = threadIdx.x & 31;
    const int r = int(blockIdx.x) * 32 + (threadIdx.x >> 3), t = threadIdx.x & 7;
    const size_t w_off = L.down_off + size_t(r) * L.d_row;
    const int src = (lane & ~7) | ((lane - 1) & 7);
    uint32_t w01[5], w23[5]; float dw[5];
    int e0 = 0, e1 = 0;
    const auto load_group = [&](int gi) {
        const uint8_t* wr = tb.gp(gi) + w_off;
        e0 = tb.gs(gi); e1 = tb.gs(gi + 1);
#pragma unroll
        for (int b = 0; b < 5; ++b) { const uint8_t* p = wr + 34 * b; dw[b] = h2f(ld_u16(p));
            w01[b] = ld_u16(p + 2 + 4 * t); w23[b] = ld_u16(p + 4 + 4 * t);
        }
    };
    int g = int(blockIdx.y);
    load_group(g);
#pragma unroll
    for (int k = 0; k < 4; ++k) s_lut[threadIdx.x + 256 * k] = lw[k];
    __syncthreads();
    for (;;) {
        int q[5][4];
#pragma unroll
        for (int b = 0; b < 5; ++b) tq_codes(w01[b], w23[b], __shfl(w23[b] >> 8, src), lut, q[b]);
        for (int e = e0; e < e1; ++e) {
            const uint32_t* hsrc = reinterpret_cast<const uint32_t*>(hq + size_t(e - e_base) * 20);
            __syncthreads();
            for (int i = threadIdx.x; i < 180; i += 256) s_hq_buf[i] = hsrc[i];
            __syncthreads();
            float s = 0.0f;
#pragma unroll
            for (int b = 0; b < 5; ++b) {
                const block_q8_1& xb = s_hq[4 * b + (t >> 1)];
                const int* q8 = reinterpret_cast<const int*>(xb.qs) + 4 * (t & 1);
                int si = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) si = dp4a_s8(q[b][i], q8[i], si);
                s += dw[b] * (__low2float(xb.ds) * kTqScale) * float(si);
            }
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
            if (t == 0) out[size_t(tb.dst(e)) * L.n_embd + r] = s;
        }
        g += int(gridDim.y);
        if (g >= ng) break;
        load_group(g);
    }
}


}

static bool tq_decode_ok(const slgguf::kernels::NativeExpertLayout& L) {
    if (L.gu_type != 144 || L.d_type != 144 || L.n_embd != 2560 || L.n_ff != 640 || L.gu_row != 680 || L.d_row != 170) return false;
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_TQ_DECODE"); return !(e && e[0] == '0'); }();
    const auto& rot = starlight::kernels::detail::trellis_rotation();
#if defined(STARLIGHT_FN_CUDA_TQDEC)
    if (on && rot.block == 128 && rot.signs_640 != nullptr) {
        static const bool said = [] {
            std::fprintf(stderr, "flash_next: decode experts: TQ2_T (Gyro) kernels shared with the HIP build (gate/up, SwiGLU + rotation, down, by-value tables; STARLIGHT_FN_TQ_DECODE=0 = the donor kernels)\n");
            return true;
        }();
        (void) said;
    }
#endif
    return on && rot.block == 128 && rot.signs_640 != nullptr;
}

bool tq_rot_q81(const float* h, int D, int rows, void* q8, void* stream) {
    if (D != 2560 || rows <= 0) return false;
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_TQ_ROTQ"); return !(e && e[0] == '0'); }();
    const auto& rot = starlight::kernels::detail::trellis_rotation();
    if (!on || rot.block != 128 || rot.signs_2560 == nullptr) return false;
    if ((reinterpret_cast<std::uintptr_t>(h) & 15u) != 0 || (reinterpret_cast<std::uintptr_t>(q8) & 3u) != 0) return false;
    static const float scale = 1.0f / std::sqrt(128.0f);
    const unsigned nw = static_cast<unsigned>(rows) * 20u;
    tq_rot_q81_k<<<(nw + 7) / 8, 256, 0, static_cast<hipStream_t>(stream)>>>(h, rot.signs_2560, scale, static_cast<block_q8_1*>(q8), nw);
    return true;
}

bool moe_decode_supported(const slgguf::kernels::NativeExpertLayout& L) {
    if (L.gu_type == 144) return tq_decode_ok(L);
#if defined(STARLIGHT_FN_CUDA_TQDEC)
    return false;
#else
    return L.n_embd == 2560 && L.n_ff == 640 && (L.d_type == 20 || L.d_type == 42) &&
           (L.gu_type == 16 || L.gu_type == 17 || L.gu_type == 18 || L.gu_type == 21 || L.gu_type == 22 || L.gu_type == 23
#if defined(STARLIGHT_FN_GFX1100)
            || L.gu_type == 29
#endif
           );
#endif
}

namespace {
#if !defined(STARLIGHT_FN_CUDA_TQDEC)
int g_q2_variant = -1;
bool q2_down_new() {
    if (g_q2_variant >= 0) return g_q2_variant != 0;
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_Q2DOWN"); return !(e && e[0] == '0'); }();
    return on;
}
#endif


template <class Tb>
bool launch_moe_decode(const slgguf::kernels::NativeExpertLayout& L, const Tb& tb, std::int64_t cap_groups, std::int64_t cap_entries, const void* x_q8_1, void* scratch, float* out, void* stream,
                       std::int64_t grid_groups, int ng_host) {
    const bool tq = L.gu_type == 144 && L.d_type == 144;
    if (tq) {
        if (!tq_decode_ok(L)) return false;
    } else {
#if defined(STARLIGHT_FN_CUDA_TQDEC)
        return false;
#else
        if (!moe_decode_supported(L)) return false;
#endif
    }
    hipStream_t s = static_cast<hipStream_t>(stream);
    const size_t fa = ((size_t(cap_entries) * L.n_ff * sizeof(float)) + 255) & ~size_t(255);
    float* gate = static_cast<float*>(scratch);
    float* up = reinterpret_cast<float*>(static_cast<uint8_t*>(scratch) + fa);
    block_q8_1* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3 * fa);
    const auto* X = static_cast<const block_q8_1*>(x_q8_1);
    static const int gy_env = [] { const char* e = std::getenv("STARLIGHT_FN_MOE_GY"); return e ? std::atoi(e) : 0; }();
    std::int64_t gy_want = std::min<std::int64_t>(cap_groups, 8);
    if (grid_groups > 0 && grid_groups <= cap_groups) gy_want = grid_groups;
    else if (gy_env > 0) gy_want = std::min<std::int64_t>(cap_groups, gy_env);
    else if (gy_env < 0 && ng_host > 0) gy_want = std::min<std::int64_t>(cap_groups, ng_host);
    if (ng_host > 0) gy_want = std::min<std::int64_t>(gy_want, ng_host);
    const unsigned gy = static_cast<unsigned>(std::max<std::int64_t>(1, gy_want));
    const dim3 ggu(static_cast<unsigned>((2 * L.n_ff + 15) / 16), gy);
    if (tq) {
        const auto& rot = starlight::kernels::detail::trellis_rotation();
        static const float rot_scale = 1.0f / std::sqrt(128.0f);
        moe_decode_gu_tq_k<<<ggu, 256, 0, s>>>(tb, X, L, gate, up);
        const unsigned nw = static_cast<unsigned>(cap_entries) * 5u;
        moe_decode_swiglu_rot_q81_k<<<(nw + 7) / 8, 256, 0, s>>>(gate, up, tb, rot.signs_640, rot_scale, hq);
        moe_decode_down_tq_k<<<dim3(static_cast<unsigned>(L.n_embd / 32), gy), 256, 0, s>>>(tb, hq, L, out);
        return true;
    }
#if defined(STARLIGHT_FN_CUDA_TQDEC)
    return false;
#else
    static const int lut_env = [] { const char* e = std::getenv("STARLIGHT_FN_MOE_LUT"); return (e && e[0] == '0') ? 0 : 1; }();
#define GU_LAUNCH(TYV) do { if (lut_env) moe_decode_gu_k<TYV, true><<<ggu, 256, 0, s>>>(tb, X, L, gate, up); else moe_decode_gu_k<TYV, false><<<ggu, 256, 0, s>>>(tb, X, L, gate, up); } while (0)
    switch (L.gu_type) {
        case 16: GU_LAUNCH(16); break;
        case 17: GU_LAUNCH(17); break;
        case 18: GU_LAUNCH(18); break;
        case 21: GU_LAUNCH(21); break;
        case 22: GU_LAUNCH(22); break;
#if defined(STARLIGHT_FN_GFX1100)
        case 29: GU_LAUNCH(29); break;
#endif
        case 23: moe_decode_gu_k<23, false><<<ggu, 256, 0, s>>>(tb, X, L, gate, up); break;
        default: return false;
    }
#undef GU_LAUNCH
    const long long nh = static_cast<long long>(std::max<int>(1, tb.host_entries(cap_entries))) * L.n_ff;
    const bool q2_new = L.d_type == 42 && q2_down_new();
    if (q2_new) moe_decode_swiglu_q81_k<true><<<static_cast<unsigned>((nh + 255) / 256), 256, 0, s>>>(gate, up, tb, int(L.n_ff), hq);
    else moe_decode_swiglu_q81_k<false><<<static_cast<unsigned>((nh + 255) / 256), 256, 0, s>>>(gate, up, tb, int(L.n_ff), hq);
    const int d_rows = (L.d_type == 20) ? 32 : 16;
    const dim3 gd(static_cast<unsigned>((L.n_embd + d_rows - 1) / d_rows), gy);
    if (L.d_type == 20) moe_decode_down_k<20><<<gd, 256, 0, s>>>(tb, hq, L, out);
    else if (q2_new) moe_decode_down_k<43><<<gd, 256, 0, s>>>(tb, hq, L, out);
    else moe_decode_down_k<42><<<gd, 256, 0, s>>>(tb, hq, L, out);
    return true;
#endif
}
}

void moe_decode_grouped(const slgguf::kernels::NativeExpertLayout& L,
                        const unsigned long long* grp_ptr, const std::int32_t* grp_start,
                        const std::int32_t* n_groups, const std::int32_t* ent_dst,
                        const std::int32_t* ent_tok, std::int64_t cap_groups,
                        std::int64_t cap_entries, const void* x_q8_1, void* scratch,
                        float* out, void* stream, std::int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    const TblPtr tb{grp_ptr, grp_start, n_groups, ent_dst, ent_tok};
    if (!launch_moe_decode(L, tb, cap_groups, cap_entries, x_q8_1, scratch, out, stream, grid_groups, -1))
        slgguf::kernels::native_expert_grouped(L, grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_1, scratch, out, stream, grid_groups);
}

bool moe_decode_grouped_v(const slgguf::kernels::NativeExpertLayout& L, const MoeTblV& tv, std::int64_t cap_groups, std::int64_t cap_entries, const void* x_q8_1, void* scratch, float* out,
                          void* stream, std::int64_t grid_groups) {
    if (cap_groups <= 0 || cap_entries <= 0 || tv.n_groups <= 0 || tv.n_groups > kMoeTblMax || tv.grp_start[tv.n_groups] > kMoeTblMax) return false;
    const TblVal tb{tv};
    return launch_moe_decode(L, tb, cap_groups, cap_entries, x_q8_1, scratch, out, stream, grid_groups, tv.n_groups);
}

void moe_decode_set_tq_route(int) {}
int moe_decode_tq_route_witness() { return 0; }
bool moe_decode_tq_route_available(int route) { return route == 0; }
#if !defined(STARLIGHT_FN_CUDA_TQDEC)
void moe_decode_set_q2_down_variant(int v) { g_q2_variant = v; }

#endif

}
