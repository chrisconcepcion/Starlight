#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "targets/qwen3_8_flash_next/impl/kernels.h"

namespace starlight::flash_next::k {
namespace {

constexpr int kHD = 256;
constexpr int kG = 12;
constexpr int kCK = 256;
constexpr int kWarps = 8;
constexpr int kThreads = kWarps * 32;
constexpr int kLD = kHD + 8;
constexpr int kVLD = 40;
constexpr int kCap = (kSelKeysMax + kCK - 1) / kCK;
constexpr float kNegInf = -__builtin_inff();

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    union { __half2 h; uint32_t u; } c;
    c.h = __floats2half2_rn(lo, hi);
    return c.u;
}
__device__ __forceinline__ uint4 dq8(uint32_t u, __half sc) {
    union H2 { __half2 h; uint32_t u; };
    H2 s2, bias, t0, t1, t2, t3, r0, r1, r2, r3;
    s2.h = __half2half2(sc);
    bias.u = 0x64086408u;
    t0.u = (u & 0x000F000Fu) | 0x64006400u;
    t1.u = ((u >> 4) & 0x000F000Fu) | 0x64006400u;
    t2.u = ((u >> 8) & 0x000F000Fu) | 0x64006400u;
    t3.u = ((u >> 12) & 0x000F000Fu) | 0x64006400u;
    r0.h = __hmul2(__hsub2(t0.h, bias.h), s2.h);
    r1.h = __hmul2(__hsub2(t1.h, bias.h), s2.h);
    r2.h = __hmul2(__hsub2(t2.h, bias.h), s2.h);
    r3.h = __hmul2(__hsub2(t3.h, bias.h), s2.h);
    return make_uint4(r0.u, r1.u, r2.u, r3.u);
}
__device__ __forceinline__ __half lo16(uint32_t x) { return __ushort_as_half(static_cast<unsigned short>(x & 0xFFFFu)); }
__device__ __forceinline__ __half hi16(uint32_t x) { return __ushort_as_half(static_cast<unsigned short>(x >> 16)); }

__global__ void __launch_bounds__(kThreads, 2)
sel_mma_k(const float* __restrict__ q, const uint8_t* __restrict__ kq, const uint8_t* __restrict__ vq, const __half* __restrict__ ks, const __half* __restrict__ vs, float* __restrict__ part_acc,
          float* __restrict__ part_m, float* __restrict__ part_l, const int* __restrict__ sel, const int* __restrict__ nkeys, int sel_w, int H, int max_ctx, int fault) {
    __shared__ __align__(16) __half sQ[16 * kLD];
    __shared__ __align__(16) __half sP[16 * kLD];
    __shared__ __align__(16) __half sV[kWarps][2][16 * kVLD];
    __shared__ float sM[kWarps][16], sL[kWarps][16];
    __shared__ int sRow[kCK];

    const int t = blockIdx.x, s = blockIdx.y, kvh = blockIdx.z;
    const int n = nkeys[t];
    const int k0 = s * kCK;
    if (k0 >= n) return;
    int len = min(kCK, n - k0);
    if (fault == 1) len = max(1, len - 1);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, c = lane & 3;
    const int h0 = kvh * kG;
    const int* selr = sel + static_cast<size_t>(t) * sel_w;

    {
        const int j = k0 + min(tid, len - 1);
        sRow[tid] = kvh * max_ctx + selr[j >> 2] * 4 + (j & 3);
    }
    for (int idx = tid; idx < kG * 64; idx += kThreads) {
        const int r = idx >> 6, f = idx & 63;
        const float4 v = *reinterpret_cast<const float4*>(q + (static_cast<size_t>(t) * H + h0 + r) * kHD + 4 * f);
        const float vv[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int d = 4 * f + e;
            const int cc = d >> 6, wi = (d >> 3) & 7, i = d & 7;
            const int step = 2 * wi + ((i >> 1) & 1), kappa = 2 * cc + (i >> 2) + 8 * (i & 1);
            sQ[r * kLD + 16 * step + kappa] = __float2half_rn(vv[e]);
        }
    }
    for (int idx = tid; idx < (16 - kG) * kLD; idx += kThreads) sQ[kG * kLD + idx] = __float2half_rn(0.f);
    __syncthreads();

    const int mm = lane >> 3, rr = lane & 7;
    const uint32_t qaddr = smem_u32(sQ) + static_cast<uint32_t>((((mm & 1) * 8 + rr) * kLD + (mm >> 1) * 8) * 2);
    uint4 kw0[4], kw1[4];
    uint32_t ksc2[4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int row = sRow[32 * w + 8 * nt + g];
        const uint4* kr = reinterpret_cast<const uint4*>(kq + static_cast<size_t>(row) * 128 + 32 * c);
        kw0[nt] = kr[0];
        kw1[nt] = kr[1];
        ksc2[nt] = *reinterpret_cast<const uint32_t*>(ks + static_cast<size_t>(row) * 8 + 2 * c);
    }
    float sacc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) sacc[nt][0] = sacc[nt][1] = sacc[nt][2] = sacc[nt][3] = 0.f;
#pragma unroll
    for (int wi = 0; wi < 8; ++wi) {
        uint4 r[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t word = wi < 4 ? (wi == 0 ? kw0[nt].x : wi == 1 ? kw0[nt].y : wi == 2 ? kw0[nt].z : kw0[nt].w) : (wi == 4 ? kw1[nt].x : wi == 5 ? kw1[nt].y : wi == 6 ? kw1[nt].z : kw1[nt].w);
            r[nt] = dq8(word, wi < 4 ? lo16(ksc2[nt]) : hi16(ksc2[nt]));
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint32_t a[4];
            ldsm4(a, qaddr + static_cast<uint32_t>((2 * wi + half) * 32));
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t b0 = half ? r[nt].z : r[nt].x, b1 = half ? r[nt].w : r[nt].y;
                mma16816(sacc[nt], a, b0, b1);
            }
        }
    }

    const int kb = 32 * w;
    float sv[4][4];
    float mlo = kNegInf, mhi = kNegInf;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int e = 0; e < 2; ++e) {
            const bool ok = kb + 8 * nt + 2 * c + e < len;
            sv[nt][e] = ok ? sacc[nt][e] * 0.0625f : kNegInf;
            sv[nt][2 + e] = ok ? sacc[nt][2 + e] * 0.0625f : kNegInf;
            mlo = fmaxf(mlo, sv[nt][e]);
            mhi = fmaxf(mhi, sv[nt][2 + e]);
        }
    mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 1));
    mlo = fmaxf(mlo, __shfl_xor_sync(0xffffffffu, mlo, 2));
    mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 1));
    mhi = fmaxf(mhi, __shfl_xor_sync(0xffffffffu, mhi, 2));
    if (c == 0) {
        sM[w][g] = mlo;
        sM[w][g + 8] = mhi;
    }
    __syncthreads();
    float Mlo = mlo, Mhi = mhi;
    if (fault != 3) {
        Mlo = sM[0][g];
        Mhi = sM[0][g + 8];
#pragma unroll
        for (int ww = 1; ww < kWarps; ++ww) {
            Mlo = fmaxf(Mlo, sM[ww][g]);
            Mhi = fmaxf(Mhi, sM[ww][g + 8]);
        }
    }
    float llo = 0.f, lhi = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const float p0 = __expf(sv[nt][0] - Mlo), p1 = __expf(sv[nt][1] - Mlo), p2 = __expf(sv[nt][2] - Mhi), p3 = __expf(sv[nt][3] - Mhi);
        llo += p0 + p1;
        lhi += p2 + p3;
        *reinterpret_cast<uint32_t*>(sP + g * kLD + kb + 8 * nt + 2 * c) = pack_h2(p0, p1);
        *reinterpret_cast<uint32_t*>(sP + (g + 8) * kLD + kb + 8 * nt + 2 * c) = pack_h2(p2, p3);
    }
    llo += __shfl_xor_sync(0xffffffffu, llo, 1);
    llo += __shfl_xor_sync(0xffffffffu, llo, 2);
    lhi += __shfl_xor_sync(0xffffffffu, lhi, 1);
    lhi += __shfl_xor_sync(0xffffffffu, lhi, 2);
    if (c == 0) {
        sL[w][g] = llo;
        sL[w][g + 8] = lhi;
    }
    __syncthreads();

    const int cap = (kSelKeysMax + kCK - 1) / kCK;
    if (tid < kG) {
        float M = sM[0][tid], L = sL[0][tid];
#pragma unroll
        for (int ww = 1; ww < kWarps; ++ww) {
            M = fmaxf(M, sM[ww][tid]);
            L += sL[ww][tid];
        }
        const size_t slot = (static_cast<size_t>(t) * H + h0 + tid) * cap + s;
        part_m[slot] = M;
        part_l[slot] = L;
    }

    const int kk = lane & 15, hh = lane >> 4;
    const uint32_t paddr = smem_u32(sP) + static_cast<uint32_t>((((mm & 1) * 8 + rr) * kLD + (mm >> 1) * 8) * 2);
    const uint32_t vaddr0 = smem_u32(&sV[w][0][0]) + static_cast<uint32_t>((((mm & 1) * 8 + rr) * kVLD + (mm >> 1) * 8) * 2);
    float oacc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) oacc[nt][0] = oacc[nt][1] = oacc[nt][2] = oacc[nt][3] = 0.f;
    const int nks = (len + 15) >> 4;
    const int vslab = fault == 2 ? (w ^ 1) : w;
    uint2 vw_n = make_uint2(0u, 0u);
    __half vsc_n = __float2half_rn(0.f);
    {
        const int row = sRow[min(kk, len - 1)];
        vw_n = *reinterpret_cast<const uint2*>(vq + static_cast<size_t>(row) * 128 + 16 * w + 8 * hh);
        vsc_n = vs[static_cast<size_t>(row) * 8 + vslab];
    }
    for (int ks_ = 0; ks_ < nks; ++ks_) {
        const uint2 vw = vw_n;
        const __half vsc = vsc_n;
        if (ks_ + 1 < nks) {
            const int row = sRow[min(16 * (ks_ + 1) + kk, len - 1)];
            vw_n = *reinterpret_cast<const uint2*>(vq + static_cast<size_t>(row) * 128 + 16 * w + 8 * hh);
            vsc_n = vs[static_cast<size_t>(row) * 8 + vslab];
        }
        __half* tile = &sV[w][ks_ & 1][0];
        *reinterpret_cast<uint4*>(tile + kk * kVLD + 16 * hh) = dq8(vw.x, vsc);
        *reinterpret_cast<uint4*>(tile + kk * kVLD + 16 * hh + 8) = dq8(vw.y, vsc);
        __syncwarp();
        uint32_t a[4];
        ldsm4(a, paddr + static_cast<uint32_t>(ks_ * 32));
        const uint32_t vaddr = vaddr0 + static_cast<uint32_t>((ks_ & 1) * (16 * kVLD * 2));
#pragma unroll
        for (int jp = 0; jp < 2; ++jp) {
            uint32_t r[4];
            ldsm4t(r, vaddr + static_cast<uint32_t>(jp * 32));
            mma16816(oacc[2 * jp], a, r[0], r[1]);
            mma16816(oacc[2 * jp + 1], a, r[2], r[3]);
        }
    }
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int d = 32 * w + 8 * nt + c;
        float* lo = part_acc + ((static_cast<size_t>(t) * H + h0 + g) * cap + s) * kHD;
        lo[d] = oacc[nt][0];
        lo[d + 4] = oacc[nt][1];
        if (g < kG - 8) {
            float* hi = part_acc + ((static_cast<size_t>(t) * H + h0 + g + 8) * cap + s) * kHD;
            hi[d] = oacc[nt][2];
            hi[d + 4] = oacc[nt][3];
        }
    }
}

__device__ __forceinline__ float warp_max_(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum_(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void __launch_bounds__(256) sel_combine_k(const float* __restrict__ qg, const float* __restrict__ part_acc, const float* __restrict__ part_m, const float* __restrict__ part_l,
                                                      float* __restrict__ o, int H, int cap, const int* __restrict__ nkeys) {
    __shared__ float wgt[kCap];
    __shared__ float stat[2];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int ns = (nkeys[t] + kCK - 1) / kCK;
    const size_t base = (static_cast<size_t>(t) * H + h) * cap;
    if (d < 32) {
        const float m = d < ns ? part_m[base + d] : kNegInf;
        const float M = warp_max_(m);
        const float wv = d < ns ? __expf(m - M) : 0.f;
        if (d < kCap) wgt[d] = wv;
        const float L = warp_sum_(wv * (d < ns ? part_l[base + d] : 0.f));
        if (d == 0) stat[0] = L;
    }
    __syncthreads();
    float acc = 0.f;
    for (int s = 0; s < ns; ++s) acc = fmaf(wgt[s], part_acc[(base + s) * kHD + d], acc);
    const float gate = qg[(static_cast<size_t>(t) * H + h) * 2 * kHD + kHD + d];
    o[(static_cast<size_t>(t) * H + h) * kHD + d] = (acc / stat[0]) * (1.f / (1.f + __expf(-gate)));
}

}

void qsa_attn_sel_mma(const float* q, const float* qg, const void* kcache, const void* vcache, const void* kscale, const void* vscale, const int* sel, const int* nkeys, int sel_w, float* o,
                      float* ws, int T, int H, int KV, int hd, int max_ctx, cudaStream_t s) {
    if (hd != kHD || KV <= 0 || H != kG * KV || T < 1 || !kscale || !vscale || !sel || !nkeys || sel_w < 1) {
        std::fprintf(stderr, "qsa_attn_sel_mma: hd=%d H=%d KV=%d T=%d: needs hd 256, H = 12 x KV, q4 caches\n", hd, H, KV, T);
        std::abort();
    }
    static const int fault = [] {
        const char* e = std::getenv("STARLIGHT_SEL_MMA_FAULT");
        return e ? std::atoi(e) : 0;
    }();
    constexpr int kRowsPerLaunch = kSelSlots / kCap;
    float* part_acc = ws;
    float* part_m = ws + static_cast<size_t>(kSelSlots) * H * hd;
    float* part_l = part_m + static_cast<size_t>(kSelSlots) * H;
    for (int r0 = 0; r0 < T; r0 += kRowsPerLaunch) {
        const int n = T - r0 < kRowsPerLaunch ? T - r0 : kRowsPerLaunch;
        const int nk_row0 = fault == 4 && r0 > 0 ? r0 - 1 : r0;
        sel_mma_k<<<dim3(n, kCap, KV), kThreads, 0, s>>>(q + static_cast<size_t>(r0) * H * hd, static_cast<const uint8_t*>(kcache), static_cast<const uint8_t*>(vcache),
                                                          static_cast<const __half*>(kscale), static_cast<const __half*>(vscale), part_acc, part_m, part_l, sel + static_cast<size_t>(r0) * sel_w,
                                                          nkeys + nk_row0, sel_w, H, max_ctx, fault);
        if (cudaGetLastError() != cudaSuccess) {
            std::fprintf(stderr, "qsa_attn_sel_mma: split launch failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            std::abort();
        }
        sel_combine_k<<<dim3(n, H), 256, 0, s>>>(qg + static_cast<size_t>(r0) * H * 2 * hd, part_acc, part_m, part_l, o + static_cast<size_t>(r0) * H * hd, H, kCap, nkeys + r0);
        if (cudaGetLastError() != cudaSuccess) {
            std::fprintf(stderr, "qsa_attn_sel_mma: combine launch failed: %s\n", cudaGetErrorString(cudaGetLastError()));
            std::abort();
        }
    }
}

}
