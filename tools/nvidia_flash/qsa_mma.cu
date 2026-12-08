#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifndef QSA_MMA_CTAS_PER_SM
#define QSA_MMA_CTAS_PER_SM 2
#endif

namespace starlight::flash_next {
namespace {

constexpr int kHD = 256;
constexpr int kG = 12;
constexpr int kHW = 4;
constexpr int kGroups = kG / kHW;
constexpr int kTQ = 16;
constexpr int kKT = 32;
constexpr int kThreads = kHW * 32;
constexpr int kLD = kHD + 8;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNeg = -1.0e30f;

enum : int { kSabNoMask = 1, kSabNoScale = 2 };

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gsrc) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(smem_dst)), "l"(gsrc) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }
__device__ __forceinline__ float ex2(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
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

__global__ void __launch_bounds__(kThreads, QSA_MMA_CTAS_PER_SM)
qsa_mma_k(const float* __restrict__ q, const float* __restrict__ qg, const uint8_t* __restrict__ kq, const uint8_t* __restrict__ vq, const __half* __restrict__ ks, const __half* __restrict__ vs,
          float* __restrict__ o, int T, int pos0, int H, int max_ctx, int sab) {
    __shared__ __align__(16) __half sK[kKT * kLD];
    __shared__ __align__(16) __half sV[kKT * kLD];
    __shared__ __align__(16) uint8_t sKraw[kKT * 128];
    __shared__ __align__(16) uint8_t sVraw[kKT * 128];
    __shared__ __align__(16) __half sKsc[kKT * 8];
    __shared__ __align__(16) __half sVsc[kKT * 8];

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int n_tt = (T + kTQ - 1) / kTQ;
    const int ngrp = (H / kG) * kGroups;
    const int tt = n_tt - 1 - static_cast<int>(blockIdx.x) / ngrp;
    const int grp = static_cast<int>(blockIdx.x) % ngrp;
    const int kvh = grp / kGroups;
    const int h = kvh * kG + (grp % kGroups) * kHW + w;
    const int t0 = tt * kTQ;
    const int rA = min(t0 + g, T - 1), rB = min(t0 + g + 8, T - 1);
    const int limA = pos0 + rA, limB = pos0 + rB;
    const int n_hi = pos0 + min(t0 + kTQ, T);
    const int ntiles = (n_hi + kKT - 1) / kKT;
    const size_t row0 = static_cast<size_t>(kvh) * max_ctx;
    const float cs = (sab & kSabNoScale) ? kLog2e : 0.0625f * kLog2e;

    uint32_t qa[16][4];
    {
        const float* qA = q + (static_cast<size_t>(rA) * H + h) * kHD;
        const float* qB = q + (static_cast<size_t>(rB) * H + h) * kHD;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            qa[s][0] = pack_h2(qA[16 * s + t4], qA[16 * s + t4 + 4]);
            qa[s][1] = pack_h2(qB[16 * s + t4], qB[16 * s + t4 + 4]);
            qa[s][2] = pack_h2(qA[16 * s + 8 + t4], qA[16 * s + 8 + t4 + 4]);
            qa[s][3] = pack_h2(qB[16 * s + 8 + t4], qB[16 * s + 8 + t4 + 4]);
        }
    }
    float oacc[32][4];
#pragma unroll
    for (int i = 0; i < 32; ++i) oacc[i][0] = oacc[i][1] = oacc[i][2] = oacc[i][3] = 0.f;
    float mA = kNeg, mB = kNeg, lA = 0.f, lB = 0.f;

    const int mm = lane >> 3, rr = lane & 7;
    const uint32_t kaddr = smem_u32(sK) + static_cast<uint32_t>(((8 * (mm >> 1) + rr) * kLD + 8 * (mm & 1)) * 2);
    const uint32_t vaddr = smem_u32(sV) + static_cast<uint32_t>(((8 * (mm & 1) + rr) * kLD + 8 * (mm >> 1)) * 2);

    auto issue_raw = [&](int kt) {
        const int k0 = kt * kKT;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int c = tid + i * kThreads;
            const int key = c >> 3, part = c & 7;
            const size_t row = row0 + min(k0 + key, n_hi - 1);
            cp_async16(sKraw + key * 128 + part * 16, kq + row * 128 + part * 16);
            cp_async16(sVraw + key * 128 + part * 16, vq + row * 128 + part * 16);
        }
        if (tid < 64) {
            const int key = tid & 31;
            const size_t row = row0 + min(k0 + key, n_hi - 1);
            if (tid < 32) cp_async16(sKsc + key * 8, ks + row * 8);
            else cp_async16(sVsc + key * 8, vs + row * 8);
        }
        cp_async_commit();
    };
    auto dequant = [&]() {
#pragma unroll 4
        for (int i = 0; i < 8; ++i) {
            const int key = w + 4 * i;
            const uint32_t uk = *reinterpret_cast<const uint32_t*>(sKraw + key * 128 + lane * 4);
            const uint32_t uv = *reinterpret_cast<const uint32_t*>(sVraw + key * 128 + lane * 4);
            *reinterpret_cast<uint4*>(sK + key * kLD + lane * 8) = dq8(uk, sKsc[key * 8 + (lane >> 2)]);
            *reinterpret_cast<uint4*>(sV + key * kLD + lane * 8) = dq8(uv, sVsc[key * 8 + (lane >> 2)]);
        }
    };

    issue_raw(0);
    cp_async_wait0();
    __syncthreads();
    for (int kt = 0; kt < ntiles; ++kt) {
        const int k0 = kt * kKT;
        dequant();
        __syncthreads();
        if (kt + 1 < ntiles) issue_raw(kt + 1);

        float sacc[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) sacc[i][0] = sacc[i][1] = sacc[i][2] = sacc[i][3] = 0.f;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
#pragma unroll
            for (int jp = 0; jp < 2; ++jp) {
                uint32_t r[4];
                ldsm4(r, kaddr + jp * (16 * kLD * 2) + s * 32);
                mma16816(sacc[2 * jp], qa[s][0], qa[s][1], qa[s][2], qa[s][3], r[0], r[1]);
                mma16816(sacc[2 * jp + 1], qa[s][0], qa[s][1], qa[s][2], qa[s][3], r[2], r[3]);
            }
        }
        if (k0 + kKT - 1 > pos0 + t0 && !(sab & kSabNoMask)) {
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int kb = k0 + 8 * nt + 2 * t4;
                if (kb > limA) sacc[nt][0] = -INFINITY;
                if (kb + 1 > limA) sacc[nt][1] = -INFINITY;
                if (kb > limB) sacc[nt][2] = -INFINITY;
                if (kb + 1 > limB) sacc[nt][3] = -INFINITY;
            }
        }
        float xA = fmaxf(fmaxf(fmaxf(sacc[0][0], sacc[0][1]), fmaxf(sacc[1][0], sacc[1][1])), fmaxf(fmaxf(sacc[2][0], sacc[2][1]), fmaxf(sacc[3][0], sacc[3][1])));
        float xB = fmaxf(fmaxf(fmaxf(sacc[0][2], sacc[0][3]), fmaxf(sacc[1][2], sacc[1][3])), fmaxf(fmaxf(sacc[2][2], sacc[2][3]), fmaxf(sacc[3][2], sacc[3][3])));
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 1));
        xA = fmaxf(xA, __shfl_xor_sync(0xffffffffu, xA, 2));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 1));
        xB = fmaxf(xB, __shfl_xor_sync(0xffffffffu, xB, 2));
        const float mAn = fmaxf(mA, xA * cs), mBn = fmaxf(mB, xB * cs);
        const float aA = ex2(mA - mAn), aB = ex2(mB - mBn);
        mA = mAn;
        mB = mBn;
        float sA = 0.f, sB = 0.f;
        uint32_t pk[4][2];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const float p0 = ex2(fmaf(sacc[nt][0], cs, -mAn)), p1 = ex2(fmaf(sacc[nt][1], cs, -mAn));
            const float p2 = ex2(fmaf(sacc[nt][2], cs, -mBn)), p3 = ex2(fmaf(sacc[nt][3], cs, -mBn));
            sA += p0 + p1;
            sB += p2 + p3;
            pk[nt][0] = pack_h2(p0, p1);
            pk[nt][1] = pack_h2(p2, p3);
        }
        lA = lA * aA + sA;
        lB = lB * aB + sB;
        if (__any_sync(0xffffffffu, aA != 1.f || aB != 1.f)) {
#pragma unroll
            for (int dn = 0; dn < 32; ++dn) {
                oacc[dn][0] *= aA;
                oacc[dn][1] *= aA;
                oacc[dn][2] *= aB;
                oacc[dn][3] *= aB;
            }
        }
#pragma unroll
        for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
            for (int dp = 0; dp < 16; ++dp) {
                uint32_t r[4];
                ldsm4t(r, vaddr + kk * (16 * kLD * 2) + dp * 32);
                mma16816(oacc[2 * dp], pk[2 * kk][0], pk[2 * kk][1], pk[2 * kk + 1][0], pk[2 * kk + 1][1], r[0], r[1]);
                mma16816(oacc[2 * dp + 1], pk[2 * kk][0], pk[2 * kk][1], pk[2 * kk + 1][0], pk[2 * kk + 1][1], r[2], r[3]);
            }
        }
        cp_async_wait0();
        __syncthreads();
    }

    lA += __shfl_xor_sync(0xffffffffu, lA, 1);
    lA += __shfl_xor_sync(0xffffffffu, lA, 2);
    lB += __shfl_xor_sync(0xffffffffu, lB, 1);
    lB += __shfl_xor_sync(0xffffffffu, lB, 2);
    const float invA = 1.f / lA, invB = 1.f / lB;
    const int tokA = t0 + g, tokB = t0 + g + 8;
    if (tokA < T) {
        const float* gA = qg + (static_cast<size_t>(tokA) * H + h) * 2 * kHD + kHD;
        float* oA = o + (static_cast<size_t>(tokA) * H + h) * kHD;
#pragma unroll
        for (int dn = 0; dn < 32; ++dn) {
            const int d0 = 8 * dn + t4;
            oA[d0] = oacc[dn][0] * invA * (1.f / (1.f + expf(-gA[d0])));
            oA[d0 + 4] = oacc[dn][1] * invA * (1.f / (1.f + expf(-gA[d0 + 4])));
        }
    }
    if (tokB < T) {
        const float* gB = qg + (static_cast<size_t>(tokB) * H + h) * 2 * kHD + kHD;
        float* oB = o + (static_cast<size_t>(tokB) * H + h) * kHD;
#pragma unroll
        for (int dn = 0; dn < 32; ++dn) {
            const int d0 = 8 * dn + t4;
            oB[d0] = oacc[dn][2] * invB * (1.f / (1.f + expf(-gB[d0])));
            oB[d0 + 4] = oacc[dn][3] * invB * (1.f / (1.f + expf(-gB[d0 + 4])));
        }
    }
}

bool sabotage_token(const char* want) {
    const char* e = std::getenv("STARLIGHT_FN_SABOTAGE");
    if (!e || !*e) return false;
    const size_t n = std::strlen(want);
    for (const char* p = e; *p;) {
        const char* c = std::strchr(p, ',');
        const size_t len = c ? static_cast<size_t>(c - p) : std::strlen(p);
        if (len == n && std::strncmp(p, want, n) == 0) return true;
        if (!c) break;
        p = c + 1;
    }
    return false;
}

}

bool qsa_flash_supported(int H, int KV, int hd) { return hd == kHD && KV > 0 && H == kG * KV; }

void qsa_flash_wmma_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, float* o, int T, int pos0, int H, int KV, int hd, int max_ctx,
                       void* stream) {
    if (!qsa_flash_supported(H, KV, hd) || T < 1 || pos0 < 0 || pos0 + T > max_ctx || !ksc || !vsc) {
        std::fprintf(stderr, "qsa_flash_wmma_q4: H=%d KV=%d hd=%d T=%d pos0=%d max_ctx=%d scales=%p/%p (needs hd 256, H = 12 x KV, pos0 + T <= max_ctx, scale planes)\n", H, KV, hd, T, pos0, max_ctx, ksc, vsc);
        std::abort();
    }
    static const int sab = (sabotage_token("qsa_mma_nomask") ? kSabNoMask : 0) | (sabotage_token("qsa_mma_scale") ? kSabNoScale : 0);
    const int n_tt = (T + kTQ - 1) / kTQ;
    const int grid = n_tt * KV * kGroups;
    qsa_mma_k<<<grid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(q, qg, static_cast<const uint8_t*>(kc), static_cast<const uint8_t*>(vc), static_cast<const __half*>(ksc),
                                                                        static_cast<const __half*>(vsc), o, T, pos0, H, max_ctx, sab);
}

}
