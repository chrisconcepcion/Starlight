#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "gdn_mma.h"

namespace starlight::flash_next::k {
namespace {

constexpr float kScale = 0.08838834764831845f;
constexpr int kEB = 32;
constexpr int kLDK = 136;
constexpr int kLDA = 72;
constexpr int kLDM = 68;

__device__ __forceinline__ uint32_t smem_u32(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t (&r)[4], uint32_t a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void stsm4t(uint32_t a, uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3) {
    asm volatile("stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1,%2,%3,%4};\n" ::"r"(a), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp_async16z(void* smem_dst, const void* gsrc, bool valid) {
    const int n = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_u32(smem_dst)), "l"(gsrc), "r"(n) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    union { __half2 h; uint32_t u; } c;
    c.h = __floats2half2_rn(lo, hi);
    return c.u;
}
__device__ __forceinline__ uint32_t pack_h2c(float lo, float hi) { return pack_h2(fminf(fmaxf(lo, -65504.f), 65504.f), fminf(fmaxf(hi, -65504.f), 65504.f)); }
__device__ __forceinline__ float2 unpack_h2(uint32_t u) {
    union { uint32_t u; __half2 h; } c;
    c.u = u;
    return __half22float2(c.h);
}
__device__ __forceinline__ float sigmoidf_(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float siluf_(float v) { return v / (1.f + expf(-v)); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ unsigned h16_bad(unsigned h) { return (h & 0x7C00u) == 0x7C00u ? 1u : 0u; }
__device__ __forceinline__ unsigned h16_mag(float f) {
    const unsigned a = __float_as_uint(f) & 0x7FFFFFFFu;
    return a < 0x7F800000u ? a : 0u;
}
__device__ __forceinline__ float h16_to_f32(unsigned h) { return __half2float(__ushort_as_half(static_cast<unsigned short>(h))); }
__device__ __forceinline__ void h16_commit(unsigned* st, int slot, unsigned bad, unsigned mx) {
    if (!st) return;
    unsigned* line = st + 32u * (1u + ((blockIdx.x + 7u * blockIdx.y + 3u * (threadIdx.x >> 5)) & 63u));
    if (__any_sync(0xffffffffu, bad != 0u)) {
        const unsigned nb = __reduce_add_sync(0xffffffffu, bad);
        if ((threadIdx.x & 31) == 0) atomicAdd(&line[0], nb);
    }
    const unsigned wm = __reduce_max_sync(0xffffffffu, mx);
    if ((threadIdx.x & 31) == 0 && wm) atomicMax(&line[slot], wm);
}
__device__ __forceinline__ void stat_max(unsigned* stats, int slot, float v) {
    if (!stats) return;
    const unsigned u = h16_mag(v);
    const unsigned wm = __reduce_max_sync(0xffffffffu, u);
    if ((threadIdx.x & 31) == 0 && wm) atomicMax(&stats[slot], wm);
}
enum : int { kStS = 0, kStVp = 1, kStO = 2, kStW = 4, kStU = 5, kStSA = 6 };

constexpr int kPrepRows = 16;
__global__ void __launch_bounds__(128) gdn_mma_prep_k(const uint16_t* __restrict__ qkv, const float* __restrict__ cw, const float* __restrict__ cs, uint16_t* __restrict__ qo, uint16_t* __restrict__ ko,
                                                       uint16_t* __restrict__ vo, int T, int n_k, int n_v, int modulo, unsigned* __restrict__ st) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int hb = blockIdx.x * 4 + w;
    const int nhb = 2 * n_k + n_v;
    if (hb >= nhb) return;
    const int C = nhb * 128;
    const int ch = hb * 128 + lane * 4;
    const int t0 = blockIdx.y * kPrepRows, t1 = min(T, t0 + kPrepRows);
    float wt[4][4];
#pragma unroll
    for (int c = 0; c < 4; ++c)
#pragma unroll
        for (int k = 0; k < 4; ++k) wt[c][k] = cw[(size_t) (ch + c) * 4 + k];
    float x[4][4];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int r = t0 - 3 + k;
        if (r >= 0) {
            const uint2 u = *reinterpret_cast<const uint2*>(qkv + (size_t) r * C + ch);
            const float2 a = unpack_h2(u.x), b = unpack_h2(u.y);
            x[0][k] = a.x, x[1][k] = a.y, x[2][k] = b.x, x[3][k] = b.y;
        } else {
#pragma unroll
            for (int c = 0; c < 4; ++c) x[c][k] = cs[(size_t) (ch + c) * 3 + (r + 3)];
        }
    }
    const bool norm = hb < 2 * n_k;
    unsigned bad = 0, mx = 0;
    uint16_t* plane;
    size_t pstride, poff;
    if (hb < n_k) {
        plane = qo, pstride = n_k, poff = hb;
    } else if (hb < 2 * n_k) {
        plane = ko, pstride = n_k, poff = hb - n_k;
    } else {
        const int h = hb - 2 * n_k, R = n_v / n_k;
        plane = vo, pstride = n_v, poff = modulo ? (h % n_k) * R + h / n_k : h;
    }
    for (int tb = t0; tb < t1; tb += 4) {
        uint2 raw[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) raw[j] = (tb + j < t1) ? *reinterpret_cast<const uint2*>(qkv + (size_t) (tb + j) * C + ch) : make_uint2(0u, 0u);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (tb + j < t1) {
                const float2 a = unpack_h2(raw[j].x), b = unpack_h2(raw[j].y);
                x[0][3] = a.x, x[1][3] = a.y, x[2][3] = b.x, x[3][3] = b.y;
                bad += h16_bad(raw[j].x & 0xFFFFu) + h16_bad(raw[j].x >> 16) + h16_bad(raw[j].y & 0xFFFFu) + h16_bad(raw[j].y >> 16);
                mx = max(mx, max(max(h16_mag(a.x), h16_mag(a.y)), max(h16_mag(b.x), h16_mag(b.y))));
                float y[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    float a_ = wt[c][0] * x[c][0];
                    a_ = fmaf(wt[c][1], x[c][1], a_);
                    a_ = fmaf(wt[c][2], x[c][2], a_);
                    a_ = fmaf(wt[c][3], x[c][3], a_);
                    y[c] = siluf_(a_);
                }
                if (norm) {
                    const float ss = warp_sum((y[0] * y[0] + y[1] * y[1]) + (y[2] * y[2] + y[3] * y[3]));
                    const float inv = 1.f / sqrtf(ss + 1e-6f);
#pragma unroll
                    for (int c = 0; c < 4; ++c) y[c] *= inv;
                }
                const uint2 o = make_uint2(pack_h2c(y[0], y[1]), pack_h2c(y[2], y[3]));
                *reinterpret_cast<uint2*>(plane + ((size_t) (tb + j) * pstride + poff) * 128 + lane * 4) = o;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    x[c][0] = x[c][1];
                    x[c][1] = x[c][2];
                    x[c][2] = x[c][3];
                }
            }
        }
    }
    h16_commit(st, 1, bad, mx);
}

__global__ void gdn_mma_conv_state_k(const uint16_t* __restrict__ qkv, float* __restrict__ cs, int T, int C) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const float o0 = cs[ch * 3 + 0], o1 = cs[ch * 3 + 1], o2 = cs[ch * 3 + 2];
    float n[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int m = T + k;
        n[k] = m < 3 ? (m == 0 ? o0 : (m == 1 ? o1 : o2)) : h16_to_f32(qkv[(size_t) (m - 3) * C + ch]);
    }
    cs[ch * 3 + 0] = n[0];
    cs[ch * 3 + 1] = n[1];
    cs[ch * 3 + 2] = n[2];
}

__global__ void __launch_bounds__(128) gdn_mma_gates_k(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ A, const float* __restrict__ dt, float* __restrict__ G,
                                                        float* __restrict__ beta, int T, int n_k, int n_v, int modulo) {
    const int h = blockIdx.y * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (h >= n_v) return;
    const int t0 = blockIdx.x * 64 + lane * 2, t1 = t0 + 1;
    const float Ah = A[h], dth = dt[h];
    float g0 = 0.f, g1 = 0.f, b0 = 0.f, b1 = 0.f;
    if (t0 < T) {
        const float x = a[(size_t) t0 * n_v + h] + dth;
        g0 = Ah * (x > 20.f ? x : log1pf(expf(x)));
        b0 = sigmoidf_(b[(size_t) t0 * n_v + h]);
    }
    if (t1 < T) {
        const float x = a[(size_t) t1 * n_v + h] + dth;
        g1 = Ah * (x > 20.f ? x : log1pf(expf(x)));
        b1 = sigmoidf_(b[(size_t) t1 * n_v + h]);
    }
    const float pair = g0 + g1;
    float incl = pair;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const float o = __shfl_up_sync(0xffffffffu, incl, d);
        if (lane >= d) incl += o;
    }
    const float excl = incl - pair;
    const int R = n_v / n_k;
    const int hr = modulo ? (h % n_k) * R + h / n_k : h;
    if (t0 < T) {
        G[(size_t) t0 * n_v + hr] = excl + g0;
        beta[(size_t) t0 * n_v + hr] = b0;
    }
    if (t1 < T) {
        G[(size_t) t1 * n_v + hr] = excl + g0 + g1;
        beta[(size_t) t1 * n_v + hr] = b1;
    }
}

__global__ void __launch_bounds__(128, 2)
gdn_mma_pre_k(const uint16_t* __restrict__ qh, const uint16_t* __restrict__ kh, const uint16_t* __restrict__ vh, const float* __restrict__ G, const float* __restrict__ beta, uint4* __restrict__ wF,
              uint2* __restrict__ uF, uint4* __restrict__ sAF, uint4* __restrict__ qF, uint4* __restrict__ kF, int T, int Hk, int Hv, unsigned* __restrict__ stats, long long* __restrict__ prof) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    __half* Ks = reinterpret_cast<__half*>(smem_raw);
    unsigned char* xs = smem_raw + 64 * kLDK * 2;
    float* Ms = reinterpret_cast<float*>(xs);
    __half* Vs = reinterpret_cast<__half*>(xs);
    __half* As = reinterpret_cast<__half*>(xs + 64 * kLDK * 2);
    float* gl = reinterpret_cast<float*>(xs + 64 * kLDK * 2 + 64 * kLDA * 2);
    float* bl = gl + 64;

    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int c = blockIdx.x, h = blockIdx.y;
    const int grp = Hv / Hk, hk = h / grp;
    const int t0 = c * 64, L = min(64, T - t0);
    const bool lead = (h % grp) == 0;
#ifdef GDN_MMA_PROF
    long long* pf = prof ? prof + ((size_t) (blockIdx.y * gridDim.x + blockIdx.x) * 4 + w) * 8 : nullptr;
#define PF(i) do { if (pf && lane == 0) pf[i] = clock64(); } while (0)
#else
    (void) prof;
#define PF(i) ((void) 0)
#endif
    PF(0);

    for (int i = tid; i < 64 * 16; i += 128) {
        const int r = i >> 4, cc = i & 15;
        cp_async16z(&Ks[r * kLDK + cc * 8], kh + ((size_t) (t0 + min(r, L - 1)) * Hk + hk) * 128 + cc * 8, r < L);
    }
    cp_async_commit();
    if (tid < 64) {
        gl[tid] = G[(size_t) (t0 + min(tid, L - 1)) * Hv + h];
        bl[tid] = tid < L ? beta[(size_t) (t0 + tid) * Hv + h] : 0.f;
    }
    uint32_t aq[8][4];
    {
        const int r0 = 16 * w + g, r1 = r0 + 8;
        const uint16_t* q0 = qh + ((size_t) (t0 + min(r0, L - 1)) * Hk + hk) * 128 + 2 * t4;
        const uint16_t* q1 = qh + ((size_t) (t0 + min(r1, L - 1)) * Hk + hk) * 128 + 2 * t4;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            aq[ks][0] = r0 < L ? *reinterpret_cast<const uint32_t*>(q0 + 16 * ks) : 0u;
            aq[ks][1] = r1 < L ? *reinterpret_cast<const uint32_t*>(q1 + 16 * ks) : 0u;
            aq[ks][2] = r0 < L ? *reinterpret_cast<const uint32_t*>(q0 + 16 * ks + 8) : 0u;
            aq[ks][3] = r1 < L ? *reinterpret_cast<const uint32_t*>(q1 + 16 * ks + 8) : 0u;
        }
    }
    cp_async_wait0();
    __syncthreads();
    PF(1);

    if (lead) {
        uint4* dq = qF + ((size_t) (c * Hk + hk) * 4 + w) * 8 * 32 + lane;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) dq[ks * 32] = make_uint4(aq[ks][0], aq[ks][1], aq[ks][2], aq[ks][3]);
        uint4* dk = kF + ((size_t) (c * Hk + hk) * 4 + w) * 8 * 32 + lane;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks)
#pragma unroll
            for (int ntp = 0; ntp < 2; ++ntp) {
                uint32_t r[4];
                ldsm4t(r, smem_u32(&Ks[(16 * ks + (lane & 7) + ((lane >> 3) & 1) * 8) * kLDK + 32 * w + 16 * ntp + (lane >> 4) * 8]));
                dk[(ks * 2 + ntp) * 32] = make_uint4(r[0], r[1], r[2], r[3]);
            }
    }

    float Ga[8][4], Pa[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) Ga[i][j] = Pa[i][j] = 0.f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
        uint32_t ak[4];
        ldsm4(ak, smem_u32(&Ks[(16 * w + (lane & 15)) * kLDK + 16 * ks + (lane >> 4) * 8]));
#pragma unroll
        for (int np = 0; np < 4; ++np) {
            if (np <= w) {
                uint32_t b[4];
                ldsm4(b, smem_u32(&Ks[(16 * np + (lane & 7) + ((lane >> 4) << 3)) * kLDK + 16 * ks + ((lane >> 3) & 1) * 8]));
                mma16816(Ga[2 * np], ak, b[0], b[1]);
                mma16816(Ga[2 * np + 1], ak, b[2], b[3]);
                mma16816(Pa[2 * np], aq[ks], b[0], b[1]);
                mma16816(Pa[2 * np + 1], aq[ks], b[2], b[3]);
            }
        }
    }
    PF(2);
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        if (nt <= 2 * w + 1) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const int i = 16 * w + g + 8 * r;
                const float gi = gl[i], bi = bl[i];
                float mv[2];
#pragma unroll
                for (int cc = 0; cc < 2; ++cc) {
                    const int j = 8 * nt + 2 * t4 + cc;
                    const float dec = __expf(fminf(gi - gl[j], 0.f));
                    Pa[nt][2 * r + cc] = j <= i ? kScale * dec * Pa[nt][2 * r + cc] : 0.f;
                    mv[cc] = j < i ? bi * dec * Ga[nt][2 * r + cc] : 0.f;
                }
                *reinterpret_cast<float2*>(&Ms[i * kLDM + 8 * nt + 2 * t4]) = make_float2(mv[0], mv[1]);
            }
        }
    }
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        if (ks <= w) {
            sAF[((size_t) (c * Hv + h) * 10 + (w * (w + 1) / 2 + ks)) * 32 + lane] =
                make_uint4(pack_h2(Pa[2 * ks][0], Pa[2 * ks][1]), pack_h2(Pa[2 * ks][2], Pa[2 * ks][3]), pack_h2(Pa[2 * ks + 1][0], Pa[2 * ks + 1][1]), pack_h2(Pa[2 * ks + 1][2], Pa[2 * ks + 1][3]));
            if (stats) {
#pragma unroll
                for (int j = 0; j < 4; ++j) stat_max(stats, kStSA, Pa[2 * ks][j]);
            }
        }
    }
    __syncthreads();
    PF(3);

    float a[64];
    if (tid < 64) {
#pragma unroll
        for (int i = 0; i < 64; ++i) {
            float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
            for (int l = 0; l + 4 <= i; l += 4) {
                const float4 m = *reinterpret_cast<const float4*>(&Ms[i * kLDM + l]);
                s0 = fmaf(m.x, a[l], s0);
                s1 = fmaf(m.y, a[l + 1], s1);
                s2 = fmaf(m.z, a[l + 2], s2);
                s3 = fmaf(m.w, a[l + 3], s3);
            }
#pragma unroll
            for (int l = (i & ~3); l < i; ++l) s0 = fmaf(Ms[i * kLDM + l], a[l], s0);
            a[i] = (i == tid ? 1.f : 0.f) - ((s0 + s1) + (s2 + s3));
        }
        const float sw = bl[tid] * __expf(gl[tid]);
#pragma unroll
        for (int l = 0; l < 64; ++l) As[l * kLDA + tid] = __float2half_rn(a[l] * sw);
    }
    __syncthreads();
    PF(4);
    for (int i = tid; i < 64 * 16; i += 128) {
        const int r = i >> 4, cc = i & 15;
        cp_async16z(&Vs[r * kLDK + cc * 8], vh + ((size_t) (t0 + min(r, L - 1)) * Hv + h) * 128 + cc * 8, r < L);
    }
    cp_async_commit();

#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
        float acc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (ks <= w) {
                uint32_t aa[4];
                ldsm4(aa, smem_u32(&As[(16 * w + (lane & 15)) * kLDA + 16 * ks + (lane >> 4) * 8]));
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b[4];
                    ldsm4t(b, smem_u32(&Ks[(16 * ks + (lane & 7) + ((lane >> 3) & 1) * 8) * kLDK + 64 * dh + 16 * np + (lane >> 4) * 8]));
                    mma16816(acc[2 * np], aa, b[0], b[1]);
                    mma16816(acc[2 * np + 1], aa, b[2], b[3]);
                }
            }
        }
#pragma unroll
        for (int kd = 0; kd < 4; ++kd) {
            wF[(((size_t) (c * Hv + h) * 4 + w) * 8 + 4 * dh + kd) * 32 + lane] =
                make_uint4(pack_h2c(acc[2 * kd][0], acc[2 * kd][1]), pack_h2c(acc[2 * kd][2], acc[2 * kd][3]), pack_h2c(acc[2 * kd + 1][0], acc[2 * kd + 1][1]), pack_h2c(acc[2 * kd + 1][2], acc[2 * kd + 1][3]));
            if (stats) {
#pragma unroll
                for (int j = 0; j < 4; ++j) stat_max(stats, kStW, acc[2 * kd][j]);
            }
        }
    }
    PF(5);
    __syncthreads();
    if (tid < 64) {
        const float sb = bl[tid];
#pragma unroll
        for (int l = 0; l < 64; ++l) As[l * kLDA + tid] = __float2half_rn(a[l] * sb);
    }
    cp_async_wait0();
    __syncthreads();
    PF(6);

#pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
        float acc[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[i][j] = 0.f;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (ks <= w) {
                uint32_t aa[4];
                ldsm4(aa, smem_u32(&As[(16 * w + (lane & 15)) * kLDA + 16 * ks + (lane >> 4) * 8]));
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b[4];
                    ldsm4t(b, smem_u32(&Vs[(16 * ks + (lane & 7) + ((lane >> 3) & 1) * 8) * kLDK + 64 * dh + 16 * np + (lane >> 4) * 8]));
                    mma16816(acc[2 * np], aa, b[0], b[1]);
                    mma16816(acc[2 * np + 1], aa, b[2], b[3]);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            uF[(((size_t) (c * Hv + h) * 4 + w) * 16 + 8 * dh + nt) * 32 + lane] = make_uint2(pack_h2c(acc[nt][0], acc[nt][1]), pack_h2c(acc[nt][2], acc[nt][3]));
            if (stats) {
#pragma unroll
                for (int j = 0; j < 4; ++j) stat_max(stats, kStU, acc[nt][j]);
            }
        }
    }
    PF(7);
#undef PF
}

__device__ __forceinline__ void store_s16(__half* S16, const float (&sc)[2][4][4], int w, int g, int t4) {
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int e = 16 * mt + g, d = 32 * w + 8 * nt + 2 * t4;
            *reinterpret_cast<uint32_t*>(&S16[e * kLDK + d]) = pack_h2c(sc[mt][nt][0], sc[mt][nt][1]);
            *reinterpret_cast<uint32_t*>(&S16[(e + 8) * kLDK + d]) = pack_h2c(sc[mt][nt][2], sc[mt][nt][3]);
        }
}

__global__ void __launch_bounds__(128, 3)
gdn_mma_scan_k(const uint4* __restrict__ wF, const uint2* __restrict__ uF, const uint4* __restrict__ sAF, const uint4* __restrict__ qF, const uint4* __restrict__ kF, const float* __restrict__ G,
               float* __restrict__ S, uint16_t* __restrict__ O, int T, int Hk, int Hv, int modulo, unsigned* __restrict__ stats, int fault) {
    __shared__ __align__(16) __half S16[kEB * kLDK];
    __shared__ __align__(16) __half VT[kEB * kLDA];
    __shared__ __align__(16) __half VG[kEB * kLDA];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
    const int eb = blockIdx.x, hr = blockIdx.y;
    const int grp = Hv / Hk, hk = hr / grp;
    const int h = modulo ? (hr % grp) * Hk + hr / grp : hr;
    float* Sg = S + (size_t) h * 16384;

    float sc[2][4][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int e0 = eb * kEB + 16 * mt + g, d0 = 32 * w + 8 * nt + 2 * t4;
            sc[mt][nt][0] = Sg[(size_t) d0 * 128 + e0];
            sc[mt][nt][1] = Sg[(size_t) (d0 + 1) * 128 + e0];
            sc[mt][nt][2] = Sg[(size_t) d0 * 128 + e0 + 8];
            sc[mt][nt][3] = Sg[(size_t) (d0 + 1) * 128 + e0 + 8];
        }
    store_s16(S16, sc, w, g, t4);
    __syncthreads();

    const int nch = (T + 63) / 64;
    for (int c = 0; c < nch; ++c) {
        const int t0 = c * 64, L = min(64, T - t0);
        const int row0 = 16 * w + g, row1 = row0 + 8;
        const float gA = G[(size_t) (t0 + min(row0, L - 1)) * Hv + hr], gB = G[(size_t) (t0 + min(row1, L - 1)) * Hv + hr], gl = G[(size_t) (t0 + L - 1) * Hv + hr];
        const float sge0 = kScale * __expf(gA), sge1 = kScale * __expf(gB);
        const float gs0 = fault == 2 ? 1.f : __expf(gl - gA), gs1 = fault == 2 ? 1.f : __expf(gl - gB);
        const float el = fault == 1 ? 1.f : __expf(gl);

        float z[4][4], qs[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) z[i][j] = qs[i][j] = 0.f;
        const uint4* pw = wF + (((size_t) (c * Hv + hr) * 4 + w) * 8) * 32 + lane;
        const uint4* pq = qF + (((size_t) (c * Hk + hk) * 4 + w) * 8) * 32 + lane;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const uint4 vw = pw[ks * 32], vq = pq[ks * 32];
            const uint32_t aw[4] = {vw.x, vw.y, vw.z, vw.w}, aq[4] = {vq.x, vq.y, vq.z, vq.w};
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t b[4];
                ldsm4(b, smem_u32(&S16[(16 * np + (lane & 7) + ((lane >> 4) << 3)) * kLDK + 16 * ks + ((lane >> 3) & 1) * 8]));
                mma16816(z[2 * np], aw, b[0], b[1]);
                mma16816(z[2 * np + 1], aw, b[2], b[3]);
                mma16816(qs[2 * np], aq, b[0], b[1]);
                mma16816(qs[2 * np + 1], aq, b[2], b[3]);
            }
        }
        const uint2* pu = uF + (((size_t) (c * Hv + hr) * 4 + w) * 16 + eb * 4) * 32 + lane;
        float vp[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint2 uu = pu[nt * 32];
            const float2 u0 = unpack_h2(uu.x), u1 = unpack_h2(uu.y);
            vp[nt][0] = u0.x - z[nt][0];
            vp[nt][1] = u0.y - z[nt][1];
            vp[nt][2] = u1.x - z[nt][2];
            vp[nt][3] = u1.y - z[nt][3];
            if (stats) {
#pragma unroll
                for (int j = 0; j < 4; ++j) stat_max(stats, kStVp, vp[nt][j]);
            }
        }
#pragma unroll
        for (int np = 0; np < 2; ++np) {
            const uint32_t addr = smem_u32(&VT[(16 * np + (lane & 7) + ((lane >> 4) << 3)) * kLDA + 16 * w + ((lane >> 3) & 1) * 8]);
            const uint32_t addg = smem_u32(&VG[(16 * np + (lane & 7) + ((lane >> 4) << 3)) * kLDA + 16 * w + ((lane >> 3) & 1) * 8]);
            stsm4t(addr, pack_h2c(vp[2 * np][0], vp[2 * np][1]), pack_h2c(vp[2 * np][2], vp[2 * np][3]), pack_h2c(vp[2 * np + 1][0], vp[2 * np + 1][1]), pack_h2c(vp[2 * np + 1][2], vp[2 * np + 1][3]));
            stsm4t(addg, pack_h2c(gs0 * vp[2 * np][0], gs0 * vp[2 * np][1]), pack_h2c(gs1 * vp[2 * np][2], gs1 * vp[2 * np][3]), pack_h2c(gs0 * vp[2 * np + 1][0], gs0 * vp[2 * np + 1][1]),
                   pack_h2c(gs1 * vp[2 * np + 1][2], gs1 * vp[2 * np + 1][3]));
        }
        float o[4][4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            o[nt][0] = sge0 * qs[nt][0];
            o[nt][1] = sge0 * qs[nt][1];
            o[nt][2] = sge1 * qs[nt][2];
            o[nt][3] = sge1 * qs[nt][3];
        }
        __syncthreads();

        const uint4* ps = sAF + ((size_t) (c * Hv + hr) * 10 + w * (w + 1) / 2) * 32 + lane;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (ks <= w) {
                const uint4 vs = ps[ks * 32];
                const uint32_t as[4] = {vs.x, vs.y, vs.z, vs.w};
#pragma unroll
                for (int np = 0; np < 2; ++np) {
                    uint32_t b[4];
                    ldsm4(b, smem_u32(&VT[(16 * np + (lane & 7) + ((lane >> 4) << 3)) * kLDA + 16 * ks + ((lane >> 3) & 1) * 8]));
                    mma16816(o[2 * np], as, b[0], b[1]);
                    mma16816(o[2 * np + 1], as, b[2], b[3]);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int e = eb * kEB + 8 * nt + 2 * t4;
            if (row0 < L) *reinterpret_cast<uint32_t*>(&O[((size_t) (t0 + row0) * Hv + hr) * 128 + e]) = pack_h2c(o[nt][0], o[nt][1]);
            if (row1 < L) *reinterpret_cast<uint32_t*>(&O[((size_t) (t0 + row1) * Hv + hr) * 128 + e]) = pack_h2c(o[nt][2], o[nt][3]);
            if (stats) {
#pragma unroll
                for (int j = 0; j < 4; ++j) stat_max(stats, kStO, o[nt][j]);
            }
        }

#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                for (int j = 0; j < 4; ++j) sc[mt][nt][j] *= el;
        const uint4* pk = kF + (((size_t) (c * Hk + hk) * 4 + w) * 4) * 2 * 32 + lane;
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            uint32_t a[2][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) ldsm4(a[mt], smem_u32(&VG[(16 * mt + (lane & 15)) * kLDA + 16 * ks + (lane >> 4) * 8]));
#pragma unroll
            for (int ntp = 0; ntp < 2; ++ntp) {
                const uint4 kb = pk[(ks * 2 + ntp) * 32];
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    mma16816(sc[mt][2 * ntp], a[mt], kb.x, kb.y);
                    mma16816(sc[mt][2 * ntp + 1], a[mt], kb.z, kb.w);
                }
            }
        }
        if (stats) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt)
#pragma unroll
                    for (int j = 0; j < 4; ++j) stat_max(stats, kStS, sc[mt][nt][j]);
        }
        store_s16(S16, sc, w, g, t4);
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int e0 = eb * kEB + 16 * mt + g, d0 = 32 * w + 8 * nt + 2 * t4;
            Sg[(size_t) d0 * 128 + e0] = sc[mt][nt][0];
            Sg[(size_t) (d0 + 1) * 128 + e0] = sc[mt][nt][1];
            Sg[(size_t) d0 * 128 + e0 + 8] = sc[mt][nt][2];
            Sg[(size_t) (d0 + 1) * 128 + e0 + 8] = sc[mt][nt][3];
        }
}

__global__ void __launch_bounds__(128) gdn_mma_out_norm_x16_k(const uint16_t* __restrict__ o, const uint16_t* __restrict__ z, const float* __restrict__ nw, uint16_t* __restrict__ x16, int n_k, int n_v,
                                                               float eps, int modulo, int total, unsigned* __restrict__ st) {
    const int idx = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (idx >= total) return;
    const int t = idx / n_v, h = idx - t * n_v;
    const int R = n_v / n_k;
    const int hr = modulo ? (h % n_k) * R + h / n_k : h;
    const uint2 ov = *reinterpret_cast<const uint2*>(o + ((size_t) t * n_v + hr) * 128 + lane * 4);
    const size_t i = ((size_t) t * n_v + h) * 128 + lane * 4;
    const uint2 zv = *reinterpret_cast<const uint2*>(z + i);
    const float2 o01 = unpack_h2(ov.x), o23 = unpack_h2(ov.y), z01 = unpack_h2(zv.x), z23 = unpack_h2(zv.y);
    const float v[4] = {o01.x, o01.y, o23.x, o23.y}, zf[4] = {z01.x, z01.y, z23.x, z23.y}, nwc[4] = {nw[lane * 4], nw[lane * 4 + 1], nw[lane * 4 + 2], nw[lane * 4 + 3]};
    const unsigned zh[4] = {zv.x & 0xFFFFu, zv.x >> 16, zv.y & 0xFFFFu, zv.y >> 16};
    const float ss = warp_sum((v[0] * v[0] + v[1] * v[1]) + (v[2] * v[2] + v[3] * v[3]));
    const float inv = 1.f / sqrtf(ss / 128.f + eps);
    unsigned hu[4], badz = 0, magz = 0, badx = 0, magx = 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float y = v[c] * inv * nwc[c] * sigmoidf_(zf[c]);
        uint32_t u = __float_as_uint(y);
        u += 0x7FFFu + ((u >> 16) & 1u);
        const float xb = __uint_as_float(u & 0xFFFF0000u);
        const __half hh = __float2half_rn(xb);
        hu[c] = *reinterpret_cast<const unsigned short*>(&hh);
        badz += h16_bad(zh[c]);
        magz = max(magz, h16_mag(zf[c]));
        badx += h16_bad(hu[c]);
        magx = max(magx, h16_mag(xb));
    }
    *reinterpret_cast<uint2*>(x16 + i) = make_uint2(hu[0] | (hu[1] << 16), hu[2] | (hu[3] << 16));
    h16_commit(st, 1, badz, magz);
    h16_commit(st, 2, badx, magx);
}

inline std::size_t align256(std::size_t n) { return (n + 255) & ~std::size_t(255); }

}

std::size_t gdn_mma_bytes_qkv_conv(int T, int Hk, int Hv) {
    const std::size_t nch = (std::size_t(T) + 63) / 64;
    return align256(std::size_t(T) * Hk * 256) * 2 + align256(std::size_t(T) * Hv * 256) + align256(nch * Hv * 5120) + align256(nch * Hk * 16384) * 2;
}
std::size_t gdn_mma_bytes_gout(int T, int Hv) {
    const std::size_t nch = (std::size_t(T) + 63) / 64;
    return align256(nch * Hv * 16384) * 2;
}
std::size_t gdn_mma_bytes_gy(int T, int Hv) { return align256(std::size_t(T) * Hv * 256); }

bool gdn_mma_carve(GdnMmaWs& ws, void* qkv_conv, std::size_t qkv_conv_bytes, void* gout, std::size_t gout_bytes, void* gy, std::size_t gy_bytes, int T, int Hk, int Hv) {
    if (T < 1 || !qkv_conv || !gout || !gy) return false;
    if (qkv_conv_bytes < gdn_mma_bytes_qkv_conv(T, Hk, Hv) || gout_bytes < gdn_mma_bytes_gout(T, Hv) || gy_bytes < gdn_mma_bytes_gy(T, Hv)) return false;
    const std::size_t nch = (std::size_t(T) + 63) / 64;
    auto* p = static_cast<unsigned char*>(qkv_conv);
    ws.qh = reinterpret_cast<uint16_t*>(p);
    p += align256(std::size_t(T) * Hk * 256);
    ws.kh = reinterpret_cast<uint16_t*>(p);
    p += align256(std::size_t(T) * Hk * 256);
    ws.vh = reinterpret_cast<uint16_t*>(p);
    p += align256(std::size_t(T) * Hv * 256);
    ws.sAF = p;
    p += align256(nch * Hv * 5120);
    ws.qF = p;
    p += align256(nch * Hk * 16384);
    ws.kF = p;
    auto* q = static_cast<unsigned char*>(gout);
    ws.wF = q;
    ws.uF = q + align256(nch * Hv * 16384);
    ws.o = static_cast<uint16_t*>(gy);
    return true;
}

bool gdn_mma_supported(int Hk, int Hv, int dk, int dv) { return dk == 128 && dv == 128 && Hk >= 1 && Hv >= Hk && Hv % Hk == 0; }

void gdn_mma_prep(const uint16_t* qkv16, const float* conv_w, float* conv_state, uint16_t* qh, uint16_t* kh, uint16_t* vh, int T, int Hk, int Hv, bool modulo, unsigned* st, cudaStream_t s) {
    const int blocks = 2 * Hk + Hv;
    gdn_mma_prep_k<<<dim3((blocks + 3) / 4, (T + kPrepRows - 1) / kPrepRows), 128, 0, s>>>(qkv16, conv_w, conv_state, qh, kh, vh, T, Hk, Hv, modulo ? 1 : 0, st);
    gdn_mma_conv_state_k<<<(blocks * 128 + 127) / 128, 128, 0, s>>>(qkv16, conv_state, T, blocks * 128);
}

void gdn_mma_gates(const float* ga, const float* gb, const float* A, const float* dt_bias, float* G, float* beta, int T, int Hk, int Hv, bool modulo, cudaStream_t s) {
    gdn_mma_gates_k<<<dim3((T + 63) / 64, (Hv + 3) / 4), 128, 0, s>>>(ga, gb, A, dt_bias, G, beta, T, Hk, Hv, modulo ? 1 : 0);
}

void gdn_mma_pre(const GdnMmaWs& ws, const float* G, const float* beta, int T, int Hk, int Hv, unsigned* stats, cudaStream_t s, long long* prof) {
    const std::size_t smem = std::size_t(64) * kLDK * 2 * 2 + std::size_t(64) * kLDA * 2 + 512;
    gdn_mma_pre_k<<<dim3((T + 63) / 64, Hv), 128, smem, s>>>(ws.qh, ws.kh, ws.vh, G, beta, static_cast<uint4*>(ws.wF), static_cast<uint2*>(ws.uF), static_cast<uint4*>(ws.sAF), static_cast<uint4*>(ws.qF),
                                                            static_cast<uint4*>(ws.kF), T, Hk, Hv, stats, prof);
}

void gdn_mma_scan(const GdnMmaWs& ws, const float* G, float* S, int T, int Hk, int Hv, bool modulo, unsigned* stats, cudaStream_t s, int fault) {
    gdn_mma_scan_k<<<dim3(128 / kEB, Hv), 128, 0, s>>>(static_cast<const uint4*>(ws.wF), static_cast<const uint2*>(ws.uF), static_cast<const uint4*>(ws.sAF), static_cast<const uint4*>(ws.qF),
                                                      static_cast<const uint4*>(ws.kF), G, S, ws.o, T, Hk, Hv, modulo ? 1 : 0, stats, fault);
}

void gdn_mma_out_norm_x16(const uint16_t* o, const uint16_t* z16, const float* norm_w, uint16_t* x16, int T, int Hk, int Hv, float eps, bool modulo, unsigned* st, cudaStream_t s) {
    gdn_mma_out_norm_x16_k<<<(T * Hv + 3) / 4, 128, 0, s>>>(o, z16, norm_w, x16, Hk, Hv, eps, modulo ? 1 : 0, T * Hv, st);
}

}
