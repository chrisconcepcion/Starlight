#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace starlight::flash_next {
namespace {

using h8 = _Float16 __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));
using f4 = float __attribute__((ext_vector_type(4)));
using h4 = _Float16 __attribute__((ext_vector_type(4)));

constexpr int kHD = 256;
constexpr int kG = 12;
constexpr int kTQ = 16;
constexpr int kKT = 32;
constexpr int kThreads = kG * 32;
constexpr int kLDK = kHD + 8;
constexpr int kLDV = kKT + 8;
constexpr float kLog2e = 1.4426950408889634f;
constexpr float kNeg = -1.0e30f;

__device__ __forceinline__ f8 mma(h8 a, h8 b, f8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c); }

__device__ __forceinline__ h8 to_h8(const f4 a, const f4 b, float s) {
    h8 r;
    r[0] = (_Float16)(a[0] * s); r[1] = (_Float16)(a[1] * s); r[2] = (_Float16)(a[2] * s); r[3] = (_Float16)(a[3] * s);
    r[4] = (_Float16)(b[0] * s); r[5] = (_Float16)(b[1] * s); r[6] = (_Float16)(b[2] * s); r[7] = (_Float16)(b[3] * s);
    return r;
}

__device__ __forceinline__ float shfl_x16(float v) { return __shfl_xor_sync(0xffffffffu, v, 16); }

template <int KVD>
__global__ void __launch_bounds__(kThreads)
qsa_flash_k(const float* __restrict__ q, const float* __restrict__ qg, const void* __restrict__ kc, const void* __restrict__ vc, const void* __restrict__ ksc, const void* __restrict__ vsc,
            float* __restrict__ o, int T, int pos0, int H, int max_ctx) {
    __shared__ __attribute__((aligned(16))) _Float16 sK[kKT * kLDK];
    __shared__ __attribute__((aligned(16))) _Float16 sV[kHD * kLDV];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, col = lane & 15, hh = lane >> 4;
    const int g = blockIdx.y;
    const int t0 = blockIdx.x * kTQ;
    const int h = g * kG + w;
    const int tq = t0 + col;
    const int tqc = tq < T ? tq : T - 1;
    const int n_hi = pos0 + (t0 + kTQ < T ? t0 + kTQ : T);
    const int ntok = pos0 + tqc + 1;

    h8 qreg[16];
    {
        const float* qrow = q + (static_cast<size_t>(tqc) * H + h) * kHD;
        const float sc = 0.0625f * kLog2e;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const f4 a = *reinterpret_cast<const f4*>(qrow + 16 * ks + 8 * hh);
            const f4 b = *reinterpret_cast<const f4*>(qrow + 16 * ks + 8 * hh + 4);
            qreg[ks] = to_h8(a, b, sc);
        }
    }
    f8 oacc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) oacc[dt] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    float m_run = kNeg, l_run = 0.f;

    const size_t row0 = static_cast<size_t>(g) * max_ctx;
    const float* kbase = KVD == 0 ? static_cast<const float*>(kc) + row0 * kHD : nullptr;
    const float* vbase = KVD == 0 ? static_cast<const float*>(vc) + row0 * kHD : nullptr;
    const unsigned char* kq = KVD == 3 ? static_cast<const unsigned char*>(kc) + row0 * 128 : nullptr;
    const unsigned char* vq = KVD == 3 ? static_cast<const unsigned char*>(vc) + row0 * 128 : nullptr;
    const __half* ks = KVD == 3 ? static_cast<const __half*>(ksc) + row0 * 8 : nullptr;
    const __half* vs = KVD == 3 ? static_cast<const __half*>(vsc) + row0 * 8 : nullptr;
    const int ntiles = (n_hi + kKT - 1) / kKT;
    for (int kt = 0; kt < ntiles; ++kt) {
        const int k0 = kt * kKT;
        __syncthreads();
        for (int i = tid; i < kKT * 64; i += kThreads) {
            const int key = i >> 6, dq = i & 63, j = k0 + key;
            f4 v = f4{0, 0, 0, 0};
            if (KVD == 0) {
                if (j < n_hi) v = *reinterpret_cast<const f4*>(kbase + static_cast<size_t>(j) * kHD + 4 * dq);
            } else if (j < n_hi) {
                const unsigned b = *reinterpret_cast<const unsigned short*>(kq + static_cast<size_t>(j) * 128 + 2 * dq);
                const float sc = __half2float(ks[static_cast<size_t>(j) * 8 + (dq >> 3)]);
                v[0] = static_cast<float>(static_cast<int>(b & 15u) - 8) * sc;
                v[1] = static_cast<float>(static_cast<int>((b >> 4) & 15u) - 8) * sc;
                v[2] = static_cast<float>(static_cast<int>((b >> 8) & 15u) - 8) * sc;
                v[3] = static_cast<float>(static_cast<int>((b >> 12) & 15u) - 8) * sc;
            }
            const h4 hv = {(_Float16)v[0], (_Float16)v[1], (_Float16)v[2], (_Float16)v[3]};
            *reinterpret_cast<h4*>(&sK[key * kLDK + 4 * dq]) = hv;
        }
        if (w < 8) {
            const int j = k0 + lane;
            const bool ok = j < n_hi;
            if (KVD == 0) {
                const f4* src = reinterpret_cast<const f4*>(vbase + static_cast<size_t>(ok ? j : 0) * kHD + 32 * w);
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const f4 v = ok ? src[c] : f4{0, 0, 0, 0};
                    sV[(32 * w + 4 * c + 0) * kLDV + lane] = (_Float16)v[0];
                    sV[(32 * w + 4 * c + 1) * kLDV + lane] = (_Float16)v[1];
                    sV[(32 * w + 4 * c + 2) * kLDV + lane] = (_Float16)v[2];
                    sV[(32 * w + 4 * c + 3) * kLDV + lane] = (_Float16)v[3];
                }
            } else {
                const size_t jr = static_cast<size_t>(ok ? j : 0);
                const uint4 raw = *reinterpret_cast<const uint4*>(vq + jr * 128 + 16 * w);
                const float sc = ok ? __half2float(vs[jr * 8 + w]) : 0.f;
                const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi)
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni)
                        sV[(32 * w + 8 * wi + ni) * kLDV + lane] = (_Float16)(static_cast<float>(static_cast<int>((words[wi] >> (4 * ni)) & 15u) - 8) * sc);
            }
        }
        __syncthreads();

        f8 s0 = f8{0, 0, 0, 0, 0, 0, 0, 0}, s1 = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const h8 a0 = *reinterpret_cast<const h8*>(&sK[col * kLDK + 16 * ks + 8 * hh]);
            const h8 a1 = *reinterpret_cast<const h8*>(&sK[(16 + col) * kLDK + 16 * ks + 8 * hh]);
            s0 = mma(a0, qreg[ks], s0);
            s1 = mma(a1, qreg[ks], s1);
        }
        const int kb0 = k0 + 8 * hh, kb1 = k0 + 16 + 8 * hh;
        float mx = kNeg;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (kb0 + i >= ntok) s0[i] = kNeg;
            if (kb1 + i >= ntok) s1[i] = kNeg;
            mx = fmaxf(mx, fmaxf(s0[i], s1[i]));
        }
        mx = fmaxf(mx, shfl_x16(mx));
        const float m_new = fmaxf(m_run, mx);
        const float alpha = exp2f(m_run - m_new);
        float lsum = 0.f;
        h8 pb0, pb1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p0 = exp2f(s0[i] - m_new), p1 = exp2f(s1[i] - m_new);
            lsum += p0 + p1;
            pb0[i] = (_Float16)p0;
            pb1[i] = (_Float16)p1;
        }
        l_run = l_run * alpha + lsum;
        m_run = m_new;
        if (__any(alpha != 1.f)) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) oacc[dt] *= alpha;
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const h8 a0 = *reinterpret_cast<const h8*>(&sV[(16 * dt + col) * kLDV + 8 * hh]);
            const h8 a1 = *reinterpret_cast<const h8*>(&sV[(16 * dt + col) * kLDV + 16 + 8 * hh]);
            oacc[dt] = mma(a0, pb0, oacc[dt]);
            oacc[dt] = mma(a1, pb1, oacc[dt]);
        }
    }

    l_run += shfl_x16(l_run);
    const float inv = 1.f / l_run;
    if (tq < T) {
        const float* gp = qg + (static_cast<size_t>(tq) * H + h) * 2 * kHD + kHD + 8 * hh;
        float* op = o + (static_cast<size_t>(tq) * H + h) * kHD + 8 * hh;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const f4 ga = *reinterpret_cast<const f4*>(gp + 16 * dt);
            const f4 gb = *reinterpret_cast<const f4*>(gp + 16 * dt + 4);
            f4 ra, rb;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ra[i] = oacc[dt][i] * inv * (1.f / (1.f + expf(-ga[i])));
                rb[i] = oacc[dt][4 + i] * inv * (1.f / (1.f + expf(-gb[i])));
            }
            *reinterpret_cast<f4*>(op + 16 * dt) = ra;
            *reinterpret_cast<f4*>(op + 16 * dt + 4) = rb;
        }
    }
}


constexpr int kUnionCapTile = 16 * 513;

__global__ void __launch_bounds__(kThreads)
qsa_flash_sel_k(const float* __restrict__ q, const float* __restrict__ qg, const void* __restrict__ kc, const void* __restrict__ vc, const void* __restrict__ ksc, const void* __restrict__ vsc,
                const int* __restrict__ ublk, const int* __restrict__ nU, const unsigned* __restrict__ rmask, int mw, int pos_first, float* __restrict__ o, int T, int H, int max_ctx) {
    __shared__ __attribute__((aligned(16))) _Float16 sK[kKT * kLDK];
    __shared__ __attribute__((aligned(16))) _Float16 sV[kHD * kLDV];
    __shared__ int sBlk[64];
    __shared__ unsigned sMsk[64];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, col = lane & 15, hh = lane >> 4;
    const int g = blockIdx.y;
    const int tile = blockIdx.x, t0 = tile * kTQ;
    const int h = g * kG + w;
    const int tq = t0 + col;
    const int tqc = tq < T ? tq : T - 1;
    const int colc = tqc - t0;
    const int pos_col = pos_first + tqc;
    const int U = nU[tile];
    const unsigned* rm = rmask + static_cast<size_t>(tile) * mw;
    const int* ub = ublk + static_cast<size_t>(tile) * kUnionCapTile;

    h8 qreg[16];
    {
        const float* qrow = q + (static_cast<size_t>(tqc) * H + h) * kHD;
        const float sc = 0.0625f * kLog2e;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const f4 a = *reinterpret_cast<const f4*>(qrow + 16 * ks + 8 * hh);
            const f4 b = *reinterpret_cast<const f4*>(qrow + 16 * ks + 8 * hh + 4);
            qreg[ks] = to_h8(a, b, sc);
        }
    }
    f8 oacc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) oacc[dt] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    float m_run = kNeg, l_run = 0.f;

    const size_t row0 = static_cast<size_t>(g) * max_ctx;
    const unsigned char* kq = static_cast<const unsigned char*>(kc) + row0 * 128;
    const unsigned char* vq = static_cast<const unsigned char*>(vc) + row0 * 128;
    const __half* ks = static_cast<const __half*>(ksc) + row0 * 8;
    const __half* vs = static_cast<const __half*>(vsc) + row0 * 8;
    const int nsteps = (U + 7) / 8;
    for (int kt = 0; kt < nsteps; ++kt) {
        __syncthreads();
        if ((kt & 7) == 0) {
            if (tid < 64) {
                const int u = kt * 8 + tid;
                int blk = 0;
                unsigned m = 0;
                if (u < U) {
                    blk = ub[u];
                    m = (rm[blk >> 1] >> (16 * (blk & 1))) & 0xFFFFu;
                }
                sBlk[tid] = blk;
                sMsk[tid] = m;
            }
            __syncthreads();
        }
        const int wb = (kt & 7) * 8;
        for (int i = tid; i < kKT * 64; i += kThreads) {
            const int key = i >> 6, dq = i & 63, e = wb + (key >> 2);
            f4 v = f4{0, 0, 0, 0};
            if (sMsk[e] != 0u) {
                const size_t j = static_cast<size_t>(sBlk[e]) * 4 + (key & 3);
                const unsigned b = *reinterpret_cast<const unsigned short*>(kq + j * 128 + 2 * dq);
                const float sc = __half2float(ks[j * 8 + (dq >> 3)]);
                v[0] = static_cast<float>(static_cast<int>(b & 15u) - 8) * sc;
                v[1] = static_cast<float>(static_cast<int>((b >> 4) & 15u) - 8) * sc;
                v[2] = static_cast<float>(static_cast<int>((b >> 8) & 15u) - 8) * sc;
                v[3] = static_cast<float>(static_cast<int>((b >> 12) & 15u) - 8) * sc;
            }
            const h4 hv = {(_Float16)v[0], (_Float16)v[1], (_Float16)v[2], (_Float16)v[3]};
            *reinterpret_cast<h4*>(&sK[key * kLDK + 4 * dq]) = hv;
        }
        if (w < 8) {
            const int e = wb + (lane >> 2);
            const bool ok = sMsk[e] != 0u;
            const size_t jr = ok ? static_cast<size_t>(sBlk[e]) * 4 + (lane & 3) : 0;
            const uint4 raw = *reinterpret_cast<const uint4*>(vq + jr * 128 + 16 * w);
            const float sc = ok ? __half2float(vs[jr * 8 + w]) : 0.f;
            const unsigned words[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int wi = 0; wi < 4; ++wi)
#pragma unroll
                for (int ni = 0; ni < 8; ++ni)
                    sV[(32 * w + 8 * wi + ni) * kLDV + lane] = (_Float16)(static_cast<float>(static_cast<int>((words[wi] >> (4 * ni)) & 15u) - 8) * sc);
        }
        __syncthreads();

        f8 s0 = f8{0, 0, 0, 0, 0, 0, 0, 0}, s1 = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const h8 a0 = *reinterpret_cast<const h8*>(&sK[col * kLDK + 16 * kk + 8 * hh]);
            const h8 a1 = *reinterpret_cast<const h8*>(&sK[(16 + col) * kLDK + 16 * kk + 8 * hh]);
            s0 = mma(a0, qreg[kk], s0);
            s1 = mma(a1, qreg[kk], s1);
        }
        float mx = kNeg;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int ka = 8 * hh + i, kb = 16 + 8 * hh + i;
            const int ea = wb + (ka >> 2), eb = wb + (kb >> 2);
            const bool va = ((sMsk[ea] >> colc) & 1u) != 0u && sBlk[ea] * 4 + (ka & 3) <= pos_col;
            const bool vb = ((sMsk[eb] >> colc) & 1u) != 0u && sBlk[eb] * 4 + (kb & 3) <= pos_col;
            if (!va) s0[i] = kNeg;
            if (!vb) s1[i] = kNeg;
            mx = fmaxf(mx, fmaxf(s0[i], s1[i]));
        }
        mx = fmaxf(mx, shfl_x16(mx));
        const float m_new = fmaxf(m_run, mx);
        const float alpha = exp2f(m_run - m_new);
        float lsum = 0.f;
        h8 pb0, pb1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p0 = s0[i] > -1.0e29f ? exp2f(s0[i] - m_new) : 0.f, p1 = s1[i] > -1.0e29f ? exp2f(s1[i] - m_new) : 0.f;
            lsum += p0 + p1;
            pb0[i] = (_Float16)p0;
            pb1[i] = (_Float16)p1;
        }
        l_run = l_run * alpha + lsum;
        m_run = m_new;
        if (__any(alpha != 1.f)) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) oacc[dt] *= alpha;
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const h8 a0 = *reinterpret_cast<const h8*>(&sV[(16 * dt + col) * kLDV + 8 * hh]);
            const h8 a1 = *reinterpret_cast<const h8*>(&sV[(16 * dt + col) * kLDV + 16 + 8 * hh]);
            oacc[dt] = mma(a0, pb0, oacc[dt]);
            oacc[dt] = mma(a1, pb1, oacc[dt]);
        }
    }

    l_run += shfl_x16(l_run);
    const float inv = 1.f / l_run;
    if (tq < T) {
        const float* gp = qg + (static_cast<size_t>(tq) * H + h) * 2 * kHD + kHD + 8 * hh;
        float* op = o + (static_cast<size_t>(tq) * H + h) * kHD + 8 * hh;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const f4 ga = *reinterpret_cast<const f4*>(gp + 16 * dt);
            const f4 gb = *reinterpret_cast<const f4*>(gp + 16 * dt + 4);
            f4 ra, rb;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ra[i] = oacc[dt][i] * inv * (1.f / (1.f + expf(-ga[i])));
                rb[i] = oacc[dt][4 + i] * inv * (1.f / (1.f + expf(-gb[i])));
            }
            *reinterpret_cast<f4*>(op + 16 * dt) = ra;
            *reinterpret_cast<f4*>(op + 16 * dt + 4) = rb;
        }
    }
}

__global__ void __launch_bounds__(kThreads) __attribute__((amdgpu_waves_per_eu(6)))
qsa_flash_sel2_k(const float* __restrict__ q, const float* __restrict__ qg, const void* __restrict__ kc, const void* __restrict__ vc, const void* __restrict__ ksc, const void* __restrict__ vsc,
                 const int* __restrict__ ublk, const int* __restrict__ nU, const unsigned* __restrict__ rmask, int mw, int pos_first, float* __restrict__ o, int T, int H, int max_ctx, int lpt) {
    __shared__ __attribute__((aligned(16))) _Float16 sK[kKT * kLDK];
    __shared__ __attribute__((aligned(16))) _Float16 sV[kHD * kLDV];
    __shared__ __attribute__((aligned(16))) uint2 sEnt[8];
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, col = lane & 15, hh = lane >> 4;
    const int g = blockIdx.y;
    const int tile = lpt ? nU[gridDim.x + blockIdx.x] : blockIdx.x, t0 = tile * kTQ;
    const int h = g * kG + w;
    const int tq = t0 + col;
    const int tqc = tq < T ? tq : T - 1;
    const int colc = tqc - t0;
    const int pos_col = pos_first + tqc;
    const int U = nU[tile];
    const unsigned* rm = rmask + static_cast<size_t>(tile) * mw;
    const int* ub = ublk + static_cast<size_t>(tile) * kUnionCapTile;

    h8 qreg[16];
    {
        const float* qrow = q + (static_cast<size_t>(tqc) * H + h) * kHD;
        const float sc = 0.0625f * kLog2e;
#pragma unroll
        for (int ks = 0; ks < 16; ++ks) {
            const f4 a = *reinterpret_cast<const f4*>(qrow + 16 * ks + 8 * hh);
            const f4 b = *reinterpret_cast<const f4*>(qrow + 16 * ks + 8 * hh + 4);
            qreg[ks] = to_h8(a, b, sc);
        }
    }
    f8 oacc[16];
#pragma unroll
    for (int dt = 0; dt < 16; ++dt) oacc[dt] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    float m_run = kNeg, l_run = 0.f;

    const size_t row0 = static_cast<size_t>(g) * max_ctx;
    const unsigned char* kq = static_cast<const unsigned char*>(kc) + row0 * 128;
    const unsigned char* vq = static_cast<const unsigned char*>(vc) + row0 * 128;
    const unsigned short* ks16 = reinterpret_cast<const unsigned short*>(static_cast<const __half*>(ksc) + row0 * 8);
    const unsigned short* vs16 = reinterpret_cast<const unsigned short*>(static_cast<const __half*>(vsc) + row0 * 8);
    const int nsteps = (U + 7) / 8;

    const bool ldr = tid < 256, win = tid >= 256 && tid < 264;
    const int eA = ldr ? (tid >> 5) : (tid - 256), eB = lane >> 2;
    const int key_k = tid >> 3, ch_k = tid & 7;
    auto blk_a = [&](int step) { const int u = step * 8 + eA; return (ldr || win) && u < U ? ub[u] : -1; };
    auto blk_b = [&](int step) { const int u = step * 8 + eB; return ldr && u < U ? ub[u] : -1; };

    uint4 kraw = make_uint4(0, 0, 0, 0), vraw = make_uint4(0, 0, 0, 0);
    unsigned ksr = 0, vsr = 0, wmr = 0;
    auto fetch = [&](int bA, int bB) {
        if (ldr) {
            if (bA >= 0) {
                const size_t j = static_cast<size_t>(bA) * 4 + (key_k & 3);
                kraw = *reinterpret_cast<const uint4*>(kq + j * 128 + 16 * ch_k);
                ksr = ks16[j * 8 + ch_k];
            }
            if (bB >= 0) {
                const size_t j = static_cast<size_t>(bB) * 4 + (lane & 3);
                vraw = *reinterpret_cast<const uint4*>(vq + j * 128 + 16 * w);
                vsr = vs16[j * 8 + w];
            }
        } else if (win) {
            wmr = bA >= 0 ? (rm[bA >> 1] >> (16 * (bA & 1))) & 0xFFFFu : 0u;
        }
    };
    auto store = [&](int bA, int bB) {
        if (ldr) {
            h8 kv[4];
            if (bA >= 0) {
                const float sc = static_cast<float>(__builtin_bit_cast(_Float16, static_cast<unsigned short>(ksr)));
                const unsigned words[4] = {kraw.x, kraw.y, kraw.z, kraw.w};
#pragma unroll
                for (int wi = 0; wi < 4; ++wi)
#pragma unroll
                    for (int ni = 0; ni < 8; ++ni) kv[wi][ni] = (_Float16)(static_cast<float>(static_cast<int>((words[wi] >> (4 * ni)) & 15u) - 8) * sc);
            } else {
#pragma unroll
                for (int wi = 0; wi < 4; ++wi) kv[wi] = h8{0, 0, 0, 0, 0, 0, 0, 0};
            }
#pragma unroll
            for (int wi = 0; wi < 4; ++wi) *reinterpret_cast<h8*>(&sK[key_k * kLDK + 32 * ch_k + 8 * wi]) = kv[wi];
            const float sc = bB >= 0 ? static_cast<float>(__builtin_bit_cast(_Float16, static_cast<unsigned short>(vsr))) : 0.f;
            const unsigned words[4] = {vraw.x, vraw.y, vraw.z, vraw.w};
#pragma unroll
            for (int wi = 0; wi < 4; ++wi)
#pragma unroll
                for (int ni = 0; ni < 8; ++ni)
                    sV[(32 * w + 8 * wi + ni) * kLDV + lane] = bB >= 0 ? (_Float16)(static_cast<float>(static_cast<int>((words[wi] >> (4 * ni)) & 15u) - 8) * sc) : (_Float16)0.f;
        } else if (win) {
            sEnt[tid - 256] = make_uint2(bA >= 0 ? static_cast<unsigned>(bA) * 4u : 0u, wmr);
        }
    };

    int cur_a = blk_a(0), cur_b = blk_b(0), nxt_a = blk_a(1), nxt_b = blk_b(1);
    if (nsteps > 0) fetch(cur_a, cur_b);
    for (int kt = 0; kt < nsteps; ++kt) {
        __syncthreads();
        store(cur_a, cur_b);
        cur_a = nxt_a;
        cur_b = nxt_b;
        if (kt + 1 < nsteps) fetch(cur_a, cur_b);
        nxt_a = blk_a(kt + 2);
        nxt_b = blk_b(kt + 2);
        __syncthreads();

        f8 s0 = f8{0, 0, 0, 0, 0, 0, 0, 0}, s1 = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const h8 a0 = *reinterpret_cast<const h8*>(&sK[col * kLDK + 16 * kk + 8 * hh]);
            const h8 a1 = *reinterpret_cast<const h8*>(&sK[(16 + col) * kLDK + 16 * kk + 8 * hh]);
            s0 = mma(a0, qreg[kk], s0);
            s1 = mma(a1, qreg[kk], s1);
        }
        const uint2 ea0 = sEnt[2 * hh], ea1 = sEnt[2 * hh + 1], eb0 = sEnt[4 + 2 * hh], eb1 = sEnt[5 + 2 * hh];
        float mx = kNeg;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint2 ea = i < 4 ? ea0 : ea1, eb = i < 4 ? eb0 : eb1;
            const bool va = ((ea.y >> colc) & 1u) != 0u & (static_cast<int>(ea.x) + (i & 3) <= pos_col);
            const bool vb = ((eb.y >> colc) & 1u) != 0u & (static_cast<int>(eb.x) + (i & 3) <= pos_col);
            if (!va) s0[i] = kNeg;
            if (!vb) s1[i] = kNeg;
            mx = fmaxf(mx, fmaxf(s0[i], s1[i]));
        }
        mx = fmaxf(mx, shfl_x16(mx));
        const float m_new = fmaxf(m_run, mx);
        const float alpha = exp2f(m_run - m_new);
        float lsum = 0.f;
        h8 pb0, pb1;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p0 = s0[i] > -1.0e29f ? exp2f(s0[i] - m_new) : 0.f, p1 = s1[i] > -1.0e29f ? exp2f(s1[i] - m_new) : 0.f;
            lsum += p0 + p1;
            pb0[i] = (_Float16)p0;
            pb1[i] = (_Float16)p1;
        }
        l_run = l_run * alpha + lsum;
        m_run = m_new;
        if (__any(alpha != 1.f)) {
#pragma unroll
            for (int dt = 0; dt < 16; ++dt) oacc[dt] *= alpha;
        }
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const h8 a0 = *reinterpret_cast<const h8*>(&sV[(16 * dt + col) * kLDV + 8 * hh]);
            const h8 a1 = *reinterpret_cast<const h8*>(&sV[(16 * dt + col) * kLDV + 16 + 8 * hh]);
            oacc[dt] = mma(a0, pb0, oacc[dt]);
            oacc[dt] = mma(a1, pb1, oacc[dt]);
        }
    }

    l_run += shfl_x16(l_run);
    const float inv = 1.f / l_run;
    if (tq < T) {
        const float* gp = qg + (static_cast<size_t>(tq) * H + h) * 2 * kHD + kHD + 8 * hh;
        float* op = o + (static_cast<size_t>(tq) * H + h) * kHD + 8 * hh;
#pragma unroll
        for (int dt = 0; dt < 16; ++dt) {
            const f4 ga = *reinterpret_cast<const f4*>(gp + 16 * dt);
            const f4 gb = *reinterpret_cast<const f4*>(gp + 16 * dt + 4);
            f4 ra, rb;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ra[i] = oacc[dt][i] * inv * (1.f / (1.f + expf(-ga[i])));
                rb[i] = oacc[dt][4 + i] * inv * (1.f / (1.f + expf(-gb[i])));
            }
            *reinterpret_cast<f4*>(op + 16 * dt) = ra;
            *reinterpret_cast<f4*>(op + 16 * dt + 4) = rb;
        }
    }
}

using h2 = _Float16 __attribute__((ext_vector_type(2)));
using u4 = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__ void nib4(unsigned w, h2& p0, h2& p1, h2& p2, h2& p3) {
    const unsigned t = w >> 8;
    p0 = __builtin_bit_cast(h2, (w & 0x000F000Fu) | 0x64006400u) - h2{static_cast<_Float16>(1032.f), static_cast<_Float16>(1032.f)};
    p1 = __builtin_bit_cast(h2, (w & 0x00F000F0u) | 0x54005400u) - h2{static_cast<_Float16>(72.f), static_cast<_Float16>(72.f)};
    p2 = __builtin_bit_cast(h2, (t & 0x000F000Fu) | 0x64006400u) - h2{static_cast<_Float16>(1032.f), static_cast<_Float16>(1032.f)};
    p3 = __builtin_bit_cast(h2, (t & 0x00F000F0u) | 0x54005400u) - h2{static_cast<_Float16>(72.f), static_cast<_Float16>(72.f)};
}
__device__ __forceinline__ h8 dq_h8(unsigned w, h2 s2) {
    h2 a, b, c, d;
    nib4(w, a, b, c, d);
    a *= s2;
    b *= s2;
    c *= s2;
    d *= s2;
    return h8{a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]};
}
__device__ __forceinline__ h2 scale2(unsigned s16) { return __builtin_bit_cast(h2, (s16 & 0xFFFFu) | (s16 << 16)); }
constexpr int row_f(int D) { return 8 * (D >> 3) + 2 * (D & 3) + ((D >> 2) & 1); }

constexpr int kRowThreads = 32;

__global__ void __launch_bounds__(kRowThreads)
qsa_flash_row_k(const float* __restrict__ q, const float* __restrict__ qg, const void* __restrict__ kc, const void* __restrict__ vc, const void* __restrict__ ksc, const void* __restrict__ vsc,
                const int* __restrict__ sel, const int* __restrict__ seqused, int selw, float* __restrict__ o, int T, int H, int max_ctx) {
    const int lane = threadIdx.x, col = lane & 15, hh = lane >> 4;
    const int t = blockIdx.x, g = blockIdx.y;
    const int n = seqused[t];
    const int* selr = sel + static_cast<size_t>(t) * selw;
    const bool live = col < kG;
    const int h = g * kG + (live ? col : 0);

    h8 qreg[16];
    {
        const float* qrow = q + (static_cast<size_t>(t) * H + h) * kHD + 128 * hh;
        const float sc = live ? 0.0625f * kLog2e : 0.f;
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            const f4 a = *reinterpret_cast<const f4*>(qrow + 8 * kk);
            const f4 b = *reinterpret_cast<const f4*>(qrow + 8 * kk + 4);
            qreg[kk] = h8{static_cast<_Float16>(a[0] * sc), static_cast<_Float16>(b[0] * sc), static_cast<_Float16>(a[1] * sc), static_cast<_Float16>(b[1] * sc),
                          static_cast<_Float16>(a[2] * sc), static_cast<_Float16>(b[2] * sc), static_cast<_Float16>(a[3] * sc), static_cast<_Float16>(b[3] * sc)};
        }
    }
    f8 oacc[16];
#pragma unroll
    for (int f = 0; f < 16; ++f) oacc[f] = f8{0, 0, 0, 0, 0, 0, 0, 0};
    float m_run = kNeg, l_run = 0.f;

    const size_t row0 = static_cast<size_t>(g) * max_ctx;
    const unsigned char* kq = static_cast<const unsigned char*>(kc) + row0 * 128;
    const unsigned char* vq = static_cast<const unsigned char*>(vc) + row0 * 128;
    const unsigned char* ks8 = reinterpret_cast<const unsigned char*>(static_cast<const __half*>(ksc) + row0 * 8);
    const unsigned char* vs8 = reinterpret_cast<const unsigned char*>(static_cast<const __half*>(vsc) + row0 * 8);
    const int nsteps = (n + 15) >> 4, nbl = (n - 1) >> 2;
    const int nfull = n >> 4;

    auto step = [&]<bool MASK>(const int st) {
        const int j0 = 16 * st;
        unsigned bid[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) bid[c] = static_cast<unsigned>(selr[MASK ? min(4 * st + c, nbl) : 4 * st + c]);

        const unsigned rk = bid[col >> 2] * 4u + (col & 3u);
        const uint4* kp = reinterpret_cast<const uint4*>(kq + static_cast<size_t>(rk * 128u + 64u * hh));
        const uint4 k0 = kp[0], k1 = kp[1], k2 = kp[2], k3 = kp[3];
        const uint2 ksv = *reinterpret_cast<const uint2*>(ks8 + static_cast<size_t>(rk * 16u + 8u * hh));
        const unsigned ba = hh ? bid[2] : bid[0], bb = hh ? bid[3] : bid[1];
        uint2 vraw[8];
        unsigned vscl[8];
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const unsigned rv = (jj < 4 ? ba : bb) * 4u + (jj & 3);
            vraw[jj] = *reinterpret_cast<const uint2*>(vq + static_cast<size_t>(rv * 128u + 8u * col));
            const unsigned s = *reinterpret_cast<const unsigned short*>(vs8 + static_cast<size_t>(rv * 16u + 2u * (col >> 1)));
            vscl[jj] = MASK ? ((j0 + 8 * hh + jj < n) ? s : 0u) : s;
        }

        f8 sacc = f8{0, 0, 0, 0, 0, 0, 0, 0};
        const unsigned kw[16] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w, k2.x, k2.y, k2.z, k2.w, k3.x, k3.y, k3.z, k3.w};
        const unsigned ksw[4] = {ksv.x & 0xFFFFu, ksv.x >> 16, ksv.y & 0xFFFFu, ksv.y >> 16};
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) sacc = mma(dq_h8(kw[kk], scale2(ksw[kk >> 2])), qreg[kk], sacc);

        float mx = kNeg;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (MASK && j0 + 8 * hh + i >= n) sacc[i] = kNeg;
            mx = fmaxf(mx, sacc[i]);
        }
        mx = fmaxf(mx, shfl_x16(mx));
        const float m_new = fmaxf(m_run, mx);
        const float alpha = __builtin_amdgcn_exp2f(m_run - m_new);
        float lsum = 0.f;
        h8 pb;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float pv = __builtin_amdgcn_exp2f(sacc[i] - m_new);
            lsum += pv;
            pb[i] = (_Float16)pv;
        }
        l_run = l_run * alpha + lsum;
        m_run = m_new;
        if (__any(alpha != 1.f)) {
#pragma unroll
            for (int f = 0; f < 16; ++f) oacc[f] *= alpha;
        }

#pragma unroll
        for (int wi = 0; wi < 2; ++wi) {
            unsigned pr[8][4];
#pragma unroll
            for (int jj = 0; jj < 8; ++jj) {
                h2 a, b, c, d;
                nib4(wi ? vraw[jj].y : vraw[jj].x, a, b, c, d);
                const h2 s2 = scale2(vscl[jj]);
                pr[jj][0] = __builtin_bit_cast(unsigned, a * s2);
                pr[jj][1] = __builtin_bit_cast(unsigned, b * s2);
                pr[jj][2] = __builtin_bit_cast(unsigned, c * s2);
                pr[jj][3] = __builtin_bit_cast(unsigned, d * s2);
            }
#pragma unroll
            for (int c = 0; c < 4; ++c)
#pragma unroll
                for (int hl = 0; hl < 2; ++hl) {
                    const unsigned sl = hl ? 0x07060302u : 0x05040100u;
                    const u4 a = u4{__builtin_amdgcn_perm(pr[1][c], pr[0][c], sl), __builtin_amdgcn_perm(pr[3][c], pr[2][c], sl), __builtin_amdgcn_perm(pr[5][c], pr[4][c], sl),
                                    __builtin_amdgcn_perm(pr[7][c], pr[6][c], sl)};
                    const int f = 8 * wi + 2 * c + hl;
                    oacc[f] = mma(__builtin_bit_cast(h8, a), pb, oacc[f]);
                }
        }
    };
    for (int st = 0; st < nfull; ++st) step.template operator()<false>(st);
    if (nfull < nsteps) step.template operator()<true>(nfull);

    l_run += shfl_x16(l_run);
    const float inv = 1.f / l_run;
    if (live) {
        const float* gp = qg + (static_cast<size_t>(t) * H + h) * 2 * kHD + kHD + 128 * hh;
        float* op = o + (static_cast<size_t>(t) * H + h) * kHD + 128 * hh;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const f4 gv = *reinterpret_cast<const f4*>(gp + 16 * i + 4 * c);
                f4 rv;
#pragma unroll
                for (int e = 0; e < 4; ++e) rv[e] = oacc[row_f(4 * c + e)][i] * inv * (1.f / (1.f + expf(-gv[e])));
                *reinterpret_cast<f4*>(op + 16 * i + 4 * c) = rv;
            }
        }
    }
}

int g_sel_version = -1;

}

void qsa_flash_sel_set_version(int v) { g_sel_version = v; }

bool qsa_flash_supported(int H, int KV, int hd) { return hd == kHD && KV > 0 && H == kG * KV; }

void qsa_flash_wmma(const float* q, const float* qg, const float* kc, const float* vc, float* o, int T, int pos0, int H, int KV, int hd, int max_ctx, void* stream) {
    if (!qsa_flash_supported(H, KV, hd) || T < 1 || pos0 < 0 || pos0 + T > max_ctx) {
        std::fprintf(stderr, "qsa_flash_wmma: H=%d KV=%d hd=%d T=%d pos0=%d max_ctx=%d (needs hd 256, H = 12 x KV, pos0 + T <= max_ctx)\n", H, KV, hd, T, pos0, max_ctx);
        std::abort();
    }
    qsa_flash_k<0><<<dim3((T + kTQ - 1) / kTQ, KV), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(q, qg, kc, vc, nullptr, nullptr, o, T, pos0, H, max_ctx);
}

void qsa_flash_wmma_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, float* o, int T, int pos0, int H, int KV, int hd, int max_ctx,
                       void* stream) {
    if (!qsa_flash_supported(H, KV, hd) || T < 1 || pos0 < 0 || pos0 + T > max_ctx || !ksc || !vsc) {
        std::fprintf(stderr, "qsa_flash_wmma_q4: H=%d KV=%d hd=%d T=%d pos0=%d max_ctx=%d scales=%p/%p (needs hd 256, H = 12 x KV, pos0 + T <= max_ctx, scale planes)\n", H, KV, hd, T, pos0, max_ctx, ksc,
                     vsc);
        std::abort();
    }
    qsa_flash_k<3><<<dim3((T + kTQ - 1) / kTQ, KV), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(q, qg, kc, vc, ksc, vsc, o, T, pos0, H, max_ctx);
}

void qsa_flash_sel_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, const int* ublk, const int* nU, const unsigned* rmask, int mw,
                      int pos_first, float* o, int T, int H, int KV, int hd, int max_ctx, void* stream) {
    if (!qsa_flash_supported(H, KV, hd) || T < 1 || pos_first < 0 || pos_first + T > max_ctx || !ksc || !vsc || !ublk || !nU || !rmask) {
        std::fprintf(stderr, "qsa_flash_sel_q4: H=%d KV=%d hd=%d T=%d pos_first=%d max_ctx=%d (needs hd 256, H = 12 x KV, q4 scale planes and the union tables)\n", H, KV, hd, T, pos_first, max_ctx);
        std::abort();
    }
    if (g_sel_version < 0) {
        const char* e = std::getenv("STARLIGHT_FN_SEL_V");
        g_sel_version = e ? std::atoi(e) : 2;
    }
    if (g_sel_version == 1) qsa_flash_sel_k<<<dim3((T + kTQ - 1) / kTQ, KV), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(q, qg, kc, vc, ksc, vsc, ublk, nU, rmask, mw, pos_first, o, T, H, max_ctx);
    else {
        static const int lpt = [] { const char* e = std::getenv("STARLIGHT_FN_SEL_LPT"); return e ? std::atoi(e) : 1; }();
        qsa_flash_sel2_k<<<dim3((T + kTQ - 1) / kTQ, KV), kThreads, 0, static_cast<cudaStream_t>(stream)>>>(q, qg, kc, vc, ksc, vsc, ublk, nU, rmask, mw, pos_first, o, T, H, max_ctx, lpt);
    }
}

void qsa_flash_row_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, const int* sel, const int* seqused, int selw, float* o, int T, int H, int KV,
                      int hd, int max_ctx, void* stream) {
    if (!qsa_flash_supported(H, KV, hd) || T < 1 || !ksc || !vsc || !sel || !seqused || selw < 1) {
        std::fprintf(stderr, "qsa_flash_row_q4: H=%d KV=%d hd=%d T=%d selw=%d (needs hd 256, H = 12 x KV, q4 scale planes, the selection)\n", H, KV, hd, T, selw);
        std::abort();
    }
    qsa_flash_row_k<<<dim3(T, KV), kRowThreads, 0, static_cast<cudaStream_t>(stream)>>>(q, qg, kc, vc, ksc, vsc, sel, seqused, selw, o, T, H, max_ctx);
}

}
