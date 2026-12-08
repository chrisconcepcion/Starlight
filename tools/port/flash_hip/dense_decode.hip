#include "dense_decode.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>


namespace starlight::flash_next::k {
namespace {

struct Q81Blk { __half d; __half s; int8_t qs[32]; };
struct IQ4XSBlk { __half d; uint16_t scales_h; uint8_t scales_l[4]; uint8_t qs[128]; };
struct IQ4NLBlk { __half d; uint8_t qs[16]; };
static_assert(sizeof(IQ4NLBlk) == 18, "IQ4_NL block");

__device__ __forceinline__ float warp_sum32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float bf16_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

__device__ __forceinline__ int dp4a_s8(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    return __dp4a(a, b, c);
#endif
}

#define iq4xs_dp4a dp4a_s8

__device__ __forceinline__ void iq4_lut8(uint32_t w, int& lo, int& hi) {
    constexpr uint32_t t0 = 0xbfad9881u, t1 = 0xf6eaddcfu, t2 = 0x26190d01u, t3 = 0x71594535u;
    const uint32_t qe = w, qo = w >> 4;
    const uint32_t se = qe & 0x07070707u, so = qo & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, se), eh = __builtin_amdgcn_perm(t3, t2, se);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, so), oh = __builtin_amdgcn_perm(t3, t2, so);
    lo = static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((qe & 0x08080808u) >> 1)));
    hi = static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((qo & 0x08080808u) >> 1)));
}

__device__ __forceinline__ void load_iq4xs(const IQ4XSBlk* rb, int k, int (&v0)[4], int (&v1)[4], float& dw) {
    const IQ4XSBlk& b = rb[k >> 3]; const int sub = k & 7;
    const int* q4 = reinterpret_cast<const int*>(b.qs + 16 * sub);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        iq4_lut8(static_cast<uint32_t>(q4[j]), v0[j], v1[j]);
    }
    const int ls = ((b.scales_l[sub >> 1] >> (4 * (sub & 1))) & 0xf) | (((b.scales_h >> (2 * sub)) & 3) << 4);
    dw = __half2float(b.d) * static_cast<float>(ls - 32);
}

__device__ __forceinline__ float apply_iq4xs(const int (&v0)[4], const int (&v1)[4], float dw, const Q81Blk& x) {
    const int* q8 = reinterpret_cast<const int*>(x.qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) { sumi = dp4a_s8(v0[j], q8[j], sumi); sumi = dp4a_s8(v1[j], q8[j + 4], sumi); }
    return dw * __half2float(x.d) * static_cast<float>(sumi);
}

template <int T>
__global__ void __launch_bounds__(128) dense_iq4_xs_2560_k(
    const IQ4XSBlk* __restrict__ w, const Q81Blk* __restrict__ x, float* __restrict__ y, int n_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int rowA = (blockIdx.x * 4 + warp) * 2;
    if (rowA >= n_out) return;
    const int rowB = min(rowA + 1, n_out - 1);
    const IQ4XSBlk* wA = w + size_t(rowA) * 10, *wB = w + size_t(rowB) * 10;
    float sA[T] = {}, sB[T] = {};
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int k = lane + 32 * it;
        int va0[4], va1[4], vb0[4], vb1[4]; float da, db;
        load_iq4xs(wA, k, va0, va1, da); load_iq4xs(wB, k, vb0, vb1, db);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const Q81Blk& xk = x[t * 80 + k];
            sA[t] += apply_iq4xs(va0, va1, da, xk); sB[t] += apply_iq4xs(vb0, vb1, db, xk);
        }
    }
    const int k2 = 64 + (lane & 15);
    int v0[4], v1[4]; float dw;
    load_iq4xs(lane < 16 ? wA : wB, k2, v0, v1, dw);
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float val = apply_iq4xs(v0, v1, dw, x[t * 80 + k2]);
        const float valB = __shfl_xor_sync(0xffffffffu, val, 16);
        if (lane < 16) { sA[t] += val; sB[t] += valB; }
        sA[t] = warp_sum32(sA[t]); sB[t] = warp_sum32(sB[t]);
        if (lane == 0) {
            y[size_t(t) * n_out + rowA] = sA[t];
            if (rowA + 1 < n_out) y[size_t(t) * n_out + rowA + 1] = sB[t];
        }
    }
}


template <int N, int RPW>
__global__ void __launch_bounds__(128) dense_iq4nl_k(const IQ4NLBlk* __restrict__ w, const Q81Blk* __restrict__ x, float* __restrict__ y, int bpr, int n_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 4 + warp) * RPW;
    if (row0 >= n_out) return;
    const int bl = lane >> 1, hf = lane & 1;
    float acc[RPW][N];
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int j = 0; j < N; ++j) acc[r][j] = 0.f;
#pragma unroll
    for (int yv = 0; yv < 4; ++yv) {
        if (yv * 16 >= bpr) break;
        const int kb = yv * 16 + bl;
        if (kb < bpr) {
            int xq[N][4];
            float xd[N];
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const Q81Blk& xb = x[static_cast<size_t>(j) * bpr + kb];
                const int* q8 = reinterpret_cast<const int*>(xb.qs) + 2 * hf;
                xq[j][0] = q8[0]; xq[j][1] = q8[1]; xq[j][2] = q8[4]; xq[j][3] = q8[5];
                xd[j] = __half2float(xb.d);
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                if (row0 + r < n_out) {
                    const IQ4NLBlk& wb = w[static_cast<size_t>(row0 + r) * bpr + kb];
                    const uint16_t* q16 = reinterpret_cast<const uint16_t*>(wb.qs) + 4 * hf;
                    const uint32_t wa = static_cast<uint32_t>(q16[0]) | (static_cast<uint32_t>(q16[1]) << 16);
                    const uint32_t wb1 = static_cast<uint32_t>(q16[2]) | (static_cast<uint32_t>(q16[3]) << 16);
                    int lo0, hi0, lo1, hi1;
                    iq4_lut8(wa, lo0, hi0);
                    iq4_lut8(wb1, lo1, hi1);
                    const float dw = __half2float(wb.d);
#pragma unroll
                    for (int j = 0; j < N; ++j) {
                        int sumi = 0;
                        sumi = dp4a_s8(lo0, xq[j][0], sumi);
                        sumi = dp4a_s8(hi0, xq[j][2], sumi);
                        sumi = dp4a_s8(lo1, xq[j][1], sumi);
                        sumi = dp4a_s8(hi1, xq[j][3], sumi);
                        const float d = dw * xd[j];
                        const float pv = 0.f + d * static_cast<float>(sumi);
                        acc[r][j] = (yv == 0) ? pv : acc[r][j] + pv;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r)
#pragma unroll
        for (int j = 0; j < N; ++j) {
            const float v = warp_sum32(acc[r][j]);
            if (lane == 0 && row0 + r < n_out) y[static_cast<size_t>(j) * n_out + row0 + r] = v;
        }
}

__device__ __forceinline__ void gemv2560_row(const uint16_t* __restrict__ W, const float* x, float* __restrict__ y, int row, int n_out, int lane, int t) {
    constexpr int NI = 2560 / 256;
    const uint4* wr = reinterpret_cast<const uint4*>(W + size_t(row) * 2560);
    uint4 w4[NI];
    float4 xa[NI], xb[NI];
    const float* xt = x + size_t(t) * 2560 + lane * 8;
#pragma unroll
    for (int k = 0; k < NI; ++k) w4[k] = wr[lane + 32 * k];
#pragma unroll
    for (int k = 0; k < NI; ++k) {
        xa[k] = *reinterpret_cast<const float4*>(xt + k * 256);
        xb[k] = *reinterpret_cast<const float4*>(xt + k * 256 + 4);
    }
    float acc = 0.f;
#pragma unroll
    for (int k = 0; k < NI; ++k) {
        const float4 a = xa[k], b = xb[k];
        acc = fmaf(bf16_lo(w4[k].x), a.x, acc);
        acc = fmaf(bf16_hi(w4[k].x), a.y, acc);
        acc = fmaf(bf16_lo(w4[k].y), a.z, acc);
        acc = fmaf(bf16_hi(w4[k].y), a.w, acc);
        acc = fmaf(bf16_lo(w4[k].z), b.x, acc);
        acc = fmaf(bf16_hi(w4[k].z), b.y, acc);
        acc = fmaf(bf16_lo(w4[k].w), b.z, acc);
        acc = fmaf(bf16_hi(w4[k].w), b.w, acc);
    }
    const float v = warp_sum32(acc);
    if (lane == 0) y[size_t(t) * n_out + row] = v;
}

__global__ void __launch_bounds__(128) gemv2560_k(const uint16_t* __restrict__ W, const float* x, float* __restrict__ y, int n_out) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    gemv2560_row(W, x, y, r, n_out, lane, blockIdx.y);
}

__global__ void __launch_bounds__(128) gemv2560_x2_k(const uint16_t* __restrict__ W0, const uint16_t* __restrict__ W1, const float* x, float* __restrict__ y0, float* __restrict__ y1,
                                                      int n0, int n1) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n0 + n1) return;
    if (r < n0) gemv2560_row(W0, x, y0, r, n0, lane, blockIdx.y);
    else gemv2560_row(W1, x, y1, r - n0, n1, lane, blockIdx.y);
}

__global__ void __launch_bounds__(128) gemv2560_mc_k(const uint16_t* __restrict__ W, const float* x, float* __restrict__ y, int n_out, int T) {
    constexpr int NI = 2560 / 256;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= n_out) return;
    const uint4* wr = reinterpret_cast<const uint4*>(W + size_t(row) * 2560);
    uint4 w4[NI];
#pragma unroll
    for (int k = 0; k < NI; ++k) w4[k] = wr[lane + 32 * k];
    for (int t = 0; t < T; ++t) {
        const float* xt = x + size_t(t) * 2560 + lane * 8;
        float4 xa[NI], xb[NI];
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            xa[k] = *reinterpret_cast<const float4*>(xt + k * 256);
            xb[k] = *reinterpret_cast<const float4*>(xt + k * 256 + 4);
        }
        float acc = 0.f;
#pragma unroll
        for (int k = 0; k < NI; ++k) {
            const float4 a = xa[k], b = xb[k];
            acc = fmaf(bf16_lo(w4[k].x), a.x, acc);
            acc = fmaf(bf16_hi(w4[k].x), a.y, acc);
            acc = fmaf(bf16_lo(w4[k].y), a.z, acc);
            acc = fmaf(bf16_hi(w4[k].y), a.w, acc);
            acc = fmaf(bf16_lo(w4[k].z), b.x, acc);
            acc = fmaf(bf16_hi(w4[k].z), b.y, acc);
            acc = fmaf(bf16_lo(w4[k].w), b.z, acc);
            acc = fmaf(bf16_hi(w4[k].w), b.w, acc);
        }
        const float v = warp_sum32(acc);
        if (lane == 0) y[size_t(t) * n_out + row] = v;
    }
}

__global__ void __launch_bounds__(128) gdn_alpha_beta_fused_k(
    const uint16_t* __restrict__ Wa, const uint16_t* __restrict__ Wb, const float* __restrict__ x,
    float* __restrict__ ga, float* __restrict__ gb, int D, int Hv, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, idx = blockIdx.x * 4 + warp;
    if (idx >= 2 * Hv) return;
    const bool is_b = idx >= Hv; const int r = is_b ? (idx - Hv) : idx;
    const uint4* wr = reinterpret_cast<const uint4*>((is_b ? Wb : Wa) + size_t(r) * D);
    float acc[8] = {};
    for (int i = lane * 8; i < D; i += 256) {
        const uint4 w4 = wr[i >> 3];
        const float wf[8] = {bf16_lo(w4.x), bf16_hi(w4.x), bf16_lo(w4.y), bf16_hi(w4.y),
                             bf16_lo(w4.z), bf16_hi(w4.z), bf16_lo(w4.w), bf16_hi(w4.w)};
        for (int t = 0; t < T; ++t) {
            const float* xt = x + size_t(t) * D + i;
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[t] = fmaf(wf[j], xt[j], acc[t]);
        }
    }
    for (int t = 0; t < T; ++t) {
        const float v = warp_sum32(acc[t]);
        if (lane == 0) (is_b ? gb : ga)[size_t(t) * Hv + r] = v;
    }
}

__global__ void __launch_bounds__(256) router_topk_fast_k(
    const float* __restrict__ logits, std::int32_t* __restrict__ ids, float* __restrict__ w, int n_exp, int K, std::int32_t* __restrict__ ids_host, std::int32_t ids_tag) {
    __shared__ float sm_max[8], sm_sum[8], sm_wv[8];
    __shared__ int sm_wi[8];
    const int t = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int i0 = tid, i1 = tid + 256;
    const float v0 = i0 < n_exp ? logits[size_t(t) * n_exp + i0] : -INFINITY;
    const float v1 = i1 < n_exp ? logits[size_t(t) * n_exp + i1] : -INFINITY;
    const float wmax = warp_max32(fmaxf(v0, v1));
    if (lane == 0) sm_max[warp] = wmax;
    __syncthreads();
    float bmax = sm_max[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) bmax = fmaxf(bmax, sm_max[i]);
    const float e0 = i0 < n_exp ? expf(v0 - bmax) : 0.0f, e1 = i1 < n_exp ? expf(v1 - bmax) : 0.0f;
    const float wsum = warp_sum32(e0 + e1);
    if (lane == 0) sm_sum[warp] = wsum;
    __syncthreads();
    float bsum = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) bsum += sm_sum[i];
    float p0 = i0 < n_exp ? (e0 / bsum) : -1.0f, p1 = i1 < n_exp ? (e1 / bsum) : -1.0f;
    float sel[16];
    int sid[16];
    for (int k = 0; k < K; ++k) {
        float bv = p0; int bi = i0;
        if (p1 > bv || (p1 == bv && i1 < bi)) { bv = p1; bi = i1; }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o); const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sm_wv[warp] = bv; sm_wi[warp] = bi; }
        __syncthreads();
        float rv = sm_wv[0]; int ri = sm_wi[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) if (sm_wv[i] > rv || (sm_wv[i] == rv && sm_wi[i] < ri)) { rv = sm_wv[i]; ri = sm_wi[i]; }
        sel[k] = rv;
        sid[k] = ri;
        if (tid == 0) ids[t * K + k] = ri;
        if (ri == i0) p0 = -1.0f;
        if (ri == i1) p1 = -1.0f;
        __syncthreads();
    }
    if (tid == 0) {
        float s = 0.0f; for (int k = 0; k < K; ++k) s += sel[k];
        for (int k = 0; k < K; ++k) w[t * K + k] = sel[k] / s;
        if (ids_host) {
            for (int k = 0; k < K; ++k) ids_host[t * K + k] = sid[k] | ids_tag;
            __threadfence_system();
        }
    }
}


template <int MASK>
__device__ __forceinline__ float xor_lane(float v) {
    const int x = __float_as_int(v);
    int r;
    if constexpr (MASK == 1) r = __builtin_amdgcn_update_dpp(x, x, 0xB1, 0xF, 0xF, false);
    else if constexpr (MASK == 2) r = __builtin_amdgcn_update_dpp(x, x, 0x4E, 0xF, 0xF, false);
    else if constexpr (MASK == 4) r = __builtin_amdgcn_update_dpp(x, x, 0x164, 0xF, 0xF, false);
    else if constexpr (MASK == 8) r = __builtin_amdgcn_update_dpp(x, x, 0x168, 0xF, 0xF, false);
    else r = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false);
    return __int_as_float(r);
}
__device__ __forceinline__ float wave_sum32(float v) {
    v += xor_lane<16>(v);
    v += xor_lane<8>(v);
    v += xor_lane<4>(v);
    v += xor_lane<2>(v);
    v += xor_lane<1>(v);
    return v;
}
__device__ __forceinline__ float wave_max32(float v) {
    v = fmaxf(v, xor_lane<16>(v));
    v = fmaxf(v, xor_lane<8>(v));
    v = fmaxf(v, xor_lane<4>(v));
    v = fmaxf(v, xor_lane<2>(v));
    v = fmaxf(v, xor_lane<1>(v));
    return v;
}

__global__ void __launch_bounds__(32) router_topk_wave_k(
    const float* __restrict__ logits, std::int32_t* __restrict__ ids, float* __restrict__ w, int n_exp, int K, std::int32_t* __restrict__ ids_host, std::int32_t ids_tag, int fence) {
    __shared__ __attribute__((aligned(16))) float sp[512];
    const int t = blockIdx.x, lane = threadIdx.x;
    const float* lg = logits + size_t(t) * n_exp;
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int i = lane + 32 * j;
        v[j] = i < n_exp ? lg[i] : -INFINITY;
    }
    float m = v[0];
#pragma unroll
    for (int j = 1; j < 16; ++j) m = fmaxf(m, v[j]);
    m = wave_max32(m);
    float e[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) e[j] = (lane + 32 * j) < n_exp ? expf(v[j] - m) : 0.0f;
    float bsum = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) bsum += wave_sum32(e[g] + e[g + 8]);
#pragma unroll
    for (int j = 0; j < 16; ++j) sp[lane + 32 * j] = (lane + 32 * j) < n_exp ? (e[j] / bsum) : -1.0f;
    __syncthreads();
    float p[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) p[j] = sp[lane * 16 + j];

    float my_sel = 0.0f, ssum = 0.0f;
    int my_id = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        if (k >= K) break;
        float bv = p[0];
        int bj = 0;
#pragma unroll
        for (int j = 1; j < 16; ++j) {
            const bool r = p[j] > bv;
            bv = r ? p[j] : bv;
            bj = r ? j : bj;
        }
        const float mx = wave_max32(bv);
        const unsigned long long mask = __ballot(bv == mx);
        const int src = mask ? __ffsll(static_cast<long long>(mask)) - 1 : 0;
        const int jsrc = __builtin_amdgcn_readlane(bj, src);
#pragma unroll
        for (int j = 0; j < 16; ++j) p[j] = (lane == src && j == jsrc) ? -1.0f : p[j];
        if (lane == k) { my_sel = mx; my_id = src * 16 + jsrc; }
        ssum += mx;
    }
    if (lane < K) {
        ids[t * K + lane] = my_id;
        w[t * K + lane] = my_sel / ssum;
#if defined(__gfx1100__)
        if (ids_host) __builtin_nontemporal_store(my_id | ids_tag, &ids_host[t * K + lane]);
#else
        if (ids_host) __hip_atomic_store(&ids_host[t * K + lane], my_id | ids_tag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
    }
#if defined(__gfx1100__)
    if (ids_host) __threadfence_system();
#else
    if (fence && ids_host) __threadfence_system();
#endif
}

struct ResBits { unsigned w[16]; };

__device__ __forceinline__ void topk_soft(const float* lg, float* sp, int lane) {
    float v[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) v[j] = lg[lane + 32 * j];
    float m = v[0];
#pragma unroll
    for (int j = 1; j < 16; ++j) m = fmaxf(m, v[j]);
    m = wave_max32(m);
    float e[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) e[j] = expf(v[j] - m);
    float bsum = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) bsum += wave_sum32(e[g] + e[g + 8]);
#pragma unroll
    for (int j = 0; j < 16; ++j) sp[lane + 32 * j] = e[j] / bsum;
}

__device__ __forceinline__ void topk_select(const float* sp, int t, int lane, int K, std::int32_t* __restrict__ ids, float* __restrict__ w, std::int32_t* __restrict__ ids_host, std::int32_t ids_tag,
                                            const ResBits& rb, float beta, int keep, unsigned long long* __restrict__ stat, int conf) {
    unsigned wd = rb.w[0];
#pragma unroll
    for (int i = 1; i < 16; ++i) wd = ((lane >> 1) == i) ? rb.w[i] : wd;
    const unsigned rbits = (wd >> ((lane & 1) * 16)) & 0xFFFFu;
    float p[16];
#pragma unroll
    for (int j = 0; j < 16; ++j) p[j] = sp[lane * 16 + j];

    float my_sel = 0.0f, ssum = 0.0f;
    int my_id = 0;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        if (k >= K) break;
        if (k == keep) {
#pragma unroll
            for (int j = 0; j < 16; ++j) p[j] = (p[j] >= 0.0f && ((rbits >> j) & 1u)) ? p[j] * beta : p[j];
        }
        float bv = p[0];
        int bj = 0;
#pragma unroll
        for (int j = 1; j < 16; ++j) {
            const bool r = p[j] > bv;
            bv = r ? p[j] : bv;
            bj = r ? j : bj;
        }
        const float mx = wave_max32(bv);
        const unsigned long long mask = __ballot(bv == mx);
        const int src = mask ? __ffsll(static_cast<long long>(mask)) - 1 : 0;
        const int jsrc = __builtin_amdgcn_readlane(bj, src);
#pragma unroll
        for (int j = 0; j < 16; ++j) p[j] = (lane == src && j == jsrc) ? -1.0f : p[j];
        const float tp = sp[src * 16 + jsrc];
        if (lane == k) { my_sel = tp; my_id = src * 16 + jsrc; }
        ssum += tp;
    }
    if (lane < K) {
        ids[t * K + lane] = my_id;
        w[t * K + lane] = my_sel / ssum;
        if (ids_host) {
            int word = my_id | ids_tag;
            if (conf) {
                const int oc = static_cast<int>(floorf(-log2f(fmaxf(my_sel, 1.0e-30f)))) - 1;
                word |= (oc < 0 ? 0 : (oc > 7 ? 7 : oc)) << 9;
            }
#if defined(__gfx1100__)
            __builtin_nontemporal_store(word, &ids_host[t * K + lane]);
#else
            __hip_atomic_store(&ids_host[t * K + lane], word, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
#endif
        }
    }
#if defined(__gfx1100__)
    if (ids_host) __threadfence_system();
#endif
    if (stat) {
        int swaps = 0;
        float mass = 0.0f;
        for (int k = 0; k < K; ++k) {
            const float tpk = __shfl(my_sel, k);
            int cnt = 0;
#pragma unroll
            for (int j = 0; j < 16; ++j) cnt += (sp[lane * 16 + j] > tpk) ? 1 : 0;
            const int rank = static_cast<int>(wave_sum32(static_cast<float>(cnt)));
            if (rank >= K) { ++swaps; mass += tpk; }
        }
        if (lane == 0) {
            atomicAdd(stat + 0, static_cast<unsigned long long>(swaps));
            atomicAdd(stat + 1, 1ull);
            atomicAdd(stat + 2, static_cast<unsigned long long>(mass * 1.0e6f));
        }
    }
}

__global__ void __launch_bounds__(32) router_topk_wave_car_k(
    const float* __restrict__ logits, std::int32_t* __restrict__ ids, float* __restrict__ w, int n_exp, int K, std::int32_t* __restrict__ ids_host, std::int32_t ids_tag, int fence,
    ResBits rb, float beta, int keep, unsigned long long* __restrict__ stat, int conf) {
    __shared__ __attribute__((aligned(16))) float sp[512];
    const int t = blockIdx.x, lane = threadIdx.x;
    topk_soft(logits + size_t(t) * n_exp, sp, lane);
    __syncthreads();
    topk_select(sp, t, lane, K, ids, w, ids_host, ids_tag, rb, beta, keep, stat, conf);
    if (fence && ids_host) __threadfence_system();
}

template <bool X2>
__global__ void __launch_bounds__(128) router_gemv_topk_k(
    const uint16_t* __restrict__ W0, const uint16_t* __restrict__ W1, const float* __restrict__ x, float* y0, float* __restrict__ y1, int n0, int n1,
    std::int32_t* __restrict__ ids, float* __restrict__ w, int K, std::int32_t* __restrict__ ids_host, std::int32_t ids_tag,
    ResBits rb, float beta, int keep, unsigned long long* __restrict__ stat, int conf, unsigned* done) {
    __shared__ __attribute__((aligned(16))) float sp[512];
    __shared__ int is_last;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int t = blockIdx.y;
    const int r = blockIdx.x * 4 + warp;
    if (r < n0) gemv2560_row(W0, x, y0, r, n0, lane, t);
    else if (X2 && r < n0 + n1) gemv2560_row(W1, x, y1, r - n0, n1, lane, t);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) is_last = atomicInc(done + t, gridDim.x - 1) == gridDim.x - 1;
    __syncthreads();
    if (!is_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    if (warp == 0) topk_soft(y0 + size_t(t) * n0, sp, lane);
    __syncthreads();
    if (warp != 0) return;
    topk_select(sp, t, lane, K, ids, w, ids_host, ids_tag, rb, beta, keep, stat, conf);
}


__device__ __forceinline__ float sigmoid_donor(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float block_sum_donor(float v, float* sm) {
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    v = warp_sum32(v);
    if (l == 0) sm[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += sm[i];
    __syncthreads();
    return r;
}
__global__ void __launch_bounds__(1024) moe_combine_inject_abl4_k(const float* __restrict__ rows, const float* __restrict__ w, const float* __restrict__ sgl, const float* __restrict__ shared,
                                                                   float* __restrict__ x, const float* __restrict__ inj, const float* __restrict__ r, int K, int D) {
    __shared__ float sm[32];
    const int t = blockIdx.x, c = threadIdx.x, Dq = D >> 2;
    const float4* rows4 = reinterpret_cast<const float4*>(rows) + static_cast<size_t>(t) * K * Dq;
    float4 rv[16];
#pragma unroll
    for (int k = 0; k < 16; ++k)
        if (k < K) rv[k] = rows4[static_cast<size_t>(k) * Dq + c];
    const float4 sh = reinterpret_cast<const float4*>(shared + static_cast<size_t>(t) * D)[c];
    const float4 rr = reinterpret_cast<const float4*>(r)[c];
    float4* xt = reinterpret_cast<float4*>(x + static_cast<size_t>(t) * 4 * D);
    float4 xv[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) xv[s] = xt[s * Dq + c];
    float ax = 0.f, ay = 0.f, az = 0.f, aw = 0.f;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        if (k < K) {
            const float wk = w[t * K + k];
            ax = fmaf(wk, rv[k].x, ax);
            ay = fmaf(wk, rv[k].y, ay);
            az = fmaf(wk, rv[k].z, az);
            aw = fmaf(wk, rv[k].w, aw);
        }
    }
    const float sg = sigmoid_donor(sgl[t]);
    const float4 yv = make_float4(ax + sg * sh.x, ay + sg * sh.y, az + sg * sh.z, aw + sg * sh.w);
    float dot = yv.x * rr.x;
    dot = fmaf(yv.y, rr.y, dot);
    dot = fmaf(yv.z, rr.z, dot);
    dot = fmaf(yv.w, rr.w, dot);
    dot = block_sum_donor(dot, sm);
    const float px = yv.x - dot * rr.x, py = yv.y - dot * rr.y, pz = yv.z - dot * rr.z, pw = yv.w - dot * rr.w;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float g = inj[t * 4 + s];
        xv[s].x += px * g;
        xv[s].y += py * g;
        xv[s].z += pz * g;
        xv[s].w += pw * g;
        xt[s * Dq + c] = xv[s];
    }
}

__global__ void __launch_bounds__(32) gdn_step_io_k(const float* __restrict__ S_in, float* __restrict__ S_out, const float* __restrict__ qkv, const float* __restrict__ g,
                                                     const float* __restrict__ beta, float* __restrict__ out, int T, int n_k, int n_v, int modulo) {
    const int h = blockIdx.x >> 2, lane = threadIdx.x, j = ((blockIdx.x & 3) << 5) + lane;
    const int hk = modulo ? h % n_k : h / (n_v / n_k);
    const std::size_t C = (std::size_t) (2 * n_k + n_v) * 128;
    const float* Sh_in = S_in + (size_t) h * 128 * 128;
    float* Sh_out = S_out + (size_t) h * 128 * 128;
    float s[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) s[i] = Sh_in[i * 128 + j];
    __shared__ __attribute__((aligned(16))) float sk[2][128];
    __shared__ __attribute__((aligned(16))) float sq[2][128];
    const float4* qkv4 = reinterpret_cast<const float4*>(qkv);
    const std::size_t q_off = ((std::size_t) hk * 128) / 4 + lane, k_off = ((std::size_t) (n_k + hk) * 128) / 4 + lane;
    float4 nq = qkv4[q_off], nk = qkv4[k_off];
    float nv = qkv[(std::size_t) (2 * n_k + h) * 128 + j], ng = g[h], nb = beta[h];
    for (int t = 0; t < T; ++t) {
        const int p = t & 1;
        const float gt = expf(ng), bt = nb, vj = nv;
        reinterpret_cast<float4*>(sk[p])[lane] = nk;
        reinterpret_cast<float4*>(sq[p])[lane] = nq;
        if (t + 1 < T) {
            const std::size_t r = (std::size_t) (t + 1) * C;
            nq = qkv4[r / 4 + q_off];
            nk = qkv4[r / 4 + k_off];
            nv = qkv[r + (std::size_t) (2 * n_k + h) * 128 + j];
            ng = g[(t + 1) * n_v + h];
            nb = beta[(t + 1) * n_v + h];
        }
        __builtin_amdgcn_wave_barrier();
        const float4* k4 = reinterpret_cast<const float4*>(sk[p]);
        const float4* q4 = reinterpret_cast<const float4*>(sq[p]);
        float kv0 = 0.f, kv1 = 0.f, kv2 = 0.f, kv3 = 0.f;
#pragma unroll
        for (int c = 0; c < 32; c += 8) {
            float4 kk[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) kk[u] = k4[c + u];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = (c + u) * 4;
                s[i] *= gt;
                s[i + 1] *= gt;
                s[i + 2] *= gt;
                s[i + 3] *= gt;
                kv0 = fmaf(s[i], kk[u].x, kv0);
                kv1 = fmaf(s[i + 1], kk[u].y, kv1);
                kv2 = fmaf(s[i + 2], kk[u].z, kv2);
                kv3 = fmaf(s[i + 3], kk[u].w, kv3);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        const float d = (vj - ((kv0 + kv1) + (kv2 + kv3))) * bt;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
        for (int c = 0; c < 32; c += 8) {
            float4 kk[8], qq[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                kk[u] = k4[c + u];
                qq[u] = q4[c + u];
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = (c + u) * 4;
                s[i] = fmaf(kk[u].x, d, s[i]);
                s[i + 1] = fmaf(kk[u].y, d, s[i + 1]);
                s[i + 2] = fmaf(kk[u].z, d, s[i + 2]);
                s[i + 3] = fmaf(kk[u].w, d, s[i + 3]);
                o0 = fmaf(s[i], qq[u].x, o0);
                o1 = fmaf(s[i + 1], qq[u].y, o1);
                o2 = fmaf(s[i + 2], qq[u].z, o2);
                o3 = fmaf(s[i + 3], qq[u].w, o3);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        out[((size_t) t * n_v + h) * 128 + j] = (o0 + o1) + (o2 + o3);
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int i = 0; i < 128; ++i) Sh_out[i * 128 + j] = s[i];
}

__global__ void __launch_bounds__(32) gdn_step_io_tbl_k(const unsigned long long* __restrict__ tbl, int T, int n_k, int n_v, int modulo) {
    const unsigned long long* ent = tbl + 5 * (size_t) blockIdx.y;
    const float* __restrict__ S_in = reinterpret_cast<const float*>(ent[0]);
    float* __restrict__ S_out = reinterpret_cast<float*>(ent[1]);
    const float* __restrict__ qkv = reinterpret_cast<const float*>(ent[2]);
    const float* __restrict__ g = reinterpret_cast<const float*>(ent[3]);
    const float* __restrict__ beta = reinterpret_cast<const float*>(ent[4]);
    const int h = blockIdx.x >> 2, lane = threadIdx.x, j = ((blockIdx.x & 3) << 5) + lane;
    const int hk = modulo ? h % n_k : h / (n_v / n_k);
    const std::size_t C = (std::size_t) (2 * n_k + n_v) * 128;
    const float* Sh_in = S_in + (size_t) h * 128 * 128;
    float* Sh_out = S_out + (size_t) h * 128 * 128;
    float s[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) s[i] = Sh_in[i * 128 + j];
    __shared__ __attribute__((aligned(16))) float sk[2][128];
    __shared__ __attribute__((aligned(16))) float sq[2][128];
    const float4* qkv4 = reinterpret_cast<const float4*>(qkv);
    const std::size_t q_off = ((std::size_t) hk * 128) / 4 + lane, k_off = ((std::size_t) (n_k + hk) * 128) / 4 + lane;
    float4 nq = qkv4[q_off], nk = qkv4[k_off];
    float nv = qkv[(std::size_t) (2 * n_k + h) * 128 + j], ng = g[h], nb = beta[h];
    for (int t = 0; t < T; ++t) {
        const int p = t & 1;
        const float gt = expf(ng), bt = nb, vj = nv;
        reinterpret_cast<float4*>(sk[p])[lane] = nk;
        reinterpret_cast<float4*>(sq[p])[lane] = nq;
        if (t + 1 < T) {
            const std::size_t r = (std::size_t) (t + 1) * C;
            nq = qkv4[r / 4 + q_off];
            nk = qkv4[r / 4 + k_off];
            nv = qkv[r + (std::size_t) (2 * n_k + h) * 128 + j];
            ng = g[(t + 1) * n_v + h];
            nb = beta[(t + 1) * n_v + h];
        }
        __builtin_amdgcn_wave_barrier();
        const float4* k4 = reinterpret_cast<const float4*>(sk[p]);
        const float4* q4 = reinterpret_cast<const float4*>(sq[p]);
        float kv0 = 0.f, kv1 = 0.f, kv2 = 0.f, kv3 = 0.f;
#pragma unroll
        for (int c = 0; c < 32; c += 8) {
            float4 kk[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) kk[u] = k4[c + u];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = (c + u) * 4;
                s[i] *= gt;
                s[i + 1] *= gt;
                s[i + 2] *= gt;
                s[i + 3] *= gt;
                kv0 = fmaf(s[i], kk[u].x, kv0);
                kv1 = fmaf(s[i + 1], kk[u].y, kv1);
                kv2 = fmaf(s[i + 2], kk[u].z, kv2);
                kv3 = fmaf(s[i + 3], kk[u].w, kv3);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        const float d = (vj - ((kv0 + kv1) + (kv2 + kv3))) * bt;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f;
#pragma unroll
        for (int c = 0; c < 32; c += 8) {
            float4 kk[8], qq[8];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                kk[u] = k4[c + u];
                qq[u] = q4[c + u];
            }
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const int i = (c + u) * 4;
                s[i] = fmaf(kk[u].x, d, s[i]);
                s[i + 1] = fmaf(kk[u].y, d, s[i + 1]);
                s[i + 2] = fmaf(kk[u].z, d, s[i + 2]);
                s[i + 3] = fmaf(kk[u].w, d, s[i + 3]);
                o0 = fmaf(s[i], qq[u].x, o0);
                o1 = fmaf(s[i + 1], qq[u].y, o1);
                o2 = fmaf(s[i + 2], qq[u].z, o2);
                o3 = fmaf(s[i + 3], qq[u].w, o3);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        (void) o0; (void) o1; (void) o2; (void) o3;
        __builtin_amdgcn_wave_barrier();
    }
#pragma unroll
    for (int i = 0; i < 128; ++i) Sh_out[i * 128 + j] = s[i];
}


__global__ void __launch_bounds__(256) hist_replay_tbl_k(const unsigned long long* __restrict__ tbl, int Tm, int C, int H) {
    const unsigned long long* ent = tbl + 3 * (size_t) blockIdx.y;
    const float* __restrict__ snap = reinterpret_cast<const float*>(ent[0]);
    const float* __restrict__ rows = reinterpret_cast<const float*>(ent[1]);
    float* __restrict__ hist = reinterpret_cast<float*>(ent[2]);
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    for (int i = 0; i < H; ++i) {
        const int j = Tm + i;
        hist[(size_t) ch * H + i] = (j < H) ? snap[(size_t) ch * H + j] : rows[(size_t) (j - H) * C + ch];
    }
}

__global__ void __launch_bounds__(256) copy_batch_k(const unsigned long long* __restrict__ table) {
    const unsigned long long* e = table + 3 * static_cast<size_t>(blockIdx.y);
    uint4* dst = reinterpret_cast<uint4*>(e[0]);
    const uint4* src = reinterpret_cast<const uint4*>(e[1]);
    const size_t n16 = e[2] >> 4;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x; i < n16; i += static_cast<size_t>(gridDim.x) * 256) dst[i] = src[i];
}


__device__ __forceinline__ uint32_t kq_ld32(const char* b, uint32_t o) { return *reinterpret_cast<const uint32_t*>(b + o); }
__device__ __forceinline__ uint32_t kq_ld16(const char* b, uint32_t o) { return *reinterpret_cast<const uint16_t*>(b + o); }
__device__ __forceinline__ int kq_ld8s(const char* b, uint32_t o) { return *reinterpret_cast<const int8_t*>(b + o); }
__device__ __forceinline__ float kq_h2f(uint32_t h) { return __half2float(__ushort_as_half(static_cast<unsigned short>(h))); }
template <int CTRL>
__device__ __forceinline__ float kq_dpp_add(float v) {
    return v + __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), CTRL, 0xf, 0xf, false));
}
__device__ __forceinline__ float kq_warp_sum(float v) {
    v += __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(0, __builtin_bit_cast(int, v), 0x76543210u, 0xfedcba98u, false, false));
    v = kq_dpp_add<0x168>(v);
    v = kq_dpp_add<0x164>(v);
    v = kq_dpp_add<0x04E>(v);
    v = kq_dpp_add<0x0B1>(v);
    return v;
}


template <int KIND, int NC, int ROWS, bool FULL>
__global__ void __launch_bounds__(128) kq_multi_k(const char* __restrict__ w, const char* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    constexpr int BLK = KIND == 4 ? 144 : KIND == 5 ? 176 : 210;
    constexpr int T = KIND == 6 ? 32 : 16;
    constexpr int BPI = KIND == 6 ? 4 : 8;
    const int nb = n_in / 256;
    const int tid = 32 * static_cast<int>(threadIdx.y) + static_cast<int>(threadIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int row0 = ROWS * static_cast<int>(blockIdx.x);
    const uint32_t xs = static_cast<uint32_t>(n_in / 32) * 36u;
    const uint32_t rowb = static_cast<uint32_t>(nb) * BLK;
    const char* wbase = w + static_cast<size_t>(row0) * rowb;
    float acc[NC][ROWS];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[c][r] = 0.f;

    if constexpr (KIND != 6) {
        const int g = lane & 15, bq8 = 2 * (g >> 2), gq = g & 3, j = bq8 >> 1, jm = j & 1;
        const uint32_t hi = static_cast<uint32_t>(-static_cast<int32_t>(j >= 2));
        const uint32_t qs_off = (KIND == 5 ? 48u : 16u) + 16u * bq8 + 4u * gq;
        const uint32_t qh_off = 16u + 4u * gq;
        const uint32_t sc0 = 4u + 2u * jm, sc2 = 4u + 2u * (jm + 2), sc4 = 4u + 2u * (jm + 4);
        const uint32_t ds_in = static_cast<uint32_t>(bq8) * 36u;
        const uint32_t u_in = ds_in + 4u + 4u * gq;
        for (int kbx = tid / T; kbx < nb; kbx += BPI) {
            const uint32_t xo = static_cast<uint32_t>(kbx) * 288u;
            int u[NC][4], sa[NC][2];
            float d8[NC][2];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint32_t o = xo + static_cast<uint32_t>(c) * xs;
                u[c][0] = static_cast<int>(kq_ld32(x, o + u_in));
                u[c][1] = static_cast<int>(kq_ld32(x, o + u_in + 16));
                u[c][2] = static_cast<int>(kq_ld32(x, o + u_in + 36));
                u[c][3] = static_cast<int>(kq_ld32(x, o + u_in + 52));
                d8[c][0] = kq_h2f(kq_ld16(x, o + ds_in));
                d8[c][1] = kq_h2f(kq_ld16(x, o + ds_in + 36));
                sa[c][0] = dp4a_s8(0x01010101, u[c][0], dp4a_s8(0x01010101, u[c][1], 0));
                sa[c][1] = dp4a_s8(0x01010101, u[c][2], dp4a_s8(0x01010101, u[c][3], 0));
            }
            const uint32_t wo = static_cast<uint32_t>(kbx) * BLK;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (FULL || row0 + r < n_out) {
                    const uint32_t wb = wo + static_cast<uint32_t>(r) * rowb;
                    const uint32_t vl0 = kq_ld32(wbase, wb + qs_off), vl1 = kq_ld32(wbase, wb + qs_off + 16);
                    uint32_t vh0 = 0, vh1 = 0;
                    if constexpr (KIND == 5) {
                        vh0 = kq_ld32(wbase, wb + qh_off) >> bq8;
                        vh1 = kq_ld32(wbase, wb + qh_off + 16) >> bq8;
                    }
                    const uint32_t s0 = kq_ld16(wbase, wb + sc0), s2 = kq_ld16(wbase, wb + sc2), s4 = kq_ld16(wbase, wb + sc4);
                    const uint32_t a0 = ((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi);
                    const uint32_t a1 = ((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi);
                    const int scv[2] = {static_cast<int>(a0 & 0xffu), static_cast<int>((a0 >> 8) & 0xffu)};
                    const int mv[2] = {static_cast<int>(a1 & 0xffu), static_cast<int>((a1 >> 8) & 0xffu)};
                    const uint32_t dmw = kq_ld32(wbase, wb);
                    const float dmx = kq_h2f(dmw & 0xffffu), dmy = kq_h2f(dmw >> 16);
                    int v0i[2], v1i[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint32_t l0 = (vl0 >> (4 * i)) & 0x0f0f0f0fu, l1 = (vl1 >> (4 * i)) & 0x0f0f0f0fu;
                        if constexpr (KIND == 5) {
                            v0i[i] = static_cast<int>(l0 | (((vh0 >> i) << 4) & 0x10101010u));
                            v1i[i] = static_cast<int>(l1 | (((vh1 >> i) << 4) & 0x10101010u));
                        } else {
                            v0i[i] = static_cast<int>(l0);
                            v1i[i] = static_cast<int>(l1);
                        }
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int dot1a = dp4a_s8(v0i[0], u[c][0], dp4a_s8(v1i[0], u[c][1], 0));
                        const int dot1b = dp4a_s8(v0i[1], u[c][2], dp4a_s8(v1i[1], u[c][3], 0));
                        const float sd = d8[c][0] * static_cast<float>(__mul24(dot1a, scv[0])) + d8[c][1] * static_cast<float>(__mul24(dot1b, scv[1]));
                        const float sm = d8[c][0] * static_cast<float>(__mul24(sa[c][0], mv[0])) + d8[c][1] * static_cast<float>(__mul24(sa[c][1], mv[1]));
                        acc[c][r] += dmx * sd - dmy * sm;
                    }
                }
            }
        }
    } else {
        const int iqs = lane;
        const int bq8 = 4 * (iqs / 16) + (iqs % 16) / 8;
        const uint32_t sc_off = 192u + 8u * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const uint32_t vl_off = 4u * iqs;
        const uint32_t vh_off = 128u + 4u * (8 * (iqs / 16) + iqs % 8);
        const uint32_t ds_in = static_cast<uint32_t>(bq8) * 36u;
        const uint32_t u_in = ds_in + 4u + 4u * (iqs % 8);
        for (int kbx = tid / T; kbx < nb; kbx += BPI) {
            const uint32_t xo = static_cast<uint32_t>(kbx) * 288u;
            int u[NC][2];
            float d8[NC][2];
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                const uint32_t o = xo + static_cast<uint32_t>(c) * xs;
                u[c][0] = static_cast<int>(kq_ld32(x, o + u_in));
                u[c][1] = static_cast<int>(kq_ld32(x, o + u_in + 72));
                d8[c][0] = kq_h2f(kq_ld16(x, o + ds_in));
                d8[c][1] = kq_h2f(kq_ld16(x, o + ds_in + 72));
            }
            const uint32_t wo = static_cast<uint32_t>(kbx) * BLK;
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                if (FULL || row0 + r < n_out) {
                    const uint32_t wb = wo + static_cast<uint32_t>(r) * rowb;
                    const uint32_t vl = kq_ld16(wbase, wb + vl_off) | (kq_ld16(wbase, wb + vl_off + 2) << 16);
                    const uint32_t vh = (kq_ld16(wbase, wb + vh_off) | (kq_ld16(wbase, wb + vh_off + 2) << 16)) >> vh_shift;
                    const int s0 = kq_ld8s(wbase, wb + sc_off), s1 = kq_ld8s(wbase, wb + sc_off + 4);
                    const float d = kq_h2f(kq_ld16(wbase, wb + 208));
                    int vi[2];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const uint32_t vil = (vl >> (4 * i)) & 0x0f0f0f0fu;
                        const uint32_t vih = ((vh >> (4 * i)) << 4) & 0x30303030u;
                        vi[i] = static_cast<int>(__vsubss4(vil | vih, 0x20202020u));
                    }
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const float t0 = d8[c][0] * static_cast<float>(__mul24(dp4a_s8(vi[0], u[c][0], 0), s0));
                        const float t1 = d8[c][1] * static_cast<float>(__mul24(dp4a_s8(vi[1], u[c][1], 0), s1));
                        acc[c][r] += d * (t0 + t1);
                    }
                }
            }
        }
    }
    __shared__ float partial[3][NC][ROWS][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < ROWS; ++r) partial[threadIdx.y - 1][c][r][lane] = acc[c][r];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int l = 0; l < 3; ++l) acc[c][r] += partial[l][c][r][lane];
            acc[c][r] = kq_warp_sum(acc[c][r]);
        }
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
            if (lane == r && (FULL || row0 + r < n_out)) y[static_cast<size_t>(c) * n_out + row0 + r] = acc[c][r];
}

template <int KIND, int NC, int ROWS>
static void kq_launch(const void* w, const void* x, float* y, int n_in, int n_out, hipStream_t s) {
    const unsigned blocks = static_cast<unsigned>((n_out + ROWS - 1) / ROWS);
    if (n_out % ROWS == 0) kq_multi_k<KIND, NC, ROWS, true><<<dim3(blocks), dim3(32, 4), 0, s>>>(static_cast<const char*>(w), static_cast<const char*>(x), y, n_in, n_out);
    else kq_multi_k<KIND, NC, ROWS, false><<<dim3(blocks), dim3(32, 4), 0, s>>>(static_cast<const char*>(w), static_cast<const char*>(x), y, n_in, n_out);
}
template <int KIND, int NC>
static void kq_launch_rows(int rows, const void* w, const void* x, float* y, int n_in, int n_out, hipStream_t s) {
    if (rows == 4) kq_launch<KIND, NC, 4>(w, x, y, n_in, n_out, s);
    else if (rows == 1) kq_launch<KIND, NC, 1>(w, x, y, n_in, n_out, s);
    else kq_launch<KIND, NC, 2>(w, x, y, n_in, n_out, s);
}


template <int NC, int ROWS, bool FULL>
__global__ void __launch_bounds__(128) q80_multi_k(const char* __restrict__ w, const char* __restrict__ x, float* __restrict__ y, int n_in, int n_out) {
    const int bpr = n_in / 32;
    const int tid = 32 * static_cast<int>(threadIdx.y) + static_cast<int>(threadIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    const int row0 = ROWS * static_cast<int>(blockIdx.x);
    const uint32_t xs = static_cast<uint32_t>(bpr) * 36u;
    const uint32_t rowb = static_cast<uint32_t>(bpr) * 34u;
    const char* wbase = w + static_cast<size_t>(row0) * rowb;
    const int kbx0 = tid >> 2;
    const uint32_t kqs = static_cast<uint32_t>(2 * (tid & 3));
    float acc[NC][ROWS];
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) acc[c][r] = 0.f;

    for (int kbx = kbx0; kbx < bpr; kbx += 32) {
        const uint32_t xo = static_cast<uint32_t>(kbx) * 36u;
        int u[NC][2];
        float d8[NC];
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const uint32_t o = xo + static_cast<uint32_t>(c) * xs;
            u[c][0] = static_cast<int>(kq_ld32(x, o + 4u + 4u * kqs));
            u[c][1] = static_cast<int>(kq_ld32(x, o + 8u + 4u * kqs));
            d8[c] = kq_h2f(kq_ld16(x, o));
        }
        const uint32_t wo = static_cast<uint32_t>(kbx) * 34u;
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            if (FULL || row0 + r < n_out) {
                const uint32_t wb = wo + static_cast<uint32_t>(r) * rowb;
                const float d0 = kq_h2f(kq_ld16(wbase, wb));
                const int v0 = static_cast<int>(kq_ld16(wbase, wb + 2u + 4u * kqs) | (kq_ld16(wbase, wb + 4u + 4u * kqs) << 16));
                const int v1 = static_cast<int>(kq_ld16(wbase, wb + 6u + 4u * kqs) | (kq_ld16(wbase, wb + 8u + 4u * kqs) << 16));
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    int sumi = dp4a_s8(v0, u[c][0], 0);
                    sumi = dp4a_s8(v1, u[c][1], sumi);
                    acc[c][r] += d0 * d8[c] * static_cast<float>(sumi);
                }
            }
        }
    }
    __shared__ float partial[3][NC][ROWS][32];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int c = 0; c < NC; ++c)
#pragma unroll
            for (int r = 0; r < ROWS; ++r) partial[threadIdx.y - 1][c][r][lane] = acc[c][r];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
#pragma unroll
            for (int l = 0; l < 3; ++l) acc[c][r] += partial[l][c][r][lane];
            acc[c][r] = kq_warp_sum(acc[c][r]);
        }
#pragma unroll
    for (int c = 0; c < NC; ++c)
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
            if (lane == r && (FULL || row0 + r < n_out)) y[static_cast<size_t>(c) * n_out + row0 + r] = acc[c][r];
}

template <int NC, int ROWS>
static void q80_launch(const void* w, const void* x, float* y, int n_in, int n_out, hipStream_t s) {
    const unsigned blocks = static_cast<unsigned>((n_out + ROWS - 1) / ROWS);
    if (n_out % ROWS == 0) q80_multi_k<NC, ROWS, true><<<dim3(blocks), dim3(32, 4), 0, s>>>(static_cast<const char*>(w), static_cast<const char*>(x), y, n_in, n_out);
    else q80_multi_k<NC, ROWS, false><<<dim3(blocks), dim3(32, 4), 0, s>>>(static_cast<const char*>(w), static_cast<const char*>(x), y, n_in, n_out);
}
template <int NC>
static void q80_launch_rows(int rows, const void* w, const void* x, float* y, int n_in, int n_out, hipStream_t s) {
    if (rows == 4) q80_launch<NC, 4>(w, x, y, n_in, n_out, s);
    else if (rows == 1) q80_launch<NC, 1>(w, x, y, n_in, n_out, s);
    else q80_launch<NC, 2>(w, x, y, n_in, n_out, s);
}

__device__ constexpr int8_t kIq4nlValues[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__global__ void __launch_bounds__(32) embed_rows_k(int ty, const std::uint8_t* __restrict__ table, std::size_t row_bytes,
                                                   const std::int32_t* __restrict__ tokens, std::int64_t n_embd, float* __restrict__ out) {
    const int t = blockIdx.y;
    const std::int64_t ibs = blockIdx.x;
    const int tid = threadIdx.x;
    const std::uint8_t* row = table + static_cast<std::size_t>(tokens[t]) * row_bytes;
    float* yy = out + static_cast<std::size_t>(t) * n_embd + ibs * 256;
    switch (ty) {
        case 23: {
            const IQ4XSBlk* x = reinterpret_cast<const IQ4XSBlk*>(row) + ibs;
            const int il = tid / 8, ib = tid % 8;
            float* y = yy + 32 * ib + 4 * il;
            const std::uint8_t* q4 = x->qs + 16 * ib + 4 * il;
            const float d = __half2float(x->d) * static_cast<float>((((x->scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((x->scales_h >> (2 * ib)) & 3) << 4)) - 32);
            for (int j = 0; j < 4; ++j) {
                y[j + 0] = d * static_cast<float>(kIq4nlValues[q4[j] & 0xf]);
                y[j + 16] = d * static_cast<float>(kIq4nlValues[q4[j] >> 4]);
            }
            break;
        }
        case 14: {
            const char* b = reinterpret_cast<const char*>(row) + ibs * 210;
            const float d = kq_h2f(kq_ld16(b, 208));
            for (int tt = tid; tt < 64; tt += 32) {
                const int ip = tt / 32, il = tt % 32, is = 8 * ip + il / 16;
                float* y = yy + 128 * ip + il;
                const std::uint8_t* ql = reinterpret_cast<const std::uint8_t*>(b) + 64 * ip + il;
                const std::uint8_t qh = reinterpret_cast<const std::uint8_t*>(b + 128)[32 * ip + il];
                const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(b + 192) + is;
                y[0] = d * sc[0] * static_cast<float>(static_cast<std::int8_t>((ql[0] & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
                y[32] = d * sc[2] * static_cast<float>(static_cast<std::int8_t>((ql[32] & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
                y[64] = d * sc[4] * static_cast<float>(static_cast<std::int8_t>((ql[0] >> 4) | (((qh >> 4) & 3) << 4)) - 32);
                y[96] = d * sc[6] * static_cast<float>(static_cast<std::int8_t>((ql[32] >> 4) | (((qh >> 6) & 3) << 4)) - 32);
            }
            break;
        }
        case 12: {
            const char* b = reinterpret_cast<const char*>(row) + ibs * 144;
            const int il = tid / 8, ir = tid % 8, is = 2 * il;
            float* y = yy + 64 * il + 4 * ir;
            const std::uint32_t dmw = kq_ld32(b, 0);
            const float dall = kq_h2f(dmw & 0xffffu), dmin = kq_h2f(dmw >> 16);
            const std::uint8_t* sc_p = reinterpret_cast<const std::uint8_t*>(b + 4);
            const std::uint8_t* q = reinterpret_cast<const std::uint8_t*>(b + 16) + 32 * il + 4 * ir;
            auto get_sm = [&](int j, std::uint8_t& d_out, std::uint8_t& m_out) {
                if (j < 4) { d_out = sc_p[j] & 63; m_out = sc_p[j + 4] & 63; }
                else { d_out = (sc_p[j + 4] & 0xF) | ((sc_p[j - 4] >> 6) << 4); m_out = (sc_p[j + 4] >> 4) | ((sc_p[j - 0] >> 6) << 4); }
            };
            std::uint8_t sc, m;
            get_sm(is + 0, sc, m); const float d1 = dall * sc, m1 = dmin * m;
            get_sm(is + 1, sc, m); const float d2 = dall * sc, m2 = dmin * m;
            for (int l = 0; l < 4; ++l) {
                y[l + 0] = d1 * (q[l] & 0xF) - m1;
                y[l + 32] = d2 * (q[l] >> 4) - m2;
            }
            break;
        }
        case 13: {
            const char* b = reinterpret_cast<const char*>(row) + ibs * 176;
            const std::uint32_t dmw = kq_ld32(b, 0);
            const float dall = kq_h2f(dmw & 0xffffu), dmin = kq_h2f(dmw >> 16);
            const std::uint8_t* sc_p = reinterpret_cast<const std::uint8_t*>(b + 4);
            auto get_sm = [&](int j, std::uint8_t& d_out, std::uint8_t& m_out) {
                if (j < 4) { d_out = sc_p[j] & 63; m_out = sc_p[j + 4] & 63; }
                else { d_out = (sc_p[j + 4] & 0xF) | ((sc_p[j - 4] >> 6) << 4); m_out = (sc_p[j + 4] >> 4) | ((sc_p[j - 0] >> 6) << 4); }
            };
            for (int tt = tid; tt < 64; tt += 32) {
                const int il = tt / 16, ir = tt % 16, is = 2 * il;
                float* y = yy + 64 * il + 2 * ir;
                const std::uint8_t* ql = reinterpret_cast<const std::uint8_t*>(b + 48) + 32 * il + 2 * ir;
                const std::uint8_t* qh = reinterpret_cast<const std::uint8_t*>(b + 16) + 2 * ir;
                std::uint8_t sc, m;
                get_sm(is + 0, sc, m); const float d1 = dall * sc, m1 = dmin * m;
                get_sm(is + 1, sc, m); const float d2 = dall * sc, m2 = dmin * m;
                std::uint8_t hm = static_cast<std::uint8_t>(1 << (2 * il));
                y[0] = d1 * ((ql[0] & 0xF) + (qh[0] & hm ? 16 : 0)) - m1;
                y[1] = d1 * ((ql[1] & 0xF) + (qh[1] & hm ? 16 : 0)) - m1;
                hm <<= 1;
                y[32] = d2 * ((ql[0] >> 4) + (qh[0] & hm ? 16 : 0)) - m2;
                y[33] = d2 * ((ql[1] >> 4) + (qh[1] & hm ? 16 : 0)) - m2;
            }
            break;
        }
        case 8: {
            const int ib = tid % 8, il = tid / 8;
            const char* b = reinterpret_cast<const char*>(row) + (ibs * 8 + ib) * 34;
            const float d = kq_h2f(kq_ld16(b, 0));
            const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(b + 2) + 8 * il;
            float* y = yy + 32 * ib + 8 * il;
            for (int j = 0; j < 8; ++j) y[j] = static_cast<float>(qs[j]) * d;
            break;
        }
        case 30: {
            const std::uint16_t* x = reinterpret_cast<const std::uint16_t*>(row) + ibs * 256 + tid * 8;
            for (int j = 0; j < 8; ++j) yy[tid * 8 + j] = __uint_as_float(static_cast<std::uint32_t>(x[j]) << 16);
            break;
        }
        default: break;
    }
}

}


bool dense_kquant_mmvq(int type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int T, hipStream_t s) {
    return dense_kquant_mmvq_rows(0, type, weights, x_q8_1, y, n_in, n_out, T, s);
}

#if defined(STARLIGHT_FN_GFX1100)
#define KQ_MIN_T 1
#else
#define KQ_MIN_T 2
#endif
bool dense_kquant_mmvq_rows(int rows_req, int type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int T, hipStream_t s) {
#if defined(STARLIGHT_FN_GFX1100)
    if ((type != 12 && type != 13 && type != 14) || T < KQ_MIN_T || n_in <= 0 || (n_in % 256) || n_out <= 0) return false;
#else
    if ((type != 12 && type != 13 && type != 14) || T < KQ_MIN_T || T > 4 || n_in <= 0 || (n_in % 256) || n_out <= 0) return false;
#endif
    const auto aligned = [](const void* p, std::uintptr_t a) { return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0; };
    if (!aligned(weights, type == 14 ? 2 : 4) || !aligned(x_q8_1, 4)) return false;
    static const int forced = [] { const char* e = std::getenv("STARLIGHT_FN_KQ_ROWS"); return e ? std::atoi(e) : 0; }();
#if defined(STARLIGHT_FN_GFX1100)
    int rows = rows_req > 0 ? rows_req : forced > 0 ? forced : (n_out >= 8192 ? 4 : ((type == 14 && n_out >= 6144) ? 4 : 2));
#else
    int rows = rows_req > 0 ? rows_req : forced > 0 ? forced : ((type == 14 && n_out >= 8192) ? 4 : 2);
#endif
    if (rows_req <= 0 && forced <= 0) {
#if defined(STARLIGHT_FN_GFX1100)
        const auto bad = [&](int r) { const int b = (n_out + r - 1) / r; return b == 768 || b == 1536; };
#else
        const auto bad = [&](int r) { const int b = (n_out + r - 1) / r; return b == 512 || b == 1024; };
#endif
        for (const int alt : {rows, 2, 4, 1})
            if (!bad(alt)) { rows = alt; break; }
    }
#if defined(STARLIGHT_FN_GFX1100)
    const std::size_t x_col_bytes = static_cast<std::size_t>(n_in / 32) * 36u;
    for (int c0 = 0; c0 < T; c0 += 4) {
        const int tc = std::min(4, T - c0);
        const void* xc = static_cast<const char*>(x_q8_1) + static_cast<std::size_t>(c0) * x_col_bytes;
        float* yc = y + static_cast<std::size_t>(c0) * n_out;
#define KQ_CASE(KIND, NC) kq_launch_rows<KIND, NC>(rows, weights, xc, yc, n_in, n_out, s)
        switch (type) {
            case 12: if (tc == 1) KQ_CASE(4, 1); else if (tc == 2) KQ_CASE(4, 2); else if (tc == 3) KQ_CASE(4, 3); else KQ_CASE(4, 4); break;
            case 13: if (tc == 1) KQ_CASE(5, 1); else if (tc == 2) KQ_CASE(5, 2); else if (tc == 3) KQ_CASE(5, 3); else KQ_CASE(5, 4); break;
            default: if (tc == 1) KQ_CASE(6, 1); else if (tc == 2) KQ_CASE(6, 2); else if (tc == 3) KQ_CASE(6, 3); else KQ_CASE(6, 4); break;
        }
#undef KQ_CASE
    }
    return true;
#else
#define KQ_CASE(KIND, NC) kq_launch_rows<KIND, NC>(rows, weights, x_q8_1, y, n_in, n_out, s)
    switch (type) {
#define KQ_ONE(KIND)
        case 12: KQ_ONE(4) if (T == 2) KQ_CASE(4, 2); else if (T == 3) KQ_CASE(4, 3); else KQ_CASE(4, 4); break;
        case 13: KQ_ONE(5) if (T == 2) KQ_CASE(5, 2); else if (T == 3) KQ_CASE(5, 3); else KQ_CASE(5, 4); break;
        default: KQ_ONE(6) if (T == 2) KQ_CASE(6, 2); else if (T == 3) KQ_CASE(6, 3); else KQ_CASE(6, 4); break;
    }
#undef KQ_ONE
#undef KQ_CASE
    return true;
#endif
}

bool dense_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int T, hipStream_t s) {
    if (T < 1 || n_in <= 0 || (n_in & 31) || n_out <= 0) return false;
    const auto aligned = [](const void* p, std::uintptr_t a) { return (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0; };
    if (!aligned(weights, 2) || !aligned(x_q8_1, 4)) return false;
    const int rows = (n_in <= 1024) ? 4 : 2;
    const std::size_t x_col_bytes = static_cast<std::size_t>(n_in / 32) * 36u;
    for (int c0 = 0; c0 < T; c0 += 4) {
        const int tc = std::min(4, T - c0);
        const void* xc = static_cast<const char*>(x_q8_1) + static_cast<std::size_t>(c0) * x_col_bytes;
        float* yc = y + static_cast<std::size_t>(c0) * n_out;
        if (tc == 1) q80_launch_rows<1>(rows, weights, xc, yc, n_in, n_out, s);
        else if (tc == 2) q80_launch_rows<2>(rows, weights, xc, yc, n_in, n_out, s);
        else if (tc == 3) q80_launch_rows<3>(rows, weights, xc, yc, n_in, n_out, s);
        else q80_launch_rows<4>(rows, weights, xc, yc, n_in, n_out, s);
    }
    return true;
}

bool embed_rows(int type, const void* table, std::size_t row_bytes, const std::int32_t* tokens, std::int64_t n_tok, std::int64_t n_embd, float* out, hipStream_t s) {
    if (n_tok <= 0) return true;
    if (n_embd <= 0 || (n_embd % 256) != 0) return false;
    if (type != 23 && type != 14 && type != 12 && type != 13 && type != 8 && type != 30) return false;
    embed_rows_k<<<dim3(static_cast<unsigned>(n_embd / 256), static_cast<unsigned>(n_tok)), 32, 0, s>>>(
        type, static_cast<const std::uint8_t*>(table), row_bytes, tokens, n_embd, out);
    return true;
}

bool dense_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int T, hipStream_t s) {
    if (n_in != 2560 || n_out <= 0 || T < 1 || T > 8) return false;
    const auto* w = static_cast<const IQ4XSBlk*>(weights);
    const auto* x = static_cast<const Q81Blk*>(x_q8_1);
    const dim3 g((n_out + 7) / 8);
    switch (T) {
        case 1: dense_iq4_xs_2560_k<1><<<g, 128, 0, s>>>(w, x, y, n_out); break;
        case 2: dense_iq4_xs_2560_k<2><<<g, 128, 0, s>>>(w, x, y, n_out); break;
        case 3: dense_iq4_xs_2560_k<3><<<g, 128, 0, s>>>(w, x, y, n_out); break;
        case 4: dense_iq4_xs_2560_k<4><<<g, 128, 0, s>>>(w, x, y, n_out); break;
        case 5: dense_iq4_xs_2560_k<5><<<g, 128, 0, s>>>(w, x, y, n_out); break;
        case 6: dense_iq4_xs_2560_k<6><<<g, 128, 0, s>>>(w, x, y, n_out); break;
        case 7: dense_iq4_xs_2560_k<7><<<g, 128, 0, s>>>(w, x, y, n_out); break;
        case 8: dense_iq4_xs_2560_k<8><<<g, 128, 0, s>>>(w, x, y, n_out); break;
    }
    return true;
}

bool dense_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int T, hipStream_t s) {
    if (n_in <= 0 || (n_in & 31) || n_in / 32 > 64 || n_out <= 0 || T < 1 || T > 8) return false;
    static const int rpw = [] { const char* e = std::getenv("STARLIGHT_FN_IQ4NL_RPW"); return (e && e[0] == '2') ? 2 : 1; }();
    const auto* w = static_cast<const IQ4NLBlk*>(weights);
    const auto* x = static_cast<const Q81Blk*>(x_q8_1);
    const int bpr = n_in / 32;
#define IQ4NL_CASE(N)                                                                                                     \
    case N:                                                                                                               \
        if (rpw == 2) dense_iq4nl_k<N, 2><<<dim3((n_out + 7) / 8), 128, 0, s>>>(w, x, y, bpr, n_out);                    \
        else dense_iq4nl_k<N, 1><<<dim3((n_out + 3) / 4), 128, 0, s>>>(w, x, y, bpr, n_out);                             \
        break;
    switch (T) {
        IQ4NL_CASE(1) IQ4NL_CASE(2) IQ4NL_CASE(3) IQ4NL_CASE(4) IQ4NL_CASE(5) IQ4NL_CASE(6) IQ4NL_CASE(7) IQ4NL_CASE(8)
    }
#undef IQ4NL_CASE
    return true;
}

bool dense_gemv_bf16_2560(const std::uint16_t* W, const float* x, float* y, int n_out, int T, hipStream_t s) {
    if (n_out <= 0 || T < 1 || T > 8) return false;
    gemv2560_k<<<dim3((n_out + 3) / 4, T), 128, 0, s>>>(W, x, y, n_out);
    return true;
}

bool dense_gemv_bf16_2560_mc(const std::uint16_t* W, const float* x, float* y, int n_out, int T, hipStream_t s) {
    if (n_out <= 0 || T < 1 || T > 8) return false;
    gemv2560_mc_k<<<dim3((n_out + 3) / 4), 128, 0, s>>>(W, x, y, n_out, T);
    return true;
}

bool dense_gemv_bf16_x2_2560(const std::uint16_t* W0, const std::uint16_t* W1, const float* x, float* y0, float* y1, int n0, int n1, int T, hipStream_t s) {
    if (n0 <= 0 || n1 <= 0 || T < 1 || T > 8) return false;
    gemv2560_x2_k<<<dim3((n0 + n1 + 3) / 4, T), 128, 0, s>>>(W0, W1, x, y0, y1, n0, n1);
    return true;
}

void gdn_alpha_beta_fused_bf16(const std::uint16_t* Wa, const std::uint16_t* Wb, const float* x,
                               float* ga, float* gb, int D, int Hv, int T, hipStream_t s) {
    gdn_alpha_beta_fused_k<<<(2 * Hv + 3) / 4, 128, 0, s>>>(Wa, Wb, x, ga, gb, D, Hv, T);
}


void gdn_step_io(const float* S_in, float* S_out, const float* qkv_conv, const float* g, const float* beta, float* out, int T, int n_k, int n_v, bool modulo_pairing, hipStream_t s) {
    if (T < 1) std::abort();
    gdn_step_io_k<<<n_v * 4, 32, 0, s>>>(S_in, S_out, qkv_conv, g, beta, out, T, n_k, n_v, modulo_pairing ? 1 : 0);
}

void gdn_step_io_batch(const unsigned long long* tbl, int n_layers, int T, int n_k, int n_v, bool modulo_pairing, hipStream_t s) {
    if (T < 1 || n_layers < 1) std::abort();
    gdn_step_io_tbl_k<<<dim3(n_v * 4, n_layers), 32, 0, s>>>(tbl, T, n_k, n_v, modulo_pairing ? 1 : 0);
}

void hist_replay_batch(const unsigned long long* tbl, int n_layers, int Tm, int C, int H, hipStream_t s) {
    if (n_layers < 1) std::abort();
    hist_replay_tbl_k<<<dim3((C + 255) / 256, n_layers), 256, 0, s>>>(tbl, Tm, C, H);
}

bool moe_combine_inject_abl(const float* rows, const float* w, const float* sgl, const float* shared, float* x, const float* inj, const float* r, int T, int K, int D, hipStream_t s) {
    if (T < 1 || K < 1 || K > 16 || (D & 127) || D / 4 > 1024) return false;
    moe_combine_inject_abl4_k<<<T, D / 4, 0, s>>>(rows, w, sgl, shared, x, inj, r, K, D);
    return true;
}

void copy_batch(const unsigned long long* table, int n, std::size_t max_bytes, hipStream_t s) {
    if (n < 1 || max_bytes < 16) return;
    const unsigned gx = static_cast<unsigned>(std::min<std::size_t>(32, (max_bytes / 16 + 255) / 256));
    copy_batch_k<<<dim3(gx, static_cast<unsigned>(n)), 256, 0, s>>>(table);
}

void router_topk_fast(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, hipStream_t s, std::int32_t* ids_host, std::int32_t ids_tag) {
    router_topk_fast_k<<<T, 256, 0, s>>>(logits, ids, w, n_exp, K, ids_host, ids_tag);
}

bool router_topk_wave(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, hipStream_t s, std::int32_t* ids_host, std::int32_t ids_tag, bool fence) {
    if (n_exp > 512 || (n_exp & 15) || K < 1 || K > 16 || T < 1) return false;
    router_topk_wave_k<<<T, 32, 0, s>>>(logits, ids, w, n_exp, K, ids_host, ids_tag, fence ? 1 : 0);
    return true;
}

bool router_topk_wave_car(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, hipStream_t s, std::int32_t* ids_host, std::int32_t ids_tag, const std::uint32_t* res_bits, float beta, int keep, unsigned long long* stat, int conf) {
    if (n_exp != 512 || K < 1 || K > 16 || T < 1 || !res_bits) return false;
    ResBits rb;
    for (int i = 0; i < 16; ++i) rb.w[i] = res_bits[i];
    router_topk_wave_car_k<<<T, 32, 0, s>>>(logits, ids, w, n_exp, K, ids_host, ids_tag, 0, rb, beta, keep < 0 ? 0 : keep, stat, conf);
    return true;
}


bool router_gemv_topk(const std::uint16_t* W0, const std::uint16_t* W1, const float* x, float* y0, float* y1, int n0, int n1, int T, std::int32_t* ids, float* w, int K, hipStream_t s,
                      std::int32_t* ids_host, std::int32_t ids_tag, const std::uint32_t* res_bits, float beta, int keep, unsigned long long* stat, int conf, unsigned* done) {
    if (n0 != 512 || n1 < 0 || (n1 > 0 && (!W1 || !y1)) || T < 1 || T > 8 || K < 1 || K > 16 || !done) return false;
    ResBits rb;
    if (res_bits) {
        for (int i = 0; i < 16; ++i) rb.w[i] = res_bits[i];
        if (keep < 0) keep = 0;
    } else {
        for (int i = 0; i < 16; ++i) rb.w[i] = 0u;
        beta = 1.f;
        keep = K;
    }
    const dim3 grid(static_cast<unsigned>((n0 + n1 + 3) / 4), static_cast<unsigned>(T));
    if (n1 > 0) router_gemv_topk_k<true><<<grid, 128, 0, s>>>(W0, W1, x, y0, y1, n0, n1, ids, w, K, ids_host, ids_tag, rb, beta, keep, stat, conf, done);
    else router_gemv_topk_k<false><<<grid, 128, 0, s>>>(W0, nullptr, x, y0, nullptr, n0, 0, ids, w, K, ids_host, ids_tag, rb, beta, keep, stat, conf, done);
    return true;
}

}
