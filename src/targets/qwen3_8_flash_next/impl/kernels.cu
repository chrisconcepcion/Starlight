#include "kernels.h"

#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace starlight::flash_next::k {

#if defined(__HIP_PLATFORM_AMD__)
#define FN_WAVE_BARRIER() __builtin_amdgcn_wave_barrier()
#define FN_SCHED_BARRIER(mask) __builtin_amdgcn_sched_barrier(mask)
#else
#define FN_WAVE_BARRIER() __syncwarp()
#define FN_SCHED_BARRIER(mask) ((void) 0)
#endif

#define FN_CHECK(call)                                                                                      \
    do {                                                                                                     \
        cudaError_t e_ = (call);                                                                             \
        if (e_ != cudaSuccess) {                                                                             \
            std::fprintf(stderr, "flash_next kernel error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
            std::abort();                                                                                    \
        }                                                                                                    \
    } while (0)

namespace {

template <class K>
size_t lds_static_bytes(K kernel) {
#if defined(__HIP_PLATFORM_AMD__)
    (void) kernel;
    return 0;
#else
    cudaFuncAttributes fa{};
    FN_CHECK(cudaFuncGetAttributes(&fa, kernel));
    return fa.sharedSizeBytes;
#endif
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* sm) {
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    v = warp_sum(v);
    if (l == 0) sm[w] = v;
    __syncthreads();
    float r = 0.f;
    for (int i = 0; i < nw; ++i) r += sm[i];
    __syncthreads();
    return r;
}
__device__ __forceinline__ float block_max(float v, float* sm) {
    const int w = threadIdx.x >> 5, l = threadIdx.x & 31, nw = blockDim.x >> 5;
    v = warp_max(v);
    if (l == 0) sm[w] = v;
    __syncthreads();
    float r = sm[0];
    for (int i = 1; i < nw; ++i) r = fmaxf(r, sm[i]);
    __syncthreads();
    return r;
}

template <int ACT>
__device__ __forceinline__ float apply_act(float v) {
    if (ACT == 1) return v / (1.f + expf(-v));
    if (ACT == 2) return 1.f / (1.f + expf(-v));
    if (ACT == 3) return 2.f / (1.f + expf(-v));
    return v;
}
__device__ __forceinline__ float sigmoidf_(float v) { return 1.f / (1.f + expf(-v)); }
__device__ __forceinline__ float siluf_(float v) { return v / (1.f + expf(-v)); }

__device__ __forceinline__ float bf_lo(uint32_t u) { return __uint_as_float(u << 16); }
__device__ __forceinline__ float bf_hi(uint32_t u) { return __uint_as_float(u & 0xffff0000u); }

template <int ACT>
__global__ void __launch_bounds__(128) gemv_bf16_k(const uint16_t* __restrict__ W, const float* __restrict__ x, float* __restrict__ y, int n_in,
                                                    int n_out, int T, float alpha) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n_out) return;
    float acc[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) acc[t] = 0.f;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t) r * n_in);
    for (int i = lane * 8; i < n_in; i += 256) {
        const uint4 w4 = __ldg(&wr[i >> 3]);
        const float wf[8] = {bf_lo(w4.x), bf_hi(w4.x), bf_lo(w4.y), bf_hi(w4.y), bf_lo(w4.z), bf_hi(w4.z), bf_lo(w4.w), bf_hi(w4.w)};
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < T) {
                const float4 a = *reinterpret_cast<const float4*>(x + (size_t) t * n_in + i);
                const float4 b = *reinterpret_cast<const float4*>(x + (size_t) t * n_in + i + 4);
                float s = acc[t];
                s = fmaf(wf[0], a.x, s);
                s = fmaf(wf[1], a.y, s);
                s = fmaf(wf[2], a.z, s);
                s = fmaf(wf[3], a.w, s);
                s = fmaf(wf[4], b.x, s);
                s = fmaf(wf[5], b.y, s);
                s = fmaf(wf[6], b.z, s);
                s = fmaf(wf[7], b.w, s);
                acc[t] = s;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        if (t < T) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) t * n_out + r] = apply_act<ACT>(alpha * v);
        }
    }
}

__global__ void __launch_bounds__(128) gemv_bf16_x2_k(const uint16_t* __restrict__ W0, const uint16_t* __restrict__ W1, const float* __restrict__ x, float* __restrict__ y0,
                                                       float* __restrict__ y1, int n_in, int n0, int n1, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n0 + n1) return;
    const bool second = r >= n0;
    const int row = second ? r - n0 : r;
    const int n_out = second ? n1 : n0;
    const uint16_t* W = second ? W1 : W0;
    float* y = second ? y1 : y0;
    float acc[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) acc[t] = 0.f;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t) row * n_in);
    for (int i = lane * 8; i < n_in; i += 256) {
        const uint4 w4 = __ldg(&wr[i >> 3]);
        const float wf[8] = {bf_lo(w4.x), bf_hi(w4.x), bf_lo(w4.y), bf_hi(w4.y), bf_lo(w4.z), bf_hi(w4.z), bf_lo(w4.w), bf_hi(w4.w)};
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < T) {
                const float4 a = *reinterpret_cast<const float4*>(x + (size_t) t * n_in + i);
                const float4 b = *reinterpret_cast<const float4*>(x + (size_t) t * n_in + i + 4);
                float sacc = acc[t];
                sacc = fmaf(wf[0], a.x, sacc);
                sacc = fmaf(wf[1], a.y, sacc);
                sacc = fmaf(wf[2], a.z, sacc);
                sacc = fmaf(wf[3], a.w, sacc);
                sacc = fmaf(wf[4], b.x, sacc);
                sacc = fmaf(wf[5], b.y, sacc);
                sacc = fmaf(wf[6], b.z, sacc);
                sacc = fmaf(wf[7], b.w, sacc);
                acc[t] = sacc;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        if (t < T) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) t * n_out + row] = apply_act<0>(1.f * v);
        }
    }
}

#if !defined(__HIP_PLATFORM_AMD__)
template <int U>
__global__ void __launch_bounds__(128) gemv_bf16_x2p_k(const uint16_t* __restrict__ W0, const uint16_t* __restrict__ W1, const float* __restrict__ x, float* __restrict__ y0,
                                                      float* __restrict__ y1, int n_in, int n0, int n1, int T) {
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 4 + warp;
    if (r >= n0 + n1) return;
    const bool second = r >= n0;
    const int row = second ? r - n0 : r;
    const int n_out = second ? n1 : n0;
    const uint16_t* W = second ? W1 : W0;
    float* y = second ? y1 : y0;
    float acc[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) acc[t] = 0.f;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (size_t) row * n_in);
    for (int i0 = lane * 8; i0 < n_in; i0 += 256 * U) {
        uint4 w4[U];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            const int i = i0 + 256 * u;
            w4[u] = make_uint4(0, 0, 0, 0);
            if (i < n_in) w4[u] = __ldg(&wr[i >> 3]);
        }
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < T) {
                float4 a[U], b[U];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int i = i0 + 256 * u;
                    a[u] = make_float4(0.f, 0.f, 0.f, 0.f);
                    b[u] = a[u];
                    if (i < n_in) {
                        a[u] = *reinterpret_cast<const float4*>(x + (size_t) t * n_in + i);
                        b[u] = *reinterpret_cast<const float4*>(x + (size_t) t * n_in + i + 4);
                    }
                }
                float sacc = acc[t];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    const int i = i0 + 256 * u;
                    if (i < n_in) {
                        sacc = fmaf(bf_lo(w4[u].x), a[u].x, sacc);
                        sacc = fmaf(bf_hi(w4[u].x), a[u].y, sacc);
                        sacc = fmaf(bf_lo(w4[u].y), a[u].z, sacc);
                        sacc = fmaf(bf_hi(w4[u].y), a[u].w, sacc);
                        sacc = fmaf(bf_lo(w4[u].z), b[u].x, sacc);
                        sacc = fmaf(bf_hi(w4[u].z), b[u].y, sacc);
                        sacc = fmaf(bf_lo(w4[u].w), b[u].z, sacc);
                        sacc = fmaf(bf_hi(w4[u].w), b[u].w, sacc);
                    }
                }
                acc[t] = sacc;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        if (t < T) {
            const float v = warp_sum(acc[t]);
            if (lane == 0) y[(size_t) t * n_out + row] = apply_act<0>(1.f * v);
        }
    }
}
#endif

__global__ void __launch_bounds__(256) grouped_rmsnorm_k(const float* __restrict__ x, const float* __restrict__ scale, float* __restrict__ n,
                                                          int n_groups, int group, float eps) {
    __shared__ float sm[8];
    const int g = blockIdx.x, t = blockIdx.y;
    const size_t base = (size_t) t * n_groups * group + (size_t) g * group;
    float ss = 0.f;
    for (int c = threadIdx.x; c < group; c += blockDim.x) {
        const float v = x[base + c];
        ss = fmaf(v, v, ss);
    }
    ss = block_sum(ss, sm);
    const float inv = 1.f / sqrtf(ss / (float) group + eps);
    for (int c = threadIdx.x; c < group; c += blockDim.x) n[base + c] = x[base + c] * inv * scale[(size_t) g * group + c];
}

__global__ void hc_combine_k(const float* __restrict__ g, const float* __restrict__ n, float* __restrict__ mixed, int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) a += g[(size_t) t * 4 * D + (size_t) s * D + c] * n[(size_t) t * 4 * D + (size_t) s * D + c];
    mixed[(size_t) t * D + c] = 0.25f * a;
}

__global__ void hc_inject_k(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, int D) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4 * D) return;
    const int s = i / D, c = i - s * D;
    x[(size_t) t * 4 * D + i] += y[(size_t) t * D + c] * inj[t * 4 + s];
}

__global__ void hc_inject_abl_k(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, const float* __restrict__ r, int D) {
    __shared__ float sm[32];
    const int t = blockIdx.x;
    const float* yt = y + (size_t) t * D;
    float dot = 0.f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) dot = fmaf(yt[c], r[c], dot);
    dot = block_sum(dot, sm);
    for (int i = threadIdx.x; i < 4 * D; i += blockDim.x) {
        const int s = i / D, c = i - s * D;
        x[(size_t) t * 4 * D + i] += (yt[c] - dot * r[c]) * inj[t * 4 + s];
    }
}

__global__ void __launch_bounds__(1024) hc_inject_abl4_k(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, const float* __restrict__ r, int D) {
    __shared__ float sm[32];
#if !defined(__HIP_PLATFORM_AMD__)
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
    const int t = blockIdx.x, c = threadIdx.x, Dq = D >> 2;
    const float4 yv = reinterpret_cast<const float4*>(y + (size_t) t * D)[c];
    const float4 rv = reinterpret_cast<const float4*>(r)[c];
    float4* xt = reinterpret_cast<float4*>(x + (size_t) t * 4 * D);
    float4 xv[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) xv[s] = xt[s * Dq + c];
    float dot = yv.x * rv.x;
    dot = fmaf(yv.y, rv.y, dot);
    dot = fmaf(yv.z, rv.z, dot);
    dot = fmaf(yv.w, rv.w, dot);
    dot = block_sum(dot, sm);
    const float px = yv.x - dot * rv.x, py = yv.y - dot * rv.y, pz = yv.z - dot * rv.z, pw = yv.w - dot * rv.w;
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

__global__ void hc_expand_k(float* __restrict__ x, const float* __restrict__ emb, int D) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4 * D) return;
    x[(size_t) t * 4 * D + i] = emb[(size_t) t * D + (i % D)];
}

constexpr int kHcFusedThreads = 256;
constexpr int kHcRows = 2;

template <int NCH>
__global__ void __launch_bounds__(kHcFusedThreads) hc_down_fused_k(const uint16_t* __restrict__ Wd, const uint16_t* __restrict__ Wi, const float* __restrict__ x,
                                                                   const float* __restrict__ scale, float* __restrict__ a_out, float* __restrict__ inj_out,
                                                                   float* __restrict__ inv_out, int D, int R, float eps, float alpha_d, float alpha_i, int T) {
    const int S = 4 * D;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int down_blocks = R / kHcRows;
    const bool is_inj = static_cast<int>(blockIdx.x) >= down_blocks;
    const uint16_t* wbase = is_inj ? Wi + (size_t) (blockIdx.x - down_blocks) * kHcRows * S : Wd + (size_t) blockIdx.x * kHcRows * S;

    uint4 wv[kHcRows][NCH];
#pragma unroll
    for (int r = 0; r < kHcRows; ++r)
#pragma unroll
        for (int i = 0; i < NCH; ++i) wv[r][i] = __ldcs(reinterpret_cast<const uint4*>(wbase + (size_t) r * S + (size_t) (i * kHcFusedThreads + tid) * 8));

    __shared__ float red[kHcFusedThreads / 32][4];
    __shared__ float inv_s[4];
    __shared__ float red2[kHcFusedThreads / 32][kHcRows];
#pragma unroll 1
    for (int tok = 0; tok < T; ++tok) {
        const float* xt = x + (size_t) tok * S;
        float xv[NCH][8];
        float ss[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int i = 0; i < NCH; ++i) {
            const int e = (i * kHcFusedThreads + tid) * 8;
            const float4 a = *reinterpret_cast<const float4*>(xt + e);
            const float4 b = *reinterpret_cast<const float4*>(xt + e + 4);
            xv[i][0] = a.x; xv[i][1] = a.y; xv[i][2] = a.z; xv[i][3] = a.w;
            xv[i][4] = b.x; xv[i][5] = b.y; xv[i][6] = b.z; xv[i][7] = b.w;
            float q = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) q = fmaf(xv[i][j], xv[i][j], q);
            const int g = e / D;
#pragma unroll
            for (int k = 0; k < 4; ++k) ss[k] += (g == k) ? q : 0.f;
        }
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float v = warp_sum(ss[k]);
            if (lane == 0) red[warp][k] = v;
        }
        __syncthreads();
        if (tid < 4) {
            float sum = 0.f;
            for (int w = 0; w < kHcFusedThreads / 32; ++w) sum += red[w][tid];
            const float inv = 1.f / sqrtf(sum / (float) D + eps);
            inv_s[tid] = inv;
            if (blockIdx.x == 0) inv_out[tok * 4 + tid] = inv;
        }
        __syncthreads();

        float part[kHcRows];
#pragma unroll
        for (int r = 0; r < kHcRows; ++r) part[r] = 0.f;
#pragma unroll
        for (int i = 0; i < NCH; ++i) {
            const int e = (i * kHcFusedThreads + tid) * 8;
            const float inv = inv_s[e / D];
            const float4 sa = __ldg(reinterpret_cast<const float4*>(scale + e));
            const float4 sb = __ldg(reinterpret_cast<const float4*>(scale + e + 4));
            const float n[8] = {xv[i][0] * inv * sa.x, xv[i][1] * inv * sa.y, xv[i][2] * inv * sa.z, xv[i][3] * inv * sa.w,
                                xv[i][4] * inv * sb.x, xv[i][5] * inv * sb.y, xv[i][6] * inv * sb.z, xv[i][7] * inv * sb.w};
#pragma unroll
            for (int r = 0; r < kHcRows; ++r) {
                const uint4 w4 = wv[r][i];
                const float wf[8] = {bf_lo(w4.x), bf_hi(w4.x), bf_lo(w4.y), bf_hi(w4.y), bf_lo(w4.z), bf_hi(w4.z), bf_lo(w4.w), bf_hi(w4.w)};
                float s = part[r];
#pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(wf[j], n[j], s);
                part[r] = s;
            }
        }
#pragma unroll
        for (int r = 0; r < kHcRows; ++r) {
            const float v = warp_sum(part[r]);
            if (lane == 0) red2[warp][r] = v;
        }
        __syncthreads();
        if (tid < kHcRows) {
            float sum = 0.f;
            for (int w = 0; w < kHcFusedThreads / 32; ++w) sum += red2[w][tid];
            if (!is_inj) a_out[(size_t) tok * R + blockIdx.x * kHcRows + tid] = apply_act<1>(alpha_d * sum);
            else inj_out[tok * 4 + (blockIdx.x - down_blocks) * kHcRows + tid] = apply_act<3>(alpha_i * sum);
        }
    }
}

template <int RANK>
__global__ void __launch_bounds__(128) hc_up_combine_k(const uint16_t* __restrict__ Wu, const float* __restrict__ a_in, const float* __restrict__ x,
                                                       const float* __restrict__ scale, const float* __restrict__ inv_in, float* __restrict__ mixed, int D, int T) {
    static_assert(RANK % 64 == 0 && RANK <= 512, "hc_up_combine_k: rank must be a multiple of 64 (8 lanes x 8-element vectors)");
    constexpr int PER = RANK / 8;
    constexpr int NQ = PER / 8;
    extern __shared__ __align__(16) float a_sm[];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c = blockIdx.x * 4 + warp;
    const int s = lane >> 3, j = lane & 7;
    const size_t row = (size_t) s * D + c;
    const uint4* wp = reinterpret_cast<const uint4*>(Wu + row * RANK + (size_t) j * PER);
    uint4 wv[NQ];
#pragma unroll
    for (int q = 0; q < NQ; ++q) wv[q] = __ldcs(wp + q);
    const float sc = __ldg(scale + row);
    for (int i = threadIdx.x; i < T * (RANK / 4); i += blockDim.x) reinterpret_cast<float4*>(a_sm)[i] = reinterpret_cast<const float4*>(a_in)[i];
    __syncthreads();
#pragma unroll 1
    for (int tok = 0; tok < T; ++tok) {
        const float xs = x[(size_t) tok * 4 * D + row], inv = inv_in[tok * 4 + s];
        const float* as = a_sm + tok * RANK;
        float acc = 0.f;
#pragma unroll
        for (int q = 0; q < NQ; ++q) {
            const float4 a0 = *reinterpret_cast<const float4*>(as + j * PER + q * 8);
            const float4 a1 = *reinterpret_cast<const float4*>(as + j * PER + q * 8 + 4);
            acc = fmaf(bf_lo(wv[q].x), a0.x, acc);
            acc = fmaf(bf_hi(wv[q].x), a0.y, acc);
            acc = fmaf(bf_lo(wv[q].y), a0.z, acc);
            acc = fmaf(bf_hi(wv[q].y), a0.w, acc);
            acc = fmaf(bf_lo(wv[q].z), a1.x, acc);
            acc = fmaf(bf_hi(wv[q].z), a1.y, acc);
            acc = fmaf(bf_lo(wv[q].w), a1.z, acc);
            acc = fmaf(bf_hi(wv[q].w), a1.w, acc);
        }
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        float p = apply_act<2>(acc) * (xs * inv * sc);
        p += __shfl_xor_sync(0xffffffffu, p, 8);
        p += __shfl_xor_sync(0xffffffffu, p, 16);
        if (lane == 0) mixed[(size_t) tok * D + c] = 0.25f * p;
    }
}

__global__ void __launch_bounds__(256) hc_cmp_k(const float* __restrict__ mixed, const float* __restrict__ ref, const float* __restrict__ inj, const float* __restrict__ inj_ref,
                                                int D, float* __restrict__ st) {
    __shared__ float sm[8];
    float ra = 0.f, rd = 0.f, sr = 0.f, sd = 0.f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float r = ref[i], d = mixed[i] - r;
        ra = fmaxf(ra, fabsf(r));
        rd = fmaxf(rd, fabsf(d));
        sr = fmaf(r, r, sr);
        sd = fmaf(d, d, sd);
    }
    ra = block_max(ra, sm);
    rd = block_max(rd, sm);
    sr = block_sum(sr, sm);
    sd = block_sum(sd, sm);
    if (threadIdx.x == 0) {
        float ia = 0.f, id = 0.f;
        if (inj)
            for (int i = 0; i < 4; ++i) {
                ia = fmaxf(ia, fabsf(inj_ref[i]));
                id = fmaxf(id, fabsf(inj[i] - inj_ref[i]));
            }
        st[0] = ra; st[1] = rd; st[2] = sr; st[3] = sd; st[4] = ia; st[5] = id;
    }
}

#ifdef __USE_FAST_MATH__
#error "kernels.cu defines the IEEE-exact Q8_1 quantiser: it must not be compiled with --use_fast_math"
#endif

struct Q81Block {
    __half d;
    __half s;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36, "Q8_1 block layout is half2 ds + 32 x int8");

__device__ __forceinline__ float q81_finite(float v) { return fabsf(v) > 65504.0f ? copysignf(65504.0f, v) : v; }

__device__ __forceinline__ void q81_quant_store(Q81Block* __restrict__ y, int i, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q81_finite(__fdiv_rn(amax, 127.0f));
    float q = 0.0f;
    if (amax != 0.0f) q = fminf(127.0f, fmaxf(-127.0f, roundf(__fdiv_rn(xi, d))));
    Q81Block& b = y[i >> 5];
    b.qs[i & 31] = static_cast<int8_t>(q);
    if ((i & 31) == 0) {
        b.d = __float2half(d);
        b.s = __float2half(q81_finite(sum));
    }
}

template <bool kSwiglu>
__global__ void __launch_bounds__(256) quantize_q8_1_k(const float* __restrict__ a, const float* __restrict__ u, Q81Block* __restrict__ y, int n) {
    const int i = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    if (i >= n) return;
    float xi = a[i];
    if (kSwiglu) xi = __fmul_rn(__fdiv_rn(xi, __fadd_rn(1.0f, expf(-xi))), u[i]);
    q81_quant_store(y, i, xi);
}

__device__ __forceinline__ void gdn_conv_l2_body(const float* __restrict__ qkv, const float* __restrict__ cw, float* __restrict__ cs, float* __restrict__ out, int T, int n_k, int hb, int C) {
    __shared__ float sm[4];
    const int j = threadIdx.x;
    const int ch = hb * 128 + j;
    float xs[3 + kMaxT];
    xs[0] = cs[ch * 3 + 0];
    xs[1] = cs[ch * 3 + 1];
    xs[2] = cs[ch * 3 + 2];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) xs[3 + t] = (t < T) ? qkv[(size_t) t * C + ch] : 0.f;
    const float w0 = cw[ch * 4 + 0], w1 = cw[ch * 4 + 1], w2 = cw[ch * 4 + 2], w3 = cw[ch * 4 + 3];
    float y[kMaxT];
#pragma unroll
    for (int t = 0; t < kMaxT; ++t) {
        float a = w0 * xs[t];
        a = fmaf(w1, xs[t + 1], a);
        a = fmaf(w2, xs[t + 2], a);
        a = fmaf(w3, xs[t + 3], a);
        y[t] = siluf_(a);
    }
    {
        float n0 = 0.f, n1 = 0.f, n2 = 0.f;
#pragma unroll
        for (int t = 1; t <= kMaxT; ++t) {
            if (t == T) {
                n0 = xs[t];
                n1 = xs[t + 1];
                n2 = xs[t + 2];
            }
        }
        cs[ch * 3 + 0] = n0;
        cs[ch * 3 + 1] = n1;
        cs[ch * 3 + 2] = n2;
    }
    if (hb < 2 * n_k) {
        const float qscale = (hb < n_k) ? 0.08838834764831845f : 1.f;
#pragma unroll
        for (int t = 0; t < kMaxT; ++t) {
            if (t < T) {
                const float ss = block_sum(y[t] * y[t], sm);
                y[t] = y[t] * (1.f / sqrtf(ss + 1e-6f)) * qscale;
            }
        }
    }
#pragma unroll
    for (int t = 0; t < kMaxT; ++t)
        if (t < T) out[(size_t) t * C + ch] = y[t];
}

__global__ void __launch_bounds__(128) gdn_conv_l2_k(const float* __restrict__ qkv, const float* __restrict__ cw, float* __restrict__ cs, float* __restrict__ out, int T, int n_k) {
    gdn_conv_l2_body(qkv, cw, cs, out, T, n_k, blockIdx.x, gridDim.x * 128);
}

__global__ void gdn_gates_k(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ A, const float* __restrict__ dt,
                            float* __restrict__ g, float* __restrict__ beta, int n_v) {
    const int t = blockIdx.x, h = threadIdx.x;
    if (h >= n_v) return;
    const float x = a[t * n_v + h] + dt[h];
    const float sp = x > 20.f ? x : log1pf(expf(x));
    g[t * n_v + h] = A[h] * sp;
    beta[t * n_v + h] = sigmoidf_(b[t * n_v + h]);
}

__global__ void __launch_bounds__(128) gdn_conv_l2_gates_k(const float* __restrict__ qkv, const float* __restrict__ cw, float* __restrict__ cs, float* __restrict__ out, int T, int n_k,
                                                            const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ A, const float* __restrict__ dt,
                                                            float* __restrict__ g, float* __restrict__ beta, int n_v) {
    const int n_conv = gridDim.x - 1;
    if (blockIdx.x < n_conv) {
        gdn_conv_l2_body(qkv, cw, cs, out, T, n_k, blockIdx.x, n_conv * 128);
        return;
    }
    const int h = threadIdx.x;
    if (h >= n_v) return;
    for (int t = 0; t < T; ++t) {
        const float x = a[t * n_v + h] + dt[h];
        const float sp = x > 20.f ? x : log1pf(expf(x));
        g[t * n_v + h] = A[h] * sp;
        beta[t * n_v + h] = sigmoidf_(b[t * n_v + h]);
    }
}

__global__ void __launch_bounds__(32) gdn_step_k(float* __restrict__ S, const float* __restrict__ qkv, const float* __restrict__ g,
                                                  const float* __restrict__ beta, float* __restrict__ out, int T, int n_k, int n_v, int modulo) {
    const int h = blockIdx.x >> 2, lane = threadIdx.x, j = ((blockIdx.x & 3) << 5) + lane;
    const int hk = modulo ? h % n_k : h / (n_v / n_k);
    const std::size_t C = (std::size_t) (2 * n_k + n_v) * 128;
    float* Sh = S + (size_t) h * 128 * 128;
    float s[128];
#pragma unroll
    for (int i = 0; i < 128; ++i) s[i] = Sh[i * 128 + j];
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
        FN_WAVE_BARRIER();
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
            FN_SCHED_BARRIER(0);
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
            FN_SCHED_BARRIER(0);
        }
        out[((size_t) t * n_v + h) * 128 + j] = (o0 + o1) + (o2 + o3);
        FN_WAVE_BARRIER();
    }
#pragma unroll
    for (int i = 0; i < 128; ++i) Sh[i * 128 + j] = s[i];
}

#if !defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(32) gdn_step4_k(float* __restrict__ S, const float* __restrict__ qkv, const float* __restrict__ g, const float* __restrict__ beta, float* __restrict__ out, int T,
                                                   int n_k, int n_v, int modulo, int fault) {
    const int h = blockIdx.x >> 4, lane = threadIdx.x, c = lane >> 2, m = lane & 3;
    const int j = ((blockIdx.x & 15) << 3) + c;
    const int hk = modulo ? h % n_k : h / (n_v / n_k);
    const std::size_t C = (std::size_t) (2 * n_k + n_v) * 128;
    float* Sh = S + (size_t) h * 128 * 128;
    float s[32];
#pragma unroll
    for (int n = 0; n < 32; ++n) s[n] = Sh[(size_t) (4 * n + m) * 128 + j];
    __shared__ __attribute__((aligned(16))) float sk[2][4 * 36];
    __shared__ __attribute__((aligned(16))) float sq[2][4 * 36];
    const float4* qkv4 = reinterpret_cast<const float4*>(qkv);
    const std::size_t q_off = ((std::size_t) hk * 128) / 4 + lane, k_off = ((std::size_t) (n_k + hk) * 128) / 4 + lane;
    float4 nq = qkv4[q_off], nk = qkv4[k_off];
    float nv = qkv[(std::size_t) (2 * n_k + h) * 128 + j], ng = g[h], nb = beta[h];
    for (int t = 0; t < T; ++t) {
        const int p = t & 1;
        const float gt = expf(ng), bt = nb, vj = nv;
        float* skp = sk[p];
        float* sqp = sq[p];
        skp[lane] = nk.x;
        skp[36 + lane] = nk.y;
        skp[72 + lane] = nk.z;
        skp[108 + lane] = nk.w;
        sqp[lane] = nq.x;
        sqp[36 + lane] = nq.y;
        sqp[72 + lane] = nq.z;
        sqp[108 + lane] = nq.w;
        if (t + 1 < T) {
            const std::size_t r = (std::size_t) (t + 1) * C;
            nq = qkv4[r / 4 + q_off];
            nk = qkv4[r / 4 + k_off];
            nv = qkv[r + (std::size_t) (2 * n_k + h) * 128 + j];
            ng = g[(t + 1) * n_v + h];
            nb = beta[(fault == 2 ? t : t + 1) * n_v + h];
        }
        __syncwarp();
        const float4* k4 = reinterpret_cast<const float4*>(skp + m * 36);
        const float4* q4 = reinterpret_cast<const float4*>(sqp + m * 36);
        float kk[32], qq[32];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float4 a = k4[u], b = q4[u];
            kk[4 * u] = a.x; kk[4 * u + 1] = a.y; kk[4 * u + 2] = a.z; kk[4 * u + 3] = a.w;
            qq[4 * u] = b.x; qq[4 * u + 1] = b.y; qq[4 * u + 2] = b.z; qq[4 * u + 3] = b.w;
        }
        float kv = 0.f;
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            s[n] *= gt;
            kv = fmaf(s[n], kk[n], kv);
        }
        kv = kv + __shfl_xor_sync(0xffffffffu, kv, fault == 1 ? 2 : 1);
        kv = kv + __shfl_xor_sync(0xffffffffu, kv, fault == 1 ? 1 : 2);
        const float d = (vj - kv) * bt;
        float o = 0.f;
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            s[n] = fmaf(kk[n], d, s[n]);
            o = fmaf(s[n], qq[n], o);
        }
        o = o + __shfl_xor_sync(0xffffffffu, o, 1);
        o = o + __shfl_xor_sync(0xffffffffu, o, 2);
        if (m == 0 && !(fault == 3 && t == T - 1)) out[((size_t) t * n_v + h) * 128 + j] = o;
        __syncwarp();
    }
#pragma unroll
    for (int n = 0; n < 32; ++n) Sh[(size_t) (4 * n + m) * 128 + j] = s[n];
}
#endif

#define FN_GDN_STEP4_W64_TRY(S_, qkv_, g_, beta_, out_, T_, nk_, nv_, mod_, s_)

#line 757
__global__ void __launch_bounds__(128) gdn_out_norm_k(const float* __restrict__ out, const float* __restrict__ z, const float* __restrict__ nw,
                                                       float* __restrict__ y, int n_v, float eps) {
    __shared__ float sm[4];
    const size_t base = (size_t) blockIdx.x * 128;
    const int j = threadIdx.x;
    const float v = out[base + j];
    const float ss = block_sum(v * v, sm);
    const float inv = 1.f / sqrtf(ss / 128.f + eps);
    y[base + j] = v * inv * nw[j] * sigmoidf_(z[base + j]);
}

__global__ void __launch_bounds__(128) gdn_out_norm_q8_k(const float* __restrict__ out, const float* __restrict__ z, const float* __restrict__ nw, Q81Block* __restrict__ q8, float eps) {
    __shared__ float sm[4];
    const size_t base = (size_t) blockIdx.x * 128;
    const int j = threadIdx.x;
    const float v = out[base + j];
    const float ss = block_sum(v * v, sm);
    const float inv = 1.f / sqrtf(ss / 128.f + eps);
    const float y = v * inv * nw[j] * sigmoidf_(z[base + j]);
    q81_quant_store(q8, int(base) + j, y);
}

template <int KVD>
__device__ __forceinline__ void kv_store_elem(void* __restrict__ data, void* __restrict__ scales, size_t row, int d, float x) {
    if constexpr (KVD == kKvF32) {
        static_cast<float*>(data)[row * 256 + d] = x;
    } else if constexpr (KVD == kKvF16) {
        static_cast<__half*>(data)[row * 256 + d] = __float2half(x);
    } else {
        constexpr int qmax = KVD == kKvQ8 ? 127 : 7;
        const float amax = warp_max(fabsf(x));
        const __half dh = __float2half(amax / (float) qmax);
        const float dd = __half2float(dh);
        int q = dd > 0.f ? __float2int_rn(x / dd) : 0;
        q = max(-qmax, min(qmax, q));
        if ((d & 31) == 0) static_cast<__half*>(scales)[row * 8 + (d >> 5)] = dh;
        if constexpr (KVD == kKvQ8) {
            static_cast<signed char*>(data)[row * 256 + d] = static_cast<signed char>(q);
        } else {
            const int qn = __shfl_down_sync(0xffffffffu, q, 1);
            if ((d & 1) == 0) static_cast<unsigned char*>(data)[row * 128 + (d >> 1)] = static_cast<unsigned char>((q + 8) | ((qn + 8) << 4));
        }
    }
}

template <int KVD>
__global__ void __launch_bounds__(256) qsa_prep_k(const float* __restrict__ qg, const float* __restrict__ kin, const float* __restrict__ vin,
                                                   const float* __restrict__ q_scale, const float* __restrict__ k_scale,
                                                   const float* __restrict__ cos_t, const float* __restrict__ sin_t, float* __restrict__ q_out,
                                                   void* __restrict__ kc, void* __restrict__ vc, void* __restrict__ ksc, void* __restrict__ vsc, int pos0, int H, int KV,
                                                   int hd, int rd, int max_ctx, float eps) {
    __shared__ float sm[8];
    __shared__ float xs[256];
    const int t = blockIdx.x, hb = blockIdx.y, d = threadIdx.x;
    const int pos = pos0 + t;
    const bool is_q = hb < H;
    const float* src = is_q ? qg + ((size_t) t * H + hb) * 2 * hd : kin + ((size_t) t * KV + (hb - H)) * hd;
    const float v = src[d];
    const float ss = block_sum(v * v, sm);
    const float inv = 1.f / sqrtf(ss / (float) hd + eps);
    const float nv = v * inv * (is_q ? q_scale[d] : k_scale[d]);
    xs[d] = nv;
    __syncthreads();
    float o = nv;
    const int half = rd / 2;
    if (d < rd) {
        const int jj = d % half;
        const float c = cos_t[(size_t) pos * half + jj], s_ = sin_t[(size_t) pos * half + jj];
        o = (d < half) ? xs[d] * c - xs[d + half] * s_ : xs[d] * c + xs[d - half] * s_;
    }
    if (is_q) {
        q_out[((size_t) t * H + hb) * hd + d] = o;
    } else {
        const int kvh = hb - H;
        const size_t row = (size_t) kvh * max_ctx + pos;
        kv_store_elem<KVD>(kc, ksc, row, d, o);
        kv_store_elem<KVD>(vc, vsc, row, d, vin[((size_t) t * KV + kvh) * hd + d]);
    }
}

template <int KVD>
__global__ void __launch_bounds__(256) kv_quant_rows_k(const float* __restrict__ src, void* __restrict__ data, void* __restrict__ scales) {
    const size_t row = blockIdx.x;
    kv_store_elem<KVD>(data, scales, row, threadIdx.x, src[row * 256 + threadIdx.x]);
}

__global__ void __launch_bounds__(256) qsa_attn_k(const float* __restrict__ q, const float* __restrict__ qg, const float* __restrict__ kc,
                                                   const float* __restrict__ vc, float* __restrict__ o, int pos0, int H, int KV, int hd,
                                                   int max_ctx) {
    extern __shared__ float sc[];
    __shared__ float sq[256];
    __shared__ float sm[8];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int n = pos0 + t + 1;
    const int kvh = h / (H / KV);
    sq[d] = q[((size_t) t * H + h) * hd + d];
    __syncthreads();
    const float* Kb = kc + (size_t) kvh * max_ctx * hd;
    const float* Vb = vc + (size_t) kvh * max_ctx * hd;
    const float scale = 1.f / sqrtf((float) hd);
    float lmax = -INFINITY;
    for (int j = d; j < n; j += blockDim.x) {
        const float4* kr = reinterpret_cast<const float4*>(Kb + (size_t) j * hd);
        float a = 0.f;
        for (int i = 0; i < hd / 4; ++i) {
            const float4 kk = kr[i];
            a = fmaf(sq[4 * i + 0], kk.x, a);
            a = fmaf(sq[4 * i + 1], kk.y, a);
            a = fmaf(sq[4 * i + 2], kk.z, a);
            a = fmaf(sq[4 * i + 3], kk.w, a);
        }
        a *= scale;
        sc[j] = a;
        lmax = fmaxf(lmax, a);
    }
    const float m = block_max(lmax, sm);
    float lsum = 0.f;
    for (int j = d; j < n; j += blockDim.x) {
        const float e = expf(sc[j] - m);
        sc[j] = e;
        lsum += e;
    }
    const float sum = block_sum(lsum, sm);
    float acc = 0.f;
    for (int j = 0; j < n; ++j) acc = fmaf(sc[j], Vb[(size_t) j * hd + d], acc);
    const float gate = qg[((size_t) t * H + h) * 2 * hd + hd + d];
    o[((size_t) t * H + h) * hd + d] = (acc / sum) * sigmoidf_(gate);
}

constexpr int kSplitG = 12;

template <int KVD, bool SEL = false>
__global__ void __launch_bounds__(256) qsa_attn_split_k(const float* __restrict__ q, const void* __restrict__ kc, const void* __restrict__ vc, const void* __restrict__ ksc,
                                                         const void* __restrict__ vsc, float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
                                                         int pos0, int H, int KV, int hd, int max_ctx, int chunk, int cap, int sab_flags, const int* __restrict__ sel,
                                                         const int* __restrict__ nkeys, int sel_w) {
    static_assert(!SEL || KVD != kKvF32, "the gathered mode reads the quantised / half cache formats");
    extern __shared__ float smem[];
    __shared__ float sm_m[kSplitG], sm_l[kSplitG];
    float* sq = smem;
    float* ss = smem + kSplitG * 256;
    const int t = blockIdx.x, s = blockIdx.y, kvh = blockIdx.z;
    const int n = SEL ? nkeys[t] : pos0 + t + 1;
    const int k0 = s * chunk;
    if (k0 >= n) return;
    const int k1 = min(n, k0 + chunk), len = k1 - k0;
    const int tid = threadIdx.x, w = tid >> 5, ln = tid & 31;
    if constexpr (KVD == kKvF32) {
        for (int i = tid; i < kSplitG * 256; i += 256) sq[i] = q[((size_t) t * H + kvh * kSplitG + (i >> 8)) * hd + (i & 255)];
    } else {
        float4* sqw = reinterpret_cast<float4*>(sq);
        for (int i = tid; i < kSplitG * 64; i += 256) {
            const int g = i >> 6, e4 = i & 63;
            sqw[g * 64 + (e4 & 7) * 8 + (e4 >> 3)] = *reinterpret_cast<const float4*>(q + ((size_t) t * H + kvh * kSplitG + g) * hd + 4 * e4);
        }
    }
    __syncthreads();
    [[maybe_unused]] const float* Kb = KVD == kKvF32 ? static_cast<const float*>(kc) + (size_t) kvh * max_ctx * hd : nullptr;
    [[maybe_unused]] const float* Vb = KVD == kKvF32 ? static_cast<const float*>(vc) + (size_t) kvh * max_ctx * hd : nullptr;
    [[maybe_unused]] const size_t row0 = (size_t) kvh * max_ctx + k0;
    [[maybe_unused]] const int* selr = SEL ? sel + (size_t) t * sel_w : nullptr;
    auto krow = [&](int jl) -> size_t {
        if constexpr (SEL) {
            const int j = k0 + jl;
            return (size_t) kvh * max_ctx + (size_t) selr[j >> 2] * 4 + (j & 3);
        } else {
            return row0 + jl;
        }
    };
    const float scale = 1.f / sqrtf((float) hd);
    if constexpr (KVD == kKvF32) {
        {
            const int kg = ln >> 3, l8 = ln & 7;
            const float4* sq4 = reinterpret_cast<const float4*>(sq);
            for (int base = 0; base < len; base += 32) {
                const int jl = base + w * 4 + kg;
                float a[kSplitG];
    #pragma unroll
                for (int g = 0; g < kSplitG; ++g) a[g] = 0.f;
                if (jl < len) {
                    const float4* kr = reinterpret_cast<const float4*>(Kb + (size_t) (k0 + jl) * hd);
                    float4 kk[8];
    #pragma unroll
                    for (int i = 0; i < 8; ++i) kk[i] = kr[l8 + 8 * i];
    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
    #pragma unroll
                        for (int g = 0; g < kSplitG; ++g) {
                            const float4 qq = sq4[g * 64 + l8 + 8 * i];
                            a[g] = fmaf(qq.x, kk[i].x, a[g]);
                            a[g] = fmaf(qq.y, kk[i].y, a[g]);
                            a[g] = fmaf(qq.z, kk[i].z, a[g]);
                            a[g] = fmaf(qq.w, kk[i].w, a[g]);
                        }
                    }
                }
    #pragma unroll
                for (int g = 0; g < kSplitG; ++g) {
                    a[g] += __shfl_xor_sync(0xffffffffu, a[g], 1);
                    a[g] += __shfl_xor_sync(0xffffffffu, a[g], 2);
                    a[g] += __shfl_xor_sync(0xffffffffu, a[g], 4);
                }
                if (jl < len) {
    #pragma unroll
                    for (int g = 0; g < kSplitG; ++g)
                        if ((g & 7) == l8) ss[g * chunk + jl] = a[g] * scale;
                }
            }
        }
    } else {
        const int kg = ln >> 3, l8 = ln & 7;
        const float4* sq4 = reinterpret_cast<const float4*>(sq);
        for (int base = 0; base < len; base += 32) {
            const int jl = base + w * 4 + kg;
            float a[kSplitG];
#pragma unroll
            for (int g = 0; g < kSplitG; ++g) a[g] = 0.f;
            if (jl < len) {
                const size_t row = krow(jl);
                float kf[32];
                float dscale = 1.f;
                if constexpr (KVD == kKvF16) {
                    const uint4* kr = reinterpret_cast<const uint4*>(static_cast<const char*>(kc) + row * 512) + 4 * l8;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const uint4 u = kr[c];
                        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&w4[e]));
                            kf[8 * c + 2 * e] = f2.x;
                            kf[8 * c + 2 * e + 1] = f2.y;
                        }
                    }
                } else if constexpr (KVD == kKvQ8) {
                    const uint4* kr = reinterpret_cast<const uint4*>(static_cast<const char*>(kc) + row * 256) + 2 * l8;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const uint4 u = kr[c];
                        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            kf[16 * c + 4 * e + 0] = (float) ((int) (w4[e] << 24) >> 24);
                            kf[16 * c + 4 * e + 1] = (float) ((int) (w4[e] << 16) >> 24);
                            kf[16 * c + 4 * e + 2] = (float) ((int) (w4[e] << 8) >> 24);
                            kf[16 * c + 4 * e + 3] = (float) ((int) w4[e] >> 24);
                        }
                    }
                    dscale = __half2float(static_cast<const __half*>(ksc)[row * 8 + l8]);
                } else {
                    const uint4 u = reinterpret_cast<const uint4*>(static_cast<const char*>(kc) + row * 128)[l8];
                    const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
                    for (int e = 0; e < 4; ++e)
#pragma unroll
                        for (int nb = 0; nb < 8; ++nb) kf[8 * e + nb] = (float) ((int) ((w4[e] >> (4 * nb)) & 0xFu) - 8);
                    dscale = __half2float(static_cast<const __half*>(ksc)[row * 8 + l8]);
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) {
#pragma unroll
                    for (int g = 0; g < kSplitG; ++g) {
                        const float4 qq = sq4[g * 64 + j * 8 + l8];
                        a[g] = fmaf(qq.x, kf[4 * j + 0], a[g]);
                        a[g] = fmaf(qq.y, kf[4 * j + 1], a[g]);
                        a[g] = fmaf(qq.z, kf[4 * j + 2], a[g]);
                        a[g] = fmaf(qq.w, kf[4 * j + 3], a[g]);
                    }
                }
                if constexpr (KVD != kKvF16) {
#pragma unroll
                    for (int g = 0; g < kSplitG; ++g) a[g] *= dscale;
                }
            }
#pragma unroll
            for (int g = 0; g < kSplitG; ++g) {
                a[g] += __shfl_xor_sync(0xffffffffu, a[g], 1);
                a[g] += __shfl_xor_sync(0xffffffffu, a[g], 2);
                a[g] += __shfl_xor_sync(0xffffffffu, a[g], 4);
            }
            if (jl < len) {
#pragma unroll
                for (int g = 0; g < kSplitG; ++g)
                    if ((g & 7) == l8) ss[g * chunk + jl] = a[g] * scale;
            }
        }
    }
    __syncthreads();
    for (int g = w; g < kSplitG; g += 8) {
        float* row = ss + g * chunk;
        float mx = -INFINITY;
        for (int j = ln; j < len; j += 32) mx = fmaxf(mx, row[j]);
        mx = warp_max(mx);
        float sum = 0.f;
        for (int j = ln; j < len; j += 32) {
            const float e = expf(row[j] - mx);
            row[j] = e;
            sum += e;
        }
        sum = warp_sum(sum);
        if (ln == 0) {
            sm_m[g] = mx;
            sm_l[g] = sum;
        }
    }
    __syncthreads();
    {
        const int kg = w >> 1, dq = (w & 1) * 32 + ln;
        float4 acc[kSplitG];
#pragma unroll
        for (int g = 0; g < kSplitG; ++g) acc[g] = make_float4(0.f, 0.f, 0.f, 0.f);
        [[maybe_unused]] const float4* Vq = reinterpret_cast<const float4*>(Vb);
        for (int jl = kg; jl < len; jl += 4) {
            float4 v;
            if constexpr (KVD == kKvF32) {
                v = Vq[(size_t) (k0 + jl) * 64 + dq];
            } else if constexpr (KVD == kKvF16) {
                const uint2 u = reinterpret_cast<const uint2*>(static_cast<const char*>(vc) + krow(jl) * 512)[dq];
                const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&u.x)), hi = __half22float2(*reinterpret_cast<const __half2*>(&u.y));
                v = make_float4(lo.x, lo.y, hi.x, hi.y);
            } else if constexpr (KVD == kKvQ8) {
                const size_t row = krow(jl);
                const uint32_t u = reinterpret_cast<const uint32_t*>(static_cast<const char*>(vc) + row * 256)[dq];
                const float dd = __half2float(static_cast<const __half*>(vsc)[row * 8 + (dq >> 3)]);
                v = make_float4((float) ((int) (u << 24) >> 24) * dd, (float) ((int) (u << 16) >> 24) * dd, (float) ((int) (u << 8) >> 24) * dd, (float) ((int) u >> 24) * dd);
            } else {
                const size_t row = krow(jl);
                const uint32_t u = reinterpret_cast<const uint16_t*>(static_cast<const char*>(vc) + row * 128)[dq];
                const float dd = __half2float(static_cast<const __half*>(vsc)[row * 8 + (dq >> 3)]);
                v = make_float4((float) ((int) (u & 0xFu) - 8) * dd, (float) ((int) ((u >> 4) & 0xFu) - 8) * dd, (float) ((int) ((u >> 8) & 0xFu) - 8) * dd,
                                (float) ((int) ((u >> 12) & 0xFu) - 8) * dd);
            }
#pragma unroll
            for (int g = 0; g < kSplitG; ++g) {
                const float p = ss[g * chunk + jl];
                acc[g].x = fmaf(p, v.x, acc[g].x);
                acc[g].y = fmaf(p, v.y, acc[g].y);
                acc[g].z = fmaf(p, v.z, acc[g].z);
                acc[g].w = fmaf(p, v.w, acc[g].w);
            }
        }
        __syncthreads();
        float* red = sq;
#pragma unroll
        for (int r = 0; r < 3; ++r) {
#pragma unroll
            for (int gg = 0; gg < 4; ++gg)
                if (kg > 0) *reinterpret_cast<float4*>(red + ((kg - 1) * 4 + gg) * 256 + 4 * dq) = acc[4 * r + gg];
            __syncthreads();
#pragma unroll
            for (int gg = 0; gg < 4; ++gg) {
                if (kg == 0) {
                    const float4 v1 = *reinterpret_cast<const float4*>(red + (0 * 4 + gg) * 256 + 4 * dq);
                    const float4 v2 = *reinterpret_cast<const float4*>(red + (1 * 4 + gg) * 256 + 4 * dq);
                    const float4 v3 = *reinterpret_cast<const float4*>(red + (2 * 4 + gg) * 256 + 4 * dq);
                    acc[4 * r + gg].x += (v1.x + v2.x) + v3.x;
                    acc[4 * r + gg].y += (v1.y + v2.y) + v3.y;
                    acc[4 * r + gg].z += (v1.z + v2.z) + v3.z;
                    acc[4 * r + gg].w += (v1.w + v2.w) + v3.w;
                }
            }
            __syncthreads();
        }
        if (kg == 0) {
#pragma unroll
            for (int g = 0; g < kSplitG; ++g) {
                const size_t row = ((size_t) t * H + kvh * kSplitG + g) * cap + s;
                *reinterpret_cast<float4*>(part_acc + row * hd + 4 * dq) = acc[g];
            }
        }
    }
    if (tid < kSplitG) {
        const size_t row = ((size_t) t * H + kvh * kSplitG + tid) * cap + s;
        part_m[row] = sm_m[tid];
        part_l[row] = sm_l[tid];
    }
    (void) KV;
    (void) sab_flags;
}

__global__ void __launch_bounds__(256) qsa_attn_combine_k(const float* __restrict__ qg, const float* __restrict__ part_acc, const float* __restrict__ part_m,
                                                           const float* __restrict__ part_l, float* __restrict__ o, int pos0, int H, int hd, int chunk, int cap,
                                                           int sab_flags, const int* __restrict__ nkeys) {
    __shared__ float wgt[1024];
    __shared__ float sm[8];
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int n = nkeys ? nkeys[t] : pos0 + t + 1;
    int ns = (n + chunk - 1) / chunk;
    if (sab_flags & 1) ns = ns > 1 ? ns - 1 : ns;
    const size_t base = ((size_t) t * H + h) * cap;
    float lm = -INFINITY;
    for (int s = d; s < ns; s += 256) lm = fmaxf(lm, part_m[base + s]);
    const float M = block_max(lm, sm);
    float ll = 0.f;
    for (int s = d; s < ns; s += 256) {
        const float wv = expf(part_m[base + s] - M);
        wgt[s] = wv;
        ll += wv * part_l[base + s];
    }
    const float L = block_sum(ll, sm);
    float acc = 0.f;
    for (int s = 0; s < ns; ++s) acc = fmaf(wgt[s], part_acc[(base + s) * hd + d], acc);
    const float gate = qg[((size_t) t * H + h) * 2 * hd + hd + d];
    o[((size_t) t * H + h) * hd + d] = (acc / L) * sigmoidf_(gate);
}

__global__ void __launch_bounds__(512) router_topk_k(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ w, int n_exp,
                                                      int K, int32_t* __restrict__ ids_host, int32_t ids_tag) {
    __shared__ float p[512];
    __shared__ float sm[16];
    __shared__ float wv[32];
    __shared__ int wi[32];
    const int t = blockIdx.x, tid = threadIdx.x;
    const float v = tid < n_exp ? logits[(size_t) t * n_exp + tid] : -INFINITY;
    const float m = block_max(v, sm);
    const float e = tid < n_exp ? expf(v - m) : 0.f;
    const float sum = block_sum(e, sm);
    p[tid] = tid < n_exp ? e / sum : -1.f;
    __syncthreads();
    float sel[16];
    int sid[16];
    for (int k = 0; k < K; ++k) {
        float bv = p[tid];
        int bi = tid;
#pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if ((tid & 31) == 0) {
            wv[tid >> 5] = bv;
            wi[tid >> 5] = bi;
        }
        __syncthreads();
        float rv = wv[0];
        int ri = wi[0];
        for (int i = 1; i < (blockDim.x >> 5); ++i) {
            if (wv[i] > rv || (wv[i] == rv && wi[i] < ri)) {
                rv = wv[i];
                ri = wi[i];
            }
        }
        sel[k] = rv;
        sid[k] = ri;
        if (tid == 0) {
            ids[t * K + k] = ri;
            p[ri] = -1.f;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float s = 0.f;
        for (int k = 0; k < K; ++k) s += sel[k];
        for (int k = 0; k < K; ++k) w[t * K + k] = sel[k] / s;
        if (ids_host) {
            for (int k = 0; k < K; ++k) ids_host[t * K + k] = sid[k] | ids_tag;
            __threadfence_system();
        }
    }
}

__global__ void moe_combine_k(const float* __restrict__ rows, const float* __restrict__ w, const float* __restrict__ sgl,
                              const float* __restrict__ shared, float* __restrict__ out, int K, int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float a = 0.f;
    for (int k = 0; k < K; ++k) a = fmaf(w[t * K + k], rows[((size_t) t * K + k) * D + c], a);
#if !defined(__HIP_PLATFORM_AMD__)
    out[(size_t) t * D + c] = (shared != nullptr && sgl != nullptr) ? fmaf(sigmoidf_(sgl[t]), shared[(size_t) t * D + c], a) : a;
#else
    const float sh = (shared != nullptr && sgl != nullptr) ? sigmoidf_(sgl[t]) * shared[(size_t) t * D + c] : 0.f;
    out[(size_t) t * D + c] = a + sh;
#endif
}

__global__ void moe_combine_inject_k(const float* __restrict__ rows, const float* __restrict__ w, const float* __restrict__ sgl, const float* __restrict__ shared, float* __restrict__ x,
                                     const float* __restrict__ inj, int K, int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float a = 0.f;
    for (int k = 0; k < K; ++k) a = fmaf(w[t * K + k], rows[((size_t) t * K + k) * D + c], a);
#if !defined(__HIP_PLATFORM_AMD__)
    const float y = (shared != nullptr && sgl != nullptr) ? fmaf(sigmoidf_(sgl[t]), shared[(size_t) t * D + c], a) : a;
#else
    const float sh = (shared != nullptr && sgl != nullptr) ? sigmoidf_(sgl[t]) * shared[(size_t) t * D + c] : 0.f;
    const float y = a + sh;
#endif
#pragma unroll
    for (int s = 0; s < 4; ++s) x[(size_t) t * 4 * D + (size_t) s * D + c] += y * inj[t * 4 + s];
}
#line 1274

__global__ void __launch_bounds__(256) ple_gate_k(const float* __restrict__ key_n, const float* __restrict__ q_n, const float* __restrict__ val,
                                                   float* __restrict__ gv, int D) {
    __shared__ float sm[8];
    const int s = blockIdx.x, t = blockIdx.y;
    const size_t base = (size_t) t * 4 * D + (size_t) s * D;
    float a = 0.f;
    for (int c = threadIdx.x; c < D; c += blockDim.x) a = fmaf(key_n[base + c], q_n[base + c], a);
    a = block_sum(a, sm);
    const float gate = a / sqrtf((float) D);
    const float sgn = (gate > 0.f) ? 1.f : ((gate < 0.f) ? -1.f : 0.f);
    const float g2 = sqrtf(fmaxf(fabsf(gate), 1e-6f)) * sgn;
    const float sg = sigmoidf_(g2);
    for (int c = threadIdx.x; c < D; c += blockDim.x) gv[base + c] = sg * val[(size_t) t * D + c];
}

__global__ void ple_conv_add_k(float* __restrict__ x, const float* __restrict__ gv, const float* __restrict__ gvn, const uint16_t* __restrict__ cw,
                               float* __restrict__ hist, int T, int C, int K, int dil) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const int H = dil * (K - 1);
    float xs[16 + kMaxT];
    for (int i = 0; i < H; ++i) xs[i] = hist[(size_t) ch * H + i];
    for (int t = 0; t < T; ++t) xs[H + t] = gvn[(size_t) t * C + ch];
    float w[4];
    for (int k = 0; k < K; ++k) w[k] = __half2float(__ushort_as_half(cw[(size_t) ch * K + k]));
    for (int t = 0; t < T; ++t) {
        float a = 0.f;
        for (int k = 0; k < K; ++k) a = fmaf(w[k], xs[t + k * dil], a);
        x[(size_t) t * C + ch] += gv[(size_t) t * C + ch] + siluf_(a);
    }
    for (int i = 0; i < H; ++i) hist[(size_t) ch * H + i] = xs[T + i];
}

__global__ void ple_conv_rows_k(float* __restrict__ x, const float* __restrict__ gv, const float* __restrict__ gvn, const uint16_t* __restrict__ cw,
                                const float* __restrict__ hist, int C, int K, int dil) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (ch >= C) return;
    const int H = dil * (K - 1);
    float a = 0.f;
    for (int k = 0; k < K; ++k) {
        const int i = t + k * dil;
        const float v = i < H ? hist[(size_t) ch * H + i] : gvn[(size_t) (i - H) * C + ch];
        a = fmaf(__half2float(__ushort_as_half(cw[(size_t) ch * K + k])), v, a);
    }
    x[(size_t) t * C + ch] += gv[(size_t) t * C + ch] + siluf_(a);
}

__global__ void ple_hist_roll_k(float* __restrict__ hist, const float* __restrict__ gvn, int T, int C, int H) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float keep[16];
    for (int i = 0; i < H; ++i) {
        const int j = T + i;
        keep[i] = j < H ? hist[(size_t) ch * H + j] : gvn[(size_t) (j - H) * C + ch];
    }
    for (int i = 0; i < H; ++i) hist[(size_t) ch * H + i] = keep[i];
}

}

void gemv_bf16(const uint16_t* W, const float* x, float* y, int n_in, int n_out, int T, float alpha, Act act, cudaStream_t s) {
    if (T < 1 || T > kMaxT || (n_in & 7)) {
        std::fprintf(stderr, "gemv_bf16: bad shape T=%d n_in=%d\n", T, n_in);
        std::abort();
    }
    const dim3 grid((n_out + 3) / 4);
    switch (act) {
        case Act::None: gemv_bf16_k<0><<<grid, 128, 0, s>>>(W, x, y, n_in, n_out, T, alpha); break;
        case Act::Silu: gemv_bf16_k<1><<<grid, 128, 0, s>>>(W, x, y, n_in, n_out, T, alpha); break;
        case Act::Sigmoid: gemv_bf16_k<2><<<grid, 128, 0, s>>>(W, x, y, n_in, n_out, T, alpha); break;
        case Act::TwoSigmoid: gemv_bf16_k<3><<<grid, 128, 0, s>>>(W, x, y, n_in, n_out, T, alpha); break;
    }
    FN_CHECK(cudaGetLastError());
}

void gemv_bf16_x2(const uint16_t* W0, const uint16_t* W1, const float* x, float* y0, float* y1, int n_in, int n0, int n1, int T, cudaStream_t s) {
    if (T < 1 || T > kMaxT || (n_in & 7)) {
        std::fprintf(stderr, "gemv_bf16_x2: bad shape T=%d n_in=%d\n", T, n_in);
        std::abort();
    }
    gemv_bf16_x2_k<<<dim3((n0 + n1 + 3) / 4), 128, 0, s>>>(W0, W1, x, y0, y1, n_in, n0, n1, T);
    FN_CHECK(cudaGetLastError());
}

#if !defined(__HIP_PLATFORM_AMD__)
void gemv_bf16_x2p(const uint16_t* W0, const uint16_t* W1, const float* x, float* y0, float* y1, int n_in, int n0, int n1, int T, cudaStream_t s) {
    if (T < 1 || T > kMaxT || (n_in & 7)) {
        std::fprintf(stderr, "gemv_bf16_x2p: bad shape T=%d n_in=%d\n", T, n_in);
        std::abort();
    }
    gemv_bf16_x2p_k<10><<<dim3((n0 + n1 + 3) / 4), 128, 0, s>>>(W0, W1, x, y0, y1, n_in, n0, n1, T);
    FN_CHECK(cudaGetLastError());
}
#endif

void grouped_rmsnorm(const float* x, const float* scale, float* n, int T, int n_groups, int group, float eps, cudaStream_t s) {
    grouped_rmsnorm_k<<<dim3(n_groups, T), 256, 0, s>>>(x, scale, n, n_groups, group, eps);
    FN_CHECK(cudaGetLastError());
}

void hc_combine(const float* g, const float* n, float* mixed, int T, int D, cudaStream_t s) {
    hc_combine_k<<<dim3((D + 255) / 256, T), 256, 0, s>>>(g, n, mixed, D);
    FN_CHECK(cudaGetLastError());
}

bool hc_pre_fused(const uint16_t* Wd, const uint16_t* Wu, const uint16_t* Wi, const float* scale, const float* x, float* mixed, float* inj, float* a_scratch,
                  float* inv_scratch, int T, int D, int R, float eps, float alpha_d, float alpha_i, cudaStream_t s) {
    const int S = 4 * D;
    auto aligned = [](const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15u) == 0; };
    if (T < 1 || T > kMaxT || D <= 0 || (D & 7) || S % 2048 || S / 2048 != 5 || R != 320 || (R % kHcRows)) return false;
    if (!aligned(Wd) || !aligned(Wu) || !aligned(scale) || !aligned(x) || !aligned(a_scratch) || (Wi && !aligned(Wi))) return false;
    if (D % 4) return false;
    const int blocks = R / kHcRows + (Wi ? 4 / kHcRows : 0);
    hc_down_fused_k<5><<<blocks, kHcFusedThreads, 0, s>>>(Wd, Wi, x, scale, a_scratch, inj, inv_scratch, D, R, eps, alpha_d, alpha_i, T);
    FN_CHECK(cudaGetLastError());
    hc_up_combine_k<320><<<D / 4, 128, static_cast<size_t>(T) * R * sizeof(float), s>>>(Wu, a_scratch, x, scale, inv_scratch, mixed, D, T);
    FN_CHECK(cudaGetLastError());
    return true;
}

void hc_cmp(const float* mixed, const float* ref, const float* inj, const float* inj_ref, int D, float* st6, cudaStream_t s) {
    hc_cmp_k<<<1, 256, 0, s>>>(mixed, ref, inj, inj_ref, D, st6);
    FN_CHECK(cudaGetLastError());
}

void hc_inject(float* x, const float* y, const float* inj, int T, int D, cudaStream_t s) {
    hc_inject_k<<<dim3((4 * D + 255) / 256, T), 256, 0, s>>>(x, y, inj, D);
    FN_CHECK(cudaGetLastError());
}

void hc_inject_abl(float* x, const float* y, const float* inj, const float* r, int T, int D, cudaStream_t s) {
    static const bool v4 = [] { const char* e = std::getenv("STARLIGHT_FN_ABL_V4"); return !(e && e[0] == '0'); }();
    if (v4 && (D & 127) == 0 && D / 4 <= 1024) hc_inject_abl4_k<<<T, D / 4, 0, s>>>(x, y, inj, r, D);
    else hc_inject_abl_k<<<T, 256, 0, s>>>(x, y, inj, r, D);
    FN_CHECK(cudaGetLastError());
}

void hc_expand(float* x, const float* emb, int T, int D, cudaStream_t s) {
    hc_expand_k<<<dim3((4 * D + 255) / 256, T), 256, 0, s>>>(x, emb, D);
    FN_CHECK(cudaGetLastError());
}

void quantize_q8_1(const float* x, void* q8, int n, cudaStream_t s) {
    if (n % 32 != 0) std::abort();
    quantize_q8_1_k<false><<<(n + 255) / 256, 256, 0, s>>>(x, nullptr, static_cast<Q81Block*>(q8), n);
    FN_CHECK(cudaGetLastError());
}

void swiglu_quantize_q8_1(const float* gate, const float* up, void* q8, int n, cudaStream_t s) {
    if (n % 32 != 0) std::abort();
    quantize_q8_1_k<true><<<(n + 255) / 256, 256, 0, s>>>(gate, up, static_cast<Q81Block*>(q8), n);
    FN_CHECK(cudaGetLastError());
}

void gdn_conv_l2(const float* qkv, const float* conv_w, float* conv_state, float* out, int T, int n_k, int n_v, cudaStream_t s) {
    if (T < 1 || T > kMaxT) std::abort();
    gdn_conv_l2_k<<<2 * n_k + n_v, 128, 0, s>>>(qkv, conv_w, conv_state, out, T, n_k);
    FN_CHECK(cudaGetLastError());
}

void gdn_gates(const float* a, const float* b, const float* A, const float* dt_bias, float* g, float* beta, int T, int n_v, cudaStream_t s) {
    gdn_gates_k<<<T, 64, 0, s>>>(a, b, A, dt_bias, g, beta, n_v);
    FN_CHECK(cudaGetLastError());
}

void gdn_step_ref(float* S, const float* qkv_conv, const float* g, const float* beta, float* out, int T, int n_k, int n_v, bool modulo_pairing, cudaStream_t s) {
    if (T < 1) std::abort();
    gdn_step_k<<<n_v * 4, 32, 0, s>>>(S, qkv_conv, g, beta, out, T, n_k, n_v, modulo_pairing ? 1 : 0);
    FN_CHECK(cudaGetLastError());
}

void gdn_step(float* S, const float* qkv_conv, const float* g, const float* beta, float* out, int T, int n_k, int n_v, bool modulo_pairing, cudaStream_t s) {
    if (T < 1) std::abort(); FN_GDN_STEP4_W64_TRY(S, qkv_conv, g, beta, out, T, n_k, n_v, modulo_pairing, s)
#if !defined(__HIP_PLATFORM_AMD__)
    static const bool four = [] {
        const char* e = std::getenv("STARLIGHT_FN_GDN_STEP4");
        return !(e && e[0] == '0');
    }();
    static const int fault = [] {
        const char* e = std::getenv("STARLIGHT_GDN_FAULT");
        return e ? std::atoi(e) : 0;
    }();
    if (four) {
        gdn_step4_k<<<n_v * 16, 32, 0, s>>>(S, qkv_conv, g, beta, out, T, n_k, n_v, modulo_pairing ? 1 : 0, fault);
        FN_CHECK(cudaGetLastError());
        return;
    }
#endif
    gdn_step_k<<<n_v * 4, 32, 0, s>>>(S, qkv_conv, g, beta, out, T, n_k, n_v, modulo_pairing ? 1 : 0);
    FN_CHECK(cudaGetLastError());
}

void gdn_out_norm(const float* out, const float* z, const float* norm_w, float* y, int T, int n_v, float eps, cudaStream_t s) {
    gdn_out_norm_k<<<T * n_v, 128, 0, s>>>(out, z, norm_w, y, n_v, eps);
    FN_CHECK(cudaGetLastError());
}

void gdn_conv_l2_gates(const float* qkv, const float* conv_w, float* conv_state, float* out, const float* a, const float* b, const float* A, const float* dt_bias, float* g, float* beta, int T,
                       int n_k, int n_v, cudaStream_t s) {
    if (T < 1 || T > kMaxT || n_v > 128) std::abort();
    gdn_conv_l2_gates_k<<<2 * n_k + n_v + 1, 128, 0, s>>>(qkv, conv_w, conv_state, out, T, n_k, a, b, A, dt_bias, g, beta, n_v);
    FN_CHECK(cudaGetLastError());
}

void gdn_out_norm_q8(const float* out, const float* z, const float* norm_w, void* q8, int T, int n_v, float eps, cudaStream_t s) {
    gdn_out_norm_q8_k<<<T * n_v, 128, 0, s>>>(out, z, norm_w, static_cast<Q81Block*>(q8), eps);
    FN_CHECK(cudaGetLastError());
}

size_t kv_row_bytes(int dtype, int hd) {
    if (hd != 256) return 0;
    switch (dtype) {
        case kKvF32: return 1024;
        case kKvF16: return 512;
        case kKvQ8: return 256;
        case kKvQ4: return 128;
        default: return 0;
    }
}
size_t kv_scale_row_bytes(int dtype, int hd) { return hd == 256 && (dtype == kKvQ8 || dtype == kKvQ4) ? 16 : 0; }

void kv_quantize_rows(const float* src, void* data, void* scales, int rows, int dtype, cudaStream_t s) {
    if (rows < 1 || kv_row_bytes(dtype, 256) == 0) std::abort();
    switch (dtype) {
        case kKvF32: kv_quant_rows_k<kKvF32><<<rows, 256, 0, s>>>(src, data, scales); break;
        case kKvF16: kv_quant_rows_k<kKvF16><<<rows, 256, 0, s>>>(src, data, scales); break;
        case kKvQ8: kv_quant_rows_k<kKvQ8><<<rows, 256, 0, s>>>(src, data, scales); break;
        default: kv_quant_rows_k<kKvQ4><<<rows, 256, 0, s>>>(src, data, scales); break;
    }
    FN_CHECK(cudaGetLastError());
}

void qsa_prep(const float* qg, const float* kin, const float* vin, const float* q_scale, const float* k_scale, const float* cos_t, const float* sin_t,
              float* q_out, void* kcache, void* vcache, void* kscale, void* vscale, int kv_dtype, int T, int pos0, int H, int KV, int hd, int rd, int max_ctx, float eps,
              cudaStream_t s) {
    if (hd != 256 || pos0 + T > max_ctx || kv_row_bytes(kv_dtype, hd) == 0 || (kv_scale_row_bytes(kv_dtype, hd) != 0 && (!kscale || !vscale))) {
        std::fprintf(stderr, "qsa_prep: hd=%d pos0+T=%d max_ctx=%d kv_dtype=%d\n", hd, pos0 + T, max_ctx, kv_dtype);
        std::abort();
    }
    const dim3 grid(T, H + KV);
    switch (kv_dtype) {
        case kKvF32: qsa_prep_k<kKvF32><<<grid, 256, 0, s>>>(qg, kin, vin, q_scale, k_scale, cos_t, sin_t, q_out, kcache, vcache, kscale, vscale, pos0, H, KV, hd, rd, max_ctx, eps); break;
        case kKvF16: qsa_prep_k<kKvF16><<<grid, 256, 0, s>>>(qg, kin, vin, q_scale, k_scale, cos_t, sin_t, q_out, kcache, vcache, kscale, vscale, pos0, H, KV, hd, rd, max_ctx, eps); break;
        case kKvQ8: qsa_prep_k<kKvQ8><<<grid, 256, 0, s>>>(qg, kin, vin, q_scale, k_scale, cos_t, sin_t, q_out, kcache, vcache, kscale, vscale, pos0, H, KV, hd, rd, max_ctx, eps); break;
        default: qsa_prep_k<kKvQ4><<<grid, 256, 0, s>>>(qg, kin, vin, q_scale, k_scale, cos_t, sin_t, q_out, kcache, vcache, kscale, vscale, pos0, H, KV, hd, rd, max_ctx, eps); break;
    }
    FN_CHECK(cudaGetLastError());
}

#if defined(__HIP_PLATFORM_AMD__)
static constexpr size_t kSmemMax = 64 * 1024 - 1056;
#else
static constexpr size_t kSmemMax = 96 * 1024;
#endif

int qsa_dense_max_keys(int hd) { return hd == 256 ? static_cast<int>(kSmemMax / sizeof(float)) : 0; }

void qsa_attn(const float* q, const float* qg, const float* kcache, const float* vcache, float* o, int T, int pos0, int H, int KV, int hd, int max_ctx,
              cudaStream_t s) {
    const size_t smem = (size_t) (pos0 + T) * sizeof(float);
    if (hd != 256 || smem > kSmemMax) {
        std::fprintf(stderr, "qsa_attn: hd=%d ctx=%d: the dense kernel keeps a 4 B score per key in LDS (limit %zu keys on this build); use the split-KV route (STARLIGHT_FN_ATTN=auto|split)\n",
                     hd, pos0 + T, kSmemMax / sizeof(float));
        std::abort();
    }
    static const size_t static_lds = lds_static_bytes(qsa_attn_k);
    if (smem + static_lds > 48 * 1024) FN_CHECK(cudaFuncSetAttribute(qsa_attn_k, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
    qsa_attn_k<<<dim3(T, H), 256, smem, s>>>(q, qg, kcache, vcache, o, pos0, H, KV, hd, max_ctx);
    FN_CHECK(cudaGetLastError());
}

int qsa_split_cap(int max_ctx) { return std::max(96, (max_ctx + 767) / 768) + 2; }

int qsa_split_chunk(int n_max) {
    int c = (n_max + 95) / 96;
    c = (c + 31) / 32 * 32;
    return std::min(std::max(c, 32), 768);
}

size_t qsa_split_ws_bytes(int H, int hd, int max_ctx) {
    const size_t cap = (size_t) qsa_split_cap(max_ctx);
    const size_t dense = ((size_t) kMaxT * H * cap * hd + 2 * (size_t) kMaxT * H * cap) * sizeof(float);
    const size_t gathered = ((size_t) kSelSlots * H * hd + 2 * (size_t) kSelSlots * H) * sizeof(float);
    return std::max(dense, gathered);
}

void qsa_attn_split(const float* q, const float* qg, const void* kcache, const void* vcache, const void* kscale, const void* vscale, int kv_dtype, float* o, float* ws,
                    int T, int pos0, int H, int KV, int hd, int max_ctx, int sab_flags, cudaStream_t s) {
    const int cap = qsa_split_cap(max_ctx);
    if (hd != 256 || KV <= 0 || H != kSplitG * KV || T < 1 || T > kMaxT || pos0 + T > max_ctx || cap > 1024 || kv_row_bytes(kv_dtype, hd) == 0 ||
        (kv_scale_row_bytes(kv_dtype, hd) != 0 && (!kscale || !vscale))) {
        std::fprintf(stderr, "qsa_attn_split: hd=%d H=%d KV=%d T=%d ctx=%d max_ctx=%d kv_dtype=%d (needs hd 256, H = 12 x KV, T <= %d, cap %d <= 1024)\n", hd, H, KV, T, pos0 + T,
                     max_ctx, kv_dtype, kMaxT, cap);
        std::abort();
    }
    const int chunk = qsa_split_chunk(pos0 + T);
    const int nsplit = (pos0 + T + chunk - 1) / chunk;
    float* part_acc = ws;
    float* part_m = ws + (size_t) kMaxT * H * cap * hd;
    float* part_l = part_m + (size_t) kMaxT * H * cap;
    const size_t smem = (size_t) (kSplitG * 256 + kSplitG * chunk) * sizeof(float);
    const dim3 grid(T, nsplit, KV);
#define FN_SPLIT_LAUNCH(KVD_)                                                                                                                                     \
    do {                                                                                                                                                          \
        static const size_t static_lds_ = lds_static_bytes(qsa_attn_split_k<KVD_>);           \
        if (smem + static_lds_ > 48 * 1024) FN_CHECK(cudaFuncSetAttribute(qsa_attn_split_k<KVD_>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));        \
        qsa_attn_split_k<KVD_><<<grid, 256, smem, s>>>(q, kcache, vcache, kscale, vscale, part_acc, part_m, part_l, pos0, H, KV, hd, max_ctx, chunk, cap, sab_flags, nullptr, nullptr, 0); \
        if (cudaError_t e_ = cudaGetLastError(); e_ != cudaSuccess) {                                                                                             \
            std::fprintf(stderr, "qsa_attn_split launch failed (%s): kv_dtype=%d T=%d pos0=%d chunk=%d nsplit=%d dynamic LDS=%zu B max_ctx=%d\n", cudaGetErrorString(e_), kv_dtype, T, pos0, chunk, nsplit, smem, max_ctx); \
            std::abort();                                                                                                                                         \
        }                                                                                                                                                         \
    } while (0)
    switch (kv_dtype) {
        case kKvF32: FN_SPLIT_LAUNCH(kKvF32); break;
        case kKvF16: FN_SPLIT_LAUNCH(kKvF16); break;
        case kKvQ8: FN_SPLIT_LAUNCH(kKvQ8); break;
        default: FN_SPLIT_LAUNCH(kKvQ4); break;
    }
#undef FN_SPLIT_LAUNCH
    qsa_attn_combine_k<<<dim3(T, H), 256, 0, s>>>(qg, part_acc, part_m, part_l, o, pos0, H, hd, chunk, cap, sab_flags, nullptr);
    FN_CHECK(cudaGetLastError());
}

void qsa_attn_split_sel(const float* q, const float* qg, const void* kcache, const void* vcache, const void* kscale, const void* vscale, int kv_dtype, const int* sel, const int* nkeys,
                        int sel_w, float* o, float* ws, int T, int chunk, int H, int KV, int hd, int max_ctx, cudaStream_t s) {
    const int cap = (kSelKeysMax + chunk - 1) / chunk;
    if (hd != 256 || KV <= 0 || H != kSplitG * KV || T < 1 || T * cap > kSelSlots || (chunk != 32 && chunk != 64 && chunk != 128) || kv_row_bytes(kv_dtype, hd) == 0 ||
        kv_dtype == kKvF32 || !kscale || !vscale || !sel || !nkeys) {
        std::fprintf(stderr, "qsa_attn_split_sel: hd=%d H=%d KV=%d T=%d chunk=%d cap=%d (slots %d) kv_dtype=%d (needs the quantised formats, hd 256, H = 12 x KV, T x cap <= %d)\n", hd, H, KV, T, chunk,
                     cap, kSelSlots, kv_dtype, kSelSlots);
        std::abort();
    }
    float* part_acc = ws;
    float* part_m = ws + (size_t) kSelSlots * H * hd;
    float* part_l = part_m + (size_t) kSelSlots * H;
    const size_t smem = (size_t) (kSplitG * 256 + kSplitG * chunk) * sizeof(float);
    const dim3 grid(T, cap, KV);
#define FN_SEL_LAUNCH(KVD_)                                                                                                                                      \
    qsa_attn_split_k<KVD_, true><<<grid, 256, smem, s>>>(q, kcache, vcache, kscale, vscale, part_acc, part_m, part_l, 0, H, KV, hd, max_ctx, chunk, cap, 0, sel, nkeys, sel_w); \
    FN_CHECK(cudaGetLastError())
    switch (kv_dtype) {
        case kKvF16: FN_SEL_LAUNCH(kKvF16); break;
        case kKvQ8: FN_SEL_LAUNCH(kKvQ8); break;
        default: FN_SEL_LAUNCH(kKvQ4); break;
    }
#undef FN_SEL_LAUNCH
    qsa_attn_combine_k<<<dim3(T, H), 256, 0, s>>>(qg, part_acc, part_m, part_l, o, 0, H, hd, chunk, cap, 0, nkeys);
    FN_CHECK(cudaGetLastError());
}

void router_topk(const float* logits, int32_t* ids, float* w, int T, int n_exp, int K, cudaStream_t s, int32_t* ids_host, int32_t ids_tag) {
    if (n_exp > 512 || K > 16) std::abort();
    router_topk_k<<<T, 512, 0, s>>>(logits, ids, w, n_exp, K, ids_host, ids_tag);
    FN_CHECK(cudaGetLastError());
}

__global__ void rw_noise_k(float* __restrict__ w, std::size_t n, std::uint32_t seed) {
    const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    std::uint32_t h = (static_cast<std::uint32_t>(i) + seed) * 2654435761u;
    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    if (h & 1u) w[i] = __uint_as_float(__float_as_uint(w[i]) + ((h & 2u) ? 1u : 0xFFFFFFFFu));
}
void rw_ulp_noise(float* w, std::size_t n, std::uint32_t seed, cudaStream_t s) {
    rw_noise_k<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(w, n, seed);
    FN_CHECK(cudaGetLastError());
}

__global__ void spin_k(unsigned long long ns) {
    unsigned long long t0, t1;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
    do { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1)); } while (t1 - t0 < ns);
}

void spin_ns(unsigned long long ns, cudaStream_t s) {
    spin_k<<<1, 1, 0, s>>>(ns);
    FN_CHECK(cudaGetLastError());
}

void moe_combine_inject(const float* rows, const float* w, const float* sgate_logit, const float* shared, float* x, const float* inj, int T, int K, int D, cudaStream_t s) {
    moe_combine_inject_k<<<dim3((D + 255) / 256, T), 256, 0, s>>>(rows, w, sgate_logit, shared, x, inj, K, D);
    FN_CHECK(cudaGetLastError());
}

void moe_combine(const float* rows, const float* w, const float* sgate_logit, const float* shared, float* out, int T, int K, int D, cudaStream_t s) {
    moe_combine_k<<<dim3((D + 255) / 256, T), 256, 0, s>>>(rows, w, sgate_logit, shared, out, K, D);
    FN_CHECK(cudaGetLastError());
}

#if defined(__CUDACC__)
__global__ void __launch_bounds__(256) moe_tables_gather_k(unsigned long long* gp, int* gs, int* ngd, int* ed, int* et, const unsigned long long* gp_h, const int* gs_h,
                                                            const int* ng_h, const int* ed_h, const int* et_h, int G, int E) {
    constexpr int kPer = 2;
    const int t = threadIdx.x;
    unsigned long long a[kPer];
    int b[kPer], c[kPer], d[kPer], n = 0;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = t + j * 256;
        a[j] = i < G ? gp_h[i] : 0ull;
        b[j] = i <= G ? gs_h[i] : 0;
        c[j] = i < E ? ed_h[i] : 0;
        d[j] = i < E ? et_h[i] : 0;
    }
    if (t < 2) n = ng_h[t];
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = t + j * 256;
        if (i < G) gp[i] = a[j];
        if (i <= G) gs[i] = b[j];
        if (i < E) {
            ed[i] = c[j];
            et[i] = d[j];
        }
    }
    if (t < 2) ngd[t] = n;
}
#else
__global__ void __launch_bounds__(256) moe_tables_gather_k(unsigned long long* gp, int* gs, int* ngd, int* ed, int* et, const unsigned long long* gp_h, const int* gs_h,
                                                            const int* ng_h, const int* ed_h, const int* et_h, int G, int E) {
    for (int i = threadIdx.x; i < G; i += blockDim.x) gp[i] = gp_h[i];
    for (int i = threadIdx.x; i <= G; i += blockDim.x) gs[i] = gs_h[i];
    for (int i = threadIdx.x; i < E; i += blockDim.x) {
        ed[i] = ed_h[i];
        et[i] = et_h[i];
    }
    if (threadIdx.x < 2) ngd[threadIdx.x] = ng_h[threadIdx.x];
}
#endif

void moe_tables_gather(unsigned long long* grp_ptr, int32_t* grp_start, int32_t* n_groups, int32_t* ent_dst, int32_t* ent_tok, const unsigned long long* grp_ptr_h,
                       const int32_t* grp_start_h, const int32_t* n_groups_h, const int32_t* ent_dst_h, const int32_t* ent_tok_h, int G, int E, cudaStream_t s) {
    moe_tables_gather_k<<<1, 256, 0, s>>>(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, grp_ptr_h, grp_start_h, n_groups_h, ent_dst_h, ent_tok_h, G, E);
    FN_CHECK(cudaGetLastError());
}

void ple_gate(const float* key_n, const float* q_n, const float* val, float* gv, int T, int D, cudaStream_t s) {
    ple_gate_k<<<dim3(4, T), 256, 0, s>>>(key_n, q_n, val, gv, D);
    FN_CHECK(cudaGetLastError());
}

void ple_conv_add(float* x, const float* gv, const float* gvn, const uint16_t* conv_w_f16, float* hist, int T, int C, int K, int dil, cudaStream_t s) {
    if (T < 1 || T > kMaxT || K != 4 || dil * (K - 1) > 16) std::abort();
    ple_conv_add_k<<<(C + 255) / 256, 256, 0, s>>>(x, gv, gvn, conv_w_f16, hist, T, C, K, dil);
    FN_CHECK(cudaGetLastError());
}

void ple_conv_add_rows(float* x, const float* gv, const float* gvn, const uint16_t* conv_w_f16, float* hist, int T, int C, int K, int dil, cudaStream_t s) {
    const int H = dil * (K - 1);
    if (T < 1 || T > 65535 || K != 4 || H > 16) std::abort();
    ple_conv_rows_k<<<dim3((C + 255) / 256, T), 256, 0, s>>>(x, gv, gvn, conv_w_f16, hist, C, K, dil);
    FN_CHECK(cudaGetLastError());
    ple_hist_roll_k<<<(C + 255) / 256, 256, 0, s>>>(hist, gvn, T, C, H);
    FN_CHECK(cudaGetLastError());
}

__global__ void hist_replay_k(const float* __restrict__ snap, const float* __restrict__ rows, float* __restrict__ hist, int Tm, int C, int H) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    for (int i = 0; i < H; ++i) {
        const int j = Tm + i;
        hist[(size_t) ch * H + i] = (j < H) ? snap[(size_t) ch * H + j] : rows[(size_t) (j - H) * C + ch];
    }
}

void hist_replay(const float* snap, const float* rows, float* hist, int Tm, int C, int H, cudaStream_t s) {
    hist_replay_k<<<(C + 255) / 256, 256, 0, s>>>(snap, rows, hist, Tm, C, H);
    FN_CHECK(cudaGetLastError());
}

namespace {
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return bi < 0 || v > bv || (v == bv && i < bi); }

__global__ void __launch_bounds__(256) argmax_p1_k(const float* __restrict__ lg, int V, const unsigned char* __restrict__ valid, ArgmaxExcl ex, float* __restrict__ pv, int* __restrict__ pi) {
    __shared__ float sv[256];
    __shared__ int si[256];
    const int t = blockIdx.y, b = blockIdx.x, nb = gridDim.x;
    const float* row = lg + (size_t) t * V;
    float bv = 0.f;
    int bi = -1;
    for (int i = b * blockDim.x + threadIdx.x; i < V; i += nb * blockDim.x) {
        const float v = row[i];
        if (v != v) continue;
        if (valid && !valid[i]) continue;
        bool skip = false;
        for (int e = 0; e < ex.n; ++e) skip |= (i == ex.id[e]);
        if (skip) continue;
        if (better(v, i, bv, bi)) { bv = v; bi = i; }
    }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = 128; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            const float ov = sv[threadIdx.x + o];
            const int oi = si[threadIdx.x + o];
            if (oi >= 0 && better(ov, oi, sv[threadIdx.x], si[threadIdx.x])) { sv[threadIdx.x] = ov; si[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { pv[t * nb + b] = sv[0]; pi[t * nb + b] = si[0]; }
}

__global__ void argmax_p2_k(const float* __restrict__ pv, const int* __restrict__ pi, int nb, int* __restrict__ out, float* __restrict__ out_val) {
    const int t = blockIdx.x;
    float bv = 0.f;
    int bi = -1;
    for (int b = 0; b < nb; ++b) {
        const int i = pi[t * nb + b];
        if (i >= 0 && better(pv[t * nb + b], i, bv, bi)) { bv = pv[t * nb + b]; bi = i; }
    }
    out[t] = bi;
    if (out_val) out_val[t] = bv;
}
}

void argmax_rows(const float* logits, int T, int V, const unsigned char* valid, ArgmaxExcl excl, float* part_val, int* part_idx, int* out, cudaStream_t s, float* out_val) {
    if (T < 1 || T > kMaxT || excl.n < 0 || excl.n > 8) std::abort();
    argmax_p1_k<<<dim3(kArgmaxBlocks, T), 256, 0, s>>>(logits, V, valid, excl, part_val, part_idx);
    FN_CHECK(cudaGetLastError());
    argmax_p2_k<<<T, 1, 0, s>>>(part_val, part_idx, kArgmaxBlocks, out, out_val);
    FN_CHECK(cudaGetLastError());
}

namespace {
constexpr int kNllThreads = 512;
__global__ void __launch_bounds__(kNllThreads) nll_rows_k(const float* __restrict__ lg, int V, int domain, const int* __restrict__ tgt, float* __restrict__ o_nll, int* __restrict__ o_top1, float* __restrict__ o_p1,
                                                         const int* __restrict__ ref_ids, const float* __restrict__ ref_lp, int K, float* __restrict__ o_kl, float* __restrict__ o_dp0) {
    __shared__ float sv[kNllThreads];
    __shared__ int si[kNllThreads];
    __shared__ double sd[kNllThreads];
    const int t = blockIdx.x;
    const float* row = lg + (size_t) t * V;
    float bv = 0.f;
    int bi = -1;
    for (int i = threadIdx.x; i < domain; i += blockDim.x) {
        const float v = row[i];
        if (v != v) continue;
        if (bi < 0 || v > bv) { bv = v; bi = i; }
    }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (int o = kNllThreads / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            const float ov = sv[threadIdx.x + o];
            const int oi = si[threadIdx.x + o];
            if (oi >= 0 && better(ov, oi, sv[threadIdx.x], si[threadIdx.x])) { sv[threadIdx.x] = ov; si[threadIdx.x] = oi; }
        }
        __syncthreads();
    }
    const float mx = sv[0];
    const int best = si[0];
    __syncthreads();
    double z = 0.0;
    for (int i = threadIdx.x; i < domain; i += blockDim.x) {
        const float v = row[i];
        if (v == v) z += (double) expf(v - mx);
    }
    sd[threadIdx.x] = z;
    __syncthreads();
    for (int o = kNllThreads / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) sd[threadIdx.x] += sd[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const int g = tgt[t];
        const double lz = log(sd[0]);
        o_nll[t] = (g >= 0 && g < domain && best >= 0) ? (float) (lz - (double) (row[g] - mx)) : __int_as_float(0x7fc00000);
        o_top1[t] = best;
        o_p1[t] = best >= 0 ? (float) (1.0 / sd[0]) : 0.f;
        if (ref_ids != nullptr) {
            const int* ri = ref_ids + (size_t) t * K;
            const float* rl = ref_lp + (size_t) t * K;
            double kl = 0.0, ps = 0.0, qs = 0.0, dp0 = 0.0;
            for (int j = 0; j < K; ++j) {
                const double lp = (double) rl[j];
                const double lq = (double) (row[ri[j]] - mx) - lz;
                const double p = exp(lp), q = exp(lq);
                kl += p * (lp - lq);
                ps += p;
                qs += q;
                if (j == 0) dp0 = q - p;
            }
            const double pr = fmax(1.0 - ps, 0.0), qr = fmax(1.0 - qs, 1e-12);
            if (pr > 1e-9) kl += pr * (log(pr) - log(qr));
            o_kl[t] = (float) kl;
            o_dp0[t] = (float) dp0;
        }
    }
}
}

void nll_rows(const float* logits, int T, int V, int domain, const int* targets, float* out_nll, int* out_top1, float* out_p1, cudaStream_t s) {
    if (T < 1 || T > kMaxT || domain < 1 || domain > V) std::abort();
    nll_rows_k<<<T, kNllThreads, 0, s>>>(logits, V, domain, targets, out_nll, out_top1, out_p1, nullptr, nullptr, 0, nullptr, nullptr);
    FN_CHECK(cudaGetLastError());
}

void nll_kl_rows(const float* logits, int T, int V, int domain, const int* targets, const int* ref_ids, const float* ref_lp, int K, float* out_nll, int* out_top1, float* out_p1, float* out_kl, float* out_dp0,
                 cudaStream_t s) {
    if (T < 1 || T > kMaxT || domain < 1 || domain > V || K < 1 || K > kTopkMax) std::abort();
    nll_rows_k<<<T, kNllThreads, 0, s>>>(logits, V, domain, targets, out_nll, out_top1, out_p1, ref_ids, ref_lp, K, out_kl, out_dp0);
    FN_CHECK(cudaGetLastError());
}

namespace {
constexpr int kTopkThreads = 256;
constexpr int kTopkJ1 = 32;
constexpr int kTopkJ2 = (kTopkBlocks * kTopkMax) / kTopkThreads;

__device__ __forceinline__ unsigned long long topk_key(float f, int id) {
    f += 0.0f;
    unsigned u = __float_as_uint(f);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (static_cast<unsigned long long>(u) << 32) | static_cast<unsigned long long>(0xFFFFFFFFu - static_cast<unsigned>(id));
}

__device__ __forceinline__ unsigned long long shfl_xor_u64(unsigned long long v, int o) {
    const unsigned lo = __shfl_xor_sync(0xffffffffu, static_cast<unsigned>(v), o);
    const unsigned hi = __shfl_xor_sync(0xffffffffu, static_cast<unsigned>(v >> 32), o);
    return (static_cast<unsigned long long>(hi) << 32) | lo;
}

__device__ __forceinline__ unsigned long long block_max_u64(unsigned long long v, unsigned long long (*red)[kTopkThreads / 32], int parity) {
#pragma unroll
    for (int o = 16; o; o >>= 1) {
        const unsigned long long w = shfl_xor_u64(v, o);
        v = w > v ? w : v;
    }
    const int wv = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (l == 0) red[parity][wv] = v;
    __syncthreads();
    unsigned long long m = red[parity][0];
#pragma unroll
    for (int i = 1; i < kTopkThreads / 32; ++i) m = red[parity][i] > m ? red[parity][i] : m;
    return m;
}

template <int J>
__device__ __forceinline__ void block_topk_rounds(unsigned long long (&key)[J], int K, unsigned long long* __restrict__ out, unsigned long long (*red)[kTopkThreads / 32]) {
    unsigned long long best = 0;
#pragma unroll
    for (int j = 0; j < J; ++j) best = key[j] > best ? key[j] : best;
    for (int r = 0; r < K; ++r) {
        const unsigned long long win = block_max_u64(best, red, r & 1);
        if (threadIdx.x == 0) out[r] = win;
        if (win == 0) continue;
        if (best == win) {
            best = 0;
#pragma unroll
            for (int j = 0; j < J; ++j) {
                if (key[j] == win) key[j] = 0;
                best = key[j] > best ? key[j] : best;
            }
        }
    }
}

__global__ void __launch_bounds__(kTopkThreads) topk_p1_k(const float* __restrict__ lg, int V, int id0, const unsigned char* __restrict__ valid, ArgmaxExcl ex, int K, unsigned long long* __restrict__ part) {
    __shared__ unsigned long long red[2][kTopkThreads / 32];
    const int t = blockIdx.y, b = blockIdx.x;
    const float* row = lg + static_cast<size_t>(t) * V;
    unsigned long long key[kTopkJ1];
#pragma unroll
    for (int j = 0; j < kTopkJ1; ++j) {
        const int i = (j * kTopkBlocks + b) * kTopkThreads + threadIdx.x;
        unsigned long long kk = 0;
        if (i < V) {
            const float v = row[i];
            bool ok = (v == v) && (!valid || valid[i]);
            for (int e = 0; e < ex.n; ++e) ok = ok && (i + id0 != ex.id[e]);
            if (ok) kk = topk_key(v, i + id0);
        }
        key[j] = kk;
    }
    block_topk_rounds<kTopkJ1>(key, K, part + (static_cast<size_t>(t) * kTopkBlocks + b) * kTopkMax, red);
}

__global__ void __launch_bounds__(kTopkThreads) topk_p2_k(const unsigned long long* __restrict__ part, int K, unsigned long long* __restrict__ out) {
    __shared__ unsigned long long red[2][kTopkThreads / 32];
    const int t = blockIdx.x;
    const unsigned long long* src = part + static_cast<size_t>(t) * kTopkBlocks * kTopkMax;
    unsigned long long key[kTopkJ2];
#pragma unroll
    for (int j = 0; j < kTopkJ2; ++j) {
        const int c = j * kTopkThreads + threadIdx.x;
        key[j] = (c % kTopkMax) < K ? src[c] : 0ull;
    }
    block_topk_rounds<kTopkJ2>(key, K, out + static_cast<size_t>(t) * kTopkMax, red);
}

__global__ void __launch_bounds__(kTopkThreads) topk_merge_k(const unsigned long long* __restrict__ a, const unsigned long long* __restrict__ b, int K, unsigned long long* __restrict__ out) {
    __shared__ unsigned long long red[2][kTopkThreads / 32];
    const int t = blockIdx.x, c = threadIdx.x;
    unsigned long long key[1];
    key[0] = c < K ? a[static_cast<size_t>(t) * kTopkMax + c] : (c >= kTopkMax && c - kTopkMax < K ? b[static_cast<size_t>(t) * kTopkMax + (c - kTopkMax)] : 0ull);
    block_topk_rounds<1>(key, K, out + static_cast<size_t>(t) * kTopkMax, red);
}
}

namespace {
__device__ __forceinline__ unsigned long long splitmix64_d(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

__global__ void sample_ranked_k(const unsigned long long* keys, int K, float temperature, float top_p, double u, int gumbel, unsigned long long seed, unsigned long long index, int* out) {
    if (threadIdx.x != 0) return;
    int ids[kTopkMax];
    float lg[kTopkMax];
    int n = 0;
    for (int j = 0; j < K; ++j) {
        const unsigned long long key = keys[j];
        if (key == 0) break;
        const unsigned uu = static_cast<unsigned>(key >> 32);
        const unsigned bits = (uu & 0x80000000u) ? (uu & 0x7fffffffu) : ~uu;
        lg[n] = __uint_as_float(bits);
        ids[n] = static_cast<int>(0xFFFFFFFFu - static_cast<unsigned>(key & 0xFFFFFFFFull));
        ++n;
    }
    if (n == 0) {
        out[0] = 0;
        return;
    }
    double p[kTopkMax];
    const double mx = static_cast<double>(lg[0]);
    double sum = 0;
    for (int j = 0; j < n; ++j) {
        p[j] = exp((static_cast<double>(lg[j]) - mx) / static_cast<double>(temperature));
        sum += p[j];
    }
    double cum = 0;
    int keep = n;
    for (int j = 0; j < n; ++j) {
        cum += p[j] / sum;
        if (cum >= static_cast<double>(top_p)) {
            keep = j + 1;
            break;
        }
    }
    if (gumbel) {
        int best = ids[0];
        double best_key = __longlong_as_double(0x7FF0000000000000ll);
        const unsigned long long ih = index * 0xD6E8FEB86659FD93ull + 0x2545F4914F6CDD1Dull;
        const unsigned long long sh = splitmix64_d(seed);
        for (int j = 0; j < keep; ++j) {
            const unsigned long long h = splitmix64_d(sh ^ ih ^ splitmix64_d(static_cast<unsigned long long>(ids[j]) + 0xA24BAED4963EE407ull));
            const double uj = (static_cast<double>(h >> 11) + 0.5) * (1.0 / 9007199254740992.0);
            const double key = -log(uj) / p[j];
            if (key < best_key) {
                best_key = key;
                best = ids[j];
            }
        }
        out[0] = best;
        return;
    }
    double s2 = 0;
    for (int j = 0; j < keep; ++j) s2 += p[j];
    double r = u * s2;
    int pick = ids[keep - 1];
    for (int j = 0; j < keep; ++j) {
        r -= p[j];
        if (r < 0) {
            pick = ids[j];
            break;
        }
    }
    out[0] = pick;
}
}

void sample_ranked(const unsigned long long* keys_row, int K, float temperature, float top_p, double u, int* out, cudaStream_t s, bool gumbel, unsigned long long seed, unsigned long long index) {
    if (K < 1 || K > kTopkMax) std::abort();
    sample_ranked_k<<<1, 32, 0, s>>>(keys_row, K, temperature, top_p, u, gumbel ? 1 : 0, seed, index, out);
    FN_CHECK(cudaGetLastError());
}

void topk_rows(const float* logits, int T, int V, const unsigned char* valid, ArgmaxExcl excl, int K, unsigned long long* part, unsigned long long* out, cudaStream_t s) {
    topk_rows_part(logits, T, V, 0, valid, excl, K, part, out, s);
}

void topk_rows_part(const float* logits, int T, int V, int id0, const unsigned char* valid, ArgmaxExcl excl, int K, unsigned long long* part, unsigned long long* out, cudaStream_t s) {
    if (T < 1 || T > kMaxT || K < 1 || K > kTopkMax || excl.n < 0 || excl.n > 8 || id0 < 0 || V > kTopkBlocks * kTopkThreads * kTopkJ1) std::abort();
    topk_p1_k<<<dim3(kTopkBlocks, T), kTopkThreads, 0, s>>>(logits, V, id0, valid, excl, K, part);
    FN_CHECK(cudaGetLastError());
    topk_p2_k<<<T, kTopkThreads, 0, s>>>(part, K, out);
    FN_CHECK(cudaGetLastError());
}

void topk_merge_rows(const unsigned long long* a, const unsigned long long* b, int T, int K, unsigned long long* out, cudaStream_t s) {
    if (T < 1 || T > kMaxT || K < 1 || K > kTopkMax) std::abort();
    topk_merge_k<<<T, kTopkThreads, 0, s>>>(a, b, K, out);
    FN_CHECK(cudaGetLastError());
}


namespace {
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__global__ void __launch_bounds__(256) f32_to_bf16_k(const float* __restrict__ x, uint16_t* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = f32_to_bf16_rn(x[i]);
}

__global__ void __launch_bounds__(256) hc_norm_bf16_k(const float* __restrict__ x, const float* __restrict__ scale, uint16_t* __restrict__ xb, float* __restrict__ inv_out, int n_groups, int group,
                                                       float eps) {
    __shared__ float sm[8];
    const int g = blockIdx.x, t = blockIdx.y;
    const size_t base = (size_t) t * n_groups * group + (size_t) g * group;
    float ss = 0.f;
    for (int c = threadIdx.x; c < group; c += blockDim.x) {
        const float v = x[base + c];
        ss = fmaf(v, v, ss);
    }
    ss = block_sum(ss, sm);
    const float inv = 1.f / sqrtf(ss / (float) group + eps);
    if (threadIdx.x == 0) inv_out[(size_t) t * n_groups + g] = inv;
    for (int c = threadIdx.x; c < group; c += blockDim.x) xb[base + c] = f32_to_bf16_rn(x[base + c] * inv * scale[(size_t) g * group + c]);
}

__global__ void hc_sig_combine_k(const float* __restrict__ g, const float* __restrict__ x, const float* __restrict__ scale, const float* __restrict__ inv, float* __restrict__ mixed, int D) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float a = 0.f;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t i = (size_t) t * 4 * D + (size_t) s * D + c;
        const float n = x[i] * inv[t * 4 + s] * scale[(size_t) s * D + c];
        a += apply_act<2>(g[i]) * n;
    }
    mixed[(size_t) t * D + c] = 0.25f * a;
}

__global__ void __launch_bounds__(256) hc_split_act_k(const float* __restrict__ a, uint16_t* __restrict__ xb2, float* __restrict__ inj, int R, int HC, int ld) {
    const int t = blockIdx.x;
    const float* row = a + (size_t) t * ld;
    for (int j = threadIdx.x; j < R; j += blockDim.x) xb2[(size_t) t * R + j] = f32_to_bf16_rn(apply_act<1>(row[j]));
    if (threadIdx.x < HC) inj[(size_t) t * HC + threadIdx.x] = apply_act<3>(row[R + threadIdx.x]);
}

template <int ACT>
__global__ void __launch_bounds__(256) act_to_bf16_k(const float* __restrict__ x, uint16_t* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = f32_to_bf16_rn(apply_act<ACT>(x[i]));
}

template <int ACT>
__global__ void __launch_bounds__(256) act_inplace_k(float* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = apply_act<ACT>(y[i]);
}

__global__ void __launch_bounds__(256) swiglu_to_bf16_k(const float* __restrict__ g, const float* __restrict__ u, uint16_t* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) y[i] = f32_to_bf16_rn(siluf_(g[i]) * u[i]);
}

__device__ __forceinline__ float half_bits_to_float(uint32_t h) {
    const uint32_t sign = (h & 0x8000u) << 16, ex = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    if (ex == 0) {
        const float f = (float) man * 5.9604644775390625e-08f;
        return sign ? -f : f;
    }
    if (ex == 31) return __uint_as_float(sign | 0x7f800000u | (man << 13));
    return __uint_as_float(sign | ((ex + 112u) << 23) | (man << 13));
}
__device__ __forceinline__ float half_at(const uint8_t* p) { return half_bits_to_float((uint32_t) p[0] | ((uint32_t) p[1] << 8)); }

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, int& sc, int& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

__constant__ int kIq4nlVals[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

template <int TYPE>
__device__ __forceinline__ float dq_elem(const uint8_t* b, int e);

template <>
__device__ __forceinline__ float dq_elem<8>(const uint8_t* b, int e) {
    return half_at(b) * (float) (int8_t) b[2 + e];
}
template <>
__device__ __forceinline__ float dq_elem<12>(const uint8_t* b, int e) {
    const float d = half_at(b), dmin = half_at(b + 2);
    const int g = e >> 6, hi = (e >> 5) & 1, l = e & 31;
    int sc, m;
    scale_min_k4(2 * g + hi, b + 4, sc, m);
    const uint8_t qb = b[16 + 32 * g + l];
    const int q = hi ? (qb >> 4) : (qb & 0xF);
    return d * (float) sc * (float) q - dmin * (float) m;
}
template <>
__device__ __forceinline__ float dq_elem<13>(const uint8_t* b, int e) {
    const float d = half_at(b), dmin = half_at(b + 2);
    const int g = e >> 6, hi = (e >> 5) & 1, l = e & 31;
    int sc, m;
    scale_min_k4(2 * g + hi, b + 4, sc, m);
    const uint8_t qb = b[48 + 32 * g + l];
    const int lo = hi ? (qb >> 4) : (qb & 0xF);
    const int h5 = (b[16 + l] >> (2 * g + hi)) & 1;
    return d * (float) sc * (float) (lo + 16 * h5) - dmin * (float) m;
}
template <>
__device__ __forceinline__ float dq_elem<14>(const uint8_t* b, int e) {
    const int n = e >> 7, r = e & 127, l = r & 31, qd = r >> 5;
    const uint8_t qlb = b[n * 64 + l + (qd & 1) * 32];
    const int lo = (qd >> 1) ? (qlb >> 4) : (qlb & 0xF);
    const int hb = (b[128 + n * 32 + l] >> (2 * qd)) & 3;
    const int q = (lo | (hb << 4)) - 32;
    const int sc = (int8_t) b[192 + n * 8 + (l >> 4) + 2 * qd];
    return half_at(b + 208) * (float) sc * (float) q;
}
template <>
__device__ __forceinline__ float dq_elem<23>(const uint8_t* b, int e) {
    const float d = half_at(b);
    const uint32_t sh = (uint32_t) b[2] | ((uint32_t) b[3] << 8);
    const int ib = e >> 5, i = e & 31, j = i & 15;
    const int ls = ((b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 0xf) | (((sh >> (2 * ib)) & 3) << 4);
    const uint8_t qb = b[8 + ib * 16 + j];
    const int q = (i >= 16) ? (qb >> 4) : (qb & 0xF);
    return d * (float) (ls - 32) * (float) kIq4nlVals[q];
}

template <>
__device__ __forceinline__ float dq_elem<20>(const uint8_t* b, int e) {
    const uint8_t qb = b[2 + (e & 15)];
    const int q = (e >= 16) ? (qb >> 4) : (qb & 0xF);
    return half_at(b) * (float) kIq4nlVals[q];
}

template <int TYPE, int BE, int BB>
__global__ void __launch_bounds__(256) dequant_bf16_k(const uint8_t* __restrict__ w, uint16_t* __restrict__ out, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t blk = i / BE;
    out[i] = f32_to_bf16_rn(dq_elem<TYPE>(w + blk * BB, (int) (i % BE)));
}

#if !defined(__HIP_PLATFORM_AMD__)
template <int TYPE, int BE, int BB>
__global__ void __launch_bounds__(256) dequant_f16_k(const uint8_t* __restrict__ w, uint16_t* __restrict__ out, size_t n) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const size_t blk = i / BE;
    const __half h = __float2half_rn(dq_elem<TYPE>(w + blk * BB, (int) (i % BE)));
    out[i] = *reinterpret_cast<const uint16_t*>(&h);
}
#endif

__global__ void __launch_bounds__(128) gdn_conv_l2_rows_k(const float* __restrict__ qkv, const float* __restrict__ cw, const float* __restrict__ cs, float* __restrict__ out, int n_k) {
    __shared__ float sm[4];
    const int hb = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int C = gridDim.x * 128;
    const int ch = hb * 128 + j;
    float xs[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int r = t - 3 + k;
        xs[k] = r >= 0 ? qkv[(size_t) r * C + ch] : cs[ch * 3 + (r + 3)];
    }
    const float w0 = cw[ch * 4 + 0], w1 = cw[ch * 4 + 1], w2 = cw[ch * 4 + 2], w3 = cw[ch * 4 + 3];
    float a = w0 * xs[0];
    a = fmaf(w1, xs[1], a);
    a = fmaf(w2, xs[2], a);
    a = fmaf(w3, xs[3], a);
    float y = siluf_(a);
    if (hb < 2 * n_k) {
        const float qscale = (hb < n_k) ? 0.08838834764831845f : 1.f;
        const float ss = block_sum(y * y, sm);
        y = y * (1.f / sqrtf(ss + 1e-6f)) * qscale;
    }
    out[(size_t) t * C + ch] = y;
}

__global__ void gdn_conv_state_k(const float* __restrict__ qkv, float* __restrict__ cs, int T, int C) {
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    const float o0 = cs[ch * 3 + 0], o1 = cs[ch * 3 + 1], o2 = cs[ch * 3 + 2];
    float n[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int m = T + k;
        n[k] = m < 3 ? (m == 0 ? o0 : (m == 1 ? o1 : o2)) : qkv[(size_t) (m - 3) * C + ch];
    }
    cs[ch * 3 + 0] = n[0];
    cs[ch * 3 + 1] = n[1];
    cs[ch * 3 + 2] = n[2];
}

__device__ __forceinline__ int gdn_rad_head(int h, int n_k, int n_v, int modulo) { return modulo ? (h % n_k) * (n_v / n_k) + h / n_k : h; }

__global__ void __launch_bounds__(128) gdn_conv_l2_rows_bf16_k(const float* __restrict__ qkv, const float* __restrict__ cw, const float* __restrict__ cs, uint16_t* __restrict__ qo,
                                                               uint16_t* __restrict__ ko, uint16_t* __restrict__ vo, int n_k, int n_v, int modulo) {
    __shared__ float sm[4];
    const int hb = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int C = gridDim.x * 128;
    const int ch = hb * 128 + j;
    float xs[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int r = t - 3 + k;
        xs[k] = r >= 0 ? qkv[(size_t) r * C + ch] : cs[ch * 3 + (r + 3)];
    }
    const float w0 = cw[ch * 4 + 0], w1 = cw[ch * 4 + 1], w2 = cw[ch * 4 + 2], w3 = cw[ch * 4 + 3];
    float a = w0 * xs[0];
    a = fmaf(w1, xs[1], a);
    a = fmaf(w2, xs[2], a);
    a = fmaf(w3, xs[3], a);
    float y = siluf_(a);
    if (hb < 2 * n_k) {
        const float ss = block_sum(y * y, sm);
        y = y * (1.f / sqrtf(ss + 1e-6f));
    }
    const uint16_t yb = f32_to_bf16_rn(y);
    if (hb < n_k) qo[((size_t) t * n_k + hb) * 128 + j] = yb;
    else if (hb < 2 * n_k) ko[((size_t) t * n_k + (hb - n_k)) * 128 + j] = yb;
    else vo[((size_t) t * n_v + gdn_rad_head(hb - 2 * n_k, n_k, n_v, modulo)) * 128 + j] = yb;
}

constexpr int kConvTT = 16;
__global__ void __launch_bounds__(128) gdn_conv_l2_rows_bf16_w_k(const float* __restrict__ qkv, const float* __restrict__ cw, const float* __restrict__ cs, uint16_t* __restrict__ qo,
                                                                 uint16_t* __restrict__ ko, uint16_t* __restrict__ vo, int T, int n_k, int n_v, int modulo) {
    const int lane = threadIdx.x & 31;
    const int hb = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int nb = 2 * n_k + n_v;
    if (hb >= nb) return;
    const int C = nb * 128;
    const int t0 = blockIdx.y * kConvTT, t1 = min(T, t0 + kConvTT);
    float w[4][4], x0[4], x1[4], x2[4], xn[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int ch = hb * 128 + lane + 32 * q;
        const float4 wv = reinterpret_cast<const float4*>(cw)[ch];
        w[q][0] = wv.x;
        w[q][1] = wv.y;
        w[q][2] = wv.z;
        w[q][3] = wv.w;
        const int r0 = t0 - 3, r1 = t0 - 2, r2 = t0 - 1;
        x0[q] = r0 >= 0 ? qkv[(size_t) r0 * C + ch] : cs[ch * 3 + (r0 + 3)];
        x1[q] = r1 >= 0 ? qkv[(size_t) r1 * C + ch] : cs[ch * 3 + (r1 + 3)];
        x2[q] = r2 >= 0 ? qkv[(size_t) r2 * C + ch] : cs[ch * 3 + (r2 + 3)];
        xn[q] = qkv[(size_t) t0 * C + ch];
    }
    const bool l2 = hb < 2 * n_k;
    uint16_t* out;
    size_t tstride;
    if (hb < n_k) {
        out = qo + (size_t) hb * 128;
        tstride = (size_t) n_k * 128;
    } else if (hb < 2 * n_k) {
        out = ko + (size_t) (hb - n_k) * 128;
        tstride = (size_t) n_k * 128;
    } else {
        out = vo + (size_t) gdn_rad_head(hb - 2 * n_k, n_k, n_v, modulo) * 128;
        tstride = (size_t) n_v * 128;
    }
    for (int t = t0; t < t1; ++t) {
        float x3[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) x3[q] = xn[q];
        if (t + 1 < t1) {
#pragma unroll
            for (int q = 0; q < 4; ++q) xn[q] = qkv[(size_t) (t + 1) * C + hb * 128 + lane + 32 * q];
        }
        float y[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float a = w[q][0] * x0[q];
            a = fmaf(w[q][1], x1[q], a);
            a = fmaf(w[q][2], x2[q], a);
            a = fmaf(w[q][3], x3[q], a);
            y[q] = siluf_(a);
        }
        if (l2) {
            float s[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) s[q] = warp_sum(y[q] * y[q]);
            const float ss = ((s[0] + s[1]) + s[2]) + s[3];
            const float inv = 1.f / sqrtf(ss + 1e-6f);
#pragma unroll
            for (int q = 0; q < 4; ++q) y[q] = y[q] * inv;
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) out[(size_t) t * tstride + lane + 32 * q] = f32_to_bf16_rn(y[q]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            x0[q] = x1[q];
            x1[q] = x2[q];
            x2[q] = x3[q];
        }
    }
}

__global__ void u16_diff_k(const uint16_t* __restrict__ a, const uint16_t* __restrict__ b, size_t n, unsigned long long* __restrict__ cnt) {
    unsigned long long d = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) d += a[i] != b[i];
    if (d) atomicAdd(cnt, d);
}

__global__ void __launch_bounds__(32) gdn_gates_chunk_k(const float* __restrict__ a, const float* __restrict__ b, const float* __restrict__ A, const float* __restrict__ dt, float* __restrict__ G,
                                                        float* __restrict__ beta, int* __restrict__ cu, int T, int n_k, int n_v, int modulo) {
    const int lane = threadIdx.x, t0 = blockIdx.x * 64 + lane * 2, t1 = t0 + 1;
    if (blockIdx.x == 0 && lane == 0) {
        cu[0] = 0;
        cu[1] = T;
    }
    for (int h = 0; h < n_v; ++h) {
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
        const int hr = gdn_rad_head(h, n_k, n_v, modulo);
        if (t0 < T) {
            G[(size_t) t0 * n_v + hr] = excl + g0;
            beta[(size_t) t0 * n_v + hr] = b0;
        }
        if (t1 < T) {
            G[(size_t) t1 * n_v + hr] = excl + g0 + g1;
            beta[(size_t) t1 * n_v + hr] = b1;
        }
    }
}

template <bool TO_RAD>
__global__ void __launch_bounds__(256) gdn_state_xpose_k(const float* __restrict__ src, float* __restrict__ dst, int n_k, int n_v, int modulo) {
    __shared__ float tile[32][33];
    const int h = blockIdx.z, hr = gdn_rad_head(h, n_k, n_v, modulo);
    const float* s = src + (size_t) (TO_RAD ? h : hr) * 16384;
    float* d = dst + (size_t) (TO_RAD ? hr : h) * 16384;
    const int r0 = blockIdx.y * 32, c0 = blockIdx.x * 32, tx = threadIdx.x & 31, ty = threadIdx.x >> 5;
#pragma unroll
    for (int r = ty; r < 32; r += 8) tile[r][tx] = s[(size_t) (r0 + r) * 128 + c0 + tx];
    __syncthreads();
#pragma unroll
    for (int r = ty; r < 32; r += 8) d[(size_t) (c0 + r) * 128 + r0 + tx] = tile[tx][r];
}

__global__ void __launch_bounds__(128) gdn_out_norm_rad_k(const uint16_t* __restrict__ o, const float* __restrict__ z, const float* __restrict__ nw, uint16_t* __restrict__ y, int n_k, int n_v,
                                                          float eps, int modulo) {
    __shared__ float sm[4];
    const int t = blockIdx.x / n_v, h = blockIdx.x % n_v, j = threadIdx.x;
    const float v = __uint_as_float(static_cast<uint32_t>(o[((size_t) t * n_v + gdn_rad_head(h, n_k, n_v, modulo)) * 128 + j]) << 16);
    const float ss = block_sum(v * v, sm);
    const float inv = 1.f / sqrtf(ss / 128.f + eps);
    const size_t i = ((size_t) t * n_v + h) * 128 + j;
    y[i] = f32_to_bf16_rn(v * inv * nw[j] * sigmoidf_(z[i]));
}

#if !defined(__HIP_PLATFORM_AMD__)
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

__global__ void __launch_bounds__(128) gdn_conv_l2_rows_h_k(const uint16_t* __restrict__ qkv, const float* __restrict__ cw, const float* __restrict__ cs, float* __restrict__ out, int n_k,
                                                            unsigned* __restrict__ st) {
    __shared__ float sm[4];
    const int hb = blockIdx.x, t = blockIdx.y, j = threadIdx.x;
    const int C = gridDim.x * 128;
    const int ch = hb * 128 + j;
    float xs[4];
    unsigned bad = 0, mx = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int r = t - 3 + k;
        if (r >= 0) {
            const unsigned h = qkv[(size_t) r * C + ch];
            xs[k] = h16_to_f32(h);
            if (k == 3) {
                bad = h16_bad(h);
                mx = h16_mag(xs[k]);
            }
        } else {
            xs[k] = cs[ch * 3 + (r + 3)];
        }
    }
    const float w0 = cw[ch * 4 + 0], w1 = cw[ch * 4 + 1], w2 = cw[ch * 4 + 2], w3 = cw[ch * 4 + 3];
    float a = w0 * xs[0];
    a = fmaf(w1, xs[1], a);
    a = fmaf(w2, xs[2], a);
    a = fmaf(w3, xs[3], a);
    float y = siluf_(a);
    if (hb < 2 * n_k) {
        const float qscale = (hb < n_k) ? 0.08838834764831845f : 1.f;
        const float ss = block_sum(y * y, sm);
        y = y * (1.f / sqrtf(ss + 1e-6f)) * qscale;
    }
    h16_commit(st, 1, bad, mx);
    out[(size_t) t * C + ch] = y;
}

__global__ void gdn_conv_state_h_k(const uint16_t* __restrict__ qkv, float* __restrict__ cs, int T, int C) {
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

__global__ void __launch_bounds__(128) gdn_out_norm_x16_k(const float* __restrict__ out, const uint16_t* __restrict__ z, const float* __restrict__ nw, uint16_t* __restrict__ x16, int n_v, float eps,
                                                          unsigned* __restrict__ st) {
    __shared__ float sm[4];
    const size_t base = (size_t) blockIdx.x * 128;
    const int j = threadIdx.x;
    const float v = out[base + j];
    const float ss = block_sum(v * v, sm);
    const float inv = 1.f / sqrtf(ss / 128.f + eps);
    const unsigned zh = z[base + j];
    const float zf = h16_to_f32(zh);
    const float y = v * inv * nw[j] * sigmoidf_(zf);
    const float xb = __uint_as_float(static_cast<uint32_t>(f32_to_bf16_rn(y)) << 16);
    const __half h = __float2half_rn(xb);
    const unsigned hu = *reinterpret_cast<const unsigned short*>(&h);
    x16[base + j] = static_cast<uint16_t>(hu);
    h16_commit(st, 1, h16_bad(zh), h16_mag(zf));
    h16_commit(st, 2, h16_bad(hu), h16_mag(xb));
}

__global__ void __launch_bounds__(1024) hc_inject_abl4_h_k(float* __restrict__ x, const uint16_t* __restrict__ y, const float* __restrict__ inj, const float* __restrict__ r, int D,
                                                           unsigned* __restrict__ st) {
    __shared__ float sm[32];
    const int t = blockIdx.x, c = threadIdx.x, Dq = D >> 2;
    const uint2 raw = reinterpret_cast<const uint2*>(y + (size_t) t * D)[c];
    const float2 y01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
    const float2 y23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
    const float4 yv = make_float4(y01.x, y01.y, y23.x, y23.y);
    const float4 rv = reinterpret_cast<const float4*>(r)[c];
    float4* xt = reinterpret_cast<float4*>(x + (size_t) t * 4 * D);
    float4 xv[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) xv[s] = xt[s * Dq + c];
    float dot = yv.x * rv.x;
    dot = fmaf(yv.y, rv.y, dot);
    dot = fmaf(yv.z, rv.z, dot);
    dot = fmaf(yv.w, rv.w, dot);
    dot = block_sum(dot, sm);
    const float px = yv.x - dot * rv.x, py = yv.y - dot * rv.y, pz = yv.z - dot * rv.z, pw = yv.w - dot * rv.w;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float g = inj[t * 4 + s];
        xv[s].x += px * g;
        xv[s].y += py * g;
        xv[s].z += pz * g;
        xv[s].w += pw * g;
        xt[s * Dq + c] = xv[s];
    }
    const unsigned bad = h16_bad(raw.x & 0xFFFFu) + h16_bad(raw.x >> 16) + h16_bad(raw.y & 0xFFFFu) + h16_bad(raw.y >> 16);
    const unsigned mx = max(max(h16_mag(y01.x), h16_mag(y01.y)), max(h16_mag(y23.x), h16_mag(y23.y)));
    h16_commit(st, 1, bad, mx);
}

constexpr int kHcInjNormMaxD = 2560;
template <bool YH>
__global__ void __launch_bounds__(kHcInjNormMaxD / 4, 2) hc_inject_norm_k(float* __restrict__ x, const void* __restrict__ yp, const float* __restrict__ inj, const float* __restrict__ r, const float* __restrict__ scale,
                                                         uint16_t* __restrict__ xb, float* __restrict__ inv_out, int D, float eps, unsigned* __restrict__ st) {
    __shared__ __align__(16) float xs[4 * kHcInjNormMaxD];
    __shared__ float sm[32];
    __shared__ float sq[32];
    const int t = blockIdx.x, c = threadIdx.x, Dq = D >> 2;
    float4 yv;
    unsigned ybad = 0, ymx = 0;
    if constexpr (YH) {
        const uint2 raw = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(yp) + (size_t) t * D)[c];
        const float2 y01 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
        const float2 y23 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
        yv = make_float4(y01.x, y01.y, y23.x, y23.y);
        ybad = h16_bad(raw.x & 0xFFFFu) + h16_bad(raw.x >> 16) + h16_bad(raw.y & 0xFFFFu) + h16_bad(raw.y >> 16);
        ymx = max(max(h16_mag(y01.x), h16_mag(y01.y)), max(h16_mag(y23.x), h16_mag(y23.y)));
    } else {
        yv = reinterpret_cast<const float4*>(static_cast<const float*>(yp) + (size_t) t * D)[c];
    }
    const float4 rv = reinterpret_cast<const float4*>(r)[c];
    float4* xt = reinterpret_cast<float4*>(x + (size_t) t * 4 * D);
    float4 xv[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) xv[s] = xt[s * Dq + c];
    float dot = yv.x * rv.x;
    dot = fmaf(yv.y, rv.y, dot);
    dot = fmaf(yv.z, rv.z, dot);
    dot = fmaf(yv.w, rv.w, dot);
    dot = block_sum(dot, sm);
    const float px = yv.x - dot * rv.x, py = yv.y - dot * rv.y, pz = yv.z - dot * rv.z, pw = yv.w - dot * rv.w;
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float g = inj[t * 4 + s];
        xv[s].x += px * g;
        xv[s].y += py * g;
        xv[s].z += pz * g;
        xv[s].w += pw * g;
        xt[s * Dq + c] = xv[s];
        reinterpret_cast<float4*>(xs)[s * Dq + c] = xv[s];
    }
    __syncthreads();
    if (c < 256) {
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int cc = c; cc < D; cc += 256) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float v = xs[s * D + cc];
                a[s] = fmaf(v, v, a[s]);
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) a[s] = warp_sum(a[s]);
        if ((c & 31) == 0) {
#pragma unroll
            for (int s = 0; s < 4; ++s) sq[s * 8 + (c >> 5)] = a[s];
        }
    }
    __syncthreads();
    float inv[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += sq[s * 8 + i];
        inv[s] = 1.f / sqrtf(tot / (float) D + eps);
    }
    if (c == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) inv_out[(size_t) t * 4 + s] = inv[s];
    }
    unsigned bad = 0, mx = 0;
    uint2* xbt = reinterpret_cast<uint2*>(xb + (size_t) t * 4 * D);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float4 sc = reinterpret_cast<const float4*>(scale)[s * Dq + c];
        const float v0 = xv[s].x * inv[s] * sc.x, v1 = xv[s].y * inv[s] * sc.y, v2 = xv[s].z * inv[s] * sc.z, v3 = xv[s].w * inv[s] * sc.w;
        const unsigned h0 = __half_as_ushort(__float2half_rn(v0)), h1 = __half_as_ushort(__float2half_rn(v1));
        const unsigned h2 = __half_as_ushort(__float2half_rn(v2)), h3 = __half_as_ushort(__float2half_rn(v3));
        xbt[s * Dq + c] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
        bad += h16_bad(h0) + h16_bad(h1) + h16_bad(h2) + h16_bad(h3);
        mx = max(mx, max(max(h16_mag(v0), h16_mag(v1)), max(h16_mag(v2), h16_mag(v3))));
    }
    h16_commit(st, 2, bad, mx);
    if constexpr (YH) h16_commit(st, 1, ybad, ymx);
}

__global__ void __launch_bounds__(256) f32_to_bf16_f16_k(const float4* __restrict__ x, uint2* __restrict__ xb, uint2* __restrict__ x16, size_t n4, unsigned* __restrict__ st) {
    unsigned bad = 0, mx = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const float4 v = x[i];
        const uint32_t b0 = f32_to_bf16_rn(v.x), b1 = f32_to_bf16_rn(v.y), b2 = f32_to_bf16_rn(v.z), b3 = f32_to_bf16_rn(v.w);
        const float f0 = __uint_as_float(b0 << 16), f1 = __uint_as_float(b1 << 16), f2 = __uint_as_float(b2 << 16), f3 = __uint_as_float(b3 << 16);
        const __half2 h01 = __floats2half2_rn(f0, f1), h23 = __floats2half2_rn(f2, f3);
        const unsigned u01 = *reinterpret_cast<const unsigned*>(&h01), u23 = *reinterpret_cast<const unsigned*>(&h23);
        xb[i] = make_uint2(b0 | (b1 << 16), b2 | (b3 << 16));
        x16[i] = make_uint2(u01, u23);
        bad += h16_bad(u01 & 0xFFFFu) + h16_bad(u01 >> 16) + h16_bad(u23 & 0xFFFFu) + h16_bad(u23 >> 16);
        mx = max(mx, max(max(h16_mag(f0), h16_mag(f1)), max(h16_mag(f2), h16_mag(f3))));
    }
    h16_commit(st, 2, bad, mx);
}

__global__ void __launch_bounds__(256) hc_norm_f16_k(const float* __restrict__ x, const float* __restrict__ scale, uint16_t* __restrict__ xb, float* __restrict__ inv_out, int n_groups, int group, float eps,
                                                      unsigned* __restrict__ st) {
    __shared__ float sm[8];
    const int g = blockIdx.x, t = blockIdx.y;
    const size_t base = (size_t) t * n_groups * group + (size_t) g * group;
    float ss = 0.f;
    for (int c = threadIdx.x; c < group; c += blockDim.x) {
        const float v = x[base + c];
        ss = fmaf(v, v, ss);
    }
    ss = block_sum(ss, sm);
    const float inv = 1.f / sqrtf(ss / (float) group + eps);
    if (threadIdx.x == 0) inv_out[(size_t) t * n_groups + g] = inv;
    unsigned bad = 0, mx = 0;
    for (int c = threadIdx.x; c < group; c += blockDim.x) {
        const float v = x[base + c] * inv * scale[(size_t) g * group + c];
        const unsigned short h = __half_as_ushort(__float2half_rn(v));
        xb[base + c] = h;
        bad += h16_bad(h);
        mx = max(mx, h16_mag(v));
    }
    h16_commit(st, 2, bad, mx);
}

__global__ void __launch_bounds__(256) hc_split_act_h_k(const uint16_t* __restrict__ a, uint16_t* __restrict__ xb2, float* __restrict__ inj, int R, int HC, int ld, unsigned* __restrict__ st) {
    const int t = blockIdx.x;
    const uint16_t* row = a + (size_t) t * ld;
    unsigned bad = 0, mx = 0;
    for (int j = threadIdx.x; j < R + HC; j += blockDim.x) {
        const unsigned h = row[j];
        const float v = h16_to_f32(h);
        bad += h16_bad(h);
        mx = max(mx, h16_mag(v));
        if (j < R) xb2[(size_t) t * R + j] = __half_as_ushort(__float2half_rn(apply_act<1>(v)));
        else inj[(size_t) t * HC + (j - R)] = apply_act<3>(v);
    }
    h16_commit(st, 1, bad, mx);
}

__global__ void hc_sig_combine_h_k(const uint16_t* __restrict__ g, const float* __restrict__ x, const float* __restrict__ scale, const float* __restrict__ inv, float* __restrict__ mixed, int D,
                                   unsigned* __restrict__ st) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const bool valid = c < D;
    unsigned bad = 0, mx = 0;
    if (valid) {
        float a = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t i = (size_t) t * 4 * D + (size_t) s * D + c;
            const unsigned h = g[i];
            const float gv = h16_to_f32(h);
            bad += h16_bad(h);
            mx = max(mx, h16_mag(gv));
            const float n = x[i] * inv[t * 4 + s] * scale[(size_t) s * D + c];
            a += apply_act<2>(gv) * n;
        }
        mixed[(size_t) t * D + c] = 0.25f * a;
    }
    h16_commit(st, 1, bad, mx);
}

template <int OUT>
__global__ void __launch_bounds__(256) hc_sig_combine_x_k(const uint16_t* __restrict__ g, const uint16_t* __restrict__ xb, float* __restrict__ mixed, uint16_t* __restrict__ ob, uint16_t* __restrict__ o16,
                                                          int D, unsigned* __restrict__ st) {
    const int t = blockIdx.y;
    const int c = 4 * (blockIdx.x * blockDim.x + threadIdx.x);
    const bool valid = c < D;
    unsigned bad = 0, mx = 0, bad2 = 0, mx2 = 0;
    if (valid) {
        float a[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const size_t i = (size_t) t * 4 * D + (size_t) s * D + c;
            const uint2 gr = *reinterpret_cast<const uint2*>(g + i), xr = *reinterpret_cast<const uint2*>(xb + i);
            const unsigned gh[4] = {gr.x & 0xFFFFu, gr.x >> 16, gr.y & 0xFFFFu, gr.y >> 16};
            const unsigned xh[4] = {xr.x & 0xFFFFu, xr.x >> 16, xr.y & 0xFFFFu, xr.y >> 16};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float gv = h16_to_f32(gh[j]);
                bad += h16_bad(gh[j]);
                mx = max(mx, h16_mag(gv));
                a[j] += apply_act<2>(gv) * h16_to_f32(xh[j]);
            }
        }
        const size_t o = (size_t) t * D + c;
        if constexpr (OUT == 0) {
            *reinterpret_cast<float4*>(mixed + o) = make_float4(0.25f * a[0], 0.25f * a[1], 0.25f * a[2], 0.25f * a[3]);
        } else {
            uint32_t b[4], h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = 0.25f * a[j];
                b[j] = f32_to_bf16_rn(v);
                const float f = __uint_as_float(b[j] << 16);
                h[j] = __half_as_ushort(__float2half_rn(f));
                bad2 += h16_bad(h[j]);
                mx2 = max(mx2, h16_mag(f));
            }
            *reinterpret_cast<uint2*>(ob + o) = make_uint2(b[0] | (b[1] << 16), b[2] | (b[3] << 16));
            *reinterpret_cast<uint2*>(o16 + o) = make_uint2(h[0] | (h[1] << 16), h[2] | (h[3] << 16));
        }
    }
    h16_commit(st, 1, bad, mx);
    if constexpr (OUT == 1) h16_commit(st, 2, bad2, mx2);
}

__global__ void __launch_bounds__(256) swiglu_f16_k(const uint2* __restrict__ g, const uint2* __restrict__ u, uint2* __restrict__ y, size_t n4, unsigned* __restrict__ st) {
    unsigned bad = 0, mx = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
        const uint2 gr = g[i], ur = u[i];
        const float2 g01 = __half22float2(*reinterpret_cast<const __half2*>(&gr.x)), g23 = __half22float2(*reinterpret_cast<const __half2*>(&gr.y));
        const float2 u01 = __half22float2(*reinterpret_cast<const __half2*>(&ur.x)), u23 = __half22float2(*reinterpret_cast<const __half2*>(&ur.y));
        const float r0 = siluf_(g01.x) * u01.x, r1 = siluf_(g01.y) * u01.y, r2 = siluf_(g23.x) * u23.x, r3 = siluf_(g23.y) * u23.y;
        const unsigned h0 = __half_as_ushort(__float2half_rn(r0)), h1 = __half_as_ushort(__float2half_rn(r1));
        const unsigned h2 = __half_as_ushort(__float2half_rn(r2)), h3 = __half_as_ushort(__float2half_rn(r3));
        y[i] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
        bad += h16_bad(h0) + h16_bad(h1) + h16_bad(h2) + h16_bad(h3);
        mx = max(mx, max(max(h16_mag(r0), h16_mag(r1)), max(h16_mag(r2), h16_mag(r3))));
    }
    h16_commit(st, 2, bad, mx);
}

__global__ void __launch_bounds__(256) bf16_to_f16_inplace_k(uint16_t* __restrict__ p, size_t n, unsigned* __restrict__ st) {
    unsigned bad = 0, mx = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float f = __uint_as_float(static_cast<uint32_t>(p[i]) << 16);
        const unsigned short h = __half_as_ushort(__float2half_rn(f));
        p[i] = h;
        bad += h16_bad(h);
        mx = max(mx, h16_mag(f));
    }
    h16_commit(st, 2, bad, mx);
}
#endif

#if defined(__HIP_PLATFORM_AMD__)
constexpr int kHcInjNormBf16MaxD = 2560;
template <bool ABL>
__global__ void __launch_bounds__(kHcInjNormBf16MaxD / 4) hc_inject_norm_bf16_k(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ inj, const float* __restrict__ r,
                                                                             const float* __restrict__ scale, uint16_t* __restrict__ xb, float* __restrict__ inv_out, int D, float eps) {
    __shared__ __align__(16) float xs[4 * kHcInjNormBf16MaxD];
    __shared__ float sm[32];
    __shared__ float sq[32];
    const int t = blockIdx.x, c = threadIdx.x, Dq = D >> 2;
    const float4 yv = reinterpret_cast<const float4*>(y + (size_t) t * D)[c];
    float4* xt = reinterpret_cast<float4*>(x + (size_t) t * 4 * D);
    float4 xv[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) xv[s] = xt[s * Dq + c];
    float px, py, pz, pw;
    if constexpr (ABL) {
        const float4 rv = reinterpret_cast<const float4*>(r)[c];
        float dot = yv.x * rv.x;
        dot = fmaf(yv.y, rv.y, dot);
        dot = fmaf(yv.z, rv.z, dot);
        dot = fmaf(yv.w, rv.w, dot);
        dot = block_sum(dot, sm);
        px = yv.x - dot * rv.x;
        py = yv.y - dot * rv.y;
        pz = yv.z - dot * rv.z;
        pw = yv.w - dot * rv.w;
    } else {
        px = yv.x;
        py = yv.y;
        pz = yv.z;
        pw = yv.w;
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float g = inj[t * 4 + s];
        xv[s].x += px * g;
        xv[s].y += py * g;
        xv[s].z += pz * g;
        xv[s].w += pw * g;
        xt[s * Dq + c] = xv[s];
        reinterpret_cast<float4*>(xs)[s * Dq + c] = xv[s];
    }
    __syncthreads();
    if (c < 256) {
        float a[4] = {0.f, 0.f, 0.f, 0.f};
        for (int cc = c; cc < D; cc += 256) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float v = xs[s * D + cc];
                a[s] = fmaf(v, v, a[s]);
            }
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) a[s] = warp_sum(a[s]);
        if ((c & 31) == 0) {
#pragma unroll
            for (int s = 0; s < 4; ++s) sq[s * 8 + (c >> 5)] = a[s];
        }
    }
    __syncthreads();
    float inv[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += sq[s * 8 + i];
        inv[s] = 1.f / sqrtf(tot / (float) D + eps);
    }
    if (c == 0) {
#pragma unroll
        for (int s = 0; s < 4; ++s) inv_out[(size_t) t * 4 + s] = inv[s];
    }
    uint2* xbt = reinterpret_cast<uint2*>(xb + (size_t) t * 4 * D);
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        const float4 sc = reinterpret_cast<const float4*>(scale)[s * Dq + c];
        const uint32_t h0 = f32_to_bf16_rn(xv[s].x * inv[s] * sc.x), h1 = f32_to_bf16_rn(xv[s].y * inv[s] * sc.y);
        const uint32_t h2 = f32_to_bf16_rn(xv[s].z * inv[s] * sc.z), h3 = f32_to_bf16_rn(xv[s].w * inv[s] * sc.w);
        xbt[s * Dq + c] = make_uint2(h0 | (h1 << 16), h2 | (h3 << 16));
    }
}
#endif

inline int ew_blocks(size_t n) { return (int) std::min<size_t>((n + 255) / 256, 65535); }
}

void gdn_chunk_prep(const float* qkv, const float* conv_w, float* conv_state, const float* ga, const float* gb, const float* A, const float* dt_bias, uint16_t* q, uint16_t* k, uint16_t* v, float* G,
                    float* beta, int* cu, int T, int n_k, int n_v, bool modulo, cudaStream_t s) {
    const int blocks = 2 * n_k + n_v;
    static const bool wave = [] { const char* e = std::getenv("STARLIGHT_FN_CONV_W"); return e && e[0] == '1'; }();
    static const int check_calls = [] { const char* e = std::getenv("STARLIGHT_FN_CONV_CHECK"); return e ? std::atoi(e) : 0; }();
    static int checked = 0;
    if (wave) gdn_conv_l2_rows_bf16_w_k<<<dim3((blocks + 3) / 4, (T + kConvTT - 1) / kConvTT), 128, 0, s>>>(qkv, conv_w, conv_state, q, k, v, T, n_k, n_v, modulo ? 1 : 0);
    else gdn_conv_l2_rows_bf16_k<<<dim3(blocks, T), 128, 0, s>>>(qkv, conv_w, conv_state, q, k, v, n_k, n_v, modulo ? 1 : 0);
    FN_CHECK(cudaGetLastError());
    if (wave && checked < check_calls) {
        ++checked;
        const size_t nq = (size_t) T * n_k * 128, nv = (size_t) T * n_v * 128;
        uint16_t *q2 = nullptr, *k2 = nullptr, *v2 = nullptr;
        unsigned long long* cnt = nullptr;
        FN_CHECK(cudaMalloc(&q2, nq * 2));
        FN_CHECK(cudaMalloc(&k2, nq * 2));
        FN_CHECK(cudaMalloc(&v2, nv * 2));
        FN_CHECK(cudaMalloc(&cnt, 3 * sizeof(unsigned long long)));
        FN_CHECK(cudaMemsetAsync(cnt, 0, 3 * sizeof(unsigned long long), s));
        gdn_conv_l2_rows_bf16_k<<<dim3(blocks, T), 128, 0, s>>>(qkv, conv_w, conv_state, q2, k2, v2, n_k, n_v, modulo ? 1 : 0);
        u16_diff_k<<<256, 256, 0, s>>>(q, q2, nq, cnt + 0);
        u16_diff_k<<<256, 256, 0, s>>>(k, k2, nq, cnt + 1);
        u16_diff_k<<<256, 256, 0, s>>>(v, v2, nv, cnt + 2);
        unsigned long long h[3] = {0, 0, 0};
        FN_CHECK(cudaMemcpyAsync(h, cnt, sizeof h, cudaMemcpyDeviceToHost, s));
        FN_CHECK(cudaStreamSynchronize(s));
        std::fprintf(stderr, "flash_next: CONV_CHECK T=%d: wave kernel vs block kernel, differing bf16 outputs: q %llu of %zu, k %llu of %zu, v %llu of %zu\n", T, h[0], nq, h[1], nq, h[2], nv);
        cudaFree(q2);
        cudaFree(k2);
        cudaFree(v2);
        cudaFree(cnt);
    }
    gdn_conv_state_k<<<(blocks * 128 + 127) / 128, 128, 0, s>>>(qkv, conv_state, T, blocks * 128);
    FN_CHECK(cudaGetLastError());
    gdn_gates_chunk_k<<<(T + 63) / 64, 32, 0, s>>>(ga, gb, A, dt_bias, G, beta, cu, T, n_k, n_v, modulo ? 1 : 0);
    FN_CHECK(cudaGetLastError());
}

void gdn_state_to_rad(const float* S, float* R, int n_k, int n_v, bool modulo, cudaStream_t s) {
    gdn_state_xpose_k<true><<<dim3(4, 4, n_v), 256, 0, s>>>(S, R, n_k, n_v, modulo ? 1 : 0);
    FN_CHECK(cudaGetLastError());
}

void gdn_state_from_rad(const float* R, float* S, int n_k, int n_v, bool modulo, cudaStream_t s) {
    gdn_state_xpose_k<false><<<dim3(4, 4, n_v), 256, 0, s>>>(R, S, n_k, n_v, modulo ? 1 : 0);
    FN_CHECK(cudaGetLastError());
}

void gdn_out_norm_rad(const uint16_t* o, const float* z, const float* norm_w, uint16_t* y, int T, int n_k, int n_v, float eps, bool modulo, cudaStream_t s) {
    gdn_out_norm_rad_k<<<T * n_v, 128, 0, s>>>(o, z, norm_w, y, n_k, n_v, eps, modulo ? 1 : 0);
    FN_CHECK(cudaGetLastError());
}

void f32_to_bf16(const float* x, uint16_t* y, size_t n, cudaStream_t s) {
    if (!n) return;
    f32_to_bf16_k<<<ew_blocks(n), 256, 0, s>>>(x, y, n);
    FN_CHECK(cudaGetLastError());
}

#if !defined(__HIP_PLATFORM_AMD__)
void f32_to_bf16_f16(const float* x, uint16_t* xb, uint16_t* x16, size_t n, unsigned* st, cudaStream_t s) {
    if (!n) return;
    if (n % 4) std::abort();
    const size_t n4 = n / 4;
    f32_to_bf16_f16_k<<<(unsigned) std::min<size_t>((n4 + 255) / 256, 2048), 256, 0, s>>>(reinterpret_cast<const float4*>(x), reinterpret_cast<uint2*>(xb), reinterpret_cast<uint2*>(x16), n4, st);
    FN_CHECK(cudaGetLastError());
}

#if !defined(__HIP_PLATFORM_AMD__)
void hc_norm_f16(const float* x, const float* scale, uint16_t* xb, float* inv, int T, int n_groups, int group, float eps, unsigned* st, cudaStream_t s) {
    hc_norm_f16_k<<<dim3(n_groups, T), 256, 0, s>>>(x, scale, xb, inv, n_groups, group, eps, st);
    FN_CHECK(cudaGetLastError());
}
void hc_split_act_h(const uint16_t* a, uint16_t* xb2, float* inj, int T, int R, int HC, int ld, unsigned* st, cudaStream_t s) {
    hc_split_act_h_k<<<T, 256, 0, s>>>(a, xb2, inj, R, HC, ld, st);
    FN_CHECK(cudaGetLastError());
}
void hc_sig_combine_h(const uint16_t* g, const float* x, const float* scale, const float* inv, float* mixed, int T, int D, unsigned* st, cudaStream_t s) {
    hc_sig_combine_h_k<<<dim3((D + 255) / 256, T), 256, 0, s>>>(g, x, scale, inv, mixed, D, st);
    FN_CHECK(cudaGetLastError());
}
void hc_sig_combine_x(const uint16_t* g, const uint16_t* xb, float* mixed, int T, int D, unsigned* st, cudaStream_t s) {
    if (D & 3) std::abort();
    hc_sig_combine_x_k<0><<<dim3(((D >> 2) + 255) / 256, T), 256, 0, s>>>(g, xb, mixed, nullptr, nullptr, D, st);
    FN_CHECK(cudaGetLastError());
}
void hc_sig_combine_x2(const uint16_t* g, const uint16_t* xb, uint16_t* ob, uint16_t* o16, int T, int D, unsigned* st, cudaStream_t s) {
    if (D & 3) std::abort();
    hc_sig_combine_x_k<1><<<dim3(((D >> 2) + 255) / 256, T), 256, 0, s>>>(g, xb, nullptr, ob, o16, D, st);
    FN_CHECK(cudaGetLastError());
}
void swiglu_f16(const uint16_t* gate, const uint16_t* up, uint16_t* out, size_t n, unsigned* st, cudaStream_t s) {
    if (n & 3) std::abort();
    swiglu_f16_k<<<ew_blocks(n / 4), 256, 0, s>>>(reinterpret_cast<const uint2*>(gate), reinterpret_cast<const uint2*>(up), reinterpret_cast<uint2*>(out), n / 4, st);
    FN_CHECK(cudaGetLastError());
}
void bf16_to_f16_inplace(uint16_t* p, size_t n, unsigned* st, cudaStream_t s) {
    bf16_to_f16_inplace_k<<<ew_blocks(n), 256, 0, s>>>(p, n, st);
    FN_CHECK(cudaGetLastError());
}
#endif

void gdn_conv_l2_rows_h(const uint16_t* qkv, const float* conv_w, float* conv_state, float* out, int T, int n_k, int n_v, unsigned* st, cudaStream_t s) {
    const int blocks = 2 * n_k + n_v;
    gdn_conv_l2_rows_h_k<<<dim3(blocks, T), 128, 0, s>>>(qkv, conv_w, conv_state, out, n_k, st);
    FN_CHECK(cudaGetLastError());
    gdn_conv_state_h_k<<<(blocks * 128 + 127) / 128, 128, 0, s>>>(qkv, conv_state, T, blocks * 128);
    FN_CHECK(cudaGetLastError());
}

void gdn_out_norm_x16(const float* out, const uint16_t* z, const float* norm_w, uint16_t* x16, int T, int n_v, float eps, unsigned* st, cudaStream_t s) {
    gdn_out_norm_x16_k<<<T * n_v, 128, 0, s>>>(out, z, norm_w, x16, n_v, eps, st);
    FN_CHECK(cudaGetLastError());
}

bool hc_inject_abl_h_supported(int D) {
    static const bool v4 = [] { const char* e = std::getenv("STARLIGHT_FN_ABL_V4"); return !(e && e[0] == '0'); }();
    return v4 && (D & 127) == 0 && D / 4 <= 1024;
}

void hc_inject_abl_h(float* x, const uint16_t* y, const float* inj, const float* r, int T, int D, unsigned* st, cudaStream_t s) {
    if (!hc_inject_abl_h_supported(D)) std::abort();
    hc_inject_abl4_h_k<<<T, D / 4, 0, s>>>(x, y, inj, r, D, st);
    FN_CHECK(cudaGetLastError());
}

bool hc_inject_norm_supported(int D, const void* r, const void* scale) {
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_HC_INJ_NORM"); return !(e && e[0] == '0'); }();
    return on && hc_inject_abl_h_supported(D) && (D & 255) == 0 && D <= kHcInjNormMaxD && ((reinterpret_cast<std::uintptr_t>(r) | reinterpret_cast<std::uintptr_t>(scale)) & 15) == 0;
}

void hc_inject_norm_h(float* x, const uint16_t* y, const float* inj, const float* r, const float* scale, uint16_t* xb, float* inv, int T, int D, float eps, unsigned* st, cudaStream_t s) {
    if (!hc_inject_norm_supported(D, r, scale)) std::abort();
    hc_inject_norm_k<true><<<T, D / 4, 0, s>>>(x, y, inj, r, scale, xb, inv, D, eps, st);
    FN_CHECK(cudaGetLastError());
}

void hc_inject_norm(float* x, const float* y, const float* inj, const float* r, const float* scale, uint16_t* xb, float* inv, int T, int D, float eps, unsigned* st, cudaStream_t s) {
    if (!hc_inject_norm_supported(D, r, scale)) std::abort();
    hc_inject_norm_k<false><<<T, D / 4, 0, s>>>(x, y, inj, r, scale, xb, inv, D, eps, st);
    FN_CHECK(cudaGetLastError());
}
#endif

#if defined(__HIP_PLATFORM_AMD__)
bool hc_inject_norm_bf16_supported(int D, const void* r, const void* scale) {
    static const bool on = [] { const char* e = std::getenv("STARLIGHT_FN_HC_INJ_NORM"); return !(e && e[0] == '0'); }();
    static const bool v4 = [] { const char* e = std::getenv("STARLIGHT_FN_ABL_V4"); return !(e && e[0] == '0'); }();
    return on && (r == nullptr || v4) && (D & 255) == 0 && D <= kHcInjNormBf16MaxD && ((reinterpret_cast<std::uintptr_t>(r) | reinterpret_cast<std::uintptr_t>(scale)) & 15) == 0;
}

void hc_inject_norm_bf16(float* x, const float* y, const float* inj, const float* r, const float* scale, uint16_t* xb, float* inv, int T, int D, float eps, cudaStream_t s) {
    if (!hc_inject_norm_bf16_supported(D, r, scale)) std::abort();
    if (r) hc_inject_norm_bf16_k<true><<<T, D / 4, 0, s>>>(x, y, inj, r, scale, xb, inv, D, eps);
    else hc_inject_norm_bf16_k<false><<<T, D / 4, 0, s>>>(x, y, inj, nullptr, scale, xb, inv, D, eps);
    FN_CHECK(cudaGetLastError());
}
#endif

void hc_norm_bf16(const float* x, const float* scale, uint16_t* xb, float* inv, int T, int n_groups, int group, float eps, cudaStream_t s) {
    hc_norm_bf16_k<<<dim3(n_groups, T), 256, 0, s>>>(x, scale, xb, inv, n_groups, group, eps);
    FN_CHECK(cudaGetLastError());
}

void hc_split_act(const float* a, uint16_t* xb2, float* inj, int T, int R, int HC, int ld, cudaStream_t s) {
    hc_split_act_k<<<T, 256, 0, s>>>(a, xb2, inj, R, HC, ld);
    FN_CHECK(cudaGetLastError());
}

void hc_sig_combine(const float* g, const float* x, const float* scale, const float* inv, float* mixed, int T, int D, cudaStream_t s) {
    hc_sig_combine_k<<<dim3((D + 255) / 256, T), 256, 0, s>>>(g, x, scale, inv, mixed, D);
    FN_CHECK(cudaGetLastError());
}

void act_to_bf16(const float* x, uint16_t* y, size_t n, Act act, cudaStream_t s) {
    if (!n) return;
    switch (act) {
        case Act::Silu: act_to_bf16_k<1><<<ew_blocks(n), 256, 0, s>>>(x, y, n); break;
        case Act::Sigmoid: act_to_bf16_k<2><<<ew_blocks(n), 256, 0, s>>>(x, y, n); break;
        case Act::TwoSigmoid: act_to_bf16_k<3><<<ew_blocks(n), 256, 0, s>>>(x, y, n); break;
        default: act_to_bf16_k<0><<<ew_blocks(n), 256, 0, s>>>(x, y, n); break;
    }
    FN_CHECK(cudaGetLastError());
}

void act_inplace(float* y, size_t n, Act act, cudaStream_t s) {
    if (!n) return;
    switch (act) {
        case Act::Silu: act_inplace_k<1><<<ew_blocks(n), 256, 0, s>>>(y, n); break;
        case Act::Sigmoid: act_inplace_k<2><<<ew_blocks(n), 256, 0, s>>>(y, n); break;
        case Act::TwoSigmoid: act_inplace_k<3><<<ew_blocks(n), 256, 0, s>>>(y, n); break;
        default: break;
    }
    FN_CHECK(cudaGetLastError());
}

void swiglu_to_bf16(const float* gate, const float* up, uint16_t* out, size_t n, cudaStream_t s) {
    if (!n) return;
    swiglu_to_bf16_k<<<ew_blocks(n), 256, 0, s>>>(gate, up, out, n);
    FN_CHECK(cudaGetLastError());
}

bool dequant_to_bf16(int type, const void* w, uint16_t* out, int n_out, int n_in, cudaStream_t s) {
    const size_t n = (size_t) n_out * (size_t) n_in;
    const uint8_t* b = static_cast<const uint8_t*>(w);
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    switch (type) {
        case 8: if (n_in % 32) return false; dequant_bf16_k<8, 32, 34><<<blocks, 256, 0, s>>>(b, out, n); break;
        case 12: if (n_in % 256) return false; dequant_bf16_k<12, 256, 144><<<blocks, 256, 0, s>>>(b, out, n); break;
        case 13: if (n_in % 256) return false; dequant_bf16_k<13, 256, 176><<<blocks, 256, 0, s>>>(b, out, n); break;
        case 14: if (n_in % 256) return false; dequant_bf16_k<14, 256, 210><<<blocks, 256, 0, s>>>(b, out, n); break;
        case 20: if (n_in % 32) return false; dequant_bf16_k<20, 32, 18><<<blocks, 256, 0, s>>>(b, out, n); break;
        case 23: if (n_in % 256) return false; dequant_bf16_k<23, 256, 136><<<blocks, 256, 0, s>>>(b, out, n); break;
        default: return false;
    }
    FN_CHECK(cudaGetLastError());
    return true;
}

#if !defined(__HIP_PLATFORM_AMD__)
bool dequant_to_f16(int type, const void* w, uint16_t* out, int n_out, int n_in, cudaStream_t s) {
    const size_t n = (size_t) n_out * (size_t) n_in;
    const uint8_t* b = static_cast<const uint8_t*>(w);
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    switch (type) {
        case 8: if (n_in % 32) return false; dequant_f16_k<8, 32, 34><<<blocks, 256, 0, s>>>(b, out, n); break;
        case 12: if (n_in % 256) return false; dequant_f16_k<12, 256, 144><<<blocks, 256, 0, s>>>(b, out, n); break;
        case 13: if (n_in % 256) return false; dequant_f16_k<13, 256, 176><<<blocks, 256, 0, s>>>(b, out, n); break;
        case 14: if (n_in % 256) return false; dequant_f16_k<14, 256, 210><<<blocks, 256, 0, s>>>(b, out, n); break;
        case 20: if (n_in % 32) return false; dequant_f16_k<20, 32, 18><<<blocks, 256, 0, s>>>(b, out, n); break;
        case 23: if (n_in % 256) return false; dequant_f16_k<23, 256, 136><<<blocks, 256, 0, s>>>(b, out, n); break;
        default: return false;
    }
    FN_CHECK(cudaGetLastError());
    return true;
}
#endif

void gdn_conv_l2_rows(const float* qkv, const float* conv_w, float* conv_state, float* out, int T, int n_k, int n_v, cudaStream_t s) {
    const int blocks = 2 * n_k + n_v;
    gdn_conv_l2_rows_k<<<dim3(blocks, T), 128, 0, s>>>(qkv, conv_w, conv_state, out, n_k);
    FN_CHECK(cudaGetLastError());
    gdn_conv_state_k<<<(blocks * 128 + 127) / 128, 128, 0, s>>>(qkv, conv_state, T, blocks * 128);
    FN_CHECK(cudaGetLastError());
}

namespace {
__global__ void mtp_add_embed_k(const float* __restrict__ h, const float* __restrict__ e, float* __restrict__ y, int HC, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    const int row = blockIdx.y;
    y[(size_t) row * D + d] = h[(size_t) row * D + d] + e[(size_t) (row / HC) * D + d];
}
}

namespace {
__global__ void mtp_tables_k(const int* __restrict__ ids, const unsigned char* __restrict__ base, size_t stride, int K, unsigned long long* gp, int* gs, int* ng, int* ed, int* et,
                             const unsigned long long* __restrict__ ptab) {
    if (threadIdx.x == 0) {
        int ng_cnt = 0;
        for (int g = 0; g < K; ++g) {
            const unsigned long long ptr = ptab ? ptab[ids[g]] : (unsigned long long) (base + (size_t) ids[g] * stride);
            if (ptr != 0ull) {
                gp[ng_cnt] = ptr;
                gs[ng_cnt] = ng_cnt;
                ed[ng_cnt] = g;
                et[ng_cnt] = 0;
                ++ng_cnt;
            }
        }
        gs[ng_cnt] = ng_cnt;
        *ng = ng_cnt;
    }
}
}

void mtp_tables(const int* ids, const void* base, size_t stride, int K, void* grp_ptr, int* grp_start, int* n_groups, int* ent_dst, int* ent_tok, cudaStream_t s, const unsigned long long* ptab) {
    mtp_tables_k<<<1, 32, 0, s>>>(ids, static_cast<const unsigned char*>(base), stride, K, static_cast<unsigned long long*>(grp_ptr), grp_start, n_groups, ent_dst, ent_tok, ptab);
    FN_CHECK(cudaGetLastError());
}

void mtp_add_embed(const float* h, const float* e, float* y, int T, int HC, int D, cudaStream_t s) {
    mtp_add_embed_k<<<dim3((D + 255) / 256, T * HC), 256, 0, s>>>(h, e, y, HC, D);
    FN_CHECK(cudaGetLastError());
}

namespace {
__device__ __forceinline__ unsigned long long probe_mix(uint32_t v, size_t i) {
    unsigned long long z = ((((unsigned long long) v) << 32) | v) ^ ((i + 1) * 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}
__device__ __forceinline__ unsigned long long probe_block_sum(unsigned long long acc, unsigned long long* sm) {
    sm[threadIdx.x] = acc;
    __syncthreads();
    for (int o = 128; o; o >>= 1) {
        if ((int) threadIdx.x < o) sm[threadIdx.x] += sm[threadIdx.x + o];
        __syncthreads();
    }
    return sm[0];
}
__global__ void __launch_bounds__(256) probe_rows_k(const uint32_t* __restrict__ w, size_t words, unsigned long long* __restrict__ out) {
    __shared__ unsigned long long sm[256];
    const uint32_t* r = w + (size_t) blockIdx.x * words;
    unsigned long long acc = 0;
    for (size_t i = threadIdx.x; i < words; i += 256) acc += probe_mix(r[i], i);
    const unsigned long long sum = probe_block_sum(acc, sm);
    if (threadIdx.x == 0) out[blockIdx.x] = sum | 1ull;
}
__global__ void __launch_bounds__(256) probe_blobs_k(const unsigned long long* __restrict__ ptrs, size_t words, unsigned long long* __restrict__ out) {
    __shared__ unsigned long long sm[256];
    const uint32_t* r = reinterpret_cast<const uint32_t*>(ptrs[blockIdx.x]);
    unsigned long long acc = 0;
    for (size_t i = threadIdx.x; i < words; i += 256) acc += probe_mix(r[i], i);
    const unsigned long long sum = probe_block_sum(acc, sm);
    if (threadIdx.x == 0) out[blockIdx.x] = sum | 1ull;
}
}

void probe_rows(const void* p, size_t row_bytes, int rows, unsigned long long* out, cudaStream_t s) {
    if (rows <= 0 || row_bytes < 4) return;
    probe_rows_k<<<rows, 256, 0, s>>>(static_cast<const uint32_t*>(p), row_bytes / 4, out);
    FN_CHECK(cudaGetLastError());
}

void probe_blobs(const unsigned long long* ptrs, size_t blob_bytes, int n, unsigned long long* out, cudaStream_t s) {
    if (n <= 0 || blob_bytes < 4) return;
    probe_blobs_k<<<n, 256, 0, s>>>(ptrs, blob_bytes / 4, out);
    FN_CHECK(cudaGetLastError());
}

}
