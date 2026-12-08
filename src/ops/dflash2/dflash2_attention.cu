#include "ops/dflash2/dflash2_attention.cuh"

#include "core/device.h"
#include "core/route_print.h"

#include <cuda_runtime.h>

#include <math_constants.h>

#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace starlight::ops::dflash2 {
namespace {

constexpr int HD  = kDFlash2HeadDim;
constexpr int HQ  = kDFlash2HeadsQ;
constexpr int HKV = kDFlash2HeadsKV;
constexpr int GRP = kDFlash2Group;
constexpr int W   = kDFlash2Window;

constexpr int KEY_TILE      = 32;
constexpr int MAXQ          = GRP * kDFlash2MaxBlock;
constexpr int Q_PER_WARP    = 1;
constexpr int SCORE_BATCH   = 8;
constexpr int DIMS_PER_LANE = HD / 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) { v += __shfl_down_sync(0xffffffffu, v, o); }
    return v;
}

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) block_attn_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ hk,
    const __nv_bfloat16* __restrict__ hv,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ hist_lo,
    const std::int32_t* __restrict__ hist_hi,
    float scale,
    __nv_bfloat16* __restrict__ out,
    int T, std::int32_t* __restrict__ admit_diag) {
    constexpr int THREADS   = WARPS * 32;
    constexpr int Q_PER_CTA = WARPS * Q_PER_WARP;
    static_assert(MAXQ % Q_PER_CTA == 0, "queries per CTA must divide the 32 live queries");
    const int kvh  = blockIdx.x;
    const int lane = blockIdx.y;
    const int qgrp = blockIdx.z;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lid  = static_cast<int>(threadIdx.x) & 31;

    const int nq = GRP * T;
    if (qgrp * Q_PER_CTA >= nq) { return; }

    __shared__ __align__(16) __nv_bfloat16 q_s[Q_PER_CTA][HD];
    __shared__ __align__(16) __nv_bfloat16 k_s[KEY_TILE][HD];
    __shared__ __align__(16) __nv_bfloat16 v_s[KEY_TILE][HD];

    const int cols_total = T * gridDim.y;

    for (int a = 0; a < Q_PER_WARP; ++a) {
        const int ql = warp * Q_PER_WARP + a;
        const int qi = qgrp * Q_PER_CTA + ql;
        if (qi >= nq) { break; }
        const int hq  = qi / T;
        const int t   = qi % T;
        const int col = lane * T + t;
        const __nv_bfloat16* src = q + static_cast<std::size_t>(kvh * GRP + hq) * HD +
                                   static_cast<std::size_t>(col) * (HD * HQ);
#pragma unroll
        for (int d = 0; d < HD; d += 32) { q_s[ql][d + lid] = src[d + lid]; }
    }
    __syncthreads();

    float acc[Q_PER_WARP][DIMS_PER_LANE];
    float mrow[Q_PER_WARP];
    float lrow[Q_PER_WARP];
    int qpos[Q_PER_WARP];
    int qcol[Q_PER_WARP];
    int qhead[Q_PER_WARP];
#pragma unroll
    for (int a = 0; a < Q_PER_WARP; ++a) {
#pragma unroll
        for (int j = 0; j < DIMS_PER_LANE; ++j) { acc[a][j] = 0.0f; }
        mrow[a]  = -CUDART_INF_F;
        lrow[a]  = 0.0f;
        const int qi = qgrp * Q_PER_CTA + warp * Q_PER_WARP + a;
        if (qi < nq) {
            qcol[a]  = lane * T + (qi % T);
            qhead[a] = kvh * GRP + qi / T;
            qpos[a]  = positions[qcol[a]];
        } else {
            qcol[a]  = -1;
            qhead[a] = 0;
            qpos[a]  = 0;
        }
    }

    const int block_first = positions[lane * T];

    const auto score = [&](const int a, const int key) -> float {
        const int ql = warp * Q_PER_WARP + a;
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < DIMS_PER_LANE; ++j) {
            const int d = lid * DIMS_PER_LANE + j;
            partial += __bfloat162float(q_s[ql][d]) * __bfloat162float(k_s[key][d]);
        }
        const float s = warp_sum(partial) * scale;
        return __shfl_sync(0xffffffffu, s, 0);
    };

    const auto consume = [&](const int pa, const int key, const bool in_block, const int a,
                             const float b) {
        if (qcol[a] < 0) { return; }
        if (in_block && admit_diag != nullptr && lid == 0) {
            atomicAdd(&admit_diag[qcol[a]], 1);
            atomicAdd(&admit_diag[cols_total + qcol[a]], positions[lane * T + key]);
        }
        if (!in_block) {
            if (!(pa > qpos[a] - W && pa < block_first)) { return; }
            if (admit_diag != nullptr && lid == 0) {
                atomicAdd(&admit_diag[qcol[a]], 1);
                atomicAdd(&admit_diag[cols_total + qcol[a]], (int)pa);
            }
        }
        const float m_new = fmaxf(mrow[a], b);
        const float decay = expf(mrow[a] - m_new);
        const float p     = expf(b - m_new);
        lrow[a] = lrow[a] * decay + p;
        mrow[a] = m_new;
#pragma unroll
        for (int j = 0; j < DIMS_PER_LANE; ++j) {
            const int d = lid * DIMS_PER_LANE + j;
            acc[a][j] = acc[a][j] * decay + p * __bfloat162float(v_s[key][d]);
        }
    };

    const auto consume_tile = [&](const int base, const int n, const bool in_block) {
#pragma unroll
        for (int a = 0; a < Q_PER_WARP; ++a) {
            if (qcol[a] < 0) { continue; }
            for (int kb = 0; kb < n; kb += SCORE_BATCH) {
                float bs[SCORE_BATCH];
#pragma unroll
                for (int u = 0; u < SCORE_BATCH; ++u) {
                    bs[u] = (kb + u < n) ? score(a, kb + u) : 0.0f;
                }
#pragma unroll
                for (int u = 0; u < SCORE_BATCH; ++u) {
                    if (kb + u < n) {
                        consume(in_block ? 0 : base + kb + u, kb + u, in_block, a, bs[u]);
                    }
                }
            }
        }
    };

    const int lo = hist_lo[lane];
    const int hi = hist_hi[lane];
    for (int base = lo; base < hi; base += KEY_TILE) {
        const int n = min(KEY_TILE, hi - base);
        for (int e = static_cast<int>(threadIdx.x); e < n * (HD / 8); e += THREADS) {
            const int key = e / (HD / 8);
            const int dv  = (e % (HD / 8)) * 8;
            const int pa  = base + key;
            const int slot = pa & (W - 1);
            const std::size_t off =
                static_cast<std::size_t>(dv) +
                HD * (static_cast<std::size_t>(slot) + W * (kvh + HKV * lane));
            *reinterpret_cast<uint4*>(&k_s[key][dv]) = *reinterpret_cast<const uint4*>(hk + off);
            *reinterpret_cast<uint4*>(&v_s[key][dv]) = *reinterpret_cast<const uint4*>(hv + off);
        }
        __syncthreads();
        consume_tile(base, n, false);
        __syncthreads();
    }

    for (int e = static_cast<int>(threadIdx.x); e < T * HD; e += THREADS) {
        const int key = e / HD;
        const int d   = e % HD;
        const int col = lane * T + key;
        const std::size_t off =
            static_cast<std::size_t>(d) +
            HD * (static_cast<std::size_t>(kvh) + HKV * static_cast<std::size_t>(col));
        k_s[key][d] = k_blk[off];
        v_s[key][d] = v_blk[off];
    }
    __syncthreads();
    consume_tile(0, T, true);

    if (admit_diag != nullptr && lid == 0 && qgrp == 0 && warp == 0 && qcol[0] == 0) {
        atomicAdd(&admit_diag[2 * cols_total + kvh], (int)(lrow[0] * 1000.0f));
    }

    if (admit_diag != nullptr && qgrp == 0 && warp == 0 && qcol[0] == 0) {
        atomicAdd(&admit_diag[2 * cols_total + HKV + kvh], (int)(acc[0][0] * 1000.0f));
    }

#pragma unroll
    for (int a = 0; a < Q_PER_WARP; ++a) {
        if (qcol[a] < 0) { continue; }
        const float inv = (lrow[a] > 0.0f) ? (1.0f / lrow[a]) : 0.0f;
        __nv_bfloat16* dst = out + static_cast<std::size_t>(qhead[a]) * HD +
                             static_cast<std::size_t>(qcol[a]) * (HD * HQ);
#pragma unroll
        for (int j = 0; j < DIMS_PER_LANE; ++j) {
            dst[lid * DIMS_PER_LANE + j] = __float2bfloat16_rn(acc[a][j] * inv);
        }
    }
}


#if !defined(__HIP__)
constexpr int LK_KPITCH = HD + 8;

__device__ __forceinline__ float bf16_lo(std::uint32_t x) { return __uint_as_float(x << 16); }
__device__ __forceinline__ float bf16_hi(std::uint32_t x) { return __uint_as_float(x & 0xffff0000u); }

__device__ __forceinline__ float warp_max_all(float v) {
#pragma unroll
    for (int o = 16; o; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o)); }
    return v;
}

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) block_attn_lk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ hk,
    const __nv_bfloat16* __restrict__ hv,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ hist_lo,
    const std::int32_t* __restrict__ hist_hi,
    float scale,
    __nv_bfloat16* __restrict__ out,
    int T) {
    constexpr int THREADS = WARPS * 32;
    static_assert(MAXQ % WARPS == 0, "queries per CTA must divide the 32 live queries");
    const int kvh  = blockIdx.x;
    const int lane = blockIdx.y;
    const int qgrp = blockIdx.z;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lid  = static_cast<int>(threadIdx.x) & 31;

    const int nq = GRP * T;
    if (qgrp * WARPS >= nq) { return; }

    __shared__ __align__(16) float q_f[WARPS][HD];
    __shared__ __align__(16) __nv_bfloat16 k_s[KEY_TILE][LK_KPITCH];
    __shared__ __align__(16) __nv_bfloat16 v_s[KEY_TILE][HD];

    const int qi    = qgrp * WARPS + warp;
    const bool live = qi < nq;
    int qcol = -1, qpos = 0, qhead = 0;
    if (live) {
        const int hq = qi / T;
        const int t  = qi % T;
        qcol         = lane * T + t;
        qhead        = kvh * GRP + hq;
        qpos         = positions[qcol];
        const __nv_bfloat16* src = q + static_cast<std::size_t>(qhead) * HD + static_cast<std::size_t>(qcol) * (HD * HQ);
#pragma unroll
        for (int d = 0; d < HD; d += 32) { q_f[warp][d + lid] = __bfloat162float(src[d + lid]); }
    }
    const int block_first = positions[lane * T];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_run = -CUDART_INF_F;
    float l_run = 0.0f;

    const auto process_tile = [&](const int n, const int base, const bool in_block) {
        if (!live) { return; }
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        const uint4* krow  = reinterpret_cast<const uint4*>(&k_s[lid][0]);
        const float4* qrow = reinterpret_cast<const float4*>(&q_f[warp][0]);
#pragma unroll
        for (int c = 0; c < HD / 8; ++c) {
            const uint4 kk  = krow[c];
            const float4 qa = qrow[2 * c];
            const float4 qb = qrow[2 * c + 1];
            a0 = fmaf(qa.x, bf16_lo(kk.x), a0);
            a1 = fmaf(qa.y, bf16_hi(kk.x), a1);
            a2 = fmaf(qa.z, bf16_lo(kk.y), a2);
            a3 = fmaf(qa.w, bf16_hi(kk.y), a3);
            a0 = fmaf(qb.x, bf16_lo(kk.z), a0);
            a1 = fmaf(qb.y, bf16_hi(kk.z), a1);
            a2 = fmaf(qb.z, bf16_lo(kk.w), a2);
            a3 = fmaf(qb.w, bf16_hi(kk.w), a3);
        }
        float s = ((a0 + a1) + (a2 + a3)) * scale;
        const int pa     = base + lid;
        const bool valid = (lid < n) && (in_block || (pa > qpos - W && pa < block_first));
        s                = valid ? s : -CUDART_INF_F;

        const float m_tile = warp_max_all(s);
        const float m_new  = fmaxf(m_run, m_tile);
        if (m_new == -CUDART_INF_F) { return; }
        const float decay = expf(m_run - m_new);
        const float p     = valid ? expf(s - m_new) : 0.0f;
        const float l_tile = __shfl_sync(0xffffffffu, warp_sum(p), 0);
        l_run = l_run * decay + l_tile;
        m_run = m_new;
        acc0 *= decay;
        acc1 *= decay;
        acc2 *= decay;
        acc3 *= decay;

        const std::uint32_t* vbase = reinterpret_cast<const std::uint32_t*>(&v_s[0][0]) + 2 * lid;
        int j = 0;
        for (; j + 4 <= n; j += 4) {
            const float p0 = __shfl_sync(0xffffffffu, p, j);
            const float p1 = __shfl_sync(0xffffffffu, p, j + 1);
            const float p2 = __shfl_sync(0xffffffffu, p, j + 2);
            const float p3 = __shfl_sync(0xffffffffu, p, j + 3);
            const uint2 v0 = *reinterpret_cast<const uint2*>(vbase + (j + 0) * (HD / 2));
            const uint2 v1 = *reinterpret_cast<const uint2*>(vbase + (j + 1) * (HD / 2));
            const uint2 v2 = *reinterpret_cast<const uint2*>(vbase + (j + 2) * (HD / 2));
            const uint2 v3 = *reinterpret_cast<const uint2*>(vbase + (j + 3) * (HD / 2));
            acc0 = fmaf(p0, bf16_lo(v0.x), acc0); acc1 = fmaf(p0, bf16_hi(v0.x), acc1);
            acc2 = fmaf(p0, bf16_lo(v0.y), acc2); acc3 = fmaf(p0, bf16_hi(v0.y), acc3);
            acc0 = fmaf(p1, bf16_lo(v1.x), acc0); acc1 = fmaf(p1, bf16_hi(v1.x), acc1);
            acc2 = fmaf(p1, bf16_lo(v1.y), acc2); acc3 = fmaf(p1, bf16_hi(v1.y), acc3);
            acc0 = fmaf(p2, bf16_lo(v2.x), acc0); acc1 = fmaf(p2, bf16_hi(v2.x), acc1);
            acc2 = fmaf(p2, bf16_lo(v2.y), acc2); acc3 = fmaf(p2, bf16_hi(v2.y), acc3);
            acc0 = fmaf(p3, bf16_lo(v3.x), acc0); acc1 = fmaf(p3, bf16_hi(v3.x), acc1);
            acc2 = fmaf(p3, bf16_lo(v3.y), acc2); acc3 = fmaf(p3, bf16_hi(v3.y), acc3);
        }
        for (; j < n; ++j) {
            const float pj = __shfl_sync(0xffffffffu, p, j);
            const uint2 vj = *reinterpret_cast<const uint2*>(vbase + j * (HD / 2));
            acc0 = fmaf(pj, bf16_lo(vj.x), acc0); acc1 = fmaf(pj, bf16_hi(vj.x), acc1);
            acc2 = fmaf(pj, bf16_lo(vj.y), acc2); acc3 = fmaf(pj, bf16_hi(vj.y), acc3);
        }
    };

    const int lo = hist_lo[lane];
    const int hi = hist_hi[lane];
    for (int base = lo; base < hi; base += KEY_TILE) {
        const int n = min(KEY_TILE, hi - base);
        for (int e = static_cast<int>(threadIdx.x); e < n * (HD / 8); e += THREADS) {
            const int key = e / (HD / 8);
            const int dv  = (e % (HD / 8)) * 8;
            const int slot = (base + key) & (W - 1);
            const std::size_t off =
                static_cast<std::size_t>(dv) + HD * (static_cast<std::size_t>(slot) + W * (kvh + HKV * lane));
            *reinterpret_cast<uint4*>(&k_s[key][dv]) = *reinterpret_cast<const uint4*>(hk + off);
            *reinterpret_cast<uint4*>(&v_s[key][dv]) = *reinterpret_cast<const uint4*>(hv + off);
        }
        __syncthreads();
        process_tile(n, base, false);
        __syncthreads();
    }

    for (int e = static_cast<int>(threadIdx.x); e < T * (HD / 8); e += THREADS) {
        const int key = e / (HD / 8);
        const int dv  = (e % (HD / 8)) * 8;
        const int col = lane * T + key;
        const std::size_t off =
            static_cast<std::size_t>(dv) + HD * (static_cast<std::size_t>(kvh) + HKV * static_cast<std::size_t>(col));
        *reinterpret_cast<uint4*>(&k_s[key][dv]) = *reinterpret_cast<const uint4*>(k_blk + off);
        *reinterpret_cast<uint4*>(&v_s[key][dv]) = *reinterpret_cast<const uint4*>(v_blk + off);
    }
    __syncthreads();
    process_tile(T, 0, true);

    if (live) {
        const float inv = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
        __nv_bfloat16* dst = out + static_cast<std::size_t>(qhead) * HD + static_cast<std::size_t>(qcol) * (HD * HQ) + 4 * lid;
        dst[0] = __float2bfloat16_rn(acc0 * inv);
        dst[1] = __float2bfloat16_rn(acc1 * inv);
        dst[2] = __float2bfloat16_rn(acc2 * inv);
        dst[3] = __float2bfloat16_rn(acc3 * inv);
    }
}
#endif

}

int block_attention_warps_per_cta(int T, int lanes, int sm_count) noexcept {
    const int nq = GRP * (T < 1 ? 1 : T);
    for (const int warps : {8, 4, 2, 1}) {
        const long active_ctas = static_cast<long>(HKV) * (lanes < 1 ? 1 : lanes) * ((nq + warps - 1) / warps);
        if (active_ctas * 100 >= static_cast<long>(sm_count) * 85) { return warps; }
    }
    return 1;
}

std::size_t block_attention_workspace_capacity_bytes(int , int ) {
    return 0;
}

void launch_block_attention(const __nv_bfloat16* q, const __nv_bfloat16* k_blk,
                            const __nv_bfloat16* v_blk, const __nv_bfloat16* hist_k,
                            const __nv_bfloat16* hist_v, const std::int32_t* positions,
                            const std::int32_t* hist_lo, const std::int32_t* hist_hi, float scale,
                            __nv_bfloat16* out, int T, int lanes, cudaStream_t stream,
                            std::int32_t* admit_diag) {
    if (T < 1 || T > kDFlash2MaxBlock) {
        throw std::invalid_argument("dflash2 block attention: T (" + std::to_string(T) +
                                    ") outside [1," + std::to_string(kDFlash2MaxBlock) +
                                    "] (block_size positions per lane)");
    }
    if (lanes < 1 || lanes > kDFlash2MaxLanes) {
        throw std::invalid_argument("dflash2 block attention: lanes (" + std::to_string(lanes) +
                                    ") outside [1," + std::to_string(kDFlash2MaxLanes) +
                                    "] (the batched DFlash2 lane envelope, kDFlash2MaxLanes)");
    }
    constexpr float kExpectedScale = 0.08838834764831844055f;
    if (!(scale > 0.0f) || std::fabs(scale - kExpectedScale) > 1e-7f) {
        throw std::invalid_argument("dflash2 block attention: scale must be 1/sqrt(head_dim)=" +
                                    std::to_string(kExpectedScale) + ", got " +
                                    std::to_string(scale));
    }
    if (!q || !k_blk || !v_blk || !hist_k || !hist_v || !positions || !hist_lo || !hist_hi ||
        !out) {
        throw std::invalid_argument("dflash2 block attention: null operand");
    }
#if defined(__HIP__)
    int warps = 8;
#else
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess) { device = 0; }
    int warps = block_attention_warps_per_cta(T, lanes, starlight::effective_sm_count(device));
#endif
    if (const char* forced = std::getenv("STARLIGHT_DFLASH2_ATTN_WARPS")) {
        const int w = std::atoi(forced);
        if (w == 1 || w == 2 || w == 4 || w == 8) { warps = w; }
    }
    bool lanekey = false;
#if !defined(__HIP__)
    lanekey = (admit_diag == nullptr);
    if (const char* forced = std::getenv("STARLIGHT_DFLASH2_ATTN_KERNEL")) {
        if (std::string(forced) == "perkey") { lanekey = false; }
    }
#endif
    const dim3 grid(HKV, lanes, MAXQ / warps);
    starlight::route_print_once("dflash2 block_attn: kernel=%s warps_per_cta=%d grid=%dx%dx%d (T=%d lanes=%d)",
                             lanekey ? "lane-per-key" : "per-key", warps, static_cast<int>(grid.x),
                             static_cast<int>(grid.y), static_cast<int>(grid.z), T, lanes);
#define STARLIGHT_D2_LAUNCH_PK(WARPS_)                                                                     \
    block_attn_kernel<WARPS_><<<grid, (WARPS_) * 32, 0, stream>>>(                                      \
        q, k_blk, v_blk, hist_k, hist_v, positions, hist_lo, hist_hi, scale, out, T, admit_diag)
#if !defined(__HIP__)
#define STARLIGHT_D2_LAUNCH_LK(WARPS_)                                                                     \
    block_attn_lk_kernel<WARPS_><<<grid, (WARPS_) * 32, 0, stream>>>(                                   \
        q, k_blk, v_blk, hist_k, hist_v, positions, hist_lo, hist_hi, scale, out, T)
#else
#define STARLIGHT_D2_LAUNCH_LK(WARPS_) STARLIGHT_D2_LAUNCH_PK(WARPS_)
#endif
    switch (warps) {
    case 8: if (lanekey) { STARLIGHT_D2_LAUNCH_LK(8); } else { STARLIGHT_D2_LAUNCH_PK(8); } break;
    case 4: if (lanekey) { STARLIGHT_D2_LAUNCH_LK(4); } else { STARLIGHT_D2_LAUNCH_PK(4); } break;
    case 2: if (lanekey) { STARLIGHT_D2_LAUNCH_LK(2); } else { STARLIGHT_D2_LAUNCH_PK(2); } break;
    default: if (lanekey) { STARLIGHT_D2_LAUNCH_LK(1); } else { STARLIGHT_D2_LAUNCH_PK(1); } break;
    }
#undef STARLIGHT_D2_LAUNCH_PK
#undef STARLIGHT_D2_LAUNCH_LK
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("dflash2 block attention: ") + cudaGetErrorString(err));
    }
}

}
