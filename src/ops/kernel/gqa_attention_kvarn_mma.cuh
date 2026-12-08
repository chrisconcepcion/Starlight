#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_attention_prefill_common.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace starlight::ops {

inline constexpr int kKvarnMmaBr      = 64;
inline constexpr int kKvarnMmaBc      = 64;
inline constexpr int kKvarnMmaThreads = 256;
inline constexpr int kKvarnMmaSmemBytes =
    (kKvarnMmaBr + 2 * kKvarnMmaBc) * kKvarnAttnD * static_cast<int>(sizeof(__nv_bfloat16));

static_assert(kKvarnMmaSmemBytes == 98304);
static_assert(kKvarnMmaSmemBytes <= 101376);

__device__ __forceinline__ void kvarn_mma_pack_kv(const float* X, __nv_bfloat16* dst) {
    constexpr int D = kKvarnAttnD;
    constexpr int G = kKvarnAttnG;
    const int tid   = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < G * D; idx += kKvarnMmaThreads) {
        const int g = idx / D;
        const int d = idx - g * D;
        dst[g * D + gqa_prefill_swz(g, d)] = __float2bfloat16(X[d * G + g]);
    }
    __syncthreads();
}

__device__ __forceinline__ void kvarn_mma_warp_fwht(float x[8], int lane) {
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const float u = x[i], v = x[i + 1];
        x[i]          = u + v;
        x[i + 1]      = u - v;
    }
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        const float u = x[i], v = x[i + 2];
        x[i]          = u + v;
        x[i + 2]      = u - v;
        const float u1 = x[i + 1], v1 = x[i + 3];
        x[i + 1]      = u1 + v1;
        x[i + 3]      = u1 - v1;
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float u = x[i], v = x[i + 4];
        x[i]          = u + v;
        x[i + 4]      = u - v;
    }
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, x[i], mask);
            x[i]          = (lane & mask) ? o - x[i] : x[i] + o;
        }
    }
}

__device__ __forceinline__ void kvarn_mma_acc_fwht(float acc[32][4], int lane) {
    constexpr unsigned FullMask = 0xffffffffu;
    const int lid = lane & 3;
#pragma unroll
    for (int n = 0; n < 32; ++n) {
        const float a = acc[n][0], b = acc[n][1];
        acc[n][0] = a + b;
        acc[n][1] = a - b;
        const float c = acc[n][2], d = acc[n][3];
        acc[n][2] = c + d;
        acc[n][3] = c - d;
    }
#pragma unroll
    for (int n = 0; n < 32; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = acc[n][j];
            const float p = __shfl_xor_sync(FullMask, x, 1);
            acc[n][j] = (lid & 1) ? (p - x) : (x + p);
        }
    }
#pragma unroll
    for (int n = 0; n < 32; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = acc[n][j];
            const float p = __shfl_xor_sync(FullMask, x, 2);
            acc[n][j] = (lid & 2) ? (p - x) : (x + p);
        }
    }
#pragma unroll
    for (int step = 1; step < 32; step <<= 1) {
#pragma unroll
        for (int n = 0; n < 32; ++n) {
            if (n & step) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float a = acc[n ^ step][j], b = acc[n][j];
                    acc[n ^ step][j] = a + b;
                    acc[n][j]         = a - b;
                }
            }
        }
    }
}

__device__ __forceinline__ int4 kvarn_mma_pack_bf16x8(const float* x, float norm) {
    __nv_bfloat162 p[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        p[i] = __floats2bfloat162_rn(x[2 * i] * norm, x[2 * i + 1] * norm);
    }
    int4 out;
    *reinterpret_cast<unsigned*>(&out.x) = *reinterpret_cast<unsigned*>(&p[0]);
    *reinterpret_cast<unsigned*>(&out.y) = *reinterpret_cast<unsigned*>(&p[1]);
    *reinterpret_cast<unsigned*>(&out.z) = *reinterpret_cast<unsigned*>(&p[2]);
    *reinterpret_cast<unsigned*>(&out.w) = *reinterpret_cast<unsigned*>(&p[3]);
    return out;
}

__device__ __forceinline__ void kvarn_mma_materialize_page(
    const std::uint8_t* qk, const std::uint8_t* qv, const float* scales, int layer, int head,
    int page, int n_layers, int n_heads, int n_pages, __nv_bfloat16* k_s, __nv_bfloat16* v_s,
    int k_bits = kKvarnBitsK, int v_bits = kKvarnBitsV) {
    constexpr int D = kKvarnAttnD;
    const __half* T             = reinterpret_cast<const __half*>(scales) + 1152 * (layer + n_layers * (head + n_heads * page));
    const int F     = 1;
    (void)n_pages;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int lane  = static_cast<int>(threadIdx.x) & 31;

    for (int r = 0; r < kKvarnAttnG / 8; ++r) {
        const int g   = 8 * warp + r;
        const float srow = __half2float(T[F * (512 + g)]);
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d     = 8 * lane + i;
            const std::uint8_t b = qk[d * (kKvarnAttnG / 2) + (g >> 1)];
            const float code = (g & 1) ? static_cast<float>((b >> 4) & 0x0F)
                                       : static_cast<float>(b & 0x0F);
            x[i] = (code * __half2float(T[F * d]) + __half2float(T[F * (256 + d)])) * srow;
        }
        kvarn_mma_warp_fwht(x, lane);
        const float norm = rsqrtf(static_cast<float>(D));
        *reinterpret_cast<int4*>(&k_s[g * D + ((lane ^ (g & 7)) << 3)]) =
            kvarn_mma_pack_bf16x8(x, norm);
    }

    for (int r = 0; r < kKvarnAttnG / 8; ++r) {
        const int g   = 8 * warp + r;
        const float srow = __half2float(T[F * (1088 + g)]);
        const float zp   = __half2float(T[F * (832 + g)]);
        float x[8];
        if (v_bits == 2) {
            const std::uint16_t codes =
                *reinterpret_cast<const std::uint16_t*>(qv + g * (kKvarnAttnD / 4) + 2 * lane);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d    = 8 * lane + i;
                const float code = static_cast<float>((codes >> (2 * i)) & 0x03);
                x[i] = (code * srow + zp) * __half2float(T[F * (576 + d)]);
            }
        } else {
            const std::uint8_t* row = qv + static_cast<std::size_t>(g) *
                                                ((kKvarnAttnD * v_bits) / 8);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d    = 8 * lane + i;
                const float code = kvarn_unpack_code(row, d, v_bits);
                x[i] = (code * srow + zp) * __half2float(T[F * (576 + d)]);
            }
        }
        kvarn_mma_warp_fwht(x, lane);
        const float norm = rsqrtf(static_cast<float>(D));
        *reinterpret_cast<int4*>(&v_s[g * D + ((lane ^ (g & 7)) << 3)]) =
            kvarn_mma_pack_bf16x8(x, norm);
    }
    __syncthreads();
}

__device__ __forceinline__ void kvarn_mma_stage_shadow(const __nv_bfloat16* staged_k,
                                                      const __nv_bfloat16* staged_v,
                                                      __nv_bfloat16* k_s, __nv_bfloat16* v_s,
                                                      int kv_head, int page, int heads,
                                                      int staged_pages) {
    constexpr int D = kKvarnAttnD;
    constexpr int G = kKvarnAttnG;
    const std::size_t tile_off =
        static_cast<std::size_t>(D) * G * kv_head +
        static_cast<std::size_t>(D) * G * heads * page;
    const __nv_bfloat16* sk = staged_k + tile_off;
    const __nv_bfloat16* sv = staged_v + tile_off;
    const int tid = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < G * D; idx += kKvarnMmaThreads) {
        const int d = idx % D;
        const int g = idx / D;
        k_s[g * D + gqa_prefill_swz(g, d)] = sk[idx];
    }
    __syncthreads();
    for (int idx = tid; idx < G * D; idx += kKvarnMmaThreads) {
        const int d = idx % D;
        const int g = idx / D;
        v_s[g * D + gqa_prefill_swz(g, d)] = sv[idx];
    }
    __syncthreads();
}

__device__ __forceinline__ void kvarn_mma_stage_q(const __nv_bfloat16* q, __nv_bfloat16* q_s,
                                                  int q_head, int q_heads, int q0, int tokens) {
    constexpr int D         = kKvarnAttnD;
    constexpr int Br        = kKvarnMmaBr;
    constexpr int VecPerRow = D / 8;
    const int tid           = static_cast<int>(threadIdx.x);
    const int QRowStride    = D * q_heads;
    const __nv_bfloat16* q_block =
        q + static_cast<std::int64_t>(D) * (q_head + q_heads * q0);
    for (int chunk = tid; chunk < Br * VecPerRow; chunk += kKvarnMmaThreads) {
        const int row    = chunk >> 5;
        const int d      = (chunk & 31) << 3;
        __nv_bfloat16* p = &q_s[row * D + gqa_prefill_swz(row, d)];
        if (q0 + row < tokens) {
            *reinterpret_cast<int4*>(p) =
                *reinterpret_cast<const int4*>(&q_block[row * QRowStride + d]);
        } else {
            *reinterpret_cast<int4*>(p) = make_int4(0, 0, 0, 0);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void kvarn_mma_stage_tail_k(const __nv_bfloat16* tail_k,
                                                       __nv_bfloat16* k_s, int kv_head,
                                                       int tail_count) {
    constexpr int D = kKvarnAttnD;
    constexpr int G = kKvarnAttnG;
    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int nwarp = kKvarnMmaThreads / 32;
    const float norm = rsqrtf(static_cast<float>(D));
    for (int g = warp; g < G; g += nwarp) {
        float x[8];
        if (g < tail_count) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = 8 * lane + i;
                x[i] = __bfloat162float(tail_k[g + G * (d + D * kv_head)]);
            }
            kvarn_mma_warp_fwht(x, lane);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = 0.0f;
        }
        store_vec(&k_s[g * D + gqa_prefill_swz(g, 8 * lane)], kvarn_mma_pack_bf16x8(x, norm));
    }
    __syncthreads();
}

__device__ __forceinline__ void kvarn_mma_stage_tail_v(const __nv_bfloat16* tail_v,
                                                       __nv_bfloat16* v_s, int kv_head,
                                                       int tail_count) {
    constexpr int D = kKvarnAttnD;
    constexpr int G = kKvarnAttnG;
    const int tid   = static_cast<int>(threadIdx.x);
    for (int idx = tid; idx < G * D; idx += kKvarnMmaThreads) {
        const int g = idx / D;
        const int d = idx - g * D;
        float v     = 0.0f;
        if (g < tail_count) {
            v = __bfloat162float(tail_v[d + D * (g + G * kv_head)]);
        }
        v_s[g * D + gqa_prefill_swz(g, d)] = __float2bfloat16(v);
    }
    __syncthreads();
}

__device__ __forceinline__ void kvarn_mma_stage_tail_v_rotated(const __nv_bfloat16* tail_v,
                                                               __nv_bfloat16* v_s, int kv_head,
                                                               int tail_count) {
    constexpr int D = kKvarnAttnD;
    constexpr int G = kKvarnAttnG;
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int warp  = static_cast<int>(threadIdx.x) >> 5;
    const int nwarp = kKvarnMmaThreads / 32;
    const float norm = 1.0f / static_cast<float>(D);
    for (int g = warp; g < G; g += nwarp) {
        float x[8];
        if (g < tail_count) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = 8 * lane + i;
                x[i] = __bfloat162float(tail_v[d + D * (g + G * kv_head)]);
            }
            kvarn_mma_warp_fwht(x, lane);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = 0.0f;
        }
        store_vec(&v_s[g * D + gqa_prefill_swz(g, 8 * lane)], kvarn_mma_pack_bf16x8(x, norm));
    }
    __syncthreads();
}

__device__ __forceinline__ void kvarn_mma_flash_tile(
    const __nv_bfloat16* q_s, const __nv_bfloat16* k_s, const __nv_bfloat16* v_s, float scale,
    int q0, int tokens, int k0, int n_keys, const std::int32_t* positions, float& m0, float& m1,
    float& l0, float& l1, float acc[32][4]) {
    constexpr int D             = kKvarnAttnD;
    constexpr int Bc            = kKvarnMmaBc;
    constexpr int QKNt          = Bc / 8;
    constexpr int QKKs          = D / 16;
    constexpr int PVNt          = D / 8;
    constexpr int PVKs          = Bc / 16;
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    if (warp >= 4) { return; }

    const int lane      = tid & 31;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int a_mat     = lane >> 3;
    const int a_rin     = lane & 7;
    const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const int warp_row0 = warp * 16;

    const auto q_sbase     = STARLIGHT_LDM_ADDR(q_s);
    const auto k_sbase     = STARLIGHT_LDM_ADDR(k_s);
    const auto v_sbase     = STARLIGHT_LDM_ADDR(v_s);
    const auto q_lane_base = q_sbase + static_cast<unsigned>((warp_row0 + a_rowoff) * 512);
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);
    const auto k_lane_base =
        k_sbase + static_cast<unsigned>(b_rin * 512) + (static_cast<unsigned>(lane >> 4) << 12);
    const unsigned k_as        = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r         = static_cast<unsigned>(b_rin << 4);
    const auto v_lane_base = v_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 4096) +
                            static_cast<unsigned>(b_rin * 512);
    const unsigned v_as  = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r   = static_cast<unsigned>(b_rin << 4);
    const float scale_l2 = scale * Log2E;

    float score[QKNt][4];
#pragma unroll
    for (int nt = 0; nt < QKNt; ++nt) {
        score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
    }
    unsigned af[2][4];
    unsigned bf[2][QKNt][2];
    {
        ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                    gqa_prefill_swz_addr(q_lane_base, 0u, q_as, q_r));
#pragma unroll
        for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
            ldmatrix_x4(bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                        gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2 * 4096), 0u,
                                             k_as, k_r));
        }
    }
#pragma unroll
    for (int k = 0; k < QKKs; ++k) {
        const int cur = k & 1;
        const int nxt = cur ^ 1;
        if (k + 1 < QKKs) {
            const unsigned ck = static_cast<unsigned>((k + 1) << 5);
            ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                        gqa_prefill_swz_addr(q_lane_base, ck, q_as, q_r));
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                ldmatrix_x4(bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0],
                            bf[nxt][nt2 + 1][1],
                            gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2 * 4096), ck,
                                                 k_as, k_r));
            }
        }
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur][0], af[cur][1],
                     af[cur][2], af[cur][3], bf[cur][nt][0], bf[cur][nt][1]);
        }
    }

    const int row0  = warp_row0 + gid;
    const int row1  = warp_row0 + gid + 8;
    const int qrow0 = q0 + row0;
    const int qrow1 = q0 + row1;
    const int qabs0 = (qrow0 < tokens) ? positions[qrow0] : -1;
    const int qabs1 = (qrow1 < tokens) ? positions[qrow1] : -1;

    float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
    for (int nt = 0; nt < QKNt; ++nt) {
        const int key0 = k0 + nt * 8 + 2 * lid;
        const int key1 = key0 + 1;
        score[nt][0] =
            (qrow0 < tokens && key0 < n_keys && key0 <= qabs0) ? score[nt][0] : -CUDART_INF_F;
        score[nt][1] =
            (qrow0 < tokens && key1 < n_keys && key1 <= qabs0) ? score[nt][1] : -CUDART_INF_F;
        score[nt][2] =
            (qrow1 < tokens && key0 < n_keys && key0 <= qabs1) ? score[nt][2] : -CUDART_INF_F;
        score[nt][3] =
            (qrow1 < tokens && key1 < n_keys && key1 <= qabs1) ? score[nt][3] : -CUDART_INF_F;
        bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
        bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
    }
    bm0 = warp_max<4>(bm0, FullMask);
    bm1 = warp_max<4>(bm1, FullMask);

    const float nm0        = fmaxf(m0, bm0);
    const float nm1        = fmaxf(m1, bm1);
    const float nm0_scaled = nm0 * scale_l2;
    const float nm1_scaled = nm1 * scale_l2;
    const float alpha0     = exp2_approx(__fmaf_rn(m0, scale_l2, -nm0_scaled));
    const float alpha1     = exp2_approx(__fmaf_rn(m1, scale_l2, -nm1_scaled));

    float bl0 = 0.0f, bl1 = 0.0f;
    unsigned p_frag[PVKs][4];
#pragma unroll
    for (int nt = 0; nt < QKNt; ++nt) {
        const float p00 = (score[nt][0] > -CUDART_INF_F)
                              ? exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled))
                              : 0.0f;
        const float p01 = (score[nt][1] > -CUDART_INF_F)
                              ? exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled))
                              : 0.0f;
        const float p10 = (score[nt][2] > -CUDART_INF_F)
                              ? exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled))
                              : 0.0f;
        const float p11 = (score[nt][3] > -CUDART_INF_F)
                              ? exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled))
                              : 0.0f;
        bl0 += p00 + p01;
        bl1 += p10 + p11;
        const int pk = nt >> 1;
        if ((nt & 1) == 0) {
            p_frag[pk][0] = pack_bf16x2(p00, p01);
            p_frag[pk][1] = pack_bf16x2(p10, p11);
        } else {
            p_frag[pk][2] = pack_bf16x2(p00, p01);
            p_frag[pk][3] = pack_bf16x2(p10, p11);
        }
    }

    l0 = __fmaf_rn(l0, alpha0, bl0);
    l1 = __fmaf_rn(l1, alpha1, bl1);
    m0 = nm0;
    m1 = nm1;
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        acc[n][0] *= alpha0;
        acc[n][1] *= alpha0;
        acc[n][2] *= alpha1;
        acc[n][3] *= alpha1;
    }

    constexpr int PVHalf  = PVNt / 2;
    constexpr int PVLoads = PVKs * PVHalf;
    unsigned vf[2][4];
    ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                  gqa_prefill_swz_addr(v_lane_base, 0u, v_as, v_r));
#pragma unroll
    for (int li = 0; li < PVLoads; ++li) {
        const int k   = li / PVHalf;
        const int n2  = (li % PVHalf) * 2;
        const int cur = li & 1;
        const int nxt = cur ^ 1;
        if (li + 1 < PVLoads) {
            const int k2       = (li + 1) / PVHalf;
            const int n2b      = ((li + 1) % PVHalf) * 2;
            const unsigned ckv = static_cast<unsigned>(n2b << 4);
            ldmatrix_x4_t(vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                          gqa_prefill_swz_addr(v_lane_base + static_cast<unsigned>(k2 * 8192), ckv,
                                               v_as, v_r));
        }
        mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0], p_frag[k][1],
                 p_frag[k][2], p_frag[k][3], vf[cur][0], vf[cur][1]);
        mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3], p_frag[k][0],
                 p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][2], vf[cur][3]);
    }
}

__device__ __forceinline__ void kvarn_mma_load_acc(__nv_bfloat16* out, int q_head, int q_heads,
                                                    int q0, int tokens, float acc[32][4]) {
    constexpr int D    = kKvarnAttnD;
    constexpr int PVNt = D / 8;
    const int tid      = static_cast<int>(threadIdx.x);
    if (tid >= 128) { return; }
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int warp_row0 = warp * 16;
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0    = n * 8 + 2 * lid;
        const int qrow0 = q0 + warp_row0 + gid;
        const int qrow1 = q0 + warp_row0 + gid + 8;
        if (qrow0 < tokens) {
            const __nv_bfloat16* bp =
                reinterpret_cast<const __nv_bfloat16*>(&out[d0 + D * (q_head + q_heads * qrow0)]);
            acc[n][0] = __bfloat162float(bp[0]);
            acc[n][1] = __bfloat162float(bp[1]);
        } else {
            acc[n][0] = acc[n][1] = 0.0f;
        }
        if (qrow1 < tokens) {
            const __nv_bfloat16* bp =
                reinterpret_cast<const __nv_bfloat16*>(&out[d0 + D * (q_head + q_heads * qrow1)]);
            acc[n][2] = __bfloat162float(bp[0]);
            acc[n][3] = __bfloat162float(bp[1]);
        } else {
            acc[n][2] = acc[n][3] = 0.0f;
        }
    }
}

__device__ __forceinline__ void kvarn_mma_store_acc(__nv_bfloat16* out, int q_head, int q_heads,
                                                     int q0, int tokens, const float acc[32][4]) {
    constexpr int D    = kKvarnAttnD;
    constexpr int PVNt = D / 8;
    const int tid      = static_cast<int>(threadIdx.x);
    if (tid >= 128) { return; }
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int gid       = lane >> 2;
    const int lid       = lane & 3;
    const int warp_row0 = warp * 16;
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0    = n * 8 + 2 * lid;
        const int qrow0 = q0 + warp_row0 + gid;
        const int qrow1 = q0 + warp_row0 + gid + 8;
        if (qrow0 < tokens) {
            *reinterpret_cast<unsigned*>(&out[d0 + D * (q_head + q_heads * qrow0)]) =
                pack_bf16x2(acc[n][0], acc[n][1]);
        }
        if (qrow1 < tokens) {
            *reinterpret_cast<unsigned*>(&out[d0 + D * (q_head + q_heads * qrow1)]) =
                pack_bf16x2(acc[n][2], acc[n][3]);
        }
    }
}

inline __launch_bounds__(kKvarnMmaThreads, 1) __global__ void gqa_attention_kvarn_mma_prefill_kernel(
    const __nv_bfloat16* __restrict__ q, const std::int32_t* __restrict__ positions, float scale,
    const std::uint8_t* __restrict__ k_codes, const std::uint8_t* __restrict__ v_codes,
    const float* __restrict__ scales, const std::int32_t* __restrict__ block_table,
    const __nv_bfloat16* __restrict__ tail_k, const __nv_bfloat16* __restrict__ tail_v,
    const __nv_bfloat16* __restrict__ staged_k, const __nv_bfloat16* __restrict__ staged_v,
    __nv_bfloat16* __restrict__ out, int q_heads, int kv_heads, int tokens, int packed_pages,
    int tail_count, int layer, int n_layers, int n_heads_scale, int n_pages_scale,
    int physical_pages, int staged_pages) {
    constexpr int D    = kKvarnAttnD;
    constexpr int Br   = kKvarnMmaBr;
    constexpr int Bc   = kKvarnMmaBc;
    constexpr int PVNt = D / 8;
    constexpr int MaxG = 16;

    const int kv_head = static_cast<int>(blockIdx.x);
    const int q_block = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int q0      = q_block * Br;
    if (kv_head >= kv_heads || q0 >= tokens) { return; }

    const int group   = q_heads / kv_heads;
    const int q_head0 = kv_head * group;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    __nv_bfloat16* q_s = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* k_s = q_s + Br * D;
    __nv_bfloat16* v_s = k_s + Bc * D;

    float m0_g[MaxG], m1_g[MaxG], l0_g[MaxG], l1_g[MaxG];
    if (tid < 128) {
#pragma unroll
        for (int gh = 0; gh < MaxG; ++gh) {
            m0_g[gh] = -CUDART_INF_F;
            m1_g[gh] = -CUDART_INF_F;
            l0_g[gh] = 0.0f;
            l1_g[gh] = 0.0f;
        }
    }

    for (int gh = 0; gh < group; ++gh) {
        const int q_head = q_head0 + gh;
        for (int idx = tid; idx < Br * D; idx += kKvarnMmaThreads) {
            const int row = idx / D;
            const int d   = idx - row * D;
            if (q0 + row < tokens) {
                out[d + D * (q_head + q_heads * (q0 + row))] = __float2bfloat16(0.0f);
            }
        }
    }
    __syncthreads();

    auto run_heads = [&](int k0, int n_keys) {
        float acc[PVNt][4];
        for (int gh = 0; gh < group; ++gh) {
            const int q_head = q_head0 + gh;
            kvarn_mma_stage_q(q, q_s, q_head, q_heads, q0, tokens);
            if (tid < 128) {
                kvarn_mma_load_acc(out, q_head, q_heads, q0, tokens, acc);
                kvarn_mma_flash_tile(q_s, k_s, v_s, scale, q0, tokens, k0, n_keys, positions,
                                     m0_g[gh], m1_g[gh], l0_g[gh], l1_g[gh], acc);
                kvarn_mma_store_acc(out, q_head, q_heads, q0, tokens, acc);
            }
            __syncthreads();
        }
    };

    const int shadow_pages = min(staged_pages, packed_pages);
    for (int lp = 0; lp < packed_pages; ++lp) {
        if (lp < shadow_pages) {
            kvarn_mma_stage_shadow(staged_k, staged_v, k_s, v_s, kv_head, lp, kv_heads,
                                   staged_pages);
            run_heads(lp * Bc, (lp + 1) * Bc);
            continue;
        }
        const int phys = block_table[lp];
        if (phys < 0 || phys >= physical_pages) { continue; }
        const std::uint8_t* qk =
            k_codes + (static_cast<std::size_t>(kv_head) +
                       static_cast<std::size_t>(phys) * static_cast<std::size_t>(kv_heads)) *
                          kKvarnKCodeBytes;
        const std::uint8_t* qv =
            v_codes + (static_cast<std::size_t>(kv_head) +
                       static_cast<std::size_t>(phys) * static_cast<std::size_t>(kv_heads)) *
                          kKvarnVCodeBytes;
        kvarn_mma_materialize_page(qk, qv, scales, layer, kv_head, phys, n_layers, n_heads_scale,
                                   n_pages_scale, k_s, v_s);
        run_heads(lp * Bc, (lp + 1) * Bc);
    }

    if (tail_count > 0 && tail_k != nullptr && tail_v != nullptr) {
        kvarn_mma_stage_tail_k(tail_k, k_s, kv_head, tail_count);
        kvarn_mma_stage_tail_v(tail_v, v_s, kv_head, tail_count);
        const int k0 = packed_pages * Bc;
        run_heads(k0, k0 + tail_count);
    }

    if (tid < 128) {
        const int warp      = tid >> 5;
        const int lane      = tid & 31;
        const int gid       = lane >> 2;
        const int lid       = lane & 3;
        const int warp_row0 = warp * 16;
        for (int gh = 0; gh < group; ++gh) {
            const int q_head   = q_head0 + gh;
            float l0           = warp_sum<4>(l0_g[gh]);
            float l1           = warp_sum<4>(l1_g[gh]);
            const float inv_l0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
            const float inv_l1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;
#pragma unroll
            for (int n = 0; n < PVNt; ++n) {
                const int d0    = n * 8 + 2 * lid;
                const int qrow0 = q0 + warp_row0 + gid;
                const int qrow1 = q0 + warp_row0 + gid + 8;
                if (qrow0 < tokens) {
                    __nv_bfloat16* bp =
                        reinterpret_cast<__nv_bfloat16*>(&out[d0 + D * (q_head + q_heads * qrow0)]);
                    *reinterpret_cast<unsigned*>(bp) =
                        pack_bf16x2(__bfloat162float(bp[0]) * inv_l0,
                                    __bfloat162float(bp[1]) * inv_l0);
                }
                if (qrow1 < tokens) {
                    __nv_bfloat16* bp =
                        reinterpret_cast<__nv_bfloat16*>(&out[d0 + D * (q_head + q_heads * qrow1)]);
                    *reinterpret_cast<unsigned*>(bp) =
                        pack_bf16x2(__bfloat162float(bp[0]) * inv_l1,
                                    __bfloat162float(bp[1]) * inv_l1);
                }
            }
        }
    }
}

}
