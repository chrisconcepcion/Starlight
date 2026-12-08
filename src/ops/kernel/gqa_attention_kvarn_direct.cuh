#pragma once

#include "ops/kernel/gqa_attention_prefill_bf16.cuh"
#include "ops/kernel/gqa_attention_kvarn_mma.cuh"
#include <cstdio>

namespace starlight::ops {

inline constexpr int kKvarnDirectThreads = 128;

template <typename Geometry>
__device__ __forceinline__ void kvarn_direct_stage_deq(
    __nv_bfloat16* dst_k, __nv_bfloat16* dst_v, const std::uint8_t* __restrict__ k_codes,
    const std::uint8_t* __restrict__ v_codes, const float* __restrict__ scales, int kv_head,
    int physical_page, int layer, int n_layers, int n_heads_scale, int n_pages_scale, int k0,
    int max_query_abs, int tid, bool do_k = true, bool do_v = true) {
    constexpr int D  = kGqaPrefillHeadDim;
    constexpr int G  = kGqaPrefillBc;
    constexpr int Th = kGqaPrefillThreads;
    constexpr int RPW = G / (Th / 32);

    const std::size_t code_off =
        (static_cast<std::size_t>(kv_head) + static_cast<std::size_t>(physical_page) *
                                                   static_cast<std::size_t>(Geometry::KVHeads)) *
        kKvarnKCodeBytes;
    const std::uint8_t* qk = k_codes + code_off;
    const std::uint8_t* qv =
        v_codes + (static_cast<std::size_t>(kv_head) +
                   static_cast<std::size_t>(physical_page) * static_cast<std::size_t>(Geometry::KVHeads)) *
                      kKvarnVCodeBytes;
    const __half* T             = reinterpret_cast<const __half*>(scales) + 1152 * (layer + n_layers * (kv_head + n_heads_scale * physical_page));
    const int F     = 1;
    (void)n_pages_scale;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const float norm = rsqrtf(static_cast<float>(D));

    float kc0[8], kzp[8], vc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        kc0[i] = __half2float(T[F * (8 * lane + i)]);
        kzp[i] = __half2float(T[F * (256 + 8 * lane + i)]);
        vc[i]  = __half2float(T[F * (576 + 8 * lane + i)]);
    }
    float kr[RPW], vzp[RPW], vr[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        kr[r]  = __half2float(T[F * (512 + RPW * warp + r)]);
        vzp[r] = __half2float(T[F * (832 + RPW * warp + r)]);
        vr[r]  = __half2float(T[F * (1088 + RPW * warp + r)]);
    }

    const bool full_tile = (k0 + G - 1) <= max_query_abs;

    if (do_k)
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int g      = RPW * warp + r;
        const bool valid = full_tile || (k0 + g <= max_query_abs);
        float x[8];
        if (valid) {
            const float sr = kr[r];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d   = 8 * lane + i;
                const std::uint8_t b = qk[d * (G / 2) + (g >> 1)];
                const float code = (g & 1) ? static_cast<float>((b >> 4) & 0x0F)
                                           : static_cast<float>(b & 0x0F);
                x[i] = (code * kc0[i] + kzp[i]) * sr;
            }
            kvarn_mma_warp_fwht(x, lane);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { x[i] = 0.0f; }
        }
        const int4 v = kvarn_mma_pack_bf16x8(x, norm);
        store_vec(&dst_k[g * D + gqa_prefill_swz(g, 8 * lane)], v);
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const int j      = RPW * warp + r;
        const bool valid = full_tile || (k0 + j <= max_query_abs);
        float x[8];
        if (valid) {
            const float sr = vr[r];
            const float zp = vzp[r];
            const std::uint16_t codes =
                *reinterpret_cast<const std::uint16_t*>(qv + j * (D / 4) + 2 * lane);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float code = static_cast<float>((codes >> (2 * i)) & 0x03);
                x[i] = (code * sr + zp) * vc[i];
            }
            kvarn_mma_warp_fwht(x, lane);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { x[i] = 0.0f; }
        }
        const int4 v = kvarn_mma_pack_bf16x8(x, norm);
        store_vec(&dst_v[j * D + gqa_prefill_swz(j, 8 * lane)], v);
    }
}

template <typename Geometry, typename Metadata>
__launch_bounds__(kGqaPrefillThreads, 1) __global__
    void gqa_attention_kvarn_direct_prefill_kernel(
        const __nv_bfloat16* __restrict__ q, const std::uint8_t* __restrict__ k_codes,
        const std::uint8_t* __restrict__ v_codes, const float* __restrict__ scales,
        int layer_, int n_layers_, int n_heads_scale_, int n_pages_scale_, Metadata metadata,
        const std::int32_t* __restrict__ positions, float scale,
        __nv_bfloat16* __restrict__ out, std::int32_t width) {
    constexpr int D     = kGqaPrefillHeadDim;
    constexpr int Br    = kGqaPrefillBr;
    constexpr int Bc    = kGqaPrefillBc;
    constexpr int Threads = kGqaPrefillThreads;
    constexpr int QKNt  = Bc / 8;
    constexpr int QKKs  = D / 16;
    constexpr int PVNt  = D / 8;
    constexpr int PVKs  = Bc / 16;
    constexpr float Log2E = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(Threads == 128);

    extern __shared__ __align__(16) __nv_bfloat16 gqa_smem[];
    __nv_bfloat16* q_s = gqa_smem;
    __nv_bfloat16* k_s = q_s + Br * D;
    __nv_bfloat16* v_s = k_s + Bc * D;

    const int q_block = static_cast<int>(blockIdx.x);
    const int q_head  = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int q0      = q_block * Br;
    const int kv_head = q_head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);

    if (q_head >= Geometry::QHeads || q0 >= width) { return; }
    if (q0 >= tokens) {
        gqa_prefill_zero_output_rows<Geometry>(out, q_head, q0, min(q0 + Br, width), tid, Threads);
        return;
    }
    const int base_pos              = positions[0];
    const std::int32_t* block_table = metadata.block_table();

    const int gid     = lane >> 2;
    const int lid     = lane & 3;
    const int a_mat   = lane >> 3;
    const int a_rin   = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int b_rin   = lane & 7;
    const int b_koff  = ((lane >> 3) & 1) << 3;
    const int warp_row0 = warp * 16;

    const auto q_sbase = STARLIGHT_LDM_ADDR(q_s);
    const auto k_sbase = STARLIGHT_LDM_ADDR(k_s);
    const auto v_sbase = STARLIGHT_LDM_ADDR(v_s);
    const auto q_lane_base = q_sbase + static_cast<unsigned>((warp_row0 + a_rowoff) * 512);
    const unsigned q_as = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r  = static_cast<unsigned>(a_rin << 4);
    const auto k_lane_base =
        k_sbase + static_cast<unsigned>(b_rin * 512) + (static_cast<unsigned>(lane >> 4) << 12);
    const unsigned k_as = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r  = static_cast<unsigned>(b_rin << 4);
    const auto v_lane_base = v_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 4096) +
                            static_cast<unsigned>(b_rin * 512);
    const unsigned v_as = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r  = static_cast<unsigned>(b_rin << 4);

    {
        constexpr int VecPerRow  = D / 8;
        constexpr int QRowStride = D * Geometry::QHeads;
        const __nv_bfloat16* q_block = q + gqa_prefill_q_index<Geometry>(q_head, 0, q0);
        if (q0 + Br <= tokens) {
#pragma unroll
            for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
                const int row = chunk >> 5;
                const int d   = (chunk & 31) << 3;
                __nv_bfloat16* p = &q_s[row * D + gqa_prefill_swz(row, d)];
                cp_async<16, Cache::cg>(p, &q_block[row * QRowStride + d]);
            }
        } else {
#pragma unroll
            for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
                const int row = chunk >> 5;
                const int d   = (chunk & 31) << 3;
                __nv_bfloat16* p = &q_s[row * D + gqa_prefill_swz(row, d)];
                if (q0 + row < tokens) {
                    cp_async<16, Cache::cg>(p, &q_block[row * QRowStride + d]);
                } else {
                    store_vec(p, make_int4(0, 0, 0, 0));
                }
            }
        }
    }

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    const int tile_rows     = min(Br, tokens - q0);
    const int max_query_abs = base_pos + q0 + tile_rows - 1;
    const int n_block_max   = (max_query_abs / Bc) + 1;

    const float scale_l2 = scale * Log2E;
    int physical_page    = block_table[0];

    starlight::ops::cp_commit();
    {
        const int phys0 = (physical_page >= 0) ? physical_page : 0;
        kvarn_direct_stage_deq<Geometry>(k_s, v_s, k_codes, v_codes, scales, kv_head, phys0,
                                         layer_, n_layers_, n_heads_scale_, n_pages_scale_,
                                         0, max_query_abs, tid);
    }
    __syncthreads();

    for (int kb = 0; kb < n_block_max; ++kb) {
        const int k0                 = kb * Bc;
        const int next_physical_page = (kb + 1 < n_block_max) ? block_table[kb + 1] : physical_page;

        starlight::ops::cp_wait<0>();
        __syncthreads();
        if (blockIdx.x == 0 && blockIdx.y == 0 && tid == 0 && kb == 0) {
            printf("[pre-QK] k_s[0..1]=%f %f v_s[0]=%f q_s[0..1]=%f %f\n",
                   __bfloat162float(k_s[0]), __bfloat162float(k_s[1]),
                   __bfloat162float(v_s[0]), __bfloat162float(q_s[0]), __bfloat162float(q_s[1]));
            printf("[pre-QK] swz k_s(swz(0,0))=%f k_s(swz(0,8))=%f\n",
                   __bfloat162float(k_s[gqa_prefill_swz(0,0)]),
                   __bfloat162float(k_s[gqa_prefill_swz(0,8)]));
        }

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
                            gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2 * 4096),
                                                 0u, k_as, k_r));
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
                    ldmatrix_x4(
                        bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                        gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2 * 4096), ck,
                                             k_as, k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur][0],
                         af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0], bf[cur][nt][1]);
            }
        }

        const int row0             = warp_row0 + gid;
        const int row1             = warp_row0 + gid + 8;
        const int qrow0            = q0 + row0;
        const int qrow1            = q0 + row1;
        const int qabs0            = (qrow0 < tokens) ? base_pos + qrow0 : -1;
        const int qabs1            = (qrow1 < tokens) ? base_pos + qrow1 : -1;
        const bool full_score_tile = (q0 + Br <= tokens) && ((k0 + Bc - 1) <= (base_pos + q0));

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if (full_score_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int key0 = k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                score[nt][0]   = (qrow0 < tokens && key0 <= qabs0) ? score[nt][0] : -CUDART_INF_F;
                score[nt][1]   = (qrow0 < tokens && key1 <= qabs0) ? score[nt][1] : -CUDART_INF_F;
                score[nt][2]   = (qrow1 < tokens && key0 <= qabs1) ? score[nt][2] : -CUDART_INF_F;
                score[nt][3]   = (qrow1 < tokens && key1 <= qabs1) ? score[nt][3] : -CUDART_INF_F;
                bm0            = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1            = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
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
        if (full_score_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled));
                const float p01 = exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled));
                const float p10 = exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled));
                const float p11 = exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled));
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
        } else {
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

        kvarn_direct_stage_deq<Geometry>(k_s, v_s, k_codes, v_codes, scales, kv_head,
                                         physical_page, layer_, n_layers_, n_heads_scale_,
                                         n_pages_scale_, k0, max_query_abs, tid,
                                         false, true);
        __syncthreads();

        constexpr int PVHalf  = PVNt / 2;
        constexpr int PVLoads = PVKs * PVHalf;
        unsigned vf[2][4];
        {
            ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                          gqa_prefill_swz_addr(v_lane_base, 0u, v_as, v_r));
        }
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
                              gqa_prefill_swz_addr(v_lane_base + static_cast<unsigned>(k2 * 8192),
                                                   ckv, v_as, v_r));
            }
            mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0], p_frag[k][1],
                     p_frag[k][2], p_frag[k][3], vf[cur][0], vf[cur][1]);
            mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3], p_frag[k][0],
                     p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][2], vf[cur][3]);
        }

        if (kb + 1 < n_block_max) {
            physical_page = next_physical_page;
            if (physical_page >= 0) {
                kvarn_direct_stage_deq<Geometry>(k_s, v_s, k_codes, v_codes, scales, kv_head,
                                                 physical_page, layer_, n_layers_,
                                                 n_heads_scale_, n_pages_scale_, (kb + 1) * Bc,
                                                 max_query_abs, tid,
                                                 true, false);
            }
            __syncthreads();
        }
    }

    l0 = warp_sum<4>(l0, FullMask);
    l1 = warp_sum<4>(l1, FullMask);

    const float inv_l0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0    = n * 8 + 2 * lid;
        const int qrow0 = q0 + warp_row0 + gid;
        const int qrow1 = q0 + warp_row0 + gid + 8;
        if (qrow0 < tokens) {
            *reinterpret_cast<unsigned*>(&out[gqa_prefill_q_index<Geometry>(q_head, d0, qrow0)]) =
                pack_bf16x2(acc[n][0] * inv_l0, acc[n][1] * inv_l0);
        }
        if (qrow1 < tokens) {
            *reinterpret_cast<unsigned*>(&out[gqa_prefill_q_index<Geometry>(q_head, d0, qrow1)]) =
                pack_bf16x2(acc[n][2] * inv_l1, acc[n][3] * inv_l1);
        }
    }
    gqa_prefill_zero_output_rows<Geometry>(out, q_head, tokens, min(q0 + Br, width), tid, Threads);
}

}

namespace starlight::ops {
inline __global__ void kvarn_ab_stage_kernel(
    const std::uint8_t* __restrict__ k_codes, const std::uint8_t* __restrict__ v_codes,
    const float* __restrict__ scales, int kv_head, int physical_page, int layer, int n_layers,
    int n_heads_scale, int n_pages_scale, int max_abs, __nv_bfloat16* __restrict__ out_k,
    __nv_bfloat16* __restrict__ out_v) {
    __shared__ __align__(16) __nv_bfloat16 ks[64 * 256];
    __shared__ __align__(16) __nv_bfloat16 vs[64 * 256];
    kvarn_direct_stage_deq<GqaGeometry<12, 2, 2>>(ks, vs, k_codes, v_codes, scales, kv_head,
                                                  physical_page, layer, n_layers, n_heads_scale,
                                                  n_pages_scale, 0, max_abs, threadIdx.x);
    __syncthreads();
    for (int i = threadIdx.x; i < 64 * 256; i += 128) {
        out_k[i] = ks[i];
        out_v[i] = vs[i];
    }
}
}
