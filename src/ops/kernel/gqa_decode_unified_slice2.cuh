#pragma once

#include <cuda_bf16.h>
#include <math_constants.h>
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/common/mma.cuh"

namespace starlight::ops {

template <int TKV, typename Geometry, typename CacheInput>
__device__ __forceinline__ void prologue_stage_kv_tile(
    __nv_bfloat16* k_s, __nv_bfloat16* v_s, const __nv_bfloat16* cache_k,
    const __nv_bfloat16* cache_v, const __nv_bfloat16* , const __nv_bfloat16* ,
    const std::int32_t* physical_page, int kv_head, int k0, int split_start, int split_end,
    int first_pos, int valid_tokens, int tid, int Threads, int D) {
    constexpr int Bc = 32;
    const int d = (tid % (D / 8)) * 8;
    const int key_l = tid / (D / 8);
    const int key = k0 + key_l;
    __nv_bfloat16* k_dst = &k_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
    __nv_bfloat16* v_dst = &v_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
    if (key >= split_start && key < split_end) {
        const std::int64_t off =
            gqa_cache_index<Geometry>(*physical_page, kv_head, d, key & kPagedKVPageMask);
        starlight::ops::cp_async<16>(k_dst, &cache_k[off]);
        starlight::ops::cp_async<16>(v_dst, &cache_v[off]);
    } else {
        store_vec(k_dst, make_int4(0, 0, 0, 0));
        store_vec(v_dst, make_int4(0, 0, 0, 0));
    }
}

template <typename Geometry, int TokenTile, int WarpsPerCta>
__device__ __forceinline__ void canonical_attention_body(
    const __nv_bfloat16* __restrict__ qkv_s, __nv_bfloat16* __restrict__ p_s,
    __nv_bfloat16* __restrict__ k_s, __nv_bfloat16* __restrict__ v_s,
    const std::int32_t* physical_pages_s, const std::int32_t* pos, const std::int32_t* block_table,
    int kv_head, int split, int batch, int split_count, int tokens, int full_width, int column_begin,
    float scale, __nv_bfloat16* partial_acc, float* partial_m, float* partial_l) {
    constexpr int Wc      = WarpsPerCta;
    constexpr int Bc      = 32;
    constexpr int D       = kGqaHeadDim;
    constexpr int QKNt    = Bc / 8;
    constexpr int QKKs    = D / 16;
    constexpr int PVNt    = D / 8;
    constexpr int PVKs    = Bc / 16;
    constexpr float Log2E = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr int Threads = Wc * 32;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gid = lane >> 2, lid = lane & 3;
    const int a_mat = lane >> 3, a_rin = lane & 7, a_rowoff = a_rin + ((a_mat & 1) << 3),
              a_coloff = (a_mat >> 1) << 3, b_rin = lane & 7, b_koff = ((lane >> 3) & 1) << 3;
    const int row_count = tokens * Geometry::GroupSize;
    const int warp_row0 = warp * 16;
    __nv_bfloat16* p_sw = &p_s[warp * 16 * Bc];
    const int first_pos = pos[0], last_pos = pos[tokens - 1];
    const int window = last_pos + 1;
    const int active_split_count = gqa_small_t_active_splits<Geometry, false>(window, split_count, TokenTile);
    const int logical_tiles = div_up(window, Bc);
    const bool tile_split   = logical_tiles >= active_split_count;
    const int units_per_split = tile_split ? div_up(logical_tiles, active_split_count) : div_up(window, active_split_count);
    const int split_start = split * units_per_split * (tile_split ? Bc : 1);
    const int split_limit = split_start + units_per_split * (tile_split ? Bc : 1);
    const int split_end = (split_limit < window) ? split_limit : window;
    const int first_tile = (split_start / Bc) * Bc;
    const int key_blocks  = div_up(split_end - first_tile, Bc);
    const int first_page  = first_tile >> kPagedKVPageShift;

    unsigned af_q[QKKs][4];
#pragma unroll
    for (int k = 0; k < QKKs; ++k) {
        const int arow = warp_row0 + a_rowoff, acol = k * 16 + a_coloff;
        ldmatrix_x4(af_q[k][0], af_q[k][1], af_q[k][2], af_q[k][3],
                    STARLIGHT_LDM_ADDR(&qkv_s[arow * D + gqa_small_t_tc_swz(arow, acol)]));
    }
    __syncthreads();
    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;
    int physical_page = physical_pages_s[0];

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int k0 = first_tile + kb * Bc;
        if (kb != 0 && (k0 & kPagedKVPageMask) == 0)
            physical_page = physical_pages_s[(k0 >> kPagedKVPageShift) - first_page];

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < QKKs; ++k) {
                unsigned bf[2]; const int brow = nt * 8 + b_rin, bcol = k * 16 + b_koff;
                ldmatrix_x2(bf[0], bf[1], STARLIGHT_LDM_ADDR(&k_s[brow * D + gqa_small_t_tc_swz(brow, bcol)]));
                mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af_q[k][0],
                         af_q[k][1], af_q[k][2], af_q[k][3], bf[0], bf[1]);
            }
        }
        const int row0 = warp_row0 + gid, row1 = row0 + 8;
        int q_head0, token0, q_head1, token1;
        gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, q_head0, token0);
        gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, q_head1, token1);
        const int qabs0 = (row0 < row_count) ? pos[token0] : -1;
        const int qabs1 = (row1 < row_count) ? pos[token1] : -1;
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int col0 = nt * 8 + 2 * lid, col1 = col0 + 1, key0 = k0 + col0, key1 = col1 + k0;
            score[nt][0] = (row0 < row_count && key0 >= split_start && key0 < split_end && key0 <= qabs0) ? score[nt][0] * scale : -CUDART_INF_F;
            score[nt][1] = (row0 < row_count && key1 >= split_start && key1 < split_end && key1 <= qabs0) ? score[nt][1] * scale : -CUDART_INF_F;
            score[nt][2] = (row1 < row_count && key0 >= split_start && key0 < split_end && key0 <= qabs1) ? score[nt][2] * scale : -CUDART_INF_F;
            score[nt][3] = (row1 < row_count && key1 >= split_start && key1 < split_end && key1 <= qabs1) ? score[nt][3] * scale : -CUDART_INF_F;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, FullMask); bm1 = warp_max<4>(bm1, FullMask);
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float alpha0 = (m0 == -CUDART_INF_F) ? 0.0f : exp2_approx((m0 - nm0) * Log2E);
        const float alpha1 = (m1 == -CUDART_INF_F) ? 0.0f : exp2_approx((m1 - nm1) * Log2E);
        float bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const int col0 = nt * 8 + 2 * lid, col1 = col0 + 1;
            const float p00 = (nm0 > -CUDART_INF_F && score[nt][0] > -CUDART_INF_F) ? exp2_approx((score[nt][0] - nm0) * Log2E) : 0.0f;
            const float p01 = (nm0 > -CUDART_INF_F && score[nt][1] > -CUDART_INF_F) ? exp2_approx((score[nt][1] - nm0) * Log2E) : 0.0f;
            const float p10 = (nm1 > -CUDART_INF_F && score[nt][2] > -CUDART_INF_F) ? exp2_approx((score[nt][2] - nm1) * Log2E) : 0.0f;
            const float p11 = (nm1 > -CUDART_INF_F && score[nt][3] > -CUDART_INF_F) ? exp2_approx((score[nt][3] - nm1) * Log2E) : 0.0f;
            bl0 += p00 + p01; bl1 += p10 + p11;
            p_sw[gid * Bc + gqa_small_t_tc_swz32(gid, col0)] = __float2bfloat16(p00);
            p_sw[gid * Bc + gqa_small_t_tc_swz32(gid, col1)] = __float2bfloat16(p01);
            p_sw[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col0)] = __float2bfloat16(p10);
            p_sw[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col1)] = __float2bfloat16(p11);
        }
        bl0 = warp_sum<4>(bl0, FullMask); bl1 = warp_sum<4>(bl1, FullMask);
        l0 = l0 * alpha0 + bl0; l1 = l1 * alpha1 + bl1; m0 = nm0; m1 = nm1;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) { acc[n][0] *= alpha0; acc[n][1] *= alpha0; acc[n][2] *= alpha1; acc[n][3] *= alpha1; }
        __syncwarp();
#pragma unroll
        for (int n = 0; n < PVNt; ++n)
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned pf[4]; const int pcol = k * 16 + a_coloff;
                ldmatrix_x4(pf[0], pf[1], pf[2], pf[3], STARLIGHT_LDM_ADDR(&p_sw[a_rowoff * Bc + gqa_small_t_tc_swz32(a_rowoff, pcol)]));
                unsigned vf[2]; const int vrow = k * 16 + b_koff + b_rin, vcol = n * 8;
                ldmatrix_x2_t(vf[0], vf[1], STARLIGHT_LDM_ADDR(&v_s[vrow * D + gqa_small_t_tc_swz(vrow, vcol)]));
                mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2], pf[3], vf[0], vf[1]);
            }
        __syncthreads();
    }
    if (lid == 0) {
        const int row0 = warp_row0 + gid, row1 = row0 + 8;
        if (row0 < row_count) { int qh, tk; gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, qh, tk);
            partial_m[gqa_partial_stat_index<Geometry>(qh, tk, split, tokens)] = m0;
            partial_l[gqa_partial_stat_index<Geometry>(qh, tk, split, tokens)] = l0; }
        if (row1 < row_count) { int qh, tk; gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, qh, tk);
            partial_m[gqa_partial_stat_index<Geometry>(qh, tk, split, tokens)] = m1;
            partial_l[gqa_partial_stat_index<Geometry>(qh, tk, split, tokens)] = l1; }
    }
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0 = n * 8 + 2 * lid, d1 = d0 + 1, row0 = warp_row0 + gid, row1 = row0 + 8;
        if (row0 < row_count) { qkv_s[row0 * D + d0] = __float2bfloat16(acc[n][0]); qkv_s[row0 * D + d1] = __float2bfloat16(acc[n][1]); }
        if (row1 < row_count) { qkv_s[row1 * D + d0] = __float2bfloat16(acc[n][2]); qkv_s[row1 * D + d1] = __float2bfloat16(acc[n][3]); }
    }
    __syncthreads();
    for (int chunk = tid; chunk < row_count * (D / 8); chunk += Threads) {
        const int row = chunk / (D / 8), dd = (chunk - row * (D / 8)) * 8;
        int qh, tk; gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, qh, tk);
        if (gqa_valid_q_head<Geometry>(kv_head, qh)) {
            const std::int64_t dst = gqa_partial_acc_index<Geometry>(qh, dd, tk, split, tokens);
            store_vec(&partial_acc[dst], load_vec<int4>(&qkv_s[row * D + dd]));
        }
    }
}

}
