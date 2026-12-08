#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include "ops/common/memory.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"

namespace starlight::ops {

template <int Br, int Bc, int Wc, int PageIds>
inline constexpr int kI8UnifiedSmemBytes =
    Br * kGqaHeadDim + Bc * kGqaHeadDim + Bc * kGqaHeadDim + Bc * kGqaHeadDim * 2 +
    Wc * 16 * Bc * 2 + 2 * Bc * kGqaKvQuantGroups * 2 + Br * kGqaKvQuantGroups * 4 +
    PageIds * 4;

template <typename Geometry, int TokenTile, int WarpsPerCta, bool MultiBatch, bool Masked,
          typename CacheInput>
__launch_bounds__(WarpsPerCta * 32, 2)
__global__ void gqa_decode_slice3_i8_kernel(
    const __nv_bfloat16* q, CacheInput input, const std::int32_t* pos, std::int8_t* cache_k,
    std::int8_t* cache_v, __half* cache_k_scale, __half* cache_v_scale,
    const std::int32_t* block_tables, const std::int32_t* valid_columns,
    const std::int32_t* table_rows, std::int32_t table_stride, std::int32_t tokens,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t logical_capacity, float scale,
    __nv_bfloat16* partial_acc, float* partial_m, float* partial_l) {
    static_assert(TokenTile >= 1 && TokenTile <= 6);
    static_assert(WarpsPerCta >= 1 && WarpsPerCta <= 8);
    static_assert(WarpsPerCta * 16 >= TokenTile * Geometry::GroupSize,
                  "warp count must give Br rows >= TokenTile*GroupSize");

    constexpr int Wc      = WarpsPerCta;
    constexpr int Br      = Wc * 16;
    constexpr int Bc      = 32;
    constexpr int D       = kGqaHeadDim;
    constexpr int Threads = Wc * 32;
    constexpr int QKNt    = Bc / 8;
    constexpr int PVNt    = D / 8;
    constexpr int PVKs    = Bc / 16;
    constexpr int PageIds = 64;
    constexpr int Groups  = kGqaKvQuantGroups;
    constexpr int GroupKc = kGqaKvQuantGroup / 32;
    constexpr int QKs8    = Groups * GroupKc;
    constexpr int DB16    = D / 2;
    static_assert(QKs8 * 32 == D, "s8 k-steps must cover the head dim");
    constexpr float Log2E = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    extern __shared__ __align__(16) std::int8_t smem[];
    std::int8_t* q_i8 = smem;
    std::int8_t* k_i8 = q_i8 + Br * D;
    std::int8_t* v_i8 = k_i8 + Bc * D;
    __nv_bfloat16* v_s = reinterpret_cast<__nv_bfloat16*>(v_i8 + Bc * D);
    __nv_bfloat16* p_s = reinterpret_cast<__nv_bfloat16*>(v_s + Bc * D);
    __half* k_scale_s = reinterpret_cast<__half*>(p_s + Wc * 16 * Bc);
    __half* v_scale_s = k_scale_s + Bc * Groups;
    float* q_scale_tmp = reinterpret_cast<float*>(v_scale_s + Bc * Groups);
    std::int32_t* physical_pages_s = reinterpret_cast<std::int32_t*>(q_scale_tmp + Br * Groups);

    __nv_bfloat16* q_b16 = reinterpret_cast<__nv_bfloat16*>(q_i8);
    __nv_bfloat16* k_b16 = reinterpret_cast<__nv_bfloat16*>(k_i8);

    const int kv_head     = static_cast<int>(blockIdx.x);
    const int split       = static_cast<int>(blockIdx.y);
    const int batch       = MultiBatch ? static_cast<int>(blockIdx.z) : 0;
    const int split_count = static_cast<int>(gridDim.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    int valid_tokens      = tokens;
    if constexpr (Masked) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }
    const int row_count = tokens * Geometry::GroupSize;
    std::int64_t column_base = column_begin;
    if constexpr (MultiBatch) column_base += static_cast<std::int64_t>(batch) * full_width;
    q += static_cast<std::int64_t>(kGqaHeadDim) * Geometry::QHeads * column_base;
    pos += column_base;
    if constexpr (CacheInput::writes_cache) {
        input.k += static_cast<std::int64_t>(kGqaHeadDim) * Geometry::KVHeads * column_base;
        input.v += static_cast<std::int64_t>(kGqaHeadDim) * Geometry::KVHeads * column_base;
    }
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    if constexpr (MultiBatch) {
        partial_acc += static_cast<std::int64_t>(batch) * kGqaHeadDim * Geometry::QHeads *
                       TokenTile * split_count;
        partial_m += static_cast<std::int64_t>(batch) * Geometry::QHeads * TokenTile * split_count;
        partial_l += static_cast<std::int64_t>(batch) * Geometry::QHeads * TokenTile * split_count;
    }

    auto write_neutral = [&]() {
        for (int row = tid; row < row_count; row += Threads) {
            int q_head = 0;
            int token  = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] =
                    -CUDART_INF_F;
                partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = 0.0f;
            }
        }
        for (int idx = tid; idx < row_count * D; idx += Threads) {
            const int row = idx / D;
            const int d   = idx - row * D;
            int q_head    = 0;
            int token     = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                partial_acc[gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens)] =
                    __float2bfloat16(0.0f);
            }
        }
    };

    if (kv_head < 0 || kv_head >= Geometry::KVHeads || tokens < 1 || tokens > TokenTile ||
        row_count > Br || split_count <= 0) {
        return;
    }
    if (valid_tokens == 0) {
        write_neutral();
        return;
    }

    const std::int32_t first_pos = pos[0];
    const std::int32_t last_pos  = pos[tokens - 1];
    if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) {
        write_neutral();
        return;
    }

    const int window = last_pos + 1;
    const int active_split_count =
        gqa_small_t_active_splits<Geometry, true>(window, split_count, tokens);
    if (split >= active_split_count) { return; }

    const int logical_tiles = div_up(window, Bc);
    const bool tile_split   = logical_tiles >= active_split_count;
    const int units_per_split =
        tile_split ? div_up(logical_tiles, active_split_count) : div_up(window, active_split_count);
    const int split_start = split * units_per_split * (tile_split ? Bc : 1);
    const int split_limit = split_start + units_per_split * (tile_split ? Bc : 1);
    const int split_end   = (split_limit < window) ? split_limit : window;
    if (split_start >= split_end) {
        write_neutral();
        return;
    }
    const int first_tile = (split_start / Bc) * Bc;
    const int key_blocks = div_up(split_end - first_tile, Bc);
    const int first_page = first_tile >> kPagedKVPageShift;
    const int page_count = ((split_end - 1) >> kPagedKVPageShift) - first_page + 1;
    for (int page = tid; page < page_count; page += Threads)
        physical_pages_s[page] = block_table[first_page + page];

    if constexpr (CacheInput::writes_cache) {
        for (int pair = warp; pair < valid_tokens * Groups; pair += Wc) {
            const int token    = pair / Groups;
            const int grp      = pair - token * Groups;
            const int position = pos[token];
            if (position < split_start || position >= split_end) { continue; }
            int physical_page       = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
            const int page_offset   = position & kPagedKVPageMask;
            const int d0            = grp * kGqaKvQuantGroup + lane;
            const int d1            = d0 + 32;
            const std::int64_t src0 = gqa_kv_new_index<Geometry>(kv_head, d0, token);
            const std::int64_t src1 = gqa_kv_new_index<Geometry>(kv_head, d1, token);
            const float kv0         = __bfloat162float(input.k[src0]);
            const float kv1         = __bfloat162float(input.k[src1]);
            const float vv0         = __bfloat162float(input.v[src0]);
            const float vv1         = __bfloat162float(input.v[src1]);
            float kamax             = fmaxf(fabsf(kv0), fabsf(kv1));
            float vamax             = fmaxf(fabsf(vv0), fabsf(vv1));
            kamax                   = warp_max(kamax, FullMask);
            vamax                   = warp_max(vamax, FullMask);
            const __half ksh        = __float2half_rn(kamax > 0.0f ? kamax / 127.0f : 0.0f);
            const __half vsh        = __float2half_rn(vamax > 0.0f ? vamax / 127.0f : 0.0f);
            const float ks          = __half2float(ksh);
            const float vs          = __half2float(vsh);
            const float k_inv       = ks > 0.0f ? 1.0f / ks : 0.0f;
            const float v_inv       = vs > 0.0f ? 1.0f / vs : 0.0f;
            physical_page           = __shfl_sync(FullMask, physical_page, 0);
            cache_k[gqa_kv_quant_code_index<Geometry>(physical_page, kv_head, d0, page_offset)] =
                gqa_kv_quant_code(kv0, k_inv);
            cache_k[gqa_kv_quant_code_index<Geometry>(physical_page, kv_head, d1, page_offset)] =
                gqa_kv_quant_code(kv1, k_inv);
            cache_v[gqa_kv_quant_code_index<Geometry>(physical_page, kv_head, d0, page_offset)] =
                gqa_kv_quant_code(vv0, v_inv);
            cache_v[gqa_kv_quant_code_index<Geometry>(physical_page, kv_head, d1, page_offset)] =
                gqa_kv_quant_code(vv1, v_inv);
            if (lane == 0) {
                const std::int64_t so =
                    gqa_kv_quant_scale_index<Geometry>(physical_page, kv_head, grp, page_offset);
                cache_k_scale[so] = ksh;
                cache_v_scale[so] = vsh;
            }
        }
        __syncthreads();
    }

    for (int i = tid; i < Br * D; i += Threads) { q_i8[i] = 0; }
    for (int i = tid; i < Br * Groups; i += Threads) { q_scale_tmp[i] = 0.0f; }
    for (int unit = warp; unit < row_count * Groups; unit += Wc) {
        const int row  = unit / Groups;
        const int grp  = unit - row * Groups;
        const int d0   = grp * kGqaKvQuantGroup + lane;
        const int d1   = d0 + 32;
        int q_head     = 0;
        int token      = 0;
        gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
        if (row >= row_count || !gqa_valid_q_head<Geometry>(kv_head, q_head)) { continue; }
        const float x0 = __bfloat162float(q[gqa_q_index<Geometry>(q_head, d0, token)]);
        const float x1 = __bfloat162float(q[gqa_q_index<Geometry>(q_head, d1, token)]);
        float amax     = fmaxf(fabsf(x0), fabsf(x1));
        amax           = warp_max(amax, FullMask);
        const float qs = amax > 0.0f ? amax / 127.0f : 0.0f;
        const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
#pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int d   = t == 0 ? d0 : d1;
            const float x = t == 0 ? x0 : x1;
            const int c   = d >> 1;
            const int lo  = d & 1;
            const int off = (row * DB16 + gqa_small_t_tc_swz(row, c)) * 2 + lo;
            q_i8[off]     = gqa_kv_quant_code(x, inv);
        }
        if (lane == 0) { q_scale_tmp[row * Groups + grp] = qs; }
    }
    __syncthreads();

    const int gid = lane >> 2, lid = lane & 3;
    const int a_mat = lane >> 3, a_rin = lane & 7, a_rowoff = a_rin + ((a_mat & 1) << 3), a_coloff = (a_mat >> 1) << 3;
    const int b_rin = lane & 7, b_koff = ((lane >> 3) & 1) << 3;
    const int warp_row0 = warp * 16;

    float q_scale_r0[Groups];
    float q_scale_r1[Groups];
#pragma unroll
    for (int g = 0; g < Groups; ++g) {
        const int producer_row0 = warp_row0 + gid;
        float qs0     = (lid == 0 && producer_row0 < row_count)
                            ? q_scale_tmp[producer_row0 * Groups + g]
                            : 0.0f;
        float qs1     = (lid == 0 && producer_row0 + 8 < row_count)
                            ? q_scale_tmp[(producer_row0 + 8) * Groups + g]
                            : 0.0f;
        q_scale_r0[g] = __shfl_sync(FullMask, qs0, gid * 4);
        q_scale_r1[g] = __shfl_sync(FullMask, qs1, gid * 4);
    }

    unsigned af8[QKs8][4];
#pragma unroll
    for (int k = 0; k < QKs8; ++k) {
        const int arow = warp_row0 + a_rowoff, acol = k * 16 + a_coloff;
        ldmatrix_x4(af8[k][0], af8[k][1], af8[k][2], af8[k][3],
                    STARLIGHT_LDM_ADDR(&q_b16[arow * DB16 + gqa_small_t_tc_swz(arow, acol)]));
    }

    auto issue_kv_tile = [&](int tile_k0, int physical_page) {
#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
            const int key_l = chunk / (D / 16), dc = chunk - key_l * (D / 16), d = dc * 16;
            const int key   = tile_k0 + key_l;
            std::int8_t* dst = &k_i8[key_l * D + gqa_small_t_tc_swz(key_l, dc * 8) * 2];
            if (key < split_start || key >= split_end) {
                store_vec(dst, make_int4(0, 0, 0, 0));
            } else {
                const std::int64_t off = gqa_kv_quant_code_index<Geometry>(
                    physical_page, kv_head, d, key & kPagedKVPageMask);
                cp_async<16>(dst, &cache_k[off]);
            }
        }
#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
            const int key_l = chunk / (D / 16), dc = chunk - key_l * (D / 16), d = dc * 16;
            const int key   = tile_k0 + key_l;
            if (key < split_start || key >= split_end) {
                store_vec(&v_i8[key_l * D + d], make_int4(0, 0, 0, 0));
            } else {
                const std::int64_t off = gqa_kv_quant_code_index<Geometry>(
                    physical_page, kv_head, d, key & kPagedKVPageMask);
                cp_async<16>(&v_i8[key_l * D + d], &cache_v[off]);
            }
        }
        for (int key_l = tid; key_l < Bc; key_l += Threads) {
            const int key = tile_k0 + key_l;
            if (key < split_start || key >= split_end) {
                store_vec(&k_scale_s[key_l * Groups], make_int2(0, 0));
                store_vec(&v_scale_s[key_l * Groups], make_int2(0, 0));
            } else {
                const std::int64_t soff = gqa_kv_quant_scale_index<Geometry>(
                    physical_page, kv_head, 0, key & kPagedKVPageMask);
                cp_async<8>(&k_scale_s[key_l * Groups], &cache_k_scale[soff]);
                cp_async<8>(&v_scale_s[key_l * Groups], &cache_v_scale[soff]);
            }
        }
        cp_commit();
    };

    int physical_page = physical_pages_s[0];
    issue_kv_tile(first_tile, physical_page);

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;
    __nv_bfloat16* p_sw = &p_s[warp * 16 * Bc];

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int k0 = first_tile + kb * Bc;
        cp_wait<0>();
        __syncthreads();

#pragma unroll 4
        for (int chunk = tid; chunk < Bc * (D / 8); chunk += Threads) {
            const int key_l = chunk / (D / 8), d = (chunk - key_l * (D / 8)) * 8;
            const int key   = k0 + key_l;
            __nv_bfloat16* dst = &v_s[key_l * D + gqa_small_t_tc_swz(key_l, d)];
            if (key < split_start || key >= split_end) {
                store_vec(dst, make_int4(0, 0, 0, 0));
            } else {
                const int grp = d >> 6;
                const float vs = __half2float(v_scale_s[key_l * Groups + grp]);
                store_vec(dst, gqa_kv_dequant_i8x8_from(&v_i8[key_l * D + d], vs));
            }
        }

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) for (int i = 0; i < 4; ++i) score[nt][i] = 0.0f;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
                for (int kk = 0; kk < GroupKc; ++kk) {
                    const int k   = g * GroupKc + kk;
                    unsigned bf[2];
                    const int brow = nt * 8 + b_rin, bcol = k * 16 + b_koff;
                    ldmatrix_x2(bf[0], bf[1],
                                STARLIGHT_LDM_ADDR(&k_b16[brow * DB16 + gqa_small_t_tc_swz(brow, bcol)]));
                    mma_s8(c0, c1, c2, c3, af8[k][0], af8[k][1], af8[k][2], af8[k][3], bf[0], bf[1]);
                }
                const int keya = nt * 8 + 2 * lid, keyb = keya + 1;
                float ka = 0.0f, kb2 = 0.0f;
                if (gid == 0) {
                    ka  = __half2float(k_scale_s[keya * Groups + g]);
                    kb2 = __half2float(k_scale_s[keyb * Groups + g]);
                }
                ka  = __shfl_sync(FullMask, ka, lid);
                kb2 = __shfl_sync(FullMask, kb2, lid);
                score[nt][0] += q_scale_r0[g] * ka * static_cast<float>(c0);
                score[nt][1] += q_scale_r0[g] * kb2 * static_cast<float>(c1);
                score[nt][2] += q_scale_r1[g] * ka * static_cast<float>(c2);
                score[nt][3] += q_scale_r1[g] * kb2 * static_cast<float>(c3);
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
        __syncthreads();

        const bool has_next = kb + 1 < key_blocks;
        if (has_next) {
            const int next_k0 = k0 + Bc;
            if ((next_k0 & kPagedKVPageMask) == 0) {
                physical_page = physical_pages_s[(next_k0 >> kPagedKVPageShift) - first_page];
            }
            issue_kv_tile(next_k0, physical_page);
        }

#pragma unroll
        for (int n = 0; n < PVNt; ++n)
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned pf[4];
                const int pcol = k * 16 + a_coloff;
                ldmatrix_x4(pf[0], pf[1], pf[2], pf[3],
                            STARLIGHT_LDM_ADDR(&p_sw[a_rowoff * Bc + gqa_small_t_tc_swz32(a_rowoff, pcol)]));
                unsigned vf[2];
                const int vrow = k * 16 + b_koff + b_rin, vcol = n * 8;
                ldmatrix_x2_t(vf[0], vf[1], STARLIGHT_LDM_ADDR(&v_s[vrow * D + gqa_small_t_tc_swz(vrow, vcol)]));
                mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2], pf[3], vf[0], vf[1]);
            }
    }
    if (lid == 0) {
        const int row0 = warp_row0 + gid, row1 = row0 + 8;
        if (row0 < row_count) { int q_head, token; gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, q_head, token);
            partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = m0;
            partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = l0; }
        if (row1 < row_count) { int q_head, token; gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, q_head, token);
            partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = m1;
            partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = l1; }
    }
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0 = n * 8 + 2 * lid, d1 = d0 + 1, row0 = warp_row0 + gid, row1 = row0 + 8;
        if (row0 < row_count) {
            int q_head, token; gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, q_head, token);
            const std::int64_t dst = gqa_partial_acc_index<Geometry>(q_head, d0, token, split, tokens);
            *reinterpret_cast<unsigned*>(&partial_acc[dst]) = pack_bf16x2(acc[n][0], acc[n][1]);
        }
        if (row1 < row_count) {
            int q_head, token; gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, q_head, token);
            const std::int64_t dst = gqa_partial_acc_index<Geometry>(q_head, d0, token, split, tokens);
            *reinterpret_cast<unsigned*>(&partial_acc[dst]) = pack_bf16x2(acc[n][2], acc[n][3]);
        }
    }
}

}
