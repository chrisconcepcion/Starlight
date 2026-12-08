#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math_constants.h>
#include "ops/common/memory.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"

namespace starlight::ops {

inline constexpr int kI4StagedPageIds = 64;


template <typename Geometry, int TokenTile>
inline constexpr int kI4RowTiles = (TokenTile * Geometry::GroupSize + 15) / 16;

template <int RowTiles>
inline constexpr int kI4WarpsPerTile = RowTiles == 1 ? 4 : (RowTiles <= 3 ? 2 : 1);

template <typename Geometry, int TokenTile>
inline constexpr int kI4Warps = kI4RowTiles<Geometry, TokenTile> * kI4WarpsPerTile<kI4RowTiles<Geometry, TokenTile>>;

inline constexpr int kI4FastDequant = 1;
inline constexpr int kI4MaskSkip    = 2;
inline constexpr int kI4AlphaSkip   = 4;
inline constexpr int kI4PStore      = 8;
inline constexpr int kI4PHoist      = 16;
template <typename Geometry, int TokenTile>
inline constexpr int kI4DefaultOpt =
    kI4RowTiles<Geometry, TokenTile> == 2 ? (kI4FastDequant | kI4MaskSkip | kI4AlphaSkip | kI4PStore) : kI4FastDequant;

template <int Wpm>
inline constexpr int kI4XaFloats = Wpm == 4 ? 4 * 64 : (Wpm == 2 ? 64 : 0);

template <typename Geometry, int TokenTile, int WarpsPerCta>
inline constexpr int kI4SmemBytes =
    2 * 32 * kGqaHeadDim * 2 + kI4RowTiles<Geometry, TokenTile> * 16 * 32 * 2 + kI4RowTiles<Geometry, TokenTile> * (WarpsPerCta / kI4RowTiles<Geometry, TokenTile>) * 16 * 4 +
    kI4RowTiles<Geometry, TokenTile> * kI4XaFloats<WarpsPerCta / kI4RowTiles<Geometry, TokenTile>> * 4 + 2 * 32 * (kGqaHeadDim / 2) + 2 * 32 * kGqaKvQuantGroups * 2 +
    kI4StagedPageIds * 4;

template <int Count, int Id>
__device__ __forceinline__ void gqa_i4_bar_imm() {
    asm volatile("bar.sync %0, %1;" ::"n"(Id), "n"(Count) : "memory");
}
template <int Count, int Which, int Mt, int K = 0>
__device__ __forceinline__ void gqa_i4_group_sync(int mi) {
    if constexpr (K + 1 >= Mt) {
        gqa_i4_bar_imm<Count, 1 + 2 * K + Which>();
    } else {
        if (mi == K) {
            gqa_i4_bar_imm<Count, 1 + 2 * K + Which>();
        } else {
            gqa_i4_group_sync<Count, Which, Mt, K + 1>(mi);
        }
    }
}

__device__ __forceinline__ std::uint32_t gqa_i4_pack_bf16x2_nv(float lo, float hi) {
    std::uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
    return out;
}

__device__ __forceinline__ int4 gqa_i4_dequant8_flipped(std::uint32_t r_flipped, float s) {
    constexpr std::uint32_t kMagic = 0x4B000000u;
    constexpr float kSub           = 8388616.0f;
    std::uint32_t packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t b = r_flipped >> (8 * i);
        const float x0 = (__uint_as_float((b & 0xFu) | kMagic) - kSub) * s;
        const float x1 = (__uint_as_float(((b >> 4) & 0xFu) | kMagic) - kSub) * s;
        packed[i]      = gqa_i4_pack_bf16x2_nv(x0, x1);
    }
    return make_int4(static_cast<int>(packed[0]), static_cast<int>(packed[1]), static_cast<int>(packed[2]), static_cast<int>(packed[3]));
}

__device__ __forceinline__ bool gqa_i4_e4m3_probe_on() {
#if !defined(__HIP__)
    return g_attn_kv_e4m3_emu != 0;
#else
    return false;
#endif
}

template <typename Geometry, int TokenTile, int WarpsPerCta, bool MultiBatch, bool Masked, typename CacheInput,
          int Opt = kI4DefaultOpt<Geometry, TokenTile>>
__launch_bounds__(WarpsPerCta * 32, 2)
__global__ void gqa_decode_slice5_i4_kernel(
    const __nv_bfloat16* q, CacheInput input, const std::int32_t* pos, std::uint8_t* cache_k,
    std::uint8_t* cache_v, __half* cache_k_scale, __half* cache_v_scale,
    const std::int32_t* block_tables, const std::int32_t* valid_columns,
    const std::int32_t* table_rows, std::int32_t table_stride, std::int32_t tokens,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t logical_capacity, float scale,
    __nv_bfloat16* partial_acc, float* partial_m, float* partial_l,
    __nv_bfloat16* dump_v_dequant = nullptr,
    float* dump_scores = nullptr,
    float* dump_probs = nullptr) {
    static_assert(TokenTile >= 1 && TokenTile <= 8);
    constexpr int Mt      = kI4RowTiles<Geometry, TokenTile>;
    constexpr int Wc      = WarpsPerCta;
    static_assert(Wc % Mt == 0, "the CTA warps must be a whole number of warps per row tile (use kI4Warps<Geometry, TokenTile>)");
    constexpr int Wpm     = Wc / Mt;
    constexpr int Br      = Mt * 16;
    constexpr int Bc      = 32;
    constexpr int D       = kGqaHeadDim;
    constexpr int Threads = Wc * 32;
    constexpr int QKNt    = Bc / 8;
    constexpr int QKKs    = D / 16;
    constexpr int PVNt    = D / 8;
    constexpr int PVKs    = Bc / 16;
    constexpr int QKNtW   = QKNt / Wpm;
    constexpr int PVNtW   = PVNt / Wpm;
    constexpr int Groups  = kGqaKvQuantGroups;
    constexpr int CodeRow = D / 2;
    static_assert(Wpm == 1 || Wpm == 2 || Wpm == 4);
    static_assert(QKNt % Wpm == 0 && PVNt % Wpm == 0);
    static_assert(Br >= TokenTile * Geometry::GroupSize, "row tiles must cover T*GroupSize rows");
    static_assert(Br <= 2 * Bc, "the Q tile must fit in qkv_s");
    static_assert(Wc <= 8);
    constexpr float Log2E = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr int QkvRows = 2 * Bc;

    extern __shared__ __align__(16) std::int8_t smem[];
    __nv_bfloat16* qkv_s = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* p_s   = reinterpret_cast<__nv_bfloat16*>(qkv_s + QkvRows * D);
    float* xmax_s        = reinterpret_cast<float*>(p_s + Mt * 16 * Bc);
    float* xa_s          = xmax_s + Mt * Wpm * 16;
    static_assert(((QkvRows * D * 2 + Mt * 16 * Bc * 2 + Mt * Wpm * 16 * 4 + Mt * kI4XaFloats<Wpm> * 4) & 15) == 0, "code banks must sit at a 16-byte aligned offset");
    std::uint8_t* k_code = reinterpret_cast<std::uint8_t*>(xa_s + Mt * kI4XaFloats<Wpm>);
    std::uint8_t* v_code         = k_code + Bc * CodeRow;
    __half* k_scale_s            = reinterpret_cast<__half*>(v_code + Bc * CodeRow);
    __half* v_scale_s            = k_scale_s + Bc * Groups;
    std::int32_t* physical_pages_s = reinterpret_cast<std::int32_t*>(v_scale_s + Bc * Groups);

    __nv_bfloat16* k_s = qkv_s;
    __nv_bfloat16* v_s = qkv_s + Bc * D;

    const int kv_head     = static_cast<int>(blockIdx.x);
    const int split       = static_cast<int>(blockIdx.y);
    const int batch       = MultiBatch ? static_cast<int>(blockIdx.z) : 0;
    const int split_count = static_cast<int>(gridDim.y);
    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int mi          = warp / Wpm;
    const int wi          = warp - mi * Wpm;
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
    const std::int32_t* block_table = block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    if constexpr (MultiBatch) {
        partial_acc += static_cast<std::int64_t>(batch) * kGqaHeadDim * Geometry::QHeads * TokenTile * split_count;
        partial_m += static_cast<std::int64_t>(batch) * Geometry::QHeads * TokenTile * split_count;
        partial_l += static_cast<std::int64_t>(batch) * Geometry::QHeads * TokenTile * split_count;
    }

    auto write_neutral = [&]() {
        for (int row = tid; row < row_count; row += Threads) {
            int q_head = 0, token = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = -CUDART_INF_F;
                partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = 0.0f;
            }
        }
        for (int idx = tid; idx < row_count * D; idx += Threads) {
            const int row = idx / D, d = idx - row * D;
            int q_head = 0, token = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                partial_acc[gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens)] = __float2bfloat16(0.0f);
            }
        }
    };

    if (kv_head < 0 || kv_head >= Geometry::KVHeads || tokens < 1 || tokens > TokenTile || row_count > Br || split_count <= 0) { return; }
    if (valid_tokens == 0) { write_neutral(); return; }
    const std::int32_t first_pos = pos[0];
    const std::int32_t last_pos  = pos[tokens - 1];
    if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) { write_neutral(); return; }

    const int window = last_pos + 1;
    const int active_split_count = gqa_small_t_active_splits<Geometry, false, kGqaI4SplitPolicy<Geometry>>(window, split_count, tokens);
    if (split >= active_split_count) { return; }

    const int logical_tiles = div_up(window, Bc);
    const bool tile_split   = logical_tiles >= active_split_count;
    const int units_per_split = tile_split ? div_up(logical_tiles, active_split_count) : div_up(window, active_split_count);
    const int split_start = split * units_per_split * (tile_split ? Bc : 1);
    const int split_limit = split_start + units_per_split * (tile_split ? Bc : 1);
    const int split_end   = (split_limit < window) ? split_limit : window;
    if (split_start >= split_end) { write_neutral(); return; }
    const int first_tile = (split_start / Bc) * Bc;
    const int key_blocks = div_up(split_end - first_tile, Bc);
    const int first_page = first_tile >> kPagedKVPageShift;
    const int page_count = ((split_end - 1) >> kPagedKVPageShift) - first_page + 1;
    const int staged_pages = page_count < kI4StagedPageIds ? page_count : kI4StagedPageIds;
    for (int page = tid; page < staged_pages; page += Threads) physical_pages_s[page] = block_table[first_page + page];

    if constexpr (CacheInput::writes_cache) {
        for (int pair = warp; pair < valid_tokens * Groups; pair += Wc) {
            const int token  = pair / Groups;
            const int grp    = pair - token * Groups;
            const int position = pos[token];
            if (position < split_start || position >= split_end) { continue; }
            int physical_page = lane == 0 ? paged_kv_physical_page(block_table, position) : 0;
            const int page_offset = position & kPagedKVPageMask;
            const int d0 = grp * kGqaKvQuantGroup + 2 * lane, d1 = d0 + 1;
            const std::int64_t src0 = gqa_kv_new_index<Geometry>(kv_head, d0, token);
            const std::int64_t src1 = gqa_kv_new_index<Geometry>(kv_head, d1, token);
            const float kv0 = __bfloat162float(input.k[src0]);
            const float kv1 = __bfloat162float(input.k[src1]);
            const float vv0 = __bfloat162float(input.v[src0]);
            const float vv1 = __bfloat162float(input.v[src1]);
            const float kamax = warp_max(fmaxf(fabsf(kv0), fabsf(kv1)), FullMask);
            const float vamax = warp_max(fmaxf(fabsf(vv0), fabsf(vv1)), FullMask);
            const __half ksh = __float2half_rn(kamax > 0.0f ? kamax / 7.0f : 0.0f);
            const __half vsh = __float2half_rn(vamax > 0.0f ? vamax / 7.0f : 0.0f);
            const float ks = __half2float(ksh), vs = __half2float(vsh);
            const float k_inv = ks > 0.0f ? 1.0f / ks : 0.0f;
            const float v_inv = vs > 0.0f ? 1.0f / vs : 0.0f;
            physical_page = __shfl_sync(FullMask, physical_page, 0);
            const std::int64_t coff = gqa_kv_quant_i4_code_index<Geometry>(physical_page, kv_head, d0, page_offset);
            cache_k[coff] = gqa_kv_pack_i4_pair(gqa_kv_quant_code_i4(kv0, k_inv), gqa_kv_quant_code_i4(kv1, k_inv));
            cache_v[coff] = gqa_kv_pack_i4_pair(gqa_kv_quant_code_i4(vv0, v_inv), gqa_kv_quant_code_i4(vv1, v_inv));
            if (lane == 0) {
                const std::int64_t so = gqa_kv_quant_scale_index<Geometry>(physical_page, kv_head, grp, page_offset);
                cache_k_scale[so] = ksh;
                cache_v_scale[so] = vsh;
            }
        }
        __syncthreads();
    }

    auto issue_kv_tile = [&](int tile_k0, int physical_page) {
#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (CodeRow / 16); chunk += Threads) {
            const int key_l = chunk / (CodeRow / 16), cb = chunk - key_l * (CodeRow / 16);
            const int key   = tile_k0 + key_l;
            const int byte0 = cb * 16;
            std::uint8_t* kdst = &k_code[key_l * CodeRow + byte0];
            std::uint8_t* vdst = &v_code[key_l * CodeRow + byte0];
            if (key < split_start || key >= split_end) {
                store_vec(kdst, make_int4(0, 0, 0, 0));
                store_vec(vdst, make_int4(0, 0, 0, 0));
            } else {
                const std::int64_t off = gqa_kv_quant_i4_code_index<Geometry>(physical_page, kv_head, byte0 * 2, key & kPagedKVPageMask);
                cp_async<16>(kdst, &cache_k[off]);
                cp_async<16>(vdst, &cache_v[off]);
            }
        }
        for (int key_l = tid; key_l < Bc; key_l += Threads) {
            const int key = tile_k0 + key_l;
            if (key < split_start || key >= split_end) {
                store_vec(&k_scale_s[key_l * Groups], make_int2(0, 0));
                store_vec(&v_scale_s[key_l * Groups], make_int2(0, 0));
            } else {
                const std::int64_t soff = gqa_kv_quant_scale_index<Geometry>(physical_page, kv_head, 0, key & kPagedKVPageMask);
                cp_async<8>(&k_scale_s[key_l * Groups], &cache_k_scale[soff]);
                cp_async<8>(&v_scale_s[key_l * Groups], &cache_v_scale[soff]);
            }
        }
        cp_commit();
    };

    auto dequant_kv_tile = [&](int tile_k0) {
#pragma unroll 4
        for (int chunk = tid; chunk < 2 * Bc * (D / 8); chunk += Threads) {
            const int side   = chunk / (Bc * (D / 8));
            const int unit   = chunk - side * Bc * (D / 8);
            const int key_l  = unit / (D / 8);
            const int d      = (unit - key_l * (D / 8)) * 8;
            const int key    = tile_k0 + key_l;
            const int grp    = d >> 6;
            __nv_bfloat16* dst = (side == 0 ? k_s : v_s) + key_l * D + gqa_small_t_tc_swz(key_l, d);
            if (key < split_start || key >= split_end) {
                store_vec(dst, make_int4(0, 0, 0, 0));
            } else {
                const std::uint8_t* bank = (side == 0 ? k_code : v_code) + key_l * CodeRow;
                const float s = __half2float((side == 0 ? k_scale_s : v_scale_s)[key_l * Groups + grp]);
                const int4 deq = gqa_kv_dequant_i4x8_from(bank + (d >> 1), s);
#if !defined(__HIP__)
                const int4 staged = g_attn_kv_e4m3_emu ? gqa_e4m3_roundtrip_i4x8(deq) : deq;
#else
                const int4 staged = deq;
#endif
                store_vec(dst, staged);
                if (dump_v_dequant != nullptr && side == 1 && kv_head == 0 && split == 0) store_vec(&dump_v_dequant[key * D + d], deq);
            }
        }
    };

    auto dequant_kv_tile_fast = [&]() {
        static_assert(D == 256 && Bc == 32, "the fast dequant mapping is written for the 32-key 256-dim tile");
        const int grp = lane >> 3;
        constexpr int Iters = (2 * Bc + Wc - 1) / Wc;
#pragma unroll
        for (int j = 0; j < Iters; ++j) {
            const int R = warp + Wc * j;
            if (Wc * (j + 1) <= 2 * Bc || R < 2 * Bc) {
                const int side = (32 % Wc == 0) ? ((Wc * j) >> 5) : (R >> 5);
                const int key_l = R - side * 32;
                const std::uint8_t* bank = (side == 0 ? k_code : v_code) + key_l * CodeRow + lane * 4;
                const __half* sc = (side == 0 ? k_scale_s : v_scale_s) + key_l * Groups + grp;
                __nv_bfloat16* dst = (side == 0 ? k_s : v_s) + key_l * D + gqa_small_t_tc_swz(key_l, lane * 8);
                const std::uint32_t raw = load_vec<std::uint32_t>(bank) ^ 0x88888888u;
                const float s = __half2float(*sc);
                store_vec(dst, gqa_i4_dequant8_flipped(raw, s));
            }
        }
    };

    issue_kv_tile(first_tile, block_table[first_page]);

    gqa_stage_q_tile<Geometry, Br, Threads>(qkv_s, q, kv_head, tokens, row_count, tid);
    __syncthreads();

    const int gid = lane >> 2, lid = lane & 3;
    const int a_mat = lane >> 3, a_rin = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3), a_coloff = (a_mat >> 1) << 3;
    const int b_rin = lane & 7, b_koff = ((lane >> 3) & 1) << 3;
    const int warp_row0 = mi * 16;
    __nv_bfloat16* p_sw = &p_s[mi * 16 * Bc];
    const int nt0 = wi * QKNtW;
    const int n0  = wi * PVNtW;

    unsigned af_q[QKKs][4];
#pragma unroll
    for (int k = 0; k < QKKs; ++k) {
        const int arow = warp_row0 + a_rowoff, acol = k * 16 + a_coloff;
        ldmatrix_x4(af_q[k][0], af_q[k][1], af_q[k][2], af_q[k][3], STARLIGHT_LDM_ADDR(&qkv_s[arow * D + gqa_small_t_tc_swz(arow, acol)]));
    }
    __syncthreads();

    int physical_page = physical_pages_s[0];
    int min_qabs = 0x7fffffff;
    if constexpr (Opt & kI4MaskSkip) {
        for (int t = 0; t < tokens; ++t) { const int pt = pos[t]; min_qabs = pt < min_qabs ? pt : min_qabs; }
    }

    float acc[PVNtW][4];
#pragma unroll
    for (int n = 0; n < PVNtW; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    const int row0 = warp_row0 + gid, row1 = row0 + 8;
    int q_head0, token0, q_head1, token1;
    gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, q_head0, token0);
    gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, q_head1, token1);
    const int qabs0 = (row0 < row_count) ? pos[token0] : -1;
    const int qabs1 = (row1 < row_count) ? pos[token1] : -1;

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int k0 = first_tile + kb * Bc;
        cp_wait<0>();
        __syncthreads();

        {
            const bool interior = (Opt & kI4FastDequant) && (k0 >= split_start) && (k0 + Bc <= split_end) && (dump_v_dequant == nullptr) && !gqa_i4_e4m3_probe_on();
            if (interior) { dequant_kv_tile_fast(); } else { dequant_kv_tile(k0); }
        }
        __syncthreads();

        const bool has_next = kb + 1 < key_blocks;
        if (has_next) {
            const int next_k0 = k0 + Bc;
            if ((next_k0 & kPagedKVPageMask) == 0) {
                const int rel_page = (next_k0 >> kPagedKVPageShift) - first_page;
                physical_page = rel_page < kI4StagedPageIds ? physical_pages_s[rel_page] : block_table[first_page + rel_page];
            }
            issue_kv_tile(next_k0, physical_page);
        }

        float score[QKNtW][4];
#pragma unroll
        for (int j = 0; j < QKNtW; ++j) {
            const int nt = nt0 + j;
            score[j][0] = score[j][1] = score[j][2] = score[j][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < QKKs; ++k) {
                unsigned bf[2];
                const int brow = nt * 8 + b_rin, bcol = k * 16 + b_koff;
                ldmatrix_x2(bf[0], bf[1], STARLIGHT_LDM_ADDR(&k_s[brow * D + gqa_small_t_tc_swz(brow, bcol)]));
                mma_bf16(score[j][0], score[j][1], score[j][2], score[j][3], af_q[k][0], af_q[k][1], af_q[k][2], af_q[k][3], bf[0], bf[1]);
            }
        }
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        const bool tile_unmasked = (Opt & kI4MaskSkip) && (k0 >= split_start) && (k0 + Bc <= split_end) && (k0 + Bc - 1 <= min_qabs) && (dump_scores == nullptr);
        if (tile_unmasked) {
#pragma unroll
            for (int j = 0; j < QKNtW; ++j) {
                score[j][0] *= scale; score[j][1] *= scale; score[j][2] *= scale; score[j][3] *= scale;
                bm0 = fmaxf(bm0, fmaxf(score[j][0], score[j][1]));
                bm1 = fmaxf(bm1, fmaxf(score[j][2], score[j][3]));
            }
        } else {
#pragma unroll
            for (int j = 0; j < QKNtW; ++j) {
                const int nt = nt0 + j;
                const int col0 = nt * 8 + 2 * lid, col1 = col0 + 1, key0 = k0 + col0, key1 = col1 + k0;
                score[j][0] = (row0 < row_count && key0 >= split_start && key0 < split_end && key0 <= qabs0) ? score[j][0] * scale : -CUDART_INF_F;
                score[j][1] = (row0 < row_count && key1 >= split_start && key1 < split_end && key1 <= qabs0) ? score[j][1] * scale : -CUDART_INF_F;
                score[j][2] = (row1 < row_count && key0 >= split_start && key0 < split_end && key0 <= qabs1) ? score[j][2] * scale : -CUDART_INF_F;
                score[j][3] = (row1 < row_count && key1 >= split_start && key1 < split_end && key1 <= qabs1) ? score[j][3] * scale : -CUDART_INF_F;
                if (dump_scores != nullptr && row0 == 0 && kv_head == 0) {
                    if (key0 >= split_start && key0 < split_end && key0 <= qabs0) dump_scores[key0] = score[j][0];
                    if (key1 >= split_start && key1 < split_end && key1 <= qabs0) dump_scores[key1] = score[j][1];
                }
                bm0 = fmaxf(bm0, fmaxf(score[j][0], score[j][1]));
                bm1 = fmaxf(bm1, fmaxf(score[j][2], score[j][3]));
            }
        }
        bm0 = warp_max<4>(bm0, FullMask); bm1 = warp_max<4>(bm1, FullMask);
        if constexpr (Wpm > 1) {
            float* xm = xmax_s + (mi * Wpm) * 16;
            if (lid == 0) { xm[wi * 16 + gid] = bm0; xm[wi * 16 + 8 + gid] = bm1; }
            gqa_i4_group_sync<Wpm * 32, 0, Mt>(mi);
#pragma unroll
            for (int w2 = 0; w2 < Wpm; ++w2) {
                if (w2 != wi) { bm0 = fmaxf(bm0, xm[w2 * 16 + gid]); bm1 = fmaxf(bm1, xm[w2 * 16 + 8 + gid]); }
            }
        }
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float alpha0 = (m0 == -CUDART_INF_F) ? 0.0f : exp2_approx((m0 - nm0) * Log2E);
        const float alpha1 = (m1 == -CUDART_INF_F) ? 0.0f : exp2_approx((m1 - nm1) * Log2E);
        float bl0 = 0.0f, bl1 = 0.0f;
        float ap0[QKNtW], ap1[QKNtW];
#pragma unroll
        for (int j = 0; j < QKNtW; ++j) {
            const int nt = nt0 + j;
            const int col0 = nt * 8 + 2 * lid, col1 = col0 + 1;
            const float p00 = (tile_unmasked || (nm0 > -CUDART_INF_F && score[j][0] > -CUDART_INF_F)) ? exp2_approx((score[j][0] - nm0) * Log2E) : 0.0f;
            const float p01 = (tile_unmasked || (nm0 > -CUDART_INF_F && score[j][1] > -CUDART_INF_F)) ? exp2_approx((score[j][1] - nm0) * Log2E) : 0.0f;
            const float p10 = (tile_unmasked || (nm1 > -CUDART_INF_F && score[j][2] > -CUDART_INF_F)) ? exp2_approx((score[j][2] - nm1) * Log2E) : 0.0f;
            const float p11 = (tile_unmasked || (nm1 > -CUDART_INF_F && score[j][3] > -CUDART_INF_F)) ? exp2_approx((score[j][3] - nm1) * Log2E) : 0.0f;
            ap0[j] = p00 + p01; ap1[j] = p10 + p11;
            if constexpr (Opt & kI4PStore) {
                store_vec(&p_sw[gid * Bc + gqa_small_t_tc_swz32(gid, col0)], gqa_i4_pack_bf16x2_nv(p00, p01));
                store_vec(&p_sw[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col0)], gqa_i4_pack_bf16x2_nv(p10, p11));
            } else {
                p_sw[gid * Bc + gqa_small_t_tc_swz32(gid, col0)] = __float2bfloat16(p00);
                p_sw[gid * Bc + gqa_small_t_tc_swz32(gid, col1)] = __float2bfloat16(p01);
                p_sw[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col0)] = __float2bfloat16(p10);
                p_sw[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col1)] = __float2bfloat16(p11);
            }
        }
        if constexpr (Wpm == 4) {
            float* xa = xa_s + (mi * QKNt) * 64;
#pragma unroll
            for (int j = 0; j < QKNtW; ++j) { xa[(nt0 + j) * 64 + lane] = ap0[j]; xa[(nt0 + j) * 64 + 32 + lane] = ap1[j]; }
            gqa_i4_group_sync<Wpm * 32, 1, Mt>(mi);
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) { bl0 += xa[nt * 64 + lane]; bl1 += xa[nt * 64 + 32 + lane]; }
        } else if constexpr (Wpm == 2) {
            float* xc = xa_s + mi * 64;
            if (wi == 0) {
#pragma unroll
                for (int j = 0; j < QKNtW; ++j) { bl0 += ap0[j]; bl1 += ap1[j]; }
                xc[lane] = bl0; xc[32 + lane] = bl1;
            }
            gqa_i4_group_sync<Wpm * 32, 1, Mt>(mi);
            if (wi == 1) {
                bl0 = xc[lane]; bl1 = xc[32 + lane];
#pragma unroll
                for (int j = 0; j < QKNtW; ++j) { bl0 += ap0[j]; bl1 += ap1[j]; }
            }
        } else {
#pragma unroll
            for (int j = 0; j < QKNtW; ++j) { bl0 += ap0[j]; bl1 += ap1[j]; }
            __syncwarp();
        }
        bl0 = warp_sum<4>(bl0, FullMask); bl1 = warp_sum<4>(bl1, FullMask);
        l0 = l0 * alpha0 + bl0; l1 = l1 * alpha1 + bl1; m0 = nm0; m1 = nm1;
        if (!((Opt & kI4AlphaSkip) && __all_sync(FullMask, alpha0 == 1.0f && alpha1 == 1.0f))) {
#pragma unroll
            for (int n = 0; n < PVNtW; ++n) { acc[n][0] *= alpha0; acc[n][1] *= alpha0; acc[n][2] *= alpha1; acc[n][3] *= alpha1; }
        }
        unsigned pfh[PVKs][4];
        if constexpr (Opt & kI4PHoist) {
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                const int pcol = k * 16 + a_coloff;
                ldmatrix_x4(pfh[k][0], pfh[k][1], pfh[k][2], pfh[k][3], STARLIGHT_LDM_ADDR(&p_sw[a_rowoff * Bc + gqa_small_t_tc_swz32(a_rowoff, pcol)]));
            }
        }
#pragma unroll
        for (int n = 0; n < PVNtW; ++n)
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned pf[4];
                if constexpr (Opt & kI4PHoist) {
                    pf[0] = pfh[k][0]; pf[1] = pfh[k][1]; pf[2] = pfh[k][2]; pf[3] = pfh[k][3];
                } else {
                    const int pcol = k * 16 + a_coloff;
                    ldmatrix_x4(pf[0], pf[1], pf[2], pf[3], STARLIGHT_LDM_ADDR(&p_sw[a_rowoff * Bc + gqa_small_t_tc_swz32(a_rowoff, pcol)]));
                }
                unsigned vf[2];
                const int vrow = k * 16 + b_koff + b_rin, vcol = (n0 + n) * 8;
                ldmatrix_x2_t(vf[0], vf[1], STARLIGHT_LDM_ADDR(&v_s[vrow * D + gqa_small_t_tc_swz(vrow, vcol)]));
                mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2], pf[3], vf[0], vf[1]);
            }
        __syncthreads();
    }

    if (lid == 0 && wi == Wpm - 1) {
        if (row0 < row_count) {
            int q_head, token;
            gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, q_head, token);
            partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = m0;
            partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = l0;
        }
        if (row1 < row_count) {
            int q_head, token;
            gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, q_head, token);
            partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = m1;
            partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = l1;
        }
    }
    if (dump_probs != nullptr && dump_scores != nullptr && warp == Wpm - 1 && kv_head == 0 && split == 0) {
        float m_val = __shfl_sync(FullMask, m0, 0);
        float l_val = __shfl_sync(FullMask, l0, 0);
        const float norm_inv = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        const int qabs = (tokens > 0) ? pos[0] : -1;
        for (int k = lane; k <= qabs; k += 32) {
            float s = dump_scores[k];
            dump_probs[k] = (s > -1e30f && l_val > 0.0f) ? (exp2_approx((s - m_val) * Log2E) * norm_inv) : 0.0f;
        }
    }
#pragma unroll
    for (int n = 0; n < PVNtW; ++n) {
        const int d0 = (n0 + n) * 8 + 2 * lid, d1 = d0 + 1;
        if (row0 < row_count) {
            qkv_s[row0 * D + d0] = __float2bfloat16(acc[n][0]);
            qkv_s[row0 * D + d1] = __float2bfloat16(acc[n][1]);
        }
        if (row1 < row_count) {
            qkv_s[row1 * D + d0] = __float2bfloat16(acc[n][2]);
            qkv_s[row1 * D + d1] = __float2bfloat16(acc[n][3]);
        }
    }
    __syncthreads();
    for (int chunk = tid; chunk < row_count * (D / 8); chunk += Threads) {
        const int row = chunk / (D / 8), dd = (chunk - row * (D / 8)) * 8;
        int q_head, token;
        gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
        if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
            const std::int64_t dst = gqa_partial_acc_index<Geometry>(q_head, dd, token, split, tokens);
            store_vec(&partial_acc[dst], load_vec<int4>(&qkv_s[row * D + dd]));
        }
    }
}

}
