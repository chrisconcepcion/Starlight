#pragma once

#include "ops/kernel/gqa_decode_slice6_kvarn_k5v4.cuh"

namespace starlight::ops {

template <typename Geometry, int TokenTile>
inline constexpr int kK3RowTiles = (TokenTile * Geometry::GroupSize + 15) / 16;

template <int RowTiles>
inline constexpr int kK3WarpsPerTile = RowTiles == 1 ? 4 : (RowTiles <= 3 ? 2 : 1);

template <typename Geometry, int TokenTile>
inline constexpr int kK3Warps = kK3RowTiles<Geometry, TokenTile> * kK3WarpsPerTile<kK3RowTiles<Geometry, TokenTile>>;

inline constexpr int kK3FastDequant = 1;
inline constexpr int kK3FourTiles   = 2;

template <typename Geometry, int TokenTile, int Opt>
inline constexpr int kK3MtOf = (Opt & kK3FourTiles) != 0 ? 4 : kK3RowTiles<Geometry, TokenTile>;

template <typename Geometry, int TokenTile, int Opt = 0>
inline constexpr int kK3WarpsOf = kK3MtOf<Geometry, TokenTile, Opt> * kK3WarpsPerTile<kK3MtOf<Geometry, TokenTile, Opt>>;

template <typename Geometry, int TokenTile>
inline constexpr bool kK3PairServed = kK3RowTiles<Geometry, TokenTile> <= 2;
template <typename Geometry, int TokenTile>
inline constexpr int kK3ServedOpt = kK3FastDequant | (kK3PairServed<Geometry, TokenTile> ? 0 : kK3FourTiles);

__device__ __forceinline__ void k3_half8_to_float8(const uint4& v, float (&f)[8]) {
    const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        __half2 h;
        *reinterpret_cast<unsigned*>(&h) = w[q];
        const float2 t = __half22float2(h);
        f[2 * q]     = t.x;
        f[2 * q + 1] = t.y;
    }
}

__device__ __forceinline__ float k3_code_to_float(unsigned code) { return __uint_as_float(0x4B000000u | code) - 8388608.0f; }

__device__ __forceinline__ void k3_dequant_k_fast(__nv_bfloat16* k_s, const std::uint8_t* kbuf, const __half* T, int page_offset, int lane, int warp) {
    constexpr int D = kGqaHeadDim;
    float s[8], z[8], sr[8];
    k3_half8_to_float8(__ldg(reinterpret_cast<const uint4*>(T + 8 * lane)), s);
    k3_half8_to_float8(__ldg(reinterpret_cast<const uint4*>(T + 256 + 8 * lane)), z);
    k3_half8_to_float8(__ldg(reinterpret_cast<const uint4*>(T + 512 + page_offset + 8 * warp)), sr);
    const std::uint32_t* words = reinterpret_cast<const std::uint32_t*>(kbuf) + 25 * lane + ((3 * warp) >> 2);
    const int shift = ((3 * warp) & 3) * 8;
    unsigned chunk[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) chunk[i] = __funnelshift_r(words[3 * i], words[3 * i + 1], shift);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = __fmaf_rn(k3_code_to_float((chunk[i] >> (3 * j)) & 7u), s[i], z[i]) * sr[j];
        const int t = 8 * warp + j;
        store_vec(&k_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)], kvarn_mma_pack_bf16x8(x, 1.0f));
    }
}

__device__ __forceinline__ void k3_dequant_v_fast(__nv_bfloat16* v_s, const std::uint8_t* vbuf, const __half* T, int page_offset, int lane, int warp) {
    constexpr int D = kGqaHeadDim;
    float col[8], sr[8], zp[8];
    k3_half8_to_float8(__ldg(reinterpret_cast<const uint4*>(T + 576 + 8 * lane)), col);
    k3_half8_to_float8(__ldg(reinterpret_cast<const uint4*>(T + 1088 + page_offset + 8 * warp)), sr);
    k3_half8_to_float8(__ldg(reinterpret_cast<const uint4*>(T + 832 + page_offset + 8 * warp)), zp);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int t = 8 * warp + m;
        const int boff = kKvarnV3RowBytes * t + 3 * lane;
        const std::uint32_t* w = reinterpret_cast<const std::uint32_t*>(vbuf + (boff & ~3));
        const unsigned chunk = __funnelshift_r(w[0], w[1], (boff & 3) * 8);
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = __fmaf_rn(k3_code_to_float((chunk >> (3 * i)) & 7u), sr[m], zp[m]) * col[i];
        store_vec(&v_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)], kvarn_mma_pack_bf16x8(x, 1.0f / 16.0f));
    }
}

template <typename Geometry>
__device__ __forceinline__ void k3_prologue_tile_fast(__nv_bfloat16* k_s, __nv_bfloat16* v_s, const float* scales, std::int32_t scale_page_stride, int kv_head, int page,
                                                      int page_offset, const std::uint8_t* kbuf, const std::uint8_t* vbuf, bool page_ok) {
    constexpr int Bc = 32, D = kGqaHeadDim;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (!page_ok) {
        for (int t = warp; t < Bc; t += 4) {
            float z[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) z[i] = 0.0f;
            store_vec(&k_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)], kvarn_mma_pack_bf16x8(z, 1.0f));
            store_vec(&v_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)], kvarn_mma_pack_bf16x8(z, 1.0f));
        }
        __syncthreads();
        return;
    }
    const __half* T = reinterpret_cast<const __half*>(scales) + static_cast<std::int64_t>(scale_page_stride) * (kv_head + Geometry::KVHeads * page);
    k3_dequant_k_fast(k_s, kbuf, T, page_offset, lane, warp);
    k3_dequant_v_fast(v_s, vbuf, T, page_offset, lane, warp);
    __syncthreads();
}

template <int Wpm>
inline constexpr int kK3XaFloats = Wpm == 4 ? 4 * 64 : (Wpm == 2 ? 64 : 0);

template <typename Geometry, int TokenTile, int WarpsPerCta, int Opt = 0>
inline constexpr int kK3PairSmemBytes =
    2 * 32 * kGqaHeadDim * 2 + kK3MtOf<Geometry, TokenTile, Opt> * 16 * 32 * 2 + WarpsPerCta * 16 * 4 +
    kK3MtOf<Geometry, TokenTile, Opt> * kK3XaFloats<WarpsPerCta / kK3MtOf<Geometry, TokenTile, Opt>> * 4 + kKvarnK3TileBytes + kKvarnV3TileBytes + kKvarnStagedPageIds * 4;

template <int Count, int Id>
__device__ __forceinline__ void gqa_k3_bar_imm() {
    asm volatile("bar.sync %0, %1;" ::"n"(Id), "n"(Count) : "memory");
}
template <int Count, int Which, int Mt, int K = 0>
__device__ __forceinline__ void gqa_k3_group_sync(int mi) {
    if constexpr (K + 1 >= Mt) {
        gqa_k3_bar_imm<Count, 1 + 2 * K + Which>();
    } else {
        if (mi == K) {
            gqa_k3_bar_imm<Count, 1 + 2 * K + Which>();
        } else {
            gqa_k3_group_sync<Count, Which, Mt, K + 1>(mi);
        }
    }
}

template <int Mt, int Wpm, int PVNtW>
__device__ __forceinline__ void gqa_k3_pair_acc_fwht(float (&acc)[PVNtW][4], int lane, int warp, int mi, int wi, float* scratch) {
    constexpr unsigned FullMask = 0xffffffffu;
    const int lid = lane & 3;
#pragma unroll
    for (int n = 0; n < PVNtW; ++n) {
        const float a = acc[n][0], b = acc[n][1];
        acc[n][0] = a + b;
        acc[n][1] = a - b;
        const float c = acc[n][2], d = acc[n][3];
        acc[n][2] = c + d;
        acc[n][3] = c - d;
    }
#pragma unroll
    for (int n = 0; n < PVNtW; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = acc[n][j];
            const float p = __shfl_xor_sync(FullMask, x, 1);
            acc[n][j] = (lid & 1) ? (p - x) : (x + p);
        }
    }
#pragma unroll
    for (int n = 0; n < PVNtW; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = acc[n][j];
            const float p = __shfl_xor_sync(FullMask, x, 2);
            acc[n][j] = (lid & 2) ? (p - x) : (x + p);
        }
    }
#pragma unroll
    for (int step = 1; step < PVNtW; step <<= 1) {
#pragma unroll
        for (int n = 0; n < PVNtW; ++n) {
            if (n & step) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float a = acc[n ^ step][j], b = acc[n][j];
                    acc[n ^ step][j] = a + b;
                    acc[n][j]        = a - b;
                }
            }
        }
    }
    if constexpr (Wpm > 1) {
        constexpr int Ch = (Mt * Wpm * PVNtW * 512 <= 2 * 32 * kGqaHeadDim * 2) ? PVNtW : PVNtW / 2;
        static_assert(Ch >= 1 && PVNtW % Ch == 0);
        float* mine = scratch + warp * (Ch * 128);
#pragma unroll
        for (int r = 0; (PVNtW << r) < 32; ++r) {
            const int pw = wi ^ (1 << r);
            const bool upper = (wi >> r) & 1;
            const float* theirs = scratch + (mi * Wpm + pw) * (Ch * 128);
#pragma unroll
            for (int c0 = 0; c0 < PVNtW; c0 += Ch) {
#pragma unroll
                for (int n = 0; n < Ch; ++n)
#pragma unroll
                    for (int j = 0; j < 4; ++j) mine[n * 128 + j * 32 + lane] = acc[c0 + n][j];
                __syncthreads();
#pragma unroll
                for (int n = 0; n < Ch; ++n)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float p = theirs[n * 128 + j * 32 + lane];
                        acc[c0 + n][j] = upper ? (p - acc[c0 + n][j]) : (acc[c0 + n][j] + p);
                    }
                __syncthreads();
            }
        }
    }
}

template <typename Geometry, int TokenTile, int WarpsPerCta, bool MultiBatch, bool Masked, int Opt = 0>
__launch_bounds__(WarpsPerCta * 32, 2) __global__ void gqa_decode_slice6_kvarn_k3v3_pair_kernel(
    const __nv_bfloat16* q, const std::int32_t* pos, const std::uint8_t* k_codes, const std::uint8_t* v_codes, const float* scales,
    std::int32_t scale_page_stride, std::int32_t physical_pages, const std::int32_t* block_tables, const std::int32_t* valid_columns,
    const std::int32_t* table_rows, std::int32_t table_stride, std::int32_t tokens, std::int32_t full_width, std::int32_t column_begin,
    std::int32_t logical_capacity, float scale, const __nv_bfloat16* tail_k, const __nv_bfloat16* tail_v, int packed_pages, int tail_count,
    const std::int32_t* lane_packed_pages, const std::int32_t* lane_tail_counts, int tail_batch_elems, __nv_bfloat16* partial_acc,
    float* partial_m, float* partial_l, float* dump_scores = nullptr, float* dump_probs = nullptr, __nv_bfloat16* dump_q = nullptr,
    std::uint8_t* dump_kbuf = nullptr, __nv_bfloat16* dump_ks = nullptr, std::int32_t dbanks = 0, bool scales_fp8 = false) {
    static_assert(TokenTile >= 1 && TokenTile <= 8);
    static_assert((Opt & ~(kK3FastDequant | kK3FourTiles)) == 0, "unknown option bits");
    static_assert((Opt & kK3FastDequant) == 0 || WarpsPerCta == 4, "the fast dequant maps one 8-key chunk per warp (4-warp shapes)");
    constexpr int Mt  = kK3MtOf<Geometry, TokenTile, Opt>;
    constexpr int Wc  = WarpsPerCta;
    static_assert(Wc % Mt == 0, "the CTA warps must be a whole number of warps per row tile (use kK3Warps<Geometry, TokenTile>)");
    constexpr int Wpm = Wc / Mt;
    static_assert(Wpm == 1 || Wpm == 2 || Wpm == 4);
    constexpr int Br = Mt * 16, Bc = 32, D = kGqaHeadDim, Threads = Wc * 32;
    constexpr int QKNt = Bc / 8, QKKs = D / 16, PVNt = D / 8, PVKs = Bc / 16;
    constexpr int QKNtW = QKNt / Wpm, PVNtW = PVNt / Wpm;
    constexpr int PageIds = kKvarnStagedPageIds;
    static_assert(QKNt % Wpm == 0 && PVNt % Wpm == 0);
    static_assert(Br >= TokenTile * Geometry::GroupSize, "row tiles must cover T*GroupSize rows");
    static_assert(Br <= 2 * Bc, "the Q tile must fit in qkv_s");
    static_assert(Wc <= 8);
    constexpr float Log2E = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr int QkvRows = 2 * Bc;

    extern __shared__ __align__(16) std::uint8_t k3pair_smem[];
    __nv_bfloat16* qkv_s = reinterpret_cast<__nv_bfloat16*>(k3pair_smem);
    __nv_bfloat16* p_s   = qkv_s + QkvRows * D;
    float* xmax_s        = reinterpret_cast<float*>(p_s + Mt * 16 * Bc);
    float* xa_s          = xmax_s + Mt * Wpm * 16;
    static_assert(((QkvRows * D * 2 + Mt * 16 * Bc * 2 + Mt * Wpm * 16 * 4 + Mt * kK3XaFloats<Wpm> * 4) & 15) == 0, "code banks must sit at a 16-byte aligned offset");
    std::uint8_t* const kcode_s = reinterpret_cast<std::uint8_t*>(xa_s + Mt * kK3XaFloats<Wpm>);
    std::uint8_t* const vcode_s = kcode_s + kKvarnK3TileBytes;
    std::int32_t* physical_pages_s = reinterpret_cast<std::int32_t*>(vcode_s + kKvarnV3TileBytes);
    __nv_bfloat16* k_s = qkv_s;
    __nv_bfloat16* v_s = qkv_s + Bc * D;

    const int kv_head = static_cast<int>(blockIdx.x), split = static_cast<int>(blockIdx.y), batch = MultiBatch ? static_cast<int>(blockIdx.z) : 0;
    const int split_count = static_cast<int>(gridDim.y), tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int mi = warp / Wpm;
    const int wi = warp - mi * Wpm;
    int valid_tokens = tokens;
    if constexpr (Masked) {
        const int r = valid_columns[batch] - column_begin;
        valid_tokens = r <= 0 ? 0 : (r < tokens ? r : tokens);
    }
    const int row_count = tokens * Geometry::GroupSize;
    std::int64_t column_base = column_begin;
    if constexpr (MultiBatch) column_base += static_cast<std::int64_t>(batch) * full_width;
    q += static_cast<std::int64_t>(kGqaHeadDim) * Geometry::QHeads * column_base;
    pos += column_base;
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const std::int32_t* block_table = block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    if constexpr (MultiBatch) {
        partial_acc += static_cast<std::int64_t>(batch) * kGqaHeadDim * Geometry::QHeads * tokens * split_count;
        partial_m += static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
        partial_l += static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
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
    if constexpr (MultiBatch) {
        packed_pages = lane_packed_pages[table_row];
        tail_k += static_cast<std::int64_t>(table_row) * tail_batch_elems;
        tail_v += static_cast<std::int64_t>(table_row) * tail_batch_elems;
        if (lane_tail_counts != nullptr) {
            tail_count = lane_tail_counts[table_row];
        } else {
            const int tb = window - packed_pages * kKvarnAttnG;
            tail_count = tb < 0 ? 0 : (tb > kKvarnAttnG ? kKvarnAttnG : tb);
        }
    }
    const int key_base = packed_pages * kKvarnAttnG;
    const int active_split_count = gqa_small_t_active_splits<Geometry, false, kGqaKvarnSplitPolicy<Geometry, 3, 3>>(window, split_count, TokenTile);
    if (split >= active_split_count) { return; }
    const int logical_tiles = div_up(window, Bc);
    const bool tile_split   = logical_tiles >= active_split_count;
    const int units_per_split = tile_split ? div_up(logical_tiles, active_split_count) : div_up(window, active_split_count);
    const int split_start = split * units_per_split * (tile_split ? Bc : 1);
    const int split_limit = split_start + units_per_split * (tile_split ? Bc : 1);
    const int split_end   = (split_limit < window) ? split_limit : window;
    if (split_start >= split_end) { write_neutral(); return; }
    const int first_tile = (split_start / Bc) * Bc, key_blocks = div_up(split_end - first_tile, Bc);
    const int first_page = first_tile >> kPagedKVPageShift;
    const int page_count = ((split_end - 1) >> kPagedKVPageShift) - first_page + 1;
    const int staged_pages = page_count < PageIds ? page_count : PageIds;
    for (int page = tid; page < staged_pages; page += Threads) physical_pages_s[page] = block_table[first_page + page];
    const auto page_at = [&](int rel_page) -> int { return rel_page < PageIds ? physical_pages_s[rel_page] : block_table[first_page + rel_page]; };

    if (first_tile < key_base) {
        const int phys0 = block_table[first_page];
        if (phys0 >= 0 && phys0 < physical_pages) kvarn_k5v4_prefetch_tile<Geometry, 3, 3>(kcode_s, vcode_s, k_codes, v_codes, kv_head, phys0, first_tile & 63);
    }
    __pipeline_commit();

    gqa_stage_q_tile<Geometry, Br, Threads>(qkv_s, q, kv_head, tokens, row_count, tid);
    __syncthreads();

    {
        for (int row = warp; row < row_count; row += Wc) {
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = __bfloat162float(qkv_s[row * D + gqa_small_t_tc_swz(row, 8 * lane + i)]);
            kvarn_mma_warp_fwht(x, lane);
#pragma unroll
            for (int i = 0; i < 8; ++i) qkv_s[row * D + gqa_small_t_tc_swz(row, 8 * lane + i)] = __float2bfloat16(x[i] * (1.0f / 16.0f));
        }
    }
    __syncthreads();

    const int gid = lane >> 2, lid = lane & 3;
    const int a_mat = lane >> 3, a_rin = lane & 7, a_rowoff = a_rin + ((a_mat & 1) << 3), a_coloff = (a_mat >> 1) << 3;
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
        if (kb != 0 && (k0 & kPagedKVPageMask) == 0 && k0 < key_base) physical_page = page_at((k0 >> kPagedKVPageShift) - first_page);
        if (k0 >= key_base) {
            prologue_kvarn_k5v4_tail_rows<Geometry>(k_s, v_s, tail_k, tail_v, kv_head, key_base, k0, tail_count);
        } else {
            __pipeline_wait_prior(0);
            __syncthreads();
            if constexpr ((Opt & kK3FastDequant) != 0) {
                k3_prologue_tile_fast<Geometry>(k_s, v_s, scales, scale_page_stride, kv_head, physical_page, k0 & 63, kcode_s, vcode_s,
                                                physical_page >= 0 && physical_page < physical_pages);
            } else {
                prologue_kvarn_k5v4_kv_tile<Geometry, 0, 3, 3>(k_s, v_s, scales, scale_page_stride, kv_head, physical_page, k0 & 63, kcode_s, vcode_s,
                                                               physical_page >= 0 && physical_page < physical_pages, nullptr, reinterpret_cast<const __half*>(scales),
                                                               static_cast<int>(scale_page_stride), false);
            }
            if (kb + 1 < key_blocks && (k0 + Bc) < key_base) {
                const int nk0   = k0 + Bc;
                const int nphys = page_at((nk0 >> kPagedKVPageShift) - first_page);
                if (nphys >= 0 && nphys < physical_pages) kvarn_k5v4_prefetch_tile<Geometry, 3, 3>(kcode_s, vcode_s, k_codes, v_codes, kv_head, nphys, nk0 & 63);
            }
            __pipeline_commit();
        }
        __syncthreads();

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
#pragma unroll
        for (int j = 0; j < QKNtW; ++j) {
            const int nt = nt0 + j;
            const int col0 = nt * 8 + 2 * lid, col1 = col0 + 1, key0 = k0 + col0, key1 = col1 + k0;
            score[j][0] = (row0 < row_count && key0 >= split_start && key0 < split_end && key0 <= qabs0) ? score[j][0] * scale : -CUDART_INF_F;
            score[j][1] = (row0 < row_count && key1 >= split_start && key1 < split_end && key1 <= qabs0) ? score[j][1] * scale : -CUDART_INF_F;
            score[j][2] = (row1 < row_count && key0 >= split_start && key0 < split_end && key0 <= qabs1) ? score[j][2] * scale : -CUDART_INF_F;
            score[j][3] = (row1 < row_count && key1 >= split_start && key1 < split_end && key1 <= qabs1) ? score[j][3] * scale : -CUDART_INF_F;
            bm0 = fmaxf(bm0, fmaxf(score[j][0], score[j][1]));
            bm1 = fmaxf(bm1, fmaxf(score[j][2], score[j][3]));
        }
        bm0 = warp_max<4>(bm0, FullMask); bm1 = warp_max<4>(bm1, FullMask);
        if constexpr (Wpm > 1) {
            float* xm = xmax_s + (mi * Wpm) * 16;
            if (lid == 0) { xm[wi * 16 + gid] = bm0; xm[wi * 16 + 8 + gid] = bm1; }
            gqa_k3_group_sync<Wpm * 32, 0, Mt>(mi);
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
            const float p00 = (nm0 > -CUDART_INF_F && score[j][0] > -CUDART_INF_F) ? exp2_approx((score[j][0] - nm0) * Log2E) : 0.0f;
            const float p01 = (nm0 > -CUDART_INF_F && score[j][1] > -CUDART_INF_F) ? exp2_approx((score[j][1] - nm0) * Log2E) : 0.0f;
            const float p10 = (nm1 > -CUDART_INF_F && score[j][2] > -CUDART_INF_F) ? exp2_approx((score[j][2] - nm1) * Log2E) : 0.0f;
            const float p11 = (nm1 > -CUDART_INF_F && score[j][3] > -CUDART_INF_F) ? exp2_approx((score[j][3] - nm1) * Log2E) : 0.0f;
            ap0[j] = p00 + p01; ap1[j] = p10 + p11;
            p_sw[gid * Bc + gqa_small_t_tc_swz32(gid, col0)] = __float2bfloat16(p00);
            p_sw[gid * Bc + gqa_small_t_tc_swz32(gid, col1)] = __float2bfloat16(p01);
            p_sw[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col0)] = __float2bfloat16(p10);
            p_sw[(gid + 8) * Bc + gqa_small_t_tc_swz32(gid + 8, col1)] = __float2bfloat16(p11);
        }
        if constexpr (Wpm == 4) {
            float* xa = xa_s + (mi * QKNt) * 64;
#pragma unroll
            for (int j = 0; j < QKNtW; ++j) { xa[(nt0 + j) * 64 + lane] = ap0[j]; xa[(nt0 + j) * 64 + 32 + lane] = ap1[j]; }
            gqa_k3_group_sync<Wpm * 32, 1, Mt>(mi);
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) { bl0 += xa[nt * 64 + lane]; bl1 += xa[nt * 64 + 32 + lane]; }
        } else if constexpr (Wpm == 2) {
            float* xc = xa_s + mi * 64;
            if (wi == 0) {
#pragma unroll
                for (int j = 0; j < QKNtW; ++j) { bl0 += ap0[j]; bl1 += ap1[j]; }
                xc[lane] = bl0; xc[32 + lane] = bl1;
            }
            gqa_k3_group_sync<Wpm * 32, 1, Mt>(mi);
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
#pragma unroll
        for (int n = 0; n < PVNtW; ++n) { acc[n][0] *= alpha0; acc[n][1] *= alpha0; acc[n][2] *= alpha1; acc[n][3] *= alpha1; }
#pragma unroll
        for (int n = 0; n < PVNtW; ++n)
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned pf[4];
                const int pcol = k * 16 + a_coloff;
                ldmatrix_x4(pf[0], pf[1], pf[2], pf[3], STARLIGHT_LDM_ADDR(&p_sw[a_rowoff * Bc + gqa_small_t_tc_swz32(a_rowoff, pcol)]));
                unsigned vf[2];
                const int vrow = k * 16 + b_koff + b_rin, vcol = (n0 + n) * 8;
                ldmatrix_x2_t(vf[0], vf[1], STARLIGHT_LDM_ADDR(&v_s[vrow * D + gqa_small_t_tc_swz(vrow, vcol)]));
                mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2], pf[3], vf[0], vf[1]);
            }
        __syncthreads();
    }
    gqa_k3_pair_acc_fwht<Mt, Wpm, PVNtW>(acc, lane, warp, mi, wi, reinterpret_cast<float*>(qkv_s));
    if (lid == 0 && wi == Wpm - 1) {
        if (row0 < row_count) {
            int qh, tk;
            gqa_small_t_tc_row_to_qt<Geometry>(row0, tokens, kv_head, qh, tk);
            partial_m[gqa_partial_stat_index<Geometry>(qh, tk, split, tokens)] = m0;
            partial_l[gqa_partial_stat_index<Geometry>(qh, tk, split, tokens)] = l0;
        }
        if (row1 < row_count) {
            int qh, tk;
            gqa_small_t_tc_row_to_qt<Geometry>(row1, tokens, kv_head, qh, tk);
            partial_m[gqa_partial_stat_index<Geometry>(qh, tk, split, tokens)] = m1;
            partial_l[gqa_partial_stat_index<Geometry>(qh, tk, split, tokens)] = l1;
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
        int qh, tk;
        gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, qh, tk);
        if (gqa_valid_q_head<Geometry>(kv_head, qh)) {
            const std::int64_t dst = gqa_partial_acc_index<Geometry>(qh, dd, tk, split, tokens);
            store_vec(&partial_acc[dst], load_vec<int4>(&qkv_s[row * D + dd]));
        }
    }
}

}
