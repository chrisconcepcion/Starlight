#pragma once

#include <cuda_bf16.h>
#include <cuda_pipeline.h>
#include <math_constants.h>
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_attention_kvarn_mma.cuh"
#include "ops/kernel/gqa_decode_kvarn_prologues.cuh"

namespace starlight::ops {

inline constexpr int kKvarnK5V4StageSmemBytes = kKvarnK5V4StageBytes;
inline constexpr int kKvarnK4V4StageSmemBytes = kKvarnK4V4StageBytes;
inline constexpr int kKvarnK3V3StageSmemBytes = kKvarnK3V3StageBytes;

inline constexpr int kKvarnStagedPageIds = 64;

template <typename Geometry, int KBits = 5, int VBits = 4>
__device__ __forceinline__ void kvarn_k5v4_prefetch_tile(std::uint8_t* kbuf, std::uint8_t* vbuf,
                                                    const std::uint8_t* k_codes,
                                                    const std::uint8_t* v_codes, int kv_head,
                                                    int page, int page_offset) {
    constexpr int kKCodeBytes = kKvarnAttnD * kKvarnAttnG * KBits / 8;
    constexpr int kVCodeBytes = kKvarnAttnD * kKvarnAttnG * VBits / 8;
    static_assert(kVCodeBytes == 64 * 128 || kVCodeBytes == 64 * 96,
                  "V page row = 256 ch x VBits bits = 128 B (V4) or 96 B (V3)");
    if constexpr (KBits == 5) {
        static_assert(kKCodeBytes == 256 * 40, "K5 page row = 64 keys x 5 bits = 40 B");
    } else if constexpr (KBits == 4) {
        static_assert(kKCodeBytes == 256 * 32, "K4 page row = 64 keys x 4 bits = 32 B");
    } else {
        static_assert(kKCodeBytes == 256 * 24, "K3 page row = 64 keys x 3 bits = 24 B");
    }
    const std::int64_t code_base = static_cast<std::int64_t>(kv_head + page * Geometry::KVHeads);
    const int tid = static_cast<int>(threadIdx.x), nthr = static_cast<int>(blockDim.x);
    if constexpr (KBits == 5) {
        kvarn_prefetch_k5(kbuf, k_codes + code_base * kKCodeBytes, page_offset, tid, nthr);
    } else if constexpr (KBits == 4) {
        kvarn_prefetch_k4(kbuf, k_codes + code_base * kKCodeBytes, page_offset, tid, nthr);
    } else {
        kvarn_prefetch_k3(kbuf, k_codes + code_base * kKCodeBytes, page_offset, tid, nthr);
    }
    if constexpr (VBits == 4) {
        kvarn_prefetch_v4(vbuf, v_codes + code_base * kVCodeBytes, page_offset, tid, nthr);
    } else {
        kvarn_prefetch_v3(vbuf, v_codes + code_base * kVCodeBytes, page_offset, tid, nthr);
    }
}

template <typename Geometry, int DbgSkip = 0, int KBits = 5, int VBits = 4>
__device__ __forceinline__ void prologue_kvarn_k5v4_kv_tile(
    __nv_bfloat16* k_s, __nv_bfloat16* v_s, const float* scales, std::int32_t scale_page_stride,
    int kv_head, int page, int page_offset, const std::uint8_t* kbuf, const std::uint8_t* vbuf,
    bool page_ok, float* dbg = nullptr,
    const __half* ScalesBase = nullptr, int ScaleStrideArg = 0,
    bool scales_fp8 = false) {
    constexpr int Bc = 32, D = kGqaHeadDim;
    const __half* T = reinterpret_cast<const __half*>(scales) + static_cast<std::int64_t>(scale_page_stride) *
                                   (kv_head + Geometry::KVHeads * page);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    if (dbg != nullptr && threadIdx.x == 0) {
        dbg[8] = (float)(T - reinterpret_cast<const __half*>(scales));
        dbg[9] = (float)scale_page_stride;
        dbg[10] = (float)page; dbg[11] = (float)kv_head;
    }

    if (!page_ok) {
        for (int t = warp; t < Bc; t += warps) {
            float z[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) z[i] = 0.0f;
            store_vec(&k_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)],
                      kvarn_mma_pack_bf16x8(z, 1.0f));
            store_vec(&v_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)],
                      kvarn_mma_pack_bf16x8(z, 1.0f));
        }
        __syncthreads();
        return;
    }
    if constexpr (KBits == 4 && VBits == 4) {
        if (scales_fp8) {
            const std::uint8_t* Tb = reinterpret_cast<const std::uint8_t*>(scales) +
                static_cast<std::int64_t>(scale_page_stride) *
                    (kv_head + Geometry::KVHeads * page);
            const K4v4Scales sc = k4v4_scales_load(Tb);
            kvarn_dequant_k4_tile_fp8(k_s, kbuf, sc, page_offset, lane, warp, warps);
            kvarn_dequant_v4_tile_fp8(v_s, vbuf, sc, page_offset, lane, warp, warps);
        } else {
            if constexpr ((DbgSkip & 1) == 0)
                kvarn_dequant_k4_tile(k_s, kbuf, T, page_offset, lane, warp, warps);
            if constexpr ((DbgSkip & 2) == 0)
                kvarn_dequant_v4_tile(v_s, vbuf, T, page_offset, lane, warp, warps);
        }
    } else {
    if constexpr ((DbgSkip & 1) == 0)
        if constexpr (KBits == 5) {
            kvarn_dequant_k5_tile(k_s, kbuf, T, page_offset, lane, warp, warps, dbg,
                                  reinterpret_cast<const __half*>(scales), (int)scale_page_stride);
        } else if constexpr (KBits == 4) {
            kvarn_dequant_k4_tile(k_s, kbuf, T, page_offset, lane, warp, warps);
        } else {
            kvarn_dequant_k3_tile(k_s, kbuf, T, page_offset, lane, warp, warps);
        }

    if constexpr ((DbgSkip & 2) == 0)
        if constexpr (VBits == 4) {
            kvarn_dequant_v4_tile(v_s, vbuf, T, page_offset, lane, warp, warps);
        } else {
            kvarn_dequant_v3_tile(v_s, vbuf, T, page_offset, lane, warp, warps);
        }
    }
    __syncthreads();
}

template <typename Geometry>
__device__ __forceinline__ void prologue_kvarn_k5v4_tail_rows(
    __nv_bfloat16* k_s, __nv_bfloat16* v_s, const __nv_bfloat16* tail_k,
    const __nv_bfloat16* tail_v, int kv_head, int key_base, int tile_k0, int tail_count) {
    constexpr int Bc = 32, D = kGqaHeadDim, G = kKvarnAttnG;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int warps = static_cast<int>(blockDim.x) >> 5;
    for (int t = warp; t < Bc; t += warps) {
        const int ti = (tile_k0 + t) - key_base;
        float xk[8], xv[8];
        if (ti >= 0 && ti < tail_count) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = 8 * lane + i;
                xk[i] = __bfloat162float(tail_k[ti + G * (d + D * kv_head)]);
                xv[i] = __bfloat162float(tail_v[d + D * (ti + G * kv_head)]);
            }
            kvarn_mma_warp_fwht(xk, lane);
            kvarn_mma_warp_fwht(xv, lane);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                xk[i] *= 1.0f / 16.0f;
                xv[i] *= 1.0f / 256.0f;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) { xk[i] = 0.0f; xv[i] = 0.0f; }
        }
        store_vec(&k_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)],
                  kvarn_mma_pack_bf16x8(xk, 1.0f));
        store_vec(&v_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)],
                  kvarn_mma_pack_bf16x8(xv, 1.0f));
    }
    __syncthreads();
}

template <typename Geometry, int TokenTile, int WarpsPerCta, bool MultiBatch, bool Masked,
          int DbgSkip = 0, int KBits = 5, int VBits = 4>
__launch_bounds__(WarpsPerCta * 32, 2) __global__ void gqa_decode_slice6_kvarn_k5v4_kernel(
    const __nv_bfloat16* q, const std::int32_t* pos, const std::uint8_t* k_codes,
    const std::uint8_t* v_codes, const float* scales, std::int32_t scale_page_stride,
    std::int32_t physical_pages, const std::int32_t* block_tables,
    const std::int32_t* valid_columns, const std::int32_t* table_rows, std::int32_t table_stride,
    std::int32_t tokens, std::int32_t full_width, std::int32_t column_begin,
    std::int32_t logical_capacity, float scale, const __nv_bfloat16* tail_k,
    const __nv_bfloat16* tail_v, int packed_pages, int tail_count,
    const std::int32_t* lane_packed_pages, const std::int32_t* lane_tail_counts,
    int tail_batch_elems, __nv_bfloat16* partial_acc, float* partial_m, float* partial_l,
    float* dump_scores = nullptr, float* dump_probs = nullptr, __nv_bfloat16* dump_q = nullptr,
    std::uint8_t* dump_kbuf = nullptr, __nv_bfloat16* dump_ks = nullptr,
    std::int32_t dbanks = 0, bool scales_fp8 = false) {
    static_assert(TokenTile >= 1 && TokenTile <= 8);
    static_assert(WarpsPerCta >= 1 && WarpsPerCta <= 8);
    static_assert(WarpsPerCta * 16 >= TokenTile * Geometry::GroupSize,
                  "warp count must give Br rows >= TokenTile*GroupSize");
    constexpr int Wc = WarpsPerCta, Br = Wc * 16, Bc = 32, D = kGqaHeadDim, Threads = Wc * 32;
    constexpr int QKNt = Bc / 8, QKKs = D / 16, PVNt = D / 8, PVKs = Bc / 16, PageIds = kKvarnStagedPageIds;
    static_assert((KBits == 5 && VBits == 4) || (KBits == 4 && VBits == 4) ||
                      (KBits == 3 && VBits == 3),
                  "slice6 serves only the (5,4), (4,4) and (3,3) KVarN tiers");
    constexpr float Log2E = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr int QkvRows = 2 * Bc;
    static_assert(QkvRows >= Br);
    static_assert(Wc != 4 || QkvRows == Br, "Q staging region aliasing assumption changed");

    __shared__ __align__(16) __nv_bfloat16 qkv_s[QkvRows * D];
    __shared__ __align__(16) __nv_bfloat16 p_s[Wc * 16 * Bc];
    __shared__ std::int32_t physical_pages_s[PageIds];
    extern __shared__ __align__(16) std::uint8_t stage_smem[];
    constexpr int kKTilesBytes =
        KBits == 5 ? kKvarnK5TileBytes : (KBits == 4 ? kKvarnK4TileBytes : kKvarnK3TileBytes);
    std::uint8_t* const kcode_s0 = stage_smem;
    std::uint8_t* const vcode_s0 = stage_smem + kKTilesBytes;
    const bool db = dbanks != 0;
    constexpr int kVTilesBytes =
        VBits == 4 ? kKvarnV4TileBytes : kKvarnV3TileBytes;
    std::uint8_t* const kcode_s1 = stage_smem + 2 * kKTilesBytes;
    std::uint8_t* const vcode_s1 = stage_smem + 2 * kKTilesBytes + kVTilesBytes;
    auto bank_k = [&](int kb) { return (db && (kb & 1)) ? kcode_s1 : kcode_s0; };
    auto bank_v = [&](int kb) { return (db && (kb & 1)) ? vcode_s1 : vcode_s0; };

    __nv_bfloat16* k_s = qkv_s;
    __nv_bfloat16* v_s = qkv_s + Bc * D;

    const int kv_head = (int)blockIdx.x, split = (int)blockIdx.y, batch = MultiBatch ? (int)blockIdx.z : 0;
    const int split_count = (int)gridDim.y, tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int valid_tokens = tokens;
    if constexpr (Masked) { const int r = valid_columns[batch] - column_begin; valid_tokens = r <= 0 ? 0 : (r < tokens ? r : tokens); }
    const int row_count = tokens * Geometry::GroupSize;
    std::int64_t column_base = column_begin;
    if constexpr (MultiBatch) column_base += (std::int64_t)batch * full_width;
    q += (std::int64_t)kGqaHeadDim * Geometry::QHeads * column_base;
    pos += column_base;
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    if constexpr (MultiBatch) {
        partial_acc += static_cast<std::int64_t>(batch) * kGqaHeadDim * Geometry::QHeads *
                       tokens * split_count;
        partial_m += static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
        partial_l += static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
    }

    auto write_neutral = [&]() {
        for (int row = tid; row < row_count; row += Threads) {
            int q_head = 0, token = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] =
                    -CUDART_INF_F;
                partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] = 0.0f;
            }
        }
        for (int idx = tid; idx < row_count * D; idx += Threads) {
            const int row = idx / D, d = idx - row * D;
            int q_head = 0, token = 0;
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
    const int active_split_count =
        gqa_small_t_active_splits<Geometry, false, kGqaKvarnSplitPolicy<Geometry, KBits, VBits>>(
            window, split_count, TokenTile);
    if (split >= active_split_count) return;
    const int logical_tiles = div_up(window, Bc);
    const bool tile_split = logical_tiles >= active_split_count;
    const int units_per_split = tile_split ? div_up(logical_tiles, active_split_count) : div_up(window, active_split_count);
    const int split_start = split * units_per_split * (tile_split ? Bc : 1);
    const int split_limit = split_start + units_per_split * (tile_split ? Bc : 1);
    const int split_end = (split_limit < window) ? split_limit : window;
    if (split_start >= split_end) {
        write_neutral();
        return;
    }
    const int first_tile = (split_start / Bc) * Bc, key_blocks = div_up(split_end - first_tile, Bc);
    const int first_page = first_tile >> kPagedKVPageShift;
    const int page_count = ((split_end - 1) >> kPagedKVPageShift) - first_page + 1;
    const int staged_pages = page_count < PageIds ? page_count : PageIds;
    for (int page = tid; page < staged_pages; page += Threads) physical_pages_s[page] = block_table[first_page + page];
    const auto page_at = [&](int rel_page) -> int {
        return rel_page < PageIds ? physical_pages_s[rel_page] : block_table[first_page + rel_page];
    };

    if (first_tile < key_base && (DbgSkip & 32) == 0) {
        const int phys0 = block_table[first_page];
        if (phys0 >= 0 && phys0 < physical_pages)
            kvarn_k5v4_prefetch_tile<Geometry, KBits, VBits>(kcode_s0, vcode_s0, k_codes, v_codes, kv_head, phys0,
                                          first_tile & 63);
    }
    __pipeline_commit();

    gqa_stage_q_tile<Geometry, Br, Threads>(qkv_s, q, kv_head, tokens, row_count, tid);
    __syncthreads();

    {
        const int warps_q = Threads >> 5;
        for (int row = warp; row < row_count; row += warps_q) {
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                x[i] = __bfloat162float(qkv_s[row * D + gqa_small_t_tc_swz(row, 8 * lane + i)]);
            kvarn_mma_warp_fwht(x, lane);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                qkv_s[row * D + gqa_small_t_tc_swz(row, 8 * lane + i)] =
                    __float2bfloat16(x[i] * (1.0f / 16.0f));
        }
    }
    __syncthreads();
    if (dump_q != nullptr && kv_head == 0 && split == 0) {
        for (int idx = tid; idx < row_count * D; idx += Threads) {
            const int row = idx / D, d = idx - row * D;
            dump_q[row * D + d] = qkv_s[row * D + gqa_small_t_tc_swz(row, d)];
        }
    }

    const int gid = lane >> 2, lid = lane & 3;
    const int a_mat = lane >> 3, a_rin = lane & 7, a_rowoff = a_rin + ((a_mat & 1) << 3), a_coloff = (a_mat >> 1) << 3;
    const int b_rin = lane & 7, b_koff = ((lane >> 3) & 1) << 3;
    const int warp_row0 = warp * 16;
    __nv_bfloat16* p_sw = &p_s[warp * 16 * Bc];
    unsigned af_q[QKKs][4];
#pragma unroll
    for (int k = 0; k < QKKs; ++k) {
        const int arow = warp_row0 + a_rowoff, acol = k * 16 + a_coloff;
        ldmatrix_x4(af_q[k][0], af_q[k][1], af_q[k][2], af_q[k][3], STARLIGHT_LDM_ADDR(&qkv_s[arow * D + gqa_small_t_tc_swz(arow, acol)]));
    }
    __syncthreads();
    int physical_page = physical_pages_s[0];
    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int k0 = first_tile + kb * Bc;
        if (kb != 0 && (k0 & kPagedKVPageMask) == 0 && k0 < key_base)
            physical_page = page_at((k0 >> kPagedKVPageShift) - first_page);
        if (k0 >= key_base) {
            prologue_kvarn_k5v4_tail_rows<Geometry>(k_s, v_s, tail_k, tail_v, kv_head, key_base, k0,
                                               tail_count);
        } else {
            __pipeline_wait_prior(0);
            __syncthreads();
            if (dump_kbuf != nullptr && kb == 0 && kv_head == 0 && split == 0) {
                for (int i = tid; i < kKvarnK5TileBytes; i += Threads) dump_kbuf[i] = kcode_s0[i];
            }
            prologue_kvarn_k5v4_kv_tile<Geometry, DbgSkip, KBits, VBits>(
                k_s, v_s, scales, scale_page_stride, kv_head, physical_page, k0 & 63,
                bank_k(kb), bank_v(kb), physical_page >= 0 && physical_page < physical_pages,
                dump_kbuf != nullptr && kb == 0 && kv_head == 0 && split == 0
                    ? reinterpret_cast<float*>(dump_kbuf) : nullptr,
                reinterpret_cast<const __half*>(scales), (int)scale_page_stride,
                scales_fp8);
            if (dump_ks != nullptr && kv_head == 0 && split == 0 && kb < 2) {
                for (int i = tid; i < 32 * 256; i += Threads) dump_ks[kb * 32 * 256 + i] = k_s[i];
            }
            if (kb + 1 < key_blocks && (k0 + Bc) < key_base && (DbgSkip & 32) == 0) {
                const int nk0 = k0 + Bc;
                const int nphys = page_at((nk0 >> kPagedKVPageShift) - first_page);
                if (nphys >= 0 && nphys < physical_pages)
                    kvarn_k5v4_prefetch_tile<Geometry, KBits, VBits>(bank_k(kb + 1), bank_v(kb + 1), k_codes, v_codes, kv_head,
                                                  nphys, nk0 & 63);
            }
            __pipeline_commit();
        }
        __syncthreads();

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            if constexpr ((DbgSkip & 4) == 0) {
#pragma unroll
            for (int k = 0; k < QKKs; ++k) {
                unsigned bf[2]; const int brow = nt * 8 + b_rin, bcol = k * 16 + b_koff;
                ldmatrix_x2(bf[0], bf[1], STARLIGHT_LDM_ADDR(&k_s[brow * D + gqa_small_t_tc_swz(brow, bcol)]));
                mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af_q[k][0], af_q[k][1], af_q[k][2], af_q[k][3], bf[0], bf[1]);
            }
            }
        }
        if constexpr ((DbgSkip & 8) == 0) {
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
            const int key0 = k0 + col0, key1 = k0 + col1;
            if (dump_scores != nullptr && kv_head == 0 && split == 0) {
                if (row0 < row_count && key0 < window) dump_scores[row0 * window + key0] = score[nt][0];
                if (row0 < row_count && key1 < window) dump_scores[row0 * window + key1] = score[nt][1];
                if (row1 < row_count && key0 < window) dump_scores[row1 * window + key0] = score[nt][2];
                if (row1 < row_count && key1 < window) dump_scores[row1 * window + key1] = score[nt][3];
            }
            if (dump_probs != nullptr && kv_head == 0 && split == 0) {
                if (row0 < row_count && key0 < window) dump_probs[row0 * window + key0] = p00;
                if (row0 < row_count && key1 < window) dump_probs[row0 * window + key1] = p01;
                if (row1 < row_count && key0 < window) dump_probs[row1 * window + key0] = p10;
                if (row1 < row_count && key1 < window) dump_probs[row1 * window + key1] = p11;
            }
        }
        bl0 = warp_sum<4>(bl0, FullMask); bl1 = warp_sum<4>(bl1, FullMask);
        l0 = l0 * alpha0 + bl0; l1 = l1 * alpha1 + bl1; m0 = nm0; m1 = nm1;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) { acc[n][0] *= alpha0; acc[n][1] *= alpha0; acc[n][2] *= alpha1; acc[n][3] *= alpha1; }
        }
        __syncwarp();
        if constexpr ((DbgSkip & 16) == 0) {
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
        }
        __syncthreads();
    }
    if constexpr ((DbgSkip & 64) == 0) kvarn_mma_acc_fwht(acc, lane);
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
    if constexpr ((DbgSkip & 128) == 0)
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
