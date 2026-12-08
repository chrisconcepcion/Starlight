#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math_constants.h>
#include "ops/common/memory.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_kv_quant.cuh"
#include "ops/kernel/gqa_attention_kv_quant_nvfp4.cuh"
#include "ops/kernel/nvfp4_hadamard_d256.cuh"

namespace starlight::ops {

constexpr bool kUseNvfp4Fp4QK = false;

constexpr int kNvfp4DecodeQRowsMax    = 64;
constexpr int kNvfp4DecodeQCodesBytes = kNvfp4DecodeQRowsMax * kGqaHeadDim / 2;
constexpr int kNvfp4DecodeQScalesBytes = kNvfp4DecodeQRowsMax * kNvfp4KvGroups;
static_assert(kNvfp4DecodeQCodesBytes == 8192, "Br=64 x D/2=128 B rows");
static_assert(kNvfp4DecodeQScalesBytes == 1024, "Br=64 x 16 group scales");

constexpr int kNvfp4DecodeBKeys       = 32;
constexpr int kNvfp4DecodeK64Tiles    = kGqaHeadDim / 64;
constexpr int kNvfp4DecodeBStageBytes = kNvfp4DecodeBKeys * kGqaHeadDim / 2;
constexpr int kNvfp4DecodeBSfbBytes   = kNvfp4DecodeBKeys * kNvfp4DecodeK64Tiles * 4;
static_assert(kNvfp4DecodeK64Tiles == 4, "D=256 -> 4 k64 tiles");
static_assert(kNvfp4DecodeBStageBytes == 4096, "32 keys x 128 B rows");
static_assert(kNvfp4DecodeBSfbBytes == 512, "32 keys x 4 k64 x u32");

template <int Br, int Bc, int Wc, int PageIds>
inline constexpr int kNvfp4UnifiedSmemBytes =
    2 * Bc * kGqaHeadDim * 2 + Wc * 16 * Bc * 2 + 2 * Bc * (kGqaHeadDim / 2) +
    2 * Bc * 16 + PageIds * 4 + 64;
template <int Br, int Bc, int Wc, int PageIds>
inline constexpr int kNvfp4DecodeFp4SmemBytes =
    kNvfp4UnifiedSmemBytes<Br, Bc, Wc, PageIds> + kNvfp4DecodeQCodesBytes +
    kNvfp4DecodeQScalesBytes + kNvfp4DecodeBStageBytes + kNvfp4DecodeBSfbBytes;
static_assert(kNvfp4UnifiedSmemBytes<64, 32, 4, 64> < 98304, "decode smem over 96KB cap");
static_assert(kNvfp4DecodeFp4SmemBytes<64, 32, 4, 64> < 98304, "FP4 decode smem over cap");

__device__ __forceinline__ int nvfp4_decode_b_swizzled_byte(int row, int logical_byte) {
    const int logical_segment  = logical_byte >> 4;
    const int byte_in_segment  = logical_byte & 15;
    const int physical_segment = logical_segment ^ (row & 1);
    return physical_segment * 16 + byte_in_segment;
}

__device__ __forceinline__ int nvfp4_decode_q_swizzled_byte(int row, int logical_byte) {
    const int logical_segment  = logical_byte >> 4;
    const int byte_in_segment  = logical_byte & 15;
    const int physical_segment = logical_segment ^ (row & 7);
    return physical_segment * 16 + byte_in_segment;
}

__device__ __forceinline__ void nvfp4_decode_transpose_k_tile(const std::uint8_t* k_code_bank,
                                                              const std::uint8_t* k_scale_bank,
                                                              std::uint8_t* b_stage,
                                                              std::uint8_t* b_sfb, int tid,
                                                              int threads) {
    constexpr int CodeRow = kGqaHeadDim / 2;
    for (int seg = tid; seg < kNvfp4DecodeBKeys * (CodeRow / 16); seg += threads) {
        const int row  = seg / (CodeRow / 16);
        const int s    = seg - row * (CodeRow / 16);
        const int lb   = (s >> 1) * 32 + (s & 1) * 16;
        const int phys = nvfp4_decode_b_swizzled_byte(row, lb);
        store_vec(b_stage + row * CodeRow + phys, load_vec<uint4>(k_code_bank + seg * 16));
    }
    for (int t = tid; t < kNvfp4DecodeBKeys * kNvfp4DecodeK64Tiles; t += threads) {
        const int row = t / kNvfp4DecodeK64Tiles;
        const int k64 = t - row * kNvfp4DecodeK64Tiles;
        store_vec(reinterpret_cast<unsigned*>(b_sfb) + t,
                  load_vec<unsigned>(k_scale_bank + row * kNvfp4KvGroups + k64 * 4));
    }
}

__device__ __forceinline__ void gqa_decode_nvfp4_qk_fp4(const std::uint8_t* q_code,
                                                        const std::uint8_t* q_scales,
                                                        const std::uint8_t* b_stage,
                                                        const std::uint8_t* b_sfb,
                                                        int warp_row0, int lane,
                                                        float scores[4][4]) {
    constexpr int CodeRow = kGqaHeadDim / 2;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt)
#pragma unroll
        for (int i = 0; i < 4; ++i) scores[nt][i] = 0.0f;
    const int a_matrix       = lane >> 3;
    const int a_row_offset   = (lane & 7) + ((a_matrix & 1) << 3);
    const int a_column_byte  = (a_matrix >> 1) * 16;
    const int b_row_offset   = lane & 7;
    const int b_column_byte  = ((lane >> 3) & 1) * 16;
    const int sfa_row        = ((lane & 1) << 3) | (lane >> 2);
    const int sfb_row        = lane >> 2;
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        unsigned a_frag[4];
        {
            const int row       = warp_row0 + a_row_offset;
            const int phys      = nvfp4_decode_q_swizzled_byte(row, t * 32 + a_column_byte);
            const auto* address = q_code + row * CodeRow + phys;
            ldmatrix_x4(a_frag[0], a_frag[1], a_frag[2], a_frag[3],
                        STARLIGHT_LDM_ADDR(address));
        }
        const unsigned sfa =
            load_vec<unsigned>(q_scales + (warp_row0 + sfa_row) * kNvfp4KvGroups + t * 4);
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            unsigned b_frag[2];
            {
                const int row     = nt * 8 + b_row_offset;
                const int phys    = nvfp4_decode_b_swizzled_byte(row, t * 32 + b_column_byte);
                const auto* address = b_stage + row * CodeRow + phys;
                ldmatrix_x2(b_frag[0], b_frag[1], STARLIGHT_LDM_ADDR(address));
            }
            const unsigned sfb =
                load_vec<unsigned>(b_sfb + ((nt * 8 + sfb_row) * 4 + t) * 4);
            mma_nvfp4_e4m3(scores[nt][0], scores[nt][1], scores[nt][2], scores[nt][3],
                           a_frag[0], a_frag[1], a_frag[2], a_frag[3], b_frag[0], b_frag[1],
                           sfa, sfb);
        }
    }
}

__device__ __forceinline__ void nvfp4_decode_quantize_q_row(const __nv_bfloat16* qkv_s,
                                                            int row, int row_count,
                                                            int lane, std::uint8_t* code_row,
                                                            std::uint8_t* scale_row) {
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr int D             = kGqaHeadDim;
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        values[r] = (row < row_count)
                        ? __bfloat162float(qkv_s[row * D + gqa_small_t_tc_swz(row, lane + 32 * r)])
                        : 0.0f;
    }
    const int seg = lane >> 4;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int group = 2 * r + seg;
        float m = fabsf(values[r]);
#pragma unroll
        for (int span = 1; span <= 8; span <<= 1) {
            m = fmaxf(m, __shfl_xor_sync(FullMask, m, span));
        }
        const std::uint8_t scale_b = (row < row_count) ? nvfp4_scale_byte(m) : 0;
        if ((lane & 15) == 0) { scale_row[group] = scale_b; }
        const float decoded      = nvfp4_scale_decode(scale_b);
        const float decoded_safe = decoded > 0.0f ? decoded : 1.0f;
        const float y_even       = __fdiv_rn(values[r], decoded_safe);
        const float y_odd        = __fdiv_rn(__shfl_xor_sync(FullMask, values[r], 1), decoded_safe);
        if ((lane & 1) != 0) { continue; }
        const int byte_j = (lane & 15) >> 1;
        if (scale_b == 0) {
            code_row[nvfp4_decode_q_swizzled_byte(row, 8 * group + byte_j)] = 0;
            continue;
        }
        std::uint32_t packed;
        asm volatile("{\n"
                     ".reg .b8 t0;\n"
                     "cvt.rn.satfinite.e2m1x2.f32 t0, %1, %2;\n"
                     "cvt.u32.u8 %0, t0;\n"
                     "}\n"
                     : "=r"(packed)
                     : "f"(y_odd), "f"(y_even));
        code_row[nvfp4_decode_q_swizzled_byte(row, 8 * group + byte_j)] =
            static_cast<std::uint8_t>(packed & 0xFFu);
    }
}

__device__ __forceinline__ void gqa_decode_nvfp4_quantize_q_tile(
    const __nv_bfloat16* qkv_s, std::uint8_t* q_code, std::uint8_t* q_scales, int br_rows,
    int row_count, int warps, int warp, int lane) {
    constexpr int D = kGqaHeadDim;
    for (int row = warp; row < br_rows; row += warps) {
        nvfp4_decode_quantize_q_row(qkv_s, row, row_count, lane, q_code + row * (D / 2),
                                    q_scales + row * kNvfp4KvGroups);
    }
}

template <typename Geometry, int TokenTile, int WarpsPerCta, bool MultiBatch, bool Masked,
          typename CacheInput>
__launch_bounds__(WarpsPerCta * 32, 2)
__global__ void gqa_decode_slice7_nvfp4_kernel(
    const __nv_bfloat16* q, CacheInput input, const std::int32_t* pos, std::uint8_t* cache_k,
    std::uint8_t* cache_v, std::uint8_t* cache_k_scale, std::uint8_t* cache_v_scale,
    const std::int32_t* block_tables, const std::int32_t* valid_columns,
    const std::int32_t* table_rows, std::int32_t table_stride, std::int32_t tokens,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t logical_capacity, float scale,
    __nv_bfloat16* partial_acc, float* partial_m, float* partial_l) {
    static_assert(TokenTile >= 1 && TokenTile <= 6);
    static_assert(WarpsPerCta >= 1 && WarpsPerCta <= 4);
    static_assert(WarpsPerCta * 16 >= TokenTile * Geometry::GroupSize,
                  "warp count must give Br rows >= TokenTile*GroupSize");

    constexpr int Wc      = WarpsPerCta;
    constexpr int Br      = Wc * 16;
    constexpr int Bc      = 32;
    constexpr int D       = kGqaHeadDim;
    constexpr int Threads = Wc * 32;
    constexpr int QKNt    = Bc / 8;
    constexpr int QKKs    = D / 16;
    constexpr int PVNt    = D / 8;
    constexpr int PVKs    = Bc / 16;
    constexpr int CodeRow = D / 2;
    constexpr float Log2E = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
    constexpr int QkvRows = 2 * Bc;
    static_assert(QkvRows >= Br, "the Q tile must fit in qkv_s (this is the Wc<=4 bound)");

    extern __shared__ __align__(16) std::int8_t smem[];
    __nv_bfloat16* qkv_s = reinterpret_cast<__nv_bfloat16*>(smem);
    __nv_bfloat16* p_s   = reinterpret_cast<__nv_bfloat16*>(qkv_s + QkvRows * D);
    std::uint8_t* k_code = reinterpret_cast<std::uint8_t*>(
        (reinterpret_cast<std::uintptr_t>(p_s + Wc * 16 * Bc) + 15u) & ~std::uintptr_t(15));
    std::uint8_t* v_code         = k_code + Bc * CodeRow;
    std::uint8_t* k_scale_bank   = v_code + Bc * CodeRow;
    std::uint8_t* v_scale_bank   = k_scale_bank + Bc * kNvfp4KvGroups;
    std::int32_t* physical_pages_s =
        reinterpret_cast<std::int32_t*>(v_scale_bank + Bc * kNvfp4KvGroups);
    std::uint8_t* q_code =
        reinterpret_cast<std::uint8_t*>(physical_pages_s + 64);
    std::uint8_t* q_scales = q_code + kNvfp4DecodeQCodesBytes;
    (void)q_code;
    (void)q_scales;
    std::uint8_t* b_stage = q_scales + kNvfp4DecodeQScalesBytes;
    std::uint8_t* b_sfb   = b_stage + kNvfp4DecodeBStageBytes;
    (void)b_stage;
    (void)b_sfb;

    __nv_bfloat16* k_s = qkv_s;
    __nv_bfloat16* v_s = qkv_s + Bc * D;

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
    if (valid_tokens == 0) { write_neutral(); return; }
    const std::int32_t first_pos = pos[0];
    const std::int32_t last_pos  = pos[tokens - 1];
    if (first_pos < 0 || last_pos < 0 || last_pos >= logical_capacity) {
        write_neutral();
        return;
    }

    const int window = last_pos + 1;
    const int active_split_count =
        gqa_small_t_active_splits<Geometry, false>(window, split_count, tokens);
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
        for (int unit = warp; unit < valid_tokens * Geometry::KVHeads; unit += Wc) {
            const int token  = unit / Geometry::KVHeads;
            const int kvh    = unit - token * Geometry::KVHeads;
            const int position = pos[token];
            if (position < split_start || position >= split_end) { continue; }
            const int page      = paged_kv_physical_page(block_table, position);
            const int page_off  = position & kPagedKVPageMask;
            float kvals[8];
            float vvals[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const std::int64_t src_idx =
                    gqa_kv_new_index<Geometry>(kvh, lane + 32 * r, token);
                kvals[r] = __bfloat162float(input.k[src_idx]);
                vvals[r] = __bfloat162float(input.v[src_idx]);
            }
            nvfp4_rotate_row(kvals, lane);
            nvfp4_quantize_and_store_row<Geometry>(kvals, lane, page, kvh, page_off,
                                                   cache_k, cache_k_scale);
            nvfp4_quantize_and_store_row<Geometry>(vvals, lane, page, kvh, page_off,
                                                   cache_v, cache_v_scale);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < Br * D; idx += Threads) {
        const int row = idx / D, d = idx - row * D;
        int q_head = 0, token = 0;
        gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
        __nv_bfloat16 value = __float2bfloat16(0.0f);
        if (row < row_count && gqa_valid_q_head<Geometry>(kv_head, q_head)) {
            value = q[gqa_q_index<Geometry>(q_head, d, token)];
        }
        qkv_s[row * D + gqa_small_t_tc_swz(row, d)] = value;
    }
    __syncthreads();

    for (int row = warp; row < Br; row += Wc) {
        float vals[8];
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            vals[r] = __bfloat162float(
                qkv_s[row * D + gqa_small_t_tc_swz(row, lane + 32 * r)]);
        }
        nvfp4_hadamard_d256_inplace(vals, lane);
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            qkv_s[row * D + gqa_small_t_tc_swz(row, lane + 32 * r)] =
                __float2bfloat16(vals[r]);
        }
    }
    __syncthreads();

    const int gid = lane >> 2, lid = lane & 3;
    const int a_mat = lane >> 3, a_rin = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3), a_coloff = (a_mat >> 1) << 3;
    const int b_rin = lane & 7, b_koff = ((lane >> 3) & 1) << 3;
    const int warp_row0 = warp * 16;
    __nv_bfloat16* p_sw = &p_s[warp * 16 * Bc];

    unsigned af_q[QKKs][4];
#pragma unroll
    for (int k = 0; k < QKKs; ++k) {
        const int arow = warp_row0 + a_rowoff, acol = k * 16 + a_coloff;
        ldmatrix_x4(af_q[k][0], af_q[k][1], af_q[k][2], af_q[k][3],
                    STARLIGHT_LDM_ADDR(&qkv_s[arow * D + gqa_small_t_tc_swz(arow, acol)]));
    }
    __syncthreads();

    if (kUseNvfp4Fp4QK) {
        gqa_decode_nvfp4_quantize_q_tile(qkv_s, q_code, q_scales, Br, row_count, Wc, warp,
                                         lane);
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
                const std::int64_t off = gqa_kv_quant_i4_code_index<Geometry>(
                    physical_page, kv_head, byte0 * 2, key & kPagedKVPageMask);
                cp_async<16>(kdst, &cache_k[off]);
                cp_async<16>(vdst, &cache_v[off]);
            }
        }
        for (int key_l = tid; key_l < Bc; key_l += Threads) {
            const int key = tile_k0 + key_l;
            if (key < split_start || key >= split_end) {
                store_vec(&k_scale_bank[key_l * kNvfp4KvGroups], make_int4(0, 0, 0, 0));
                store_vec(&v_scale_bank[key_l * kNvfp4KvGroups], make_int4(0, 0, 0, 0));
            } else {
                const std::int64_t soff = gqa_nvfp4_scale_index<Geometry>(
                    physical_page, kv_head, 0, key & kPagedKVPageMask);
                cp_async<16>(&k_scale_bank[key_l * kNvfp4KvGroups], &cache_k_scale[soff]);
                cp_async<16>(&v_scale_bank[key_l * kNvfp4KvGroups], &cache_v_scale[soff]);
            }
        }
        cp_commit();
    };

    auto dequant_kv_tile = [&](int tile_k0, bool want_k) {
        const int side_lo = want_k ? 0 : 1;
        for (int side = side_lo; side < 2; ++side) {
#pragma unroll 4
            for (int unit = tid; unit < Bc * (D / 8); unit += Threads) {
                const int key_l = unit / (D / 8);
                const int d     = (unit - key_l * (D / 8)) * 8;
                const int key   = tile_k0 + key_l;
                __nv_bfloat16* dst =
                    (side == 0 ? k_s : v_s) + key_l * D + gqa_small_t_tc_swz(key_l, d);
                if (key < split_start || key >= split_end) {
                    store_vec(dst, make_int4(0, 0, 0, 0));
                } else {
                    const std::uint8_t* bank =
                        (side == 0 ? k_code : v_code) + key_l * CodeRow;
                    const std::uint8_t sb =
                        (side == 0 ? k_scale_bank : v_scale_bank)[key_l * kNvfp4KvGroups +
                                                                  (d >> 4)];
                    store_vec(dst, nvfp4_dequant_e2m1x8_from(bank + (d >> 1), sb));
                }
            }
        }
    };

    int physical_page = physical_pages_s[0];
    issue_kv_tile(first_tile, physical_page);

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n)
#pragma unroll
        for (int i = 0; i < 4; ++i) acc[n][i] = 0.0f;
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int k0 = first_tile + kb * Bc;
        cp_wait<0>();
        __syncthreads();

        dequant_kv_tile(k0, !kUseNvfp4Fp4QK);
        __syncthreads();

        if (kUseNvfp4Fp4QK) {
            nvfp4_decode_transpose_k_tile(k_code, k_scale_bank, b_stage, b_sfb, tid,
                                          Threads);
            __syncthreads();
        }

        const bool has_next = kb + 1 < key_blocks;
        if (has_next) {
            const int next_k0 = k0 + Bc;
            if ((next_k0 & kPagedKVPageMask) == 0) {
                physical_page = physical_pages_s[(next_k0 >> kPagedKVPageShift) - first_page];
            }
            issue_kv_tile(next_k0, physical_page);
        }

        static_assert(QKNt == 4, "scores[4][4] contract with gqa_decode_nvfp4_qk_fp4");
        float score[QKNt][4];
        if (kUseNvfp4Fp4QK) {
            gqa_decode_nvfp4_qk_fp4(q_code, q_scales, b_stage, b_sfb, warp_row0, lane,
                                    score);
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
#pragma unroll
                for (int k = 0; k < QKKs; ++k) {
                    unsigned bf[2];
                    const int brow = nt * 8 + b_rin, bcol = k * 16 + b_koff;
                    ldmatrix_x2(bf[0], bf[1],
                                STARLIGHT_LDM_ADDR(&k_s[brow * D + gqa_small_t_tc_swz(brow, bcol)]));
                    mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af_q[k][0],
                             af_q[k][1], af_q[k][2], af_q[k][3], bf[0], bf[1]);
                }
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
                unsigned pf[4];
                const int pcol = k * 16 + a_coloff;
                ldmatrix_x4(pf[0], pf[1], pf[2], pf[3],
                            STARLIGHT_LDM_ADDR(&p_sw[a_rowoff * Bc + gqa_small_t_tc_swz32(a_rowoff, pcol)]));
                unsigned vf[2];
                const int vrow = k * 16 + b_koff + b_rin, vcol = n * 8;
                ldmatrix_x2_t(vf[0], vf[1],
                              STARLIGHT_LDM_ADDR(&v_s[vrow * D + gqa_small_t_tc_swz(vrow, vcol)]));
                mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2], pf[3],
                         vf[0], vf[1]);
            }
        __syncthreads();
    }

    if (lid == 0) {
        const int row0 = warp_row0 + gid, row1 = row0 + 8;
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
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0 = n * 8 + 2 * lid, d1 = d0 + 1, row0 = warp_row0 + gid, row1 = row0 + 8;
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
            const std::int64_t dst =
                gqa_partial_acc_index<Geometry>(q_head, dd, token, split, tokens);
            store_vec(&partial_acc[dst], load_vec<int4>(&qkv_s[row * D + dd]));
        }
    }
}

}
