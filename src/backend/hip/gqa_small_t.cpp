#include "ops/launcher/gqa_attention.h"
#include "ops/common/math.h"
#include "core/device.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <stdexcept>
#include <type_traits>

namespace starlight::ops::detail {
namespace {

constexpr int HD = 256;
constexpr int PAGE = 64;
constexpr int kQuantGroup = 64;
constexpr int kQuantGroups = HD / kQuantGroup;
using Bf16x8 = short __attribute__((ext_vector_type(8)));
using F32x8 = float __attribute__((ext_vector_type(8)));
using U32x4 = unsigned __attribute__((ext_vector_type(4)));

__device__ __forceinline__
float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(
        static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t float_to_bf16_rne(float x) {
    const std::uint32_t bits    = __float_as_uint(x);
    const std::uint32_t rounded = (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
    const std::uint32_t quieted = (bits >> 16) | 0x0040U;
    return static_cast<std::uint16_t>(((bits & 0x7fffffffU) > 0x7f800000U) ? quieted : rounded);
}

__device__ __forceinline__ bool gqa_scale_finite(float s) {
    return (__float_as_uint(s) & 0x7fffffffU) < 0x7f800000U;
}

__device__ __forceinline__ std::uint32_t gqa_rne_hi_finite(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    return bits + 0x7fffU + ((bits >> 16) & 1U);
}

template <class Emit>
__device__ __forceinline__ void gqa_i4_quarter_emit(const std::uint8_t* __restrict__ src, float scale, Emit emit) {
    const U32x4 c0 = *reinterpret_cast<const U32x4*>(src);
    const U32x4 c1 = *reinterpret_cast<const U32x4*>(src + 16);
    const std::uint32_t w[8] = {c0[0], c0[1], c0[2], c0[3], c1[0], c1[1], c1[2], c1[3]};
    if (__builtin_expect(gqa_scale_finite(scale), 1)) {
#pragma unroll
        for (int widx = 0; widx < 8; ++widx) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const std::uint8_t byte = static_cast<std::uint8_t>(w[widx] >> (b * 8));
                const std::uint32_t rlo =
                    gqa_rne_hi_finite(static_cast<float>(static_cast<int>((byte & 0x0Fu) ^ 0x08u) - 8) * scale);
                const std::uint32_t rhi =
                    gqa_rne_hi_finite(static_cast<float>(static_cast<int>((byte >> 4) ^ 0x08u) - 8) * scale);
                emit(widx * 4 + b, rlo, rhi);
            }
        }
    } else {
#pragma unroll 1
        for (int j = 0; j < 32; ++j) {
            const std::uint8_t byte = src[j];
            const float flo = static_cast<float>(static_cast<int>((byte & 0x0Fu) ^ 0x08u) - 8) * scale;
            const float fhi = static_cast<float>(static_cast<int>((byte >> 4) ^ 0x08u) - 8) * scale;
            emit(j, static_cast<std::uint32_t>(float_to_bf16_rne(flo)) << 16,
                 static_cast<std::uint32_t>(float_to_bf16_rne(fhi)) << 16);
        }
    }
}

__device__ __forceinline__
std::int64_t cache_offset(
    int d,
    int token_in_page,
    int kv_head,
    int physical_page,
    int kv_heads)
{
    return static_cast<std::int64_t>(d)
        + static_cast<std::int64_t>(HD) *
          (token_in_page
           + PAGE *
             (kv_head
              + kv_heads * physical_page));
}

__device__ __forceinline__ std::int64_t cache_scale_offset(int group, int token_in_page,
                                                           int kv_head, int physical_page,
                                                           int kv_heads) {
    return static_cast<std::int64_t>(group) +
           static_cast<std::int64_t>(kQuantGroups) *
               (token_in_page +
                PAGE * (kv_head + static_cast<std::int64_t>(kv_heads) * physical_page));
}

__device__ __forceinline__ std::int64_t cache_i4_code_offset(int byte_index, int token_in_page,
                                                              int kv_head, int physical_page,
                                                              int kv_heads) {
    constexpr int kCodeBytes = HD / 2;
    return static_cast<std::int64_t>(byte_index) +
           static_cast<std::int64_t>(kCodeBytes) *
               (token_in_page +
                PAGE * (kv_head + static_cast<std::int64_t>(kv_heads) * physical_page));
}

template <int kMode>
__device__ __forceinline__ float load_kv_float(const void* pages, const __half* scales, int d,
                                              int token_in_page, int kv_head, int physical_page,
                                              int kv_heads) {
    if constexpr (kMode == 1) {
        const std::int64_t off = cache_offset(d, token_in_page, kv_head, physical_page, kv_heads);
        const float scale = __half2float(
            scales[cache_scale_offset(d / kQuantGroup, token_in_page, kv_head, physical_page,
                                      kv_heads)]);
        return static_cast<float>(static_cast<const std::int8_t*>(pages)[off]) * scale;
    } else if constexpr (kMode == 2) {
        const float scale = __half2float(
            scales[cache_scale_offset(d / kQuantGroup, token_in_page, kv_head, physical_page,
                                      kv_heads)]);
        const std::uint8_t packed =
            static_cast<const std::uint8_t*>(
                pages)[cache_i4_code_offset(d / 2, token_in_page, kv_head, physical_page, kv_heads)];
        const unsigned nib = (d & 1) != 0 ? (packed >> 4) : (packed & 0x0Fu);
        const int code     = static_cast<int>(nib ^ 0x08u) - 8;
        return static_cast<float>(code) * scale;
    } else {
        const std::int64_t off = cache_offset(d, token_in_page, kv_head, physical_page, kv_heads);
        return bf16_to_float(static_cast<const std::uint16_t*>(pages)[off]);
    }
}

template <int kMode>
__device__ __forceinline__ std::uint16_t load_kv_bf16(const void* pages, const __half* scales, int d,
                                                     int token_in_page, int kv_head,
                                                     int physical_page, int kv_heads) {
    if constexpr (kMode == 0) {
        return static_cast<const std::uint16_t*>(
            pages)[cache_offset(d, token_in_page, kv_head, physical_page, kv_heads)];
    } else {
        return float_to_bf16_rne(load_kv_float<kMode>(pages, scales, d, token_in_page, kv_head,
                                                      physical_page, kv_heads));
    }
}

template <int kMode>
__device__ __forceinline__ void gqa_stage_key_quarter(
    const void* __restrict__ pages, const __half* __restrict__ scales,
    std::uint16_t* __restrict__ dst16, int d0, int token_in_page, int kv_head,
    int physical_page, int kv_heads) {
    constexpr int kQtrDims = 64;
    std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(dst16);
    if constexpr (kMode == 2) {
        const float scale = __half2float(
            scales[cache_scale_offset(d0 / kQuantGroup, token_in_page, kv_head, physical_page,
                                      kv_heads)]);
        const std::uint8_t* src = static_cast<const std::uint8_t*>(pages) +
            cache_i4_code_offset(d0 / 2, token_in_page, kv_head, physical_page, kv_heads);
        gqa_i4_quarter_emit(src, scale, [&](int j, std::uint32_t rlo, std::uint32_t rhi) {
            dst[j] = __builtin_amdgcn_perm(rhi, rlo, 0x07060302U);
        });
    } else if constexpr (kMode == 1) {
        const float scale = __half2float(
            scales[cache_scale_offset(d0 / kQuantGroup, token_in_page, kv_head, physical_page,
                                      kv_heads)]);
        const std::int8_t* src =
            static_cast<const std::int8_t*>(pages) +
            cache_offset(d0, token_in_page, kv_head, physical_page, kv_heads);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const U32x4 c = *reinterpret_cast<const U32x4*>(src + v * 16);
            std::uint32_t lo = 0;
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const std::uint8_t u = static_cast<std::uint8_t>(c[b / 4] >> ((b % 4) * 8));
                const float val =
                    static_cast<float>(*reinterpret_cast<const std::int8_t*>(&u)) * scale;
                const std::uint16_t bf = float_to_bf16_rne(val);
                if ((b & 1) == 0) {
                    lo = bf;
                } else {
                    dst[v * 8 + b / 2] = static_cast<std::uint32_t>(bf) << 16 | lo;
                }
            }
        }
    } else {
        const std::uint16_t* src = static_cast<const std::uint16_t*>(pages) +
            cache_offset(d0, token_in_page, kv_head, physical_page, kv_heads);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const U32x4 c = *reinterpret_cast<const U32x4*>(src + v * 8);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const std::uint16_t a = static_cast<std::uint16_t>(c[w] & 0xffffu);
                const std::uint16_t b16 = static_cast<std::uint16_t>(c[w] >> 16);
                dst[v * 4 + w] =
                    static_cast<std::uint32_t>(float_to_bf16_rne(bf16_to_float(b16))) << 16 |
                    float_to_bf16_rne(bf16_to_float(a));
            }
        }
    }
}

template <int kMode>
__device__ __forceinline__ void gqa_stage_v_transposed_quarter(
    const void* __restrict__ pages, const __half* __restrict__ scales,
    std::uint16_t* __restrict__ kv_shared, int d0, int token_in_page, int kv_head,
    int physical_page, int kv_heads, int key, int kKeyCols) {
    if constexpr (kMode == 2) {
        const float scale = __half2float(
            scales[cache_scale_offset(d0 / kQuantGroup, token_in_page, kv_head, physical_page,
                                      kv_heads)]);
        const std::uint8_t* src = static_cast<const std::uint8_t*>(pages) +
            cache_i4_code_offset(d0 / 2, token_in_page, kv_head, physical_page, kv_heads);
        gqa_i4_quarter_emit(src, scale, [&](int j, std::uint32_t rlo, std::uint32_t rhi) {
            kv_shared[(d0 + j * 2 + 0) * kKeyCols + key] = static_cast<std::uint16_t>(rlo >> 16);
            kv_shared[(d0 + j * 2 + 1) * kKeyCols + key] = static_cast<std::uint16_t>(rhi >> 16);
        });
    } else if constexpr (kMode == 1) {
        const float scale = __half2float(
            scales[cache_scale_offset(d0 / kQuantGroup, token_in_page, kv_head, physical_page,
                                      kv_heads)]);
        const std::int8_t* src =
            static_cast<const std::int8_t*>(pages) +
            cache_offset(d0, token_in_page, kv_head, physical_page, kv_heads);
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const U32x4 c = *reinterpret_cast<const U32x4*>(src + v * 16);
#pragma unroll
            for (int b = 0; b < 16; ++b) {
                const std::uint8_t u = static_cast<std::uint8_t>(c[b / 4] >> ((b % 4) * 8));
                const float val =
                    static_cast<float>(*reinterpret_cast<const std::int8_t*>(&u)) * scale;
                kv_shared[(d0 + v * 16 + b) * kKeyCols + key] = float_to_bf16_rne(val);
            }
        }
    } else {
        const std::uint16_t* src = static_cast<const std::uint16_t*>(pages) +
            cache_offset(d0, token_in_page, kv_head, physical_page, kv_heads);
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const U32x4 c = *reinterpret_cast<const U32x4*>(src + v * 8);
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const std::uint16_t a = static_cast<std::uint16_t>(c[w] & 0xffffu);
                const std::uint16_t b16 = static_cast<std::uint16_t>(c[w] >> 16);
                kv_shared[(d0 + v * 8 + w * 2 + 0) * kKeyCols + key] =
                    float_to_bf16_rne(bf16_to_float(a));
                kv_shared[(d0 + v * 8 + w * 2 + 1) * kKeyCols + key] =
                    float_to_bf16_rne(bf16_to_float(b16));
            }
        }
    }
}

__device__ __forceinline__
int physical_page_for(
    const std::int32_t* block_tables,
    int logical_pages,
    int table_row,
    int position)
{
    const int logical_page = position / PAGE;

    return block_tables[
        logical_page +
        logical_pages * table_row];
}

__global__
void append_current_kv_kernel(
    const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v,
    const std::int32_t* __restrict__ position,
    const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables,
    int logical_pages,
    std::uint16_t* __restrict__ k_pages,
    std::uint16_t* __restrict__ v_pages,
    int kv_heads)
{
    const int i =
        static_cast<int>(blockIdx.x) *
            static_cast<int>(blockDim.x)
        + static_cast<int>(threadIdx.x);

    const int n = HD * kv_heads;
    if (i >= n)
        return;

    const int kv_head = i / HD;
    const int d = i - kv_head * HD;

    const int pos = position[0];
    const int table_row = table_rows[0];

    const int physical_page =
        physical_page_for(
            block_tables,
            logical_pages,
            table_row,
            pos);

    const int slot = pos % PAGE;

    const std::int64_t dst =
        cache_offset(
            d,
            slot,
            kv_head,
            physical_page,
            kv_heads);

    const std::int64_t src =
        static_cast<std::int64_t>(kv_head) * HD + d;

    k_pages[dst] = k[src];
    v_pages[dst] = v[src];
}

template <int kMode>
__global__ void gqa_decode_t1_kernel(
    const std::uint16_t* __restrict__ q, const std::int32_t* __restrict__ position,
    const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ block_tables,
    int logical_pages, const void* __restrict__ k_pages, const void* __restrict__ v_pages,
    const __half* __restrict__ k_scales, const __half* __restrict__ v_scales, int q_heads,
    int kv_heads, float scale, std::uint16_t* __restrict__ out) {
    const int qh = static_cast<int>(blockIdx.x);
    const int d  = static_cast<int>(threadIdx.x);
    if (qh >= q_heads || d >= HD) { return; }

    const int group_size = q_heads / kv_heads;
    const int kvh        = qh / group_size;
    const int last_pos   = position[0];
    const int table_row  = table_rows == nullptr ? 0 : table_rows[0];
    const float qv       = bf16_to_float(q[static_cast<std::int64_t>(qh) * HD + d]);

    __shared__ float reduction[HD];
    __shared__ float alpha_shared;
    __shared__ float beta_shared;
    __shared__ float norm_shared;
    __shared__ float max_shared;

    float acc = 0.0f;
    if (d == 0) {
        max_shared  = -INFINITY;
        norm_shared = 0.0f;
    }
    __syncthreads();

    for (int key_pos = 0; key_pos <= last_pos; ++key_pos) {
        const int physical_page =
            physical_page_for(block_tables, logical_pages, table_row, key_pos);
        const int slot = key_pos % PAGE;
        const float kval =
            load_kv_float<kMode>(k_pages, k_scales, d, slot, kvh, physical_page, kv_heads);
        reduction[d] = qv * kval;
        __syncthreads();
        for (int stride = HD / 2; stride > 0; stride >>= 1) {
            if (d < stride) { reduction[d] += reduction[d + stride]; }
            __syncthreads();
        }
        if (d == 0) {
            const float score   = reduction[0] * scale;
            const float old_max = max_shared;
            const float new_max = fmaxf(old_max, score);
            const float alpha   = old_max == -INFINITY ? 0.0f : expf(old_max - new_max);
            const float beta    = expf(score - new_max);
            alpha_shared        = alpha;
            beta_shared         = beta;
            norm_shared         = norm_shared * alpha + beta;
            max_shared          = new_max;
        }
        __syncthreads();
        const float vv =
            load_kv_float<kMode>(v_pages, v_scales, d, slot, kvh, physical_page, kv_heads);
        acc = acc * alpha_shared + vv * beta_shared;
        __syncthreads();
    }

    out[static_cast<std::int64_t>(qh) * HD + d] = float_to_bf16_rne(acc / norm_shared);
}

__device__ __forceinline__ bool column_is_padding(const std::int32_t* valid_columns, int token) {
    return valid_columns != nullptr && token >= valid_columns[0];
}

__global__ void append_prompt_kv_kernel(
    const std::uint16_t* __restrict__ k,
    const std::uint16_t* __restrict__ v,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables,
    int logical_pages,
    std::uint16_t* __restrict__ k_pages,
    std::uint16_t* __restrict__ v_pages,
    int kv_heads,
    int column_begin,
    int width,
    const std::int32_t* __restrict__ valid_columns) {
    const std::int64_t item = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t per_token = static_cast<std::int64_t>(HD) * kv_heads;
    if (item >= static_cast<std::int64_t>(width) * per_token) { return; }
    const int local_token = static_cast<int>(item / per_token);
    const int element = static_cast<int>(item - static_cast<std::int64_t>(local_token) * per_token);
    const int token = column_begin + local_token;
    if (column_is_padding(valid_columns, token)) { return; }
    const int kv_head = element / HD;
    const int d = element - kv_head * HD;
    const int position = positions[token];
    const int physical_page = physical_page_for(
        block_tables, logical_pages, table_rows[0], position);
    const std::int64_t dst = cache_offset(d, position % PAGE, kv_head, physical_page, kv_heads);
    const std::int64_t src = static_cast<std::int64_t>(token) * per_token + kv_head * HD + d;
    k_pages[dst] = k[src];
    v_pages[dst] = v[src];
}

__device__ __forceinline__ std::int8_t quantize_i8(float x, float inv_scale) {
    const float q = nearbyintf(x * inv_scale);
    const float clamped = fminf(127.0f, fmaxf(-127.0f, q));
    return static_cast<std::int8_t>(clamped);
}

__global__ void append_prompt_kv_i8_kernel(
    const std::uint16_t* __restrict__ k, const std::uint16_t* __restrict__ v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables, int logical_pages,
    std::int8_t* __restrict__ k_pages, std::int8_t* __restrict__ v_pages,
    __half* __restrict__ k_scales, __half* __restrict__ v_scales, int kv_heads, int column_begin,
    int width, const std::int32_t* __restrict__ valid_columns) {
    const int group       = static_cast<int>(blockIdx.x);
    const int kv_head     = static_cast<int>(blockIdx.y);
    const int local_token = static_cast<int>(blockIdx.z);
    const int lane        = static_cast<int>(threadIdx.x);
    if (group >= kQuantGroups || kv_head >= kv_heads || local_token >= width ||
        lane >= kQuantGroup) {
        return;
    }
    if (column_is_padding(valid_columns, column_begin + local_token)) { return; }

    const int d     = group * kQuantGroup + lane;
    const int token = column_begin + local_token;
    const std::int64_t src =
        static_cast<std::int64_t>(token) * HD * kv_heads + kv_head * HD + d;
    const float k_value = bf16_to_float(k[src]);
    const float v_value = bf16_to_float(v[src]);

    __shared__ float k_abs[kQuantGroup];
    __shared__ float v_abs[kQuantGroup];
    k_abs[lane] = fabsf(k_value);
    v_abs[lane] = fabsf(v_value);
    __syncthreads();
    for (int stride = kQuantGroup / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            k_abs[lane] = fmaxf(k_abs[lane], k_abs[lane + stride]);
            v_abs[lane] = fmaxf(v_abs[lane], v_abs[lane + stride]);
        }
        __syncthreads();
    }

    const __half k_scale_half = __float2half(k_abs[0] / 127.0f);
    const __half v_scale_half = __float2half(v_abs[0] / 127.0f);
    const float k_scale       = __half2float(k_scale_half);
    const float v_scale       = __half2float(v_scale_half);
    const float k_inv         = k_scale == 0.0f ? 0.0f : 1.0f / k_scale;
    const float v_inv         = v_scale == 0.0f ? 0.0f : 1.0f / v_scale;

    const int position      = positions[token];
    const int physical_page = physical_page_for(block_tables, logical_pages, table_rows[0],
                                                position);
    const int slot          = position % PAGE;
    const std::int64_t dst  = cache_offset(d, slot, kv_head, physical_page, kv_heads);
    k_pages[dst]            = k_scale == 0.0f ? 0 : quantize_i8(k_value, k_inv);
    v_pages[dst]            = v_scale == 0.0f ? 0 : quantize_i8(v_value, v_inv);
    if (lane == 0) {
        const std::int64_t scale_dst =
            cache_scale_offset(group, slot, kv_head, physical_page, kv_heads);
        k_scales[scale_dst] = k_scale_half;
        v_scales[scale_dst] = v_scale_half;
    }
}

__device__ __forceinline__ std::int8_t quantize_i4(float x, float inv_scale) {
    if (inv_scale == 0.0f) { return 0; }
    const float q = nearbyintf(x * inv_scale);
    return static_cast<std::int8_t>(fminf(7.0f, fmaxf(-7.0f, q)));
}

__device__ __forceinline__ std::uint8_t pack_i4_pair(std::int8_t lo, std::int8_t hi) {
    return static_cast<std::uint8_t>((static_cast<unsigned>(hi) & 0x0Fu) << 4 |
                                     (static_cast<unsigned>(lo) & 0x0Fu));
}

__global__ void append_prompt_kv_i4_kernel(
    const std::uint16_t* __restrict__ k, const std::uint16_t* __restrict__ v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables, int logical_pages,
    std::uint8_t* __restrict__ k_pages, std::uint8_t* __restrict__ v_pages,
    __half* __restrict__ k_scales, __half* __restrict__ v_scales, int kv_heads, int column_begin,
    int width, const std::int32_t* __restrict__ valid_columns) {
    const int group       = static_cast<int>(blockIdx.x);
    const int kv_head     = static_cast<int>(blockIdx.y);
    const int local_token = static_cast<int>(blockIdx.z);
    const int lane        = static_cast<int>(threadIdx.x);
    if (group >= kQuantGroups || kv_head >= kv_heads || local_token >= width ||
        lane >= kQuantGroup) {
        return;
    }
    if (column_is_padding(valid_columns, column_begin + local_token)) { return; }

    const int d     = group * kQuantGroup + lane;
    const int token = column_begin + local_token;
    const std::int64_t src =
        static_cast<std::int64_t>(token) * HD * kv_heads + kv_head * HD + d;
    const float k_value = bf16_to_float(k[src]);
    const float v_value = bf16_to_float(v[src]);

    __shared__ float k_abs[kQuantGroup];
    __shared__ float v_abs[kQuantGroup];
    __shared__ std::int8_t k_codes[kQuantGroup];
    __shared__ std::int8_t v_codes[kQuantGroup];
    k_abs[lane] = fabsf(k_value);
    v_abs[lane] = fabsf(v_value);
    __syncthreads();
    for (int stride = kQuantGroup / 2; stride > 0; stride >>= 1) {
        if (lane < stride) {
            k_abs[lane] = fmaxf(k_abs[lane], k_abs[lane + stride]);
            v_abs[lane] = fmaxf(v_abs[lane], v_abs[lane + stride]);
        }
        __syncthreads();
    }

    const __half k_scale_half = __float2half(k_abs[0] / 7.0f);
    const __half v_scale_half = __float2half(v_abs[0] / 7.0f);
    const float k_scale       = __half2float(k_scale_half);
    const float v_scale       = __half2float(v_scale_half);
    const float k_inv         = k_scale == 0.0f ? 0.0f : 1.0f / k_scale;
    const float v_inv         = v_scale == 0.0f ? 0.0f : 1.0f / v_scale;
    k_codes[lane]             = quantize_i4(k_value, k_inv);
    v_codes[lane]             = quantize_i4(v_value, v_inv);
    __syncthreads();

    const int position      = positions[token];
    const int physical_page = physical_page_for(block_tables, logical_pages, table_rows[0],
                                                position);
    const int slot          = position % PAGE;
    if ((lane & 1) == 0) {
        const int byte_index = d / 2;
        const std::int64_t dst =
            cache_i4_code_offset(byte_index, slot, kv_head, physical_page, kv_heads);
        k_pages[dst] = pack_i4_pair(k_codes[lane], k_codes[lane + 1]);
        v_pages[dst] = pack_i4_pair(v_codes[lane], v_codes[lane + 1]);
    }
    if (lane == 0) {
        const std::int64_t scale_dst =
            cache_scale_offset(group, slot, kv_head, physical_page, kv_heads);
        k_scales[scale_dst] = k_scale_half;
        v_scales[scale_dst] = v_scale_half;
    }
}

template <int kMode>
__launch_bounds__(256, 1) __global__ void gqa_prefill_wmma_kernel(
    const std::uint16_t* __restrict__ q,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables,
    int logical_pages,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    int q_heads,
    int kv_heads,
    float scale,
    std::uint16_t* __restrict__ out,
    int tokens,
    int column_begin,
    int width,
    int n_split,
    float* __restrict__ part_acc,
    float* __restrict__ part_ml) {
    constexpr int kQueryRows = 32;
    constexpr int kKeyCols = 64;
    __shared__ __align__(16) std::uint16_t q_shared[kQueryRows * HD];
    __shared__ __align__(16) std::uint16_t kv_shared[kKeyCols * HD];
    __shared__ float scores[kQueryRows * kKeyCols];
    __shared__ __align__(16) std::uint16_t probabilities[kQueryRows * kKeyCols];
    __shared__ float running_m[kQueryRows];
    __shared__ float running_l[kQueryRows];
    __shared__ float block_alpha[kQueryRows];
    __shared__ int query_positions[kQueryRows];
    __shared__ int max_query_position;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int q_head = static_cast<int>(blockIdx.y);
    const int kv_head = q_head / (q_heads / kv_heads);
    const int query0 = column_begin + static_cast<int>(blockIdx.x) * kQueryRows;
    const int query_end = column_begin + width;

    for (int item = tid; item < kQueryRows * HD; item += 256) {
        const int row = item / HD;
        const int d = item - row * HD;
        const int token = query0 + row;
        q_shared[item] = token < query_end
            ? q[static_cast<std::int64_t>(token) * q_heads * HD + q_head * HD + d]
            : 0;
    }
    if (tid < kQueryRows) {
        const int token = query0 + tid;
        query_positions[tid] = token < query_end ? positions[token] : -1;
        running_m[tid] = -INFINITY;
        running_l[tid] = 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int maximum = -1;
        for (int row = 0; row < kQueryRows; ++row) {
            maximum = max(maximum, query_positions[row]);
        }
        max_query_position = maximum;
    }
    __syncthreads();

    F32x8 output_accum[4] = {};
    const int q_block = wave / 4;
    const int q_row_base = q_block * 16;
    const int q_row = q_row_base + (lane & 15);
    Bf16x8 q_frag[16];
    for (int step = 0; step < 16; ++step) {
        const int fragment_d = step * 16 + (lane >> 4) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            q_frag[step][i] = static_cast<short>(q_shared[q_row * HD + fragment_d + i]);
        }
    }

    const int key_blocks = (max_query_position + kKeyCols) / kKeyCols;
    const int spb   = (key_blocks + n_split - 1) / n_split;
    const int kb_lo = static_cast<int>(blockIdx.z) * spb;
    const int kb_hi = kb_lo >= key_blocks
        ? kb_lo
        : (kb_lo + spb < key_blocks ? kb_lo + spb : key_blocks);
    for (int key_block = kb_lo; key_block < kb_hi; ++key_block) {
        const int key0 = key_block * kKeyCols;
        const int physical_page = (key0 / PAGE) < logical_pages
            ? physical_page_for(block_tables, logical_pages, table_rows[0], key0)
            : -1;

        {
            const int key = tid / 4;
            const int d0 = (tid % 4) * 64;
            const int position = key0 + key;
            if (physical_page >= 0 && position <= max_query_position) {
                gqa_stage_key_quarter<kMode>(k_pages, k_scales, &kv_shared[key * HD + d0], d0,
                                             position % PAGE, kv_head, physical_page, kv_heads);
            } else {
                std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(&kv_shared[key * HD + d0]);
#pragma unroll
                for (int w = 0; w < 32; ++w) { dst[w] = 0; }
            }
        }
        __syncthreads();

        {
            const int key_block_col = wave % 4;
            const int key_base = key_block_col * 16;
            F32x8 score_accum = {};
            for (int step = 0; step < 16; ++step) {
                Bf16x8 b;
                const int fragment_d = step * 16 + (lane >> 4) * 8;
                const int key = key_base + (lane & 15);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    b[i] = static_cast<short>(kv_shared[key * HD + fragment_d + i]);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                score_accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    q_frag[step], b, score_accum);
#endif
            }
            const int key = key_base + (lane & 15);
            const int q_row0 = q_row_base + (lane >> 4) * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q_row_cur = q_row0 + i;
                const int key_position = key0 + key;
                scores[q_row_cur * kKeyCols + key] =
                    query_positions[q_row_cur] >= key_position ? score_accum[i] * scale : -INFINITY;
            }
        }
        __syncthreads();

        if (tid < kQueryRows) {
            const int row = tid;
            float block_max = -INFINITY;
            for (int key = 0; key < kKeyCols; ++key) {
                block_max = fmaxf(block_max, scores[row * kKeyCols + key]);
            }
            const float old_m = running_m[row];
            const float new_m = fmaxf(old_m, block_max);
            const float alpha = old_m == -INFINITY ? 0.0f : expf(old_m - new_m);
            float block_sum = 0.0f;
            for (int key = 0; key < kKeyCols; ++key) {
                const float score = scores[row * kKeyCols + key];
                const float p = score == -INFINITY ? 0.0f : expf(score - new_m);
                probabilities[row * kKeyCols + key] = float_to_bf16_rne(p);
                block_sum += p;
            }
            block_alpha[row] = alpha;
            running_m[row] = new_m;
            running_l[row] = running_l[row] * alpha + block_sum;
        }
        __syncthreads();

        {
            const int key = tid / 4;
            const int d0 = (tid % 4) * 64;
            const int position = key0 + key;
            if (physical_page >= 0 && position <= max_query_position) {
                gqa_stage_v_transposed_quarter<kMode>(
                    v_pages, v_scales, kv_shared, d0, position % PAGE, kv_head,
                    physical_page, kv_heads, key, kKeyCols);
            } else {
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    kv_shared[(d0 + i) * kKeyCols + key] = 0;
                }
            }
        }
        __syncthreads();

        F32x8 block_accum[4] = {};
        const int d_base0 = (wave * 2 + 0) * 16 + (lane & 15);
        const int d_base1 = (wave * 2 + 1) * 16 + (lane & 15);
        const int q_row_base0 = 0 * 16 + (lane & 15);
        const int q_row_base1 = 1 * 16 + (lane & 15);
        for (int key_step = 0; key_step < kKeyCols; key_step += 16) {
            const int fragment_key = key_step + (lane >> 4) * 8;
            Bf16x8 a0, a1, b0, b1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                a0[i] = static_cast<short>(probabilities[q_row_base0 * kKeyCols + fragment_key + i]);
                a1[i] = static_cast<short>(probabilities[q_row_base1 * kKeyCols + fragment_key + i]);
                b0[i] = static_cast<short>(kv_shared[d_base0 * kKeyCols + fragment_key + i]);
                b1[i] = static_cast<short>(kv_shared[d_base1 * kKeyCols + fragment_key + i]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            block_accum[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                a0, b0, block_accum[0]);
            block_accum[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                a1, b0, block_accum[1]);
            block_accum[2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                a0, b1, block_accum[2]);
            block_accum[3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                a1, b1, block_accum[3]);
#endif
        }
        const int q_sub = (lane >> 4) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            output_accum[0][i] = fmaf(output_accum[0][i], block_alpha[0 + q_sub + i], block_accum[0][i]);
            output_accum[1][i] = fmaf(output_accum[1][i], block_alpha[16 + q_sub + i], block_accum[1][i]);
            output_accum[2][i] = fmaf(output_accum[2][i], block_alpha[0 + q_sub + i], block_accum[2][i]);
            output_accum[3][i] = fmaf(output_accum[3][i], block_alpha[16 + q_sub + i], block_accum[3][i]);
        }
        __syncthreads();
    }

    const int d0 = (wave * 2 + 0) * 16 + (lane & 15);
    const int d1 = (wave * 2 + 1) * 16 + (lane & 15);
    const int q_sub = (lane >> 4) * 8;
    if (n_split == 1) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q_row0 = 0 + q_sub + i;
            const int token0 = query0 + q_row0;
            if (token0 < query_end) {
                out[static_cast<std::int64_t>(token0) * q_heads * HD + q_head * HD + d0] =
                    float_to_bf16_rne(output_accum[0][i] / running_l[q_row0]);
            }
            const int q_row1 = 16 + q_sub + i;
            const int token1 = query0 + q_row1;
            if (token1 < query_end) {
                out[static_cast<std::int64_t>(token1) * q_heads * HD + q_head * HD + d0] =
                    float_to_bf16_rne(output_accum[1][i] / running_l[q_row1]);
            }
            if (token0 < query_end) {
                out[static_cast<std::int64_t>(token0) * q_heads * HD + q_head * HD + d1] =
                    float_to_bf16_rne(output_accum[2][i] / running_l[q_row0]);
            }
            if (token1 < query_end) {
                out[static_cast<std::int64_t>(token1) * q_heads * HD + q_head * HD + d1] =
                    float_to_bf16_rne(output_accum[3][i] / running_l[q_row1]);
            }
        }
        return;
    }
    const int width_local = width;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q_row0 = 0 + q_sub + i;
        const int token0 = query0 + q_row0;
        const int q_row1 = 16 + q_sub + i;
        const int token1 = query0 + q_row1;
        if (token0 < query_end) {
            float* base0 = part_acc +
                (static_cast<std::int64_t>(blockIdx.z) * width_local + (token0 - column_begin)) *
                    (q_heads * HD) +
                q_head * HD;
            base0[d0] = output_accum[0][i];
            base0[d1] = output_accum[2][i];
        }
        if (token1 < query_end) {
            float* base1 = part_acc +
                (static_cast<std::int64_t>(blockIdx.z) * width_local + (token1 - column_begin)) *
                    (q_heads * HD) +
                q_head * HD;
            base1[d0] = output_accum[1][i];
            base1[d1] = output_accum[3][i];
        }
    }
    if (tid < kQueryRows) {
        const int token = query0 + tid;
        if (token < query_end) {
            float* dst = part_ml +
                (static_cast<std::int64_t>(blockIdx.z) * width_local + (token - column_begin)) *
                    (q_heads * 2) +
                q_head * 2;
            dst[0] = running_m[tid];
            dst[1] = running_l[tid];
        }
    }
}

#ifdef STARLIGHT_GQA_WMMA_ABLATE
__device__ int gqa_dbg_prefill_ablate = 0;
#endif
#ifdef STARLIGHT_GQA_PREFILL_MUTANT
__device__ int gqa_dbg_prefill_mutant = 0;
#endif

template <int kMode>
__launch_bounds__(256, 1) __global__ void gqa_prefill_grouped_wmma_kernel(
    const std::uint16_t* __restrict__ q,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables,
    int logical_pages,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    int q_heads,
    int kv_heads,
    float scale,
    std::uint16_t* __restrict__ out,
    int tokens,
    int column_begin,
    int width,
    int n_split,
    float* __restrict__ part_acc,
    float* __restrict__ part_ml) {
    constexpr int kQueryRows = 16;
    constexpr int kKeyCols = 64;
    constexpr int kQPerKv = 6;
#ifdef STARLIGHT_GQA_WMMA_ABLATE
    const int abl = gqa_dbg_prefill_ablate;
#else
    constexpr int abl = 0;
#endif
    __shared__ __align__(16) std::uint16_t kv_shared[kKeyCols * HD];
    __shared__ float scores[2 * kQueryRows * kKeyCols];
    __shared__ __align__(16) std::uint16_t probabilities[kQPerKv * kQueryRows * kKeyCols];
    __shared__ float running_m[kQPerKv * kQueryRows];
    __shared__ float running_l[kQPerKv * kQueryRows];
    __shared__ float block_alpha[kQPerKv * kQueryRows];
    __shared__ int query_positions[kQueryRows];
    __shared__ int max_query_position;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int q_head_base = kv_head * kQPerKv;
    const int query0 = column_begin + static_cast<int>(blockIdx.x) * kQueryRows;
    const int query_end = column_begin + width;

    if (tid < kQueryRows) {
        const int token = query0 + tid;
        query_positions[tid] = token < query_end ? positions[token] : -1;
    }
    if (tid < kQPerKv * kQueryRows) {
        running_m[tid] = -INFINITY;
        running_l[tid] = 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int maximum = -1;
        for (int row = 0; row < kQueryRows; ++row) {
            maximum = max(maximum, query_positions[row]);
        }
        max_query_position = maximum;
    }
    __syncthreads();

    F32x8 output_accum[kQPerKv][2] = {};

    const int key_blocks = (max_query_position + kKeyCols) / kKeyCols;
    const int spb = (key_blocks + n_split - 1) / n_split;
    const int kb_lo = static_cast<int>(blockIdx.z) * spb;
    const int kb_hi = kb_lo >= key_blocks
        ? kb_lo
        : (kb_lo + spb < key_blocks ? kb_lo + spb : key_blocks);

    for (int key_block = kb_lo; key_block < kb_hi; ++key_block) {
        const int key0 = key_block * kKeyCols;
        const int physical_page = (key0 / PAGE) < logical_pages
            ? physical_page_for(block_tables, logical_pages, table_rows[0], key0)
            : -1;

        if (abl != 1) {
            const int key = tid / 4;
            const int d0 = (tid % 4) * 64;
            const int position = key0 + key;
            if (physical_page >= 0 && position <= max_query_position) {
                gqa_stage_key_quarter<kMode>(k_pages, k_scales, &kv_shared[key * HD + d0], d0,
                                             position % PAGE, kv_head, physical_page, kv_heads);
            } else {
                std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(&kv_shared[key * HD + d0]);
#pragma unroll
                for (int w = 0; w < 32; ++w) { dst[w] = 0; }
            }
        }
        __syncthreads();

        const int q_subhead = wave / 4;
        const int key_block_col = wave % 4;
        const int key_base = key_block_col * 16;
        const int q_row = (lane & 15);
        const int token = query0 + q_row;
        const int q_row0 = (lane >> 4) * 8;
        const int key = key_base + (lane & 15);
        const int key_position = key0 + key;

#pragma unroll
        for (int pair = 0; pair < 3; ++pair) {
            const int qh_cur = pair * 2 + q_subhead;
            const int q_head_cur = q_head_base + qh_cur;

            Bf16x8 q_frag[16];
            for (int step = 0; step < 16; ++step) {
                const int fragment_d = step * 16 + (lane >> 4) * 8;
                if (token < query_end && abl != 6) {
                    const std::uint16_t* q_ptr = q +
                        static_cast<std::int64_t>(token) * q_heads * HD +
                        q_head_cur * HD + fragment_d;
                    *reinterpret_cast<U32x4*>(&q_frag[step]) =
                        *reinterpret_cast<const U32x4*>(q_ptr);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { q_frag[step][i] = 0; }
                }
            }

            F32x8 score_accum = {};
            if (abl != 2) {
                for (int step = 0; step < 16; ++step) {
                    Bf16x8 b;
                    const int fragment_d = step * 16 + (lane >> 4) * 8;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        b[i] = static_cast<short>(kv_shared[key * HD + fragment_d + i]);
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    score_accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        q_frag[step], b, score_accum);
#endif
                }
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q_row_cur = q_row0 + i;
                scores[(q_subhead * kQueryRows + q_row_cur) * kKeyCols + key] =
                    query_positions[q_row_cur] >= key_position ? score_accum[i] * scale : -INFINITY;
            }
            __syncthreads();

            if (tid < 32 && abl != 3) {
                const int sub = tid / 16;
                const int row = tid % 16;
                const int qh_sm = pair * 2 + sub;
                const float* s_row = &scores[(sub * kQueryRows + row) * kKeyCols];
                std::uint16_t* p_row = &probabilities[(qh_sm * kQueryRows + row) * kKeyCols];

                float block_max = -INFINITY;
                for (int k = 0; k < kKeyCols; ++k) {
                    block_max = fmaxf(block_max, s_row[k]);
                }
                const float old_m = running_m[qh_sm * kQueryRows + row];
                const float new_m = fmaxf(old_m, block_max);
                const float alpha = old_m == -INFINITY ? 0.0f : expf(old_m - new_m);
                float block_sum = 0.0f;
                for (int k = 0; k < kKeyCols; ++k) {
                    const float score = s_row[k];
                    const float p = score == -INFINITY ? 0.0f : expf(score - new_m);
                    p_row[k] = float_to_bf16_rne(p);
                    block_sum += p;
                }
                block_alpha[qh_sm * kQueryRows + row] = alpha;
                running_m[qh_sm * kQueryRows + row] = new_m;
                running_l[qh_sm * kQueryRows + row] = running_l[qh_sm * kQueryRows + row] * alpha + block_sum;
            }
            __syncthreads();
        }

        if (abl != 4) {
            const int key = tid / 4;
            const int d0 = (tid % 4) * 64;
            const int position = key0 + key;
            if (physical_page >= 0 && position <= max_query_position) {
                gqa_stage_v_transposed_quarter<kMode>(
                    v_pages, v_scales, kv_shared, d0, position % PAGE, kv_head,
                    physical_page, kv_heads, key, kKeyCols);
            } else {
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    kv_shared[(d0 + i) * kKeyCols + key] = 0;
                }
            }
        }
        __syncthreads();

        const int d_base0 = (wave * 2 + 0) * 16 + (lane & 15);
        const int d_base1 = (wave * 2 + 1) * 16 + (lane & 15);
        const int q_sub = (lane >> 4) * 8;
        const int q_row_base0 = (lane & 15);

        F32x8 block_accum[kQPerKv][2] = {};
        for (int key_step = 0; key_step < kKeyCols && abl != 5; key_step += 16) {
            const int fragment_key = key_step + (lane >> 4) * 8;
            Bf16x8 b0, b1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                b0[i] = static_cast<short>(kv_shared[d_base0 * kKeyCols + fragment_key + i]);
                b1[i] = static_cast<short>(kv_shared[d_base1 * kKeyCols + fragment_key + i]);
            }
#pragma unroll
            for (int qh = 0; qh < kQPerKv; ++qh) {
                const std::uint16_t* p_base = &probabilities[qh * kQueryRows * kKeyCols];
                Bf16x8 a;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    a[i] = static_cast<short>(p_base[q_row_base0 * kKeyCols + fragment_key + i]);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                block_accum[qh][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a, b0, block_accum[qh][0]);
                block_accum[qh][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a, b1, block_accum[qh][1]);
#endif
            }
        }

#pragma unroll
        for (int qh = 0; qh < kQPerKv; ++qh) {
            const float* alpha_qh = &block_alpha[qh * kQueryRows];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float a = alpha_qh[q_sub + i];
                output_accum[qh][0][i] = fmaf(output_accum[qh][0][i], a, block_accum[qh][0][i]);
                output_accum[qh][1][i] = fmaf(output_accum[qh][1][i], a, block_accum[qh][1][i]);
            }
        }
        __syncthreads();
    }

    const int d0 = (wave * 2 + 0) * 16 + (lane & 15);
    const int d1 = (wave * 2 + 1) * 16 + (lane & 15);
    const int q_sub = (lane >> 4) * 8;

    if (n_split == 1) {
#pragma unroll
        for (int qh = 0; qh < kQPerKv; ++qh) {
            const int q_head = q_head_base + qh;
            const float* l_qh = &running_l[qh * kQueryRows];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q_row0 = q_sub + i;
                const int token0 = query0 + q_row0;
                if (token0 < query_end) {
                    out[static_cast<std::int64_t>(token0) * q_heads * HD + q_head * HD + d0] =
                        float_to_bf16_rne(output_accum[qh][0][i] / l_qh[q_row0]);
                    out[static_cast<std::int64_t>(token0) * q_heads * HD + q_head * HD + d1] =
                        float_to_bf16_rne(output_accum[qh][1][i] / l_qh[q_row0]);
                }
            }
        }
        return;
    }

    const int width_local = width;
#pragma unroll
    for (int qh = 0; qh < kQPerKv; ++qh) {
        const int q_head = q_head_base + qh;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q_row0 = q_sub + i;
            const int token0 = query0 + q_row0;
            if (token0 < query_end) {
                float* base0 = part_acc +
                    (static_cast<std::int64_t>(blockIdx.z) * width_local + (token0 - column_begin)) *
                        (q_heads * HD) +
                    q_head * HD;
                base0[d0] = output_accum[qh][0][i];
                base0[d1] = output_accum[qh][1][i];
            }
        }
        if (tid < kQueryRows) {
            const int token = query0 + tid;
            if (token < query_end) {
                float* dst = part_ml +
                    (static_cast<std::int64_t>(blockIdx.z) * width_local + (token - column_begin)) *
                        (q_heads * 2) +
                    q_head * 2;
                dst[0] = running_m[qh * kQueryRows + tid];
                dst[1] = running_l[qh * kQueryRows + tid];
            }
        }
    }
}

__global__ void gqa_prefill_split_combine_kernel(
    const float* __restrict__ part_acc, const float* __restrict__ part_ml,
    std::uint16_t* __restrict__ out, int width, int column_begin, int q_heads, int n_split) {
    const int idx = static_cast<int>(blockIdx.x);
    const int head  = idx % q_heads;
    const int local = idx / q_heads;
    const int token = column_begin + local;
    float m = -INFINITY;
    for (int s = 0; s < n_split; ++s) {
        m = fmaxf(m, part_ml[(static_cast<std::int64_t>(s) * width + local) * q_heads * 2 +
                             head * 2 + 0]);
    }
    float w[8];
    float den = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        const float ms = part_ml[(static_cast<std::int64_t>(s) * width + local) * q_heads * 2 +
                                 head * 2 + 0];
        const float ls = part_ml[(static_cast<std::int64_t>(s) * width + local) * q_heads * 2 +
                                 head * 2 + 1];
        const float ws = ms == -INFINITY ? 0.0f : expf(ms - m);
        w[s] = ws;
        den  = fmaf(ls, ws, den);
    }
    const int d = static_cast<int>(threadIdx.x);
    float num = 0.0f;
    for (int s = 0; s < n_split; ++s) {
        const float acc =
            part_acc[(static_cast<std::int64_t>(s) * width + local) * q_heads * HD + head * HD + d];
        num = fmaf(acc, w[s], num);
    }
    out[static_cast<std::int64_t>(token) * q_heads * HD + head * HD + d] =
        float_to_bf16_rne(num / den);
}

namespace {
struct GqaPrefillSplitScratch {
    void* acc = nullptr;
    void* ml  = nullptr;
    std::size_t acc_bytes = 0;
    std::size_t ml_bytes  = 0;
};

GqaPrefillSplitScratch& gqa_prefill_split_scratch() {
    static GqaPrefillSplitScratch s;
    return s;
}

void gqa_prefill_split_scratch_ensure(std::size_t acc_bytes, std::size_t ml_bytes) {
    GqaPrefillSplitScratch& s = gqa_prefill_split_scratch();
    if (s.acc_bytes >= acc_bytes && s.ml_bytes >= ml_bytes) { return; }
    void* acc = nullptr;
    void* ml  = nullptr;
    STARLIGHT_GPU_CHECK(hipMalloc(&acc, acc_bytes));
    STARLIGHT_GPU_CHECK(hipMalloc(&ml, ml_bytes));
    s.acc = acc;
    s.ml  = ml;
    s.acc_bytes = acc_bytes;
    s.ml_bytes  = ml_bytes;
}

int gqa_prefill_split_count(int logical_pages) {
    static const int cap = [] {
        const char* v = std::getenv("STARLIGHT_HIP_PREFILL_SPLITS");
        if (v != nullptr && v[0] != '\0') {
            const int n = std::atoi(v);
            return n < 1 ? 1 : (n > 8 ? 8 : n);
        }
        return 4;
    }();
    if (cap <= 1) { return 1; }
    int n = (logical_pages + 127) / 128;
    return n < 1 ? 1 : (n > cap ? cap : n);
}
}

constexpr int kKeyTile       = 64;
constexpr int kMaxGroupSmallT = 6;
constexpr int kMaxSmallT      = 8;
constexpr int kQHeads        = 24;
constexpr int kKvHeads       = 4;

__device__ int gqa_dbg_splits = 0;
__device__ int gqa_dbg_ablate = 0;
__device__ int gqa_wmma_qkonly = 0;

__device__ __forceinline__ int gqa_hip_default_splits(int window) {
    if (gqa_dbg_splits > 0) { return gqa_dbg_splits > 128 ? 128 : gqa_dbg_splits; }
    constexpr int kMinSplits = 4;
    constexpr int kMaxSplits = 64;
    int splits = (window + 63) / 64;
    if (splits < kMinSplits) { splits = kMinSplits; }
    if (splits > kMaxSplits) { splits = kMaxSplits; }
    return splits;
}

__device__ __forceinline__ std::int64_t gqa_q_index(int q_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(HD) *
               (static_cast<std::int64_t>(q_head) + static_cast<std::int64_t>(kQHeads) * token);
}

__device__ __forceinline__ std::int64_t gqa_partial_acc_index(int q_head, int d, int token,
                                                              int split, int tokens) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(HD) *
               (static_cast<std::int64_t>(q_head) +
                static_cast<std::int64_t>(kQHeads) *
                    (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(tokens) * split));
}

__device__ __forceinline__ std::int64_t gqa_partial_stat_index(int q_head, int token, int split,
                                                               int tokens) {
    return static_cast<std::int64_t>(q_head) +
           static_cast<std::int64_t>(kQHeads) *
               (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(tokens) * split);
}

template <int kMode>
__global__ __launch_bounds__(256, 1) void gqa_small_t_partial_kernel_ref(
    const std::uint16_t* __restrict__ q, const std::int32_t* __restrict__ pos,
    const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ block_tables,
    int logical_pages, const void* __restrict__ k_pages, const void* __restrict__ v_pages,
    const __half* __restrict__ k_scales, const __half* __restrict__ v_scales, float scale,
    int tokens, int full_width, int column_begin, int logical_capacity, int split_count,
    const std::int32_t* valid_columns, std::uint16_t* __restrict__ partial_acc,
    float* __restrict__ partial_m, float* __restrict__ partial_l) {
    const int qh    = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int batch = static_cast<int>(blockIdx.z);
    const int tid   = static_cast<int>(threadIdx.x);
    if (qh >= kQHeads || tokens < 1 || tokens > kMaxSmallT) { return; }

    const int kvh = qh / (kQHeads / kKvHeads);
    pos += column_begin + batch * full_width;
    q += static_cast<std::int64_t>(HD) * kQHeads * (column_begin + batch * full_width);
    const std::int64_t batch_partial =
        static_cast<std::int64_t>(batch) * HD * kQHeads * tokens * split_count;
    const std::int64_t batch_stat =
        static_cast<std::int64_t>(batch) * kQHeads * tokens * split_count;
    partial_acc += batch_partial;
    partial_m += batch_stat;
    partial_l += batch_stat;

    int valid_tokens = tokens;
    if (valid_columns != nullptr) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }

    auto write_neutral = [&]() {
        for (int token = tid; token < tokens; token += 256) {
            partial_m[gqa_partial_stat_index(qh, token, split, tokens)] = -INFINITY;
            partial_l[gqa_partial_stat_index(qh, token, split, tokens)] = 0.0f;
        }
        for (int idx = tid; idx < tokens * HD; idx += 256) {
            const int token = idx / HD;
            const int d     = idx - token * HD;
            partial_acc[gqa_partial_acc_index(qh, d, token, split, tokens)] = 0;
        }
    };

    if (valid_tokens == 0) {
        write_neutral();
        return;
    }

    const int last_pos = pos[valid_tokens - 1];
    if (pos[0] < 0 || last_pos < 0 || last_pos >= logical_capacity) {
        write_neutral();
        return;
    }

    const int window     = last_pos + 1;
    int active_splits    = gqa_hip_default_splits(window);
    active_splits        = active_splits < split_count ? active_splits : split_count;
    if (split >= active_splits) { return; }

    const int logical_tiles = (window + kKeyTile - 1) / kKeyTile;
    const bool tile_split   = logical_tiles >= active_splits;
    const int units =
        tile_split ? (logical_tiles + active_splits - 1) / active_splits
                   : (window + active_splits - 1) / active_splits;
    const int unit          = tile_split ? kKeyTile : 1;
    const int split_start   = split * units * unit;
    const int split_limit   = split_start + units * unit;
    const int split_end     = split_limit < window ? split_limit : window;
    if (split_start >= split_end) {
        write_neutral();
        return;
    }

    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    __shared__ __align__(16) std::uint16_t q_s[kMaxSmallT * HD];
    __shared__ __align__(16) std::uint16_t kv_s[kKeyTile * HD];
    __shared__ float scores[kMaxSmallT * kKeyTile];
    __shared__ float alpha_s[kMaxSmallT];
    __shared__ int qpos_s[kMaxSmallT];
    __shared__ int page_s[kKeyTile];

    for (int token = 0; token < tokens; ++token) {
        const std::uint16_t value =
            token < valid_tokens ? q[gqa_q_index(qh, tid, token)] : 0;
        q_s[token * HD + tid] = value;
        if (tid == 0) { qpos_s[token] = token < valid_tokens ? pos[token] : -1; }
    }
    __syncthreads();

    float acc[kMaxSmallT];
    float running_m[kMaxSmallT];
    float running_l[kMaxSmallT];
#pragma unroll
    for (int token = 0; token < kMaxSmallT; ++token) {
        acc[token]       = 0.0f;
        running_m[token] = -INFINITY;
        running_l[token] = 0.0f;
    }

    for (int key0 = split_start; key0 < split_end; key0 += kKeyTile) {
        const int tile_n = split_end - key0 < kKeyTile ? split_end - key0 : kKeyTile;
        for (int key = tid; key < kKeyTile; key += 256) {
            page_s[key] = key < tile_n
                              ? physical_page_for(block_tables, logical_pages, table_row,
                                                  key0 + key)
                              : -1;
        }
        __syncthreads();
        for (int item = tid; item < kKeyTile * HD; item += 256) {
            const int key = item / HD;
            const int d   = item - key * HD;
            std::uint16_t value = 0;
            if (key < tile_n && page_s[key] >= 0) {
                const int position = key0 + key;
                const float v = load_kv_float<kMode>(k_pages, k_scales, d, position % PAGE, kvh,
                                                     page_s[key], kKvHeads);
                value = float_to_bf16_rne(v);
            }
            kv_s[item] = value;
        }
        __syncthreads();

        if (tid < tile_n) {
#pragma unroll
            for (int token = 0; token < kMaxSmallT; ++token) {
                if (token >= tokens) { break; }
                float dot = 0.0f;
#pragma unroll 16
                for (int d = 0; d < HD; ++d) {
                    dot = fmaf(bf16_to_float(q_s[token * HD + d]),
                               bf16_to_float(kv_s[tid * HD + d]), dot);
                }
                const int key_position = key0 + tid;
                const bool visible     = qpos_s[token] >= key_position;
                scores[token * kKeyTile + tid] = visible ? dot * scale : -INFINITY;
            }
        }
        __syncthreads();

        if (tid < tokens) {
            float block_max = -INFINITY;
            for (int key = 0; key < tile_n; ++key) {
                block_max = fmaxf(block_max, scores[tid * kKeyTile + key]);
            }
            const float old_m = running_m[tid];
            const float new_m = fmaxf(old_m, block_max);
            const float alpha = old_m == -INFINITY ? 0.0f : expf(old_m - new_m);
            float block_sum   = 0.0f;
            for (int key = 0; key < tile_n; ++key) {
                const float score = scores[tid * kKeyTile + key];
                const float p     = score == -INFINITY ? 0.0f : expf(score - new_m);
                scores[tid * kKeyTile + key] = p;
                block_sum += p;
            }
            for (int key = tile_n; key < kKeyTile; ++key) { scores[tid * kKeyTile + key] = 0.0f; }
            alpha_s[tid]       = alpha;
            running_m[tid]     = new_m;
            running_l[tid]     = running_l[tid] * alpha + block_sum;
        }
        __syncthreads();

        for (int item = tid; item < kKeyTile * HD; item += 256) {
            const int key = item / HD;
            const int d   = item - key * HD;
            std::uint16_t value = 0;
            if (key < tile_n && page_s[key] >= 0) {
                const int position = key0 + key;
                const float v = load_kv_float<kMode>(v_pages, v_scales, d, position % PAGE, kvh,
                                                     page_s[key], kKvHeads);
                value = float_to_bf16_rne(v);
            }
            kv_s[item] = value;
        }
        __syncthreads();

        const int d = tid;
#pragma unroll
        for (int token = 0; token < kMaxSmallT; ++token) {
            if (token >= tokens) { break; }
            float weighted = 0.0f;
            for (int key = 0; key < tile_n; ++key) {
                weighted = fmaf(scores[token * kKeyTile + key],
                                bf16_to_float(kv_s[key * HD + d]), weighted);
            }
            acc[token] = fmaf(acc[token], alpha_s[token], weighted);
        }
        __syncthreads();
    }

    if (tid < tokens) {
        partial_m[gqa_partial_stat_index(qh, tid, split, tokens)] = running_m[tid];
        partial_l[gqa_partial_stat_index(qh, tid, split, tokens)] = running_l[tid];
    }
    const int d = tid;
#pragma unroll
    for (int token = 0; token < kMaxSmallT; ++token) {
        if (token >= tokens) { break; }
        partial_acc[gqa_partial_acc_index(qh, d, token, split, tokens)] =
            float_to_bf16_rne(acc[token]);
    }
}

template <int kMode>
__launch_bounds__(256, 1) __global__ void gqa_small_t_partial_kernel(
    const std::uint16_t* __restrict__ q, const std::int32_t* __restrict__ pos,
    const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ block_tables,
    int logical_pages, const void* __restrict__ k_pages, const void* __restrict__ v_pages,
    const __half* __restrict__ k_scales, const __half* __restrict__ v_scales, float scale,
    int tokens, int full_width, int column_begin, int logical_capacity, int split_count,
    const std::int32_t* valid_columns, std::uint16_t* __restrict__ partial_acc,
    float* __restrict__ partial_m, float* __restrict__ partial_l) {
    const int kvh    = static_cast<int>(blockIdx.x);
    const int split  = static_cast<int>(blockIdx.y);
    const int batch  = static_cast<int>(blockIdx.z);
    const int tid    = static_cast<int>(threadIdx.x);
    if (kvh >= kKvHeads || tokens < 1 || tokens > kMaxGroupSmallT) { return; }
    const int ablate = gqa_dbg_ablate;

    constexpr int kGroup = kQHeads / kKvHeads;
    pos += column_begin + batch * full_width;
    q += static_cast<std::int64_t>(HD) * kQHeads * (column_begin + batch * full_width);
    const std::int64_t batch_partial =
        static_cast<std::int64_t>(batch) * HD * kQHeads * tokens * split_count;
    const std::int64_t batch_stat =
        static_cast<std::int64_t>(batch) * kQHeads * tokens * split_count;
    partial_acc += batch_partial;
    partial_m += batch_stat;
    partial_l += batch_stat;

    int valid_tokens = tokens;
    if (valid_columns != nullptr) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }

    auto write_neutral = [&]() {
        for (int sub = 0; sub < kGroup; ++sub) {
            const int qh = kvh * kGroup + sub;
            for (int token = tid; token < tokens; token += 256) {
                partial_m[gqa_partial_stat_index(qh, token, split, tokens)] = -INFINITY;
                partial_l[gqa_partial_stat_index(qh, token, split, tokens)] = 0.0f;
            }
            for (int idx = tid; idx < tokens * HD; idx += 256) {
                const int token = idx / HD;
                const int d     = idx - token * HD;
                partial_acc[gqa_partial_acc_index(qh, d, token, split, tokens)] = 0;
            }
        }
    };

    if (valid_tokens == 0) {
        write_neutral();
        return;
    }

    const int last_pos = pos[valid_tokens - 1];
    if (pos[0] < 0 || last_pos < 0 || last_pos >= logical_capacity) {
        write_neutral();
        return;
    }

    const int window     = last_pos + 1;
    int active_splits    = gqa_hip_default_splits(window);
    active_splits        = active_splits < split_count ? active_splits : split_count;
    if (split >= active_splits) { return; }

    const int logical_tiles = (window + kKeyTile - 1) / kKeyTile;
    const bool tile_split   = logical_tiles >= active_splits;
    const int units =
        tile_split ? (logical_tiles + active_splits - 1) / active_splits
                   : (window + active_splits - 1) / active_splits;
    const int unit          = tile_split ? kKeyTile : 1;
    const int split_start   = split * units * unit;
    const int split_limit   = split_start + units * unit;
    const int split_end     = split_limit < window ? split_limit : window;
    if (split_start >= split_end) {
        write_neutral();
        return;
    }

    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    __shared__ __align__(16) std::uint16_t q_s[kGroup * kMaxGroupSmallT * HD];
    constexpr int kVsStride = HD + 2;
    __shared__ __align__(16) std::uint16_t kv_s[kKeyTile * kVsStride];
    __shared__ float scores[kGroup * kMaxGroupSmallT * kKeyTile];
    __shared__ float alpha_s[kGroup][kMaxGroupSmallT];
    __shared__ int qpos_s[kMaxGroupSmallT];
    __shared__ int page_s[2][kKeyTile];
    __shared__ float run_ml[2 * kGroup * kMaxGroupSmallT];
    float acc_reg[kGroup][kMaxGroupSmallT];

    for (int token = tid; token < kMaxGroupSmallT; token += 256) {
        qpos_s[token] = token < valid_tokens ? pos[token] : -1;
        for (int sub = 0; sub < kGroup; ++sub) {
            run_ml[(0 * kGroup + sub) * kMaxGroupSmallT + token] = -INFINITY;
            run_ml[(1 * kGroup + sub) * kMaxGroupSmallT + token] = 0.0f;
        }
    }
#pragma unroll
    for (int sub = 0; sub < kGroup; ++sub) {
#pragma unroll
        for (int token = 0; token < kMaxGroupSmallT; ++token) {
            acc_reg[sub][token] = 0.0f;
        }
    }
    __syncthreads();

    for (int item = tid; item < kGroup * kMaxGroupSmallT * HD; item += 256) {
        const int d     = item % HD;
        const int st    = item / HD;
        const int sub   = st / kMaxGroupSmallT;
        const int token = st - sub * kMaxGroupSmallT;
        const int qh    = kvh * kGroup + sub;
        q_s[item] = token < valid_tokens ? q[gqa_q_index(qh, d, token)] : 0;
    }
    __syncthreads();

    for (int key = tid; key < kKeyTile; key += 256) {
        page_s[0][key] = key < (split_end - split_start < kKeyTile ? split_end - split_start : kKeyTile)
                            ? physical_page_for(block_tables, logical_pages, table_row,
                                                split_start + key)
                            : -1;
    }
    __syncthreads();

    int tile_index = 0;
    for (int key0 = split_start; key0 < split_end; key0 += kKeyTile, ++tile_index) {
        const int buf    = tile_index & 1;
        const int tile_n = split_end - key0 < kKeyTile ? split_end - key0 : kKeyTile;
        if (key0 + kKeyTile < split_end) {
            const int next_n = split_end - (key0 + kKeyTile) < kKeyTile
                                  ? split_end - (key0 + kKeyTile)
                                  : kKeyTile;
            for (int key = tid; key < kKeyTile; key += 256) {
                page_s[buf ^ 1][key] = key < next_n
                                           ? physical_page_for(block_tables, logical_pages,
                                                               table_row,
                                                               key0 + kKeyTile + key)
                                           : -1;
            }
        }
        __syncthreads();
        if (ablate != 4) {
            const int key   = tid / 4;
            const int d0    = (tid % 4) * 64;
            const int item0 = key * kVsStride + d0;
            const int page  = key < tile_n ? page_s[buf][key] : -1;
            if (page >= 0) {
                gqa_stage_key_quarter<kMode>(k_pages, k_scales, &kv_s[item0], d0,
                                             (key0 + key) % PAGE, kvh, page, kKvHeads);
            } else {
                std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(&kv_s[item0]);
#pragma unroll
                for (int w = 0; w < 32; ++w) { dst[w] = 0; }
            }
        } else {
            std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(&kv_s[0]) +
                static_cast<std::ptrdiff_t>(tid) * 32;
#pragma unroll
            for (int w = 0; w < 32; ++w) { dst[w] = tid + w; }
        }
        __syncthreads();

        if (ablate != 1) {
            const int wave = tid >> 5;
            const int lane = tid & 31;
            const int wp = wave >> 1;
            const int key = ((wave & 1) << 5) + lane;
            const int total_rows = kGroup * tokens;
            for (int r = wp; r < total_rows; r += 4) {
                const int cur_sub = r / tokens;
                const int cur_token = r - cur_sub * tokens;
                const int m = cur_sub * kMaxGroupSmallT + cur_token;
                if (key < tile_n) {
                    float dot = 0.0f;
                    const std::uint32_t* q_u32 = reinterpret_cast<const std::uint32_t*>(
                        &q_s[m * HD]);
                    const std::uint32_t* k_u32 = reinterpret_cast<const std::uint32_t*>(
                        &kv_s[key * kVsStride]);
#pragma unroll 16
                    for (int d2 = 0; d2 < HD / 2; ++d2) {
                        const std::uint32_t q_pair = q_u32[d2];
                        const std::uint32_t k_pair = k_u32[d2];
                        dot = fmaf(bf16_to_float(static_cast<std::uint16_t>(q_pair & 0xffffu)),
                                   bf16_to_float(static_cast<std::uint16_t>(k_pair & 0xffffu)), dot);
                        dot = fmaf(bf16_to_float(static_cast<std::uint16_t>(q_pair >> 16)),
                                   bf16_to_float(static_cast<std::uint16_t>(k_pair >> 16)), dot);
                    }
                    const int key_position = key0 + key;
                    const bool visible     = qpos_s[cur_token] >= key_position;
                    scores[m * kKeyTile + key] =
                        visible ? dot * scale : -INFINITY;
                }
            }
        } else if (tid < tile_n) {
            for (int i = 0; i < kGroup * kMaxGroupSmallT; ++i) {
                scores[i * kKeyTile + tid] = static_cast<float>(tid) * 1e-6f;
            }
        }
        __syncthreads();
        if (ablate != 2) {
            const int total_rows = kGroup * tokens;
            if (tid < total_rows) {
                const int sub = tid / tokens;
                const int tok = tid - sub * tokens;
                const int m = sub * kMaxGroupSmallT + tok;
                float block_max = -INFINITY;
                for (int key = 0; key < tile_n; ++key) {
                    block_max = fmaxf(block_max, scores[m * kKeyTile + key]);
                }
                const float old_m = run_ml[(0 * kGroup + sub) * kMaxGroupSmallT + tok];
                const float new_m = fmaxf(old_m, block_max);
                const float alpha = old_m == -INFINITY ? 0.0f : expf(old_m - new_m);
                float block_sum   = 0.0f;
                for (int key = 0; key < tile_n; ++key) {
                    const float score = scores[m * kKeyTile + key];
                    const float p     = score == -INFINITY ? 0.0f : expf(score - new_m);
                    scores[m * kKeyTile + key] = p;
                    block_sum += p;
                }
                for (int key = tile_n; key < kKeyTile; ++key) {
                    scores[m * kKeyTile + key] = 0.0f;
                }
                alpha_s[sub][tok] = alpha;
                run_ml[(0 * kGroup + sub) * kMaxGroupSmallT + tok] = new_m;
                run_ml[(1 * kGroup + sub) * kMaxGroupSmallT + tok] =
                    run_ml[(1 * kGroup + sub) * kMaxGroupSmallT + tok] * alpha + block_sum;
            }
        }
        __syncthreads();
        if (ablate != 4) {
            constexpr int kKeyTilePad = kKeyTile + 2;
            const int key   = tid / 4;
            const int d0    = (tid % 4) * 64;
            const int page  = key < tile_n ? page_s[buf][key] : -1;
            if (page >= 0) {
                gqa_stage_v_transposed_quarter<kMode>(v_pages, v_scales, kv_s, d0,
                                                     (key0 + key) % PAGE, kvh, page, kKvHeads,
                                                     key, kKeyTilePad);
            } else {
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    kv_s[(d0 + i) * kKeyTilePad + key] = 0;
                }
            }
        }
        __syncthreads();
        if (ablate != 3) {
            constexpr int kKeyTilePad = kKeyTile + 2;
            const int wave_id = tid >> 5;
            const int lane_id = tid & 31;
            const int d = ((wave_id >> 1) << 6) + (lane_id << 1) + (wave_id & 1);
            const std::uint16_t* v_d = &kv_s[d * kKeyTilePad];
            for (int sub = 0; sub < kGroup; ++sub) {
#pragma unroll
                for (int token = 0; token < kMaxGroupSmallT; ++token) {
                    if (token >= tokens) { break; }
                    float weighted = 0.0f;
                    const int m = sub * kMaxGroupSmallT + token;
                    const int tile_n4 = tile_n & ~3;
                    int key = 0;
                    for (; key < tile_n4; key += 4) {
                        const float4 s4 = *reinterpret_cast<const float4*>(
                            &scores[m * kKeyTile + key]);
                        weighted = fmaf(s4.x, bf16_to_float(v_d[key + 0]), weighted);
                        weighted = fmaf(s4.y, bf16_to_float(v_d[key + 1]), weighted);
                        weighted = fmaf(s4.z, bf16_to_float(v_d[key + 2]), weighted);
                        weighted = fmaf(s4.w, bf16_to_float(v_d[key + 3]), weighted);
                    }
                    for (; key < tile_n; ++key) {
                        weighted = fmaf(scores[m * kKeyTile + key],
                                         bf16_to_float(v_d[key]), weighted);
                    }
                    acc_reg[sub][token] =
                        fmaf(acc_reg[sub][token], alpha_s[sub][token], weighted);
                }
            }
        }
        __syncthreads();
    }

    const int wave_id = tid >> 5;
    const int lane_id = tid & 31;
    const int d = ((wave_id >> 1) << 6) + (lane_id << 1) + (wave_id & 1);
    for (int sub = 0; sub < kGroup; ++sub) {
        const int qh = kvh * kGroup + sub;
        if (tid < tokens) {
            partial_m[gqa_partial_stat_index(qh, tid, split, tokens)] =
                run_ml[(0 * kGroup + sub) * kMaxGroupSmallT + tid];
            partial_l[gqa_partial_stat_index(qh, tid, split, tokens)] =
                run_ml[(1 * kGroup + sub) * kMaxGroupSmallT + tid];
        }
#pragma unroll
        for (int token = 0; token < kMaxGroupSmallT; ++token) {
            if (token >= tokens) { break; }
            partial_acc[gqa_partial_acc_index(qh, d, token, split, tokens)] =
                float_to_bf16_rne(acc_reg[sub][token]);
        }
    }
}

constexpr int kWmTokens = 4;
constexpr int kWmRows   = 24;
constexpr int kWmPad    = 32;
constexpr int kWmStride = HD + 4;

template <int kMode>
__global__ __launch_bounds__(256, 1) void gqa_small_t_partial_wmma_kernel(
    const std::uint16_t* __restrict__ q, const std::int32_t* __restrict__ pos,
    const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ block_tables,
    int logical_pages, const void* __restrict__ k_pages, const void* __restrict__ v_pages,
    const __half* __restrict__ k_scales, const __half* __restrict__ v_scales, float scale,
    int tokens, int full_width, int column_begin, int logical_capacity, int split_count,
    const std::int32_t* valid_columns, std::uint16_t* __restrict__ partial_acc,
    float* __restrict__ partial_m, float* __restrict__ partial_l,
    int token_offset = 0, int tokens_total = 0)
{
    constexpr int kGroup = kQHeads / kKvHeads;
#ifdef STARLIGHT_GQA_WMMA_ABLATE
    const int abl = gqa_dbg_ablate;
#else
    constexpr int abl = 0;
#endif
    const int kvh   = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int batch = static_cast<int>(blockIdx.z);
    const int tid   = static_cast<int>(threadIdx.x);
    if (kvh >= kKvHeads || tokens < 1 || tokens > 4) { return; }

    const int total_t = tokens_total > 0 ? tokens_total : tokens;
    pos += column_begin + batch * full_width + token_offset;
    q += static_cast<std::int64_t>(HD) * kQHeads * (column_begin + batch * full_width + token_offset);
    const std::int64_t batch_partial =
        static_cast<std::int64_t>(batch) * HD * kQHeads * total_t * split_count;
    const std::int64_t batch_stat =
        static_cast<std::int64_t>(batch) * kQHeads * total_t * split_count;
    partial_acc += batch_partial;
    partial_m += batch_stat;
    partial_l += batch_stat;

    int valid_tokens = tokens;
    if (valid_columns != nullptr) {
        const int remaining = valid_columns[batch] - (column_begin + token_offset);
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }
    const auto write_neutral = [&]() {
        for (int sub = 0; sub < kGroup; ++sub) {
            const int qh = kvh * kGroup + sub;
            for (int token = tid; token < tokens; token += 256) {
                const int gtok = token_offset + token;
                partial_m[gqa_partial_stat_index(qh, gtok, split, total_t)] = -INFINITY;
                partial_l[gqa_partial_stat_index(qh, gtok, split, total_t)] = 0.0f;
            }
            for (int idx = tid; idx < tokens * HD; idx += 256) {
                const int token = idx / HD;
                const int d     = idx - token * HD;
                const int gtok  = token_offset + token;
                partial_acc[gqa_partial_acc_index(qh, d, gtok, split, total_t)] = 0;
            }
        }
    };
    if (valid_tokens == 0) { write_neutral(); return; }
    const int last_pos = pos[valid_tokens - 1];
    if (pos[0] < 0 || last_pos < 0 || last_pos >= logical_capacity) { write_neutral(); return; }

    const int window     = last_pos + 1;
    int active_splits    = gqa_hip_default_splits(window);
    active_splits        = active_splits < split_count ? active_splits : split_count;
    if (split >= active_splits) { return; }

    const int logical_tiles = (window + kKeyTile - 1) / kKeyTile;
    const bool tile_split   = logical_tiles >= active_splits;
    const int units =
        tile_split ? (logical_tiles + active_splits - 1) / active_splits
                   : (window + active_splits - 1) / active_splits;
    const int unit        = tile_split ? kKeyTile : 1;
    const int split_start = split * units * unit;
    const int split_limit = split_start + units * unit;
    const int split_end   = split_limit < window ? split_limit : window;
    if (split_start >= split_end) { write_neutral(); return; }
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];

    __shared__ __align__(16) std::uint16_t q_s[kWmPad * kWmStride];
    __shared__ __align__(16) std::uint16_t kv_s[kKeyTile * kWmStride];
    __shared__ float sS[kWmRows][kKeyTile];
    __shared__ float alpha_s[kWmPad];
    __shared__ std::uint16_t sPh[kWmPad][kKeyTile];
    __shared__ std::uint16_t sPl[kWmPad][kKeyTile];
    __shared__ float run_ml[2 * kWmRows];
    __shared__ int qpos_s[kMaxSmallT];
    __shared__ int page_s[2][kKeyTile];

    for (int i = tid; i < kWmPad * HD; i += 256) {
        const int m = i / HD;
        const int d = i - m * HD;
        std::uint16_t v = 0;
        if (m < kWmRows) {
            const int sub   = m / kWmTokens;
            const int token = m - sub * kWmTokens;
            if (token < valid_tokens) {
                v = q[gqa_q_index(kvh * kGroup + sub, d, token)];
            }
        }
        q_s[m * kWmStride + d] = v;
    }
    for (int token = tid; token < kMaxSmallT; token += 256) {
        qpos_s[token] = token < valid_tokens ? pos[token] : -1;
    }
    for (int m = tid; m < kWmPad; m += 256) {
        if (m < kWmRows) {
            run_ml[m]           = -INFINITY;
            run_ml[kWmRows + m] = 0.0f;
        }
        alpha_s[m] = 0.0f;
        for (int key = 0; key < kKeyTile; ++key) { sPh[m][key] = 0; sPl[m][key] = 0; }
    }
    for (int key = tid; key < kKeyTile; key += 256) {
        page_s[0][key] =
            key < (split_end - split_start < kKeyTile ? split_end - split_start : kKeyTile)
                ? physical_page_for(block_tables, logical_pages, table_row,
                                    split_start + key)
                : -1;
    }
    __syncthreads();

    const int lane  = tid & 31;
    const int wave  = tid >> 5;
    const int qk_mt = wave / 4;
    const int qk_kt = wave - qk_mt * 4;
    const int h8    = (lane >> 4) * 8;
    const int pv_mt = wave / 4;
    const int pv_dg = wave - pv_mt * 4;
    const bool qkonly = gqa_wmma_qkonly != 0;

    F32x8 oacc[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { oacc[dt][e] = 0.f; }
    }
    float tacc[kGroup][kMaxSmallT];
#pragma unroll
    for (int s2 = 0; s2 < kGroup; ++s2) {
#pragma unroll
        for (int t2 = 0; t2 < kMaxSmallT; ++t2) { tacc[s2][t2] = 0.0f; }
    }

    int tile_index = 0;
    for (int key0 = split_start; key0 < split_end; key0 += kKeyTile, ++tile_index) {
        const int buf    = tile_index & 1;
        const int tile_n = split_end - key0 < kKeyTile ? split_end - key0 : kKeyTile;
        if (key0 + kKeyTile < split_end) {
            const int next_n = split_end - (key0 + kKeyTile) < kKeyTile
                                   ? split_end - (key0 + kKeyTile)
                                   : kKeyTile;
            for (int key = tid; key < kKeyTile; key += 256) {
                page_s[buf ^ 1][key] = key < next_n
                                           ? physical_page_for(block_tables, logical_pages,
                                                               table_row,
                                                               key0 + kKeyTile + key)
                                           : -1;
            }
        }
        __syncthreads();
        if (abl != 1) {
            const int key   = tid / 4;
            const int d0    = (tid % 4) * 64;
            const int page  = key < tile_n ? page_s[buf][key] : -1;
            if (page >= 0) {
                gqa_stage_key_quarter<kMode>(k_pages, k_scales, &kv_s[key * kWmStride + d0], d0,
                                             (key0 + key) % PAGE, kvh, page, kKvHeads);
            } else {
                std::uint32_t* dst =
                    reinterpret_cast<std::uint32_t*>(&kv_s[key * kWmStride + d0]);
#pragma unroll
                for (int w = 0; w < 32; ++w) { dst[w] = 0; }
            }
        }
        __syncthreads();
        if (abl != 2) {
            Bf16x8 a{}, b{};
            F32x8 acc{};
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc[e] = 0.f; }
#pragma unroll
            for (int ks = 0; ks < HD / 16; ++ks) {
                const int db = ks * 16 + h8;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    a[i] = static_cast<short>(
                        kv_s[(qk_kt * 16 + (lane & 15)) * kWmStride + db + i]);
                    b[i] = static_cast<short>(
                        q_s[(qk_mt * 16 + (lane & 15)) * kWmStride + db + i]);
                }
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
            }
            const int m = qk_mt * 16 + (lane & 15);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int key = qk_kt * 16 + h8 + e;
                if (m < kWmRows) { sS[m][key] = acc[e]; }
            }
        }
        __syncthreads();
        if (abl != 3) {
            for (int i = tid; i < kWmRows * kKeyTile; i += 256) {
                const int m     = i / kKeyTile;
                const int key   = i - m * kKeyTile;
                const int sub   = m / kWmTokens;
                const int token = m - sub * kWmTokens;
                float s = -INFINITY;
                if (token < tokens && key < tile_n && qpos_s[token] >= key0 + key) {
                    s = sS[m][key] * scale;
                }
                sS[m][key] = s;
            }
        }
        __syncthreads();
        for (int m = tid; m < kWmRows && abl != 3; m += 256) {
            const int sub   = m / kWmTokens;
            const int token = m - sub * kWmTokens;
            if (token >= tokens) { continue; }
            float block_max = -INFINITY;
            for (int key = 0; key < tile_n; ++key) {
                block_max = fmaxf(block_max, sS[m][key]);
            }
            const float old_m = run_ml[m];
            const float new_m = fmaxf(old_m, block_max);
            const float alpha = old_m == -INFINITY ? 0.0f : expf(old_m - new_m);
            float block_sum   = 0.0f;
            for (int key = 0; key < kKeyTile; ++key) {
                const float p = sS[m][key] == -INFINITY ? 0.0f : expf(sS[m][key] - new_m);
                sS[m][key]    = p;
                const std::uint16_t phi = float_to_bf16_rne(p);
                sPh[m][key] = phi;
                sPl[m][key] = float_to_bf16_rne(p - bf16_to_float(phi));
                block_sum += p;
            }
            run_ml[m]           = new_m;
            run_ml[kWmRows + m] = run_ml[kWmRows + m] * alpha + block_sum;
            alpha_s[m]          = alpha;
        }
        __syncthreads();
        if (abl != 4) {
            const int key   = tid / 4;
            const int d0    = (tid % 4) * 64;
            const int page  = key < tile_n ? page_s[buf][key] : -1;
            if (page >= 0) {
                gqa_stage_v_transposed_quarter<kMode>(
                    v_pages, v_scales, kv_s, d0,
                    (key0 + key) % PAGE, kvh, page, kKvHeads, key, kKeyTile);
            } else {
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    kv_s[(d0 + i) * kKeyTile + key] = 0;
                }
            }
        }
        __syncthreads();
        if (qkonly) {
            const int d = tid;
#pragma unroll
            for (int sub = 0; sub < kGroup; ++sub) {
#pragma unroll
                for (int token = 0; token < kWmTokens; ++token) {
                    if (token >= tokens) { break; }
                    const int m = sub * kWmTokens + token;
                    float weighted = 0.0f;
                    for (int key = 0; key < tile_n; ++key) {
                        weighted = fmaf(sS[m][key],
                                        bf16_to_float(kv_s[d * kKeyTile + key]), weighted);
                    }
                    tacc[sub][token] = fmaf(tacc[sub][token], alpha_s[m], weighted);
                }
            }
        }
        __syncthreads();
        if (!qkonly && abl != 5) {
            const int d_base0 = (wave * 2 + 0) * 16 + (lane & 15);
            const int d_base1 = (wave * 2 + 1) * 16 + (lane & 15);
            const int q_row_base0 = 0 * 16 + (lane & 15);
            const int q_row_base1 = 1 * 16 + (lane & 15);
            F32x8 block_accum[4] = {};
            for (int key_step = 0; key_step < kKeyTile; key_step += 16) {
                const int fragment_key = key_step + (lane >> 4) * 8;
                Bf16x8 a0, a1, b0, b1;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    a0[i] = static_cast<short>(sPh[q_row_base0][fragment_key + i]);
                    a1[i] = static_cast<short>(sPh[q_row_base1][fragment_key + i]);
                    b0[i] = static_cast<short>(kv_s[d_base0 * kKeyTile + fragment_key + i]);
                    b1[i] = static_cast<short>(kv_s[d_base1 * kKeyTile + fragment_key + i]);
                }
                block_accum[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a0, b0, block_accum[0]);
                block_accum[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a1, b0, block_accum[1]);
                block_accum[2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a0, b1, block_accum[2]);
                block_accum[3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a1, b1, block_accum[3]);
                Bf16x8 al0, al1;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    al0[i] = static_cast<short>(sPl[q_row_base0][fragment_key + i]);
                    al1[i] = static_cast<short>(sPl[q_row_base1][fragment_key + i]);
                }
                block_accum[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    al0, b0, block_accum[0]);
                block_accum[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    al1, b0, block_accum[1]);
                block_accum[2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    al0, b1, block_accum[2]);
                block_accum[3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    al1, b1, block_accum[3]);
            }
            const int q_sub = (lane >> 4) * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                oacc[0][i] = fmaf(oacc[0][i], alpha_s[0 + q_sub + i], block_accum[0][i]);
                oacc[1][i] = fmaf(oacc[1][i], alpha_s[16 + q_sub + i], block_accum[1][i]);
                oacc[2][i] = fmaf(oacc[2][i], alpha_s[0 + q_sub + i], block_accum[2][i]);
                oacc[3][i] = fmaf(oacc[3][i], alpha_s[16 + q_sub + i], block_accum[3][i]);
            }
        }
        __syncthreads();
    }

    (void)scale;
    if (qkonly) {
        const int d = tid;
        for (int sub = 0; sub < kGroup; ++sub) {
            const int qh = kvh * kGroup + sub;
#pragma unroll
            for (int token = 0; token < kWmTokens; ++token) {
                if (token >= tokens) { break; }
                const int gtok = token_offset + token;
                partial_m[gqa_partial_stat_index(qh, gtok, split, total_t)] =
                    run_ml[sub * kWmTokens + token];
                partial_l[gqa_partial_stat_index(qh, gtok, split, total_t)] =
                    run_ml[kWmRows + sub * kWmTokens + token];
                partial_acc[gqa_partial_acc_index(qh, d, gtok, split, total_t)] =
                    float_to_bf16_rne(tacc[sub][token]);
            }
        }
        return;
    }
    {
        const int d0 = (wave * 2 + 0) * 16 + (lane & 15);
        const int d1 = (wave * 2 + 1) * 16 + (lane & 15);
        const int q_sub = (lane >> 4) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q0 = 0 + q_sub + i;
            if (q0 < kWmRows) {
                const int sub = q0 / kWmTokens;
                const int token = q0 % kWmTokens;
                const int qh = kvh * kGroup + sub;
                if (token < tokens) {
                    const int gtok = token_offset + token;
                    partial_acc[gqa_partial_acc_index(qh, d0, gtok, split, total_t)] =
                        float_to_bf16_rne(oacc[0][i]);
                    partial_acc[gqa_partial_acc_index(qh, d1, gtok, split, total_t)] =
                        float_to_bf16_rne(oacc[2][i]);
                    if (d0 == 0) {
                        partial_m[gqa_partial_stat_index(qh, gtok, split, total_t)] = run_ml[q0];
                        partial_l[gqa_partial_stat_index(qh, gtok, split, total_t)] =
                            run_ml[kWmRows + q0];
                    }
                }
            }
            const int q1 = 16 + q_sub + i;
            if (q1 < kWmRows) {
                const int sub = q1 / kWmTokens;
                const int token = q1 % kWmTokens;
                const int qh = kvh * kGroup + sub;
                if (token < tokens) {
                    const int gtok = token_offset + token;
                    partial_acc[gqa_partial_acc_index(qh, d0, gtok, split, total_t)] =
                        float_to_bf16_rne(oacc[1][i]);
                    partial_acc[gqa_partial_acc_index(qh, d1, gtok, split, total_t)] =
                        float_to_bf16_rne(oacc[3][i]);
                    if (d0 == 0) {
                        partial_m[gqa_partial_stat_index(qh, gtok, split, total_t)] = run_ml[q1];
                        partial_l[gqa_partial_stat_index(qh, gtok, split, total_t)] =
                            run_ml[kWmRows + q1];
                    }
                }
            }
        }
    }
}


__device__ __forceinline__ int gqa_vt_swz(int d) { return (d ^ (d >> 6)) & 7; }
__device__ __forceinline__ int gqa_vt_idx(int d, int key) {
    return d * kKeyTile + ((((key >> 3) ^ gqa_vt_swz(d)) << 3) | (key & 7));
}
template <int kMode>
__device__ __forceinline__ void gqa_stage_v_transposed_quarter_sw(
    const void* __restrict__ pages, const __half* __restrict__ scales, std::uint16_t* __restrict__ kv_shared, int d0,
    int token_in_page, int kv_head, int physical_page, int kv_heads, int key) {
    static_assert(kMode == 2, "v2 swizzled V staging is the I4 path only");
    const float scale = __half2float(
        scales[cache_scale_offset(d0 / kQuantGroup, token_in_page, kv_head, physical_page, kv_heads)]);
    const std::uint8_t* src = static_cast<const std::uint8_t*>(pages) +
        cache_i4_code_offset(d0 / 2, token_in_page, kv_head, physical_page, kv_heads);
    gqa_i4_quarter_emit(src, scale, [&](int j, std::uint32_t rlo, std::uint32_t rhi) {
        kv_shared[gqa_vt_idx(d0 + j * 2 + 0, key)] = static_cast<std::uint16_t>(rlo >> 16);
        kv_shared[gqa_vt_idx(d0 + j * 2 + 1, key)] = static_cast<std::uint16_t>(rhi >> 16);
    });
}

__device__ __forceinline__ Bf16x8 gqa_ld8_b64x2(const std::uint16_t* p) {
    const uint2 lo = *reinterpret_cast<const uint2*>(p);
    const uint2 hi = *reinterpret_cast<const uint2*>(p + 4);
    U32x4 v = {lo.x, lo.y, hi.x, hi.y};
    return __builtin_bit_cast(Bf16x8, v);
}

__device__ __forceinline__ int gqa_pr_idx(int row_head, int key) {
    return row_head * 64 + ((((key >> 3) ^ (row_head & 7)) << 3) | (key & 7));
}
template <int kCtrl>
__device__ __forceinline__ float gqa_dpp_f32(float v) {
    return __int_as_float(__builtin_amdgcn_update_dpp(__float_as_int(v), __float_as_int(v), kCtrl, 0xF, 0xF, false));
}
template <int kMode, bool kSwz = false, bool kHeadMajorPv = false, bool kDpp = false, bool kQBf = false, bool kP264 = false,
          bool kRemap = false>
__launch_bounds__(256, 1) __global__ void gqa_prefill_grouped_wmma_kernel_v2(
    const std::uint16_t* __restrict__ q,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables,
    int logical_pages,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    int q_heads,
    int kv_heads,
    float scale,
    std::uint16_t* __restrict__ out,
    int tokens,
    int column_begin,
    int width,
    int n_split,
    float* __restrict__ part_acc,
    float* __restrict__ part_ml) {
    static_assert(!kSwz || kMode == 2, "the swizzled LDS layouts are the I4 path only");
    constexpr int kQueryRows = 16;
    constexpr int kKeyCols = 64;
    constexpr int kQPerKv = 6;
    static_assert(!kP264 || kSwz, "the 264 pitch rides on the swizzled layouts");
    constexpr int kKStride = kP264 ? 264 : (kSwz ? kWmStride : HD);
#ifdef STARLIGHT_GQA_WMMA_ABLATE
    const int abl = gqa_dbg_prefill_ablate;
#else
    constexpr int abl = 0;
#endif
#ifdef STARLIGHT_GQA_PREFILL_MUTANT
    const int mut = gqa_dbg_prefill_mutant;
#else
    constexpr int mut = 0;
#endif
    __shared__ __align__(16) std::uint16_t kv_shared[kKeyCols * kKStride];
    __shared__ __align__(16) float scores[2 * kQueryRows * kKeyCols];
    __shared__ __align__(16) std::uint16_t probabilities[kQPerKv * kQueryRows * kKeyCols];
    __shared__ float running_m[kQPerKv * kQueryRows];
    __shared__ float running_l[kQPerKv * kQueryRows];
    __shared__ float block_alpha[kQPerKv * kQueryRows];
    __shared__ int query_positions[kQueryRows];
    __shared__ int max_query_position;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int st_key = kRemap ? ((((tid >> 5) & 1) << 5) | (tid & 31)) : (tid >> 2);
    const int st_d0 = kRemap ? (tid >> 6) * 64 : (tid & 3) * 64;
    const int q_head_base = kv_head * kQPerKv;
    const int query0 = column_begin + static_cast<int>(blockIdx.x) * kQueryRows;
    const int query_end = column_begin + width;

    if (tid < kQueryRows) {
        const int token = query0 + tid;
        query_positions[tid] = token < query_end ? positions[token] : -1;
    }
    if (tid < kQPerKv * kQueryRows) {
        running_m[tid] = -INFINITY;
        running_l[tid] = 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int maximum = -1;
        for (int row = 0; row < kQueryRows; ++row) {
            maximum = max(maximum, query_positions[row]);
        }
        max_query_position = maximum;
    }
    __syncthreads();

    F32x8 output_accum[kQPerKv][2] = {};

    const int key_blocks = (max_query_position + kKeyCols) / kKeyCols;
    const int spb = (key_blocks + n_split - 1) / n_split;
    const int kb_lo = static_cast<int>(blockIdx.z) * spb;
    const int kb_hi = kb_lo >= key_blocks
        ? kb_lo
        : (kb_lo + spb < key_blocks ? kb_lo + spb : key_blocks);

    for (int key_block = kb_lo; key_block < kb_hi; ++key_block) {
        const int key0 = key_block * kKeyCols;
        const int physical_page = (key0 / PAGE) < logical_pages
            ? physical_page_for(block_tables, logical_pages, table_rows[0], key0)
            : -1;

        if (abl != 1) {
            const int key = st_key;
            const int d0 = st_d0;
            const int position = key0 + key;
            if (physical_page >= 0 && position <= max_query_position) {
                gqa_stage_key_quarter<kMode>(k_pages, k_scales, &kv_shared[key * kKStride + d0], d0,
                                             position % PAGE, kv_head, physical_page, kv_heads);
            } else {
                std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(&kv_shared[key * kKStride + d0]);
#pragma unroll
                for (int w = 0; w < 32; ++w) { dst[w] = 0; }
            }
        }
        __syncthreads();

        const int q_subhead = wave / 4;
        const int key_block_col = wave % 4;
        const int key_base = key_block_col * 16;
        const int q_row = (lane & 15);
        const int token = query0 + q_row;
        const int q_row0 = (lane >> 4) * 8;
        const int key = key_base + (lane & 15);
        const int key_position = key0 + key;

#pragma unroll
        for (int pair = 0; pair < 3; ++pair) {
            const int qh_cur = pair * 2 + q_subhead;
            const int q_head_cur = q_head_base + qh_cur;

            Bf16x8 q_frag[16];
            if constexpr (kQBf) {
                const int token_q = token < query_end ? token : query_end - 1;
                const std::uint16_t* q_row_ptr = q + static_cast<std::int64_t>(token_q) * q_heads * HD + q_head_cur * HD +
                                                 (lane >> 4) * 8;
                {
                    std::uint64_t qp = reinterpret_cast<std::uint64_t>(q_row_ptr);
                    asm volatile("" : "+v"(qp));
                    q_row_ptr = reinterpret_cast<const std::uint16_t*>(qp);
                }
#pragma unroll
                for (int step = 0; step < 16; ++step) {
                    if (abl != 6) {
                        *reinterpret_cast<U32x4*>(&q_frag[step]) = *reinterpret_cast<const U32x4*>(q_row_ptr + step * 16);
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) { q_frag[step][i] = 0; }
                    }
                }
            } else {
            for (int step = 0; step < 16; ++step) {
                const int fragment_d = step * 16 + (lane >> 4) * 8;
                if (token < query_end && abl != 6) {
                    const std::uint16_t* q_ptr = q +
                        static_cast<std::int64_t>(token) * q_heads * HD +
                        q_head_cur * HD + fragment_d;
                    *reinterpret_cast<U32x4*>(&q_frag[step]) =
                        *reinterpret_cast<const U32x4*>(q_ptr);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { q_frag[step][i] = 0; }
                }
            }
            }

            F32x8 score_accum = {};
            if (abl != 2) {
                for (int step = 0; step < 16; ++step) {
                    Bf16x8 b;
                    const int fragment_d = step * 16 + (lane >> 4) * 8;
                    if constexpr (kP264) {
                        b = *reinterpret_cast<const Bf16x8*>(&kv_shared[key * kKStride + fragment_d]);
                    } else if constexpr (kSwz) {
                        b = gqa_ld8_b64x2(&kv_shared[key * kKStride + fragment_d]);
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            b[i] = static_cast<short>(kv_shared[key * kKStride + fragment_d + i]);
                        }
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    score_accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        q_frag[step], b, score_accum);
#endif
                }
            }

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q_row_cur = q_row0 + i;
                scores[(q_subhead * kQueryRows + q_row_cur) * kKeyCols + key] =
                    query_positions[q_row_cur] >= key_position ? score_accum[i] * scale : -INFINITY;
            }
            __syncthreads();

            if (abl != 3) {
                const int rh = tid >> 3;
                const int jc = tid & 7;
                const int sub = rh >> 4;
                const int row = rh & 15;
                const int qh_sm = pair * 2 + sub;
                const float* s_row = &scores[rh * kKeyCols];
                std::uint16_t* p_row = &probabilities[(qh_sm * kQueryRows + row) * kKeyCols];

                float sv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) { sv[i] = s_row[jc * 8 + i]; }

                float m8 = -INFINITY;
#pragma unroll
                for (int i = 0; i < 8; ++i) { m8 = fmaxf(m8, sv[i]); }
                if constexpr (kDpp) {
                    m8 = fmaxf(m8, gqa_dpp_f32<0xB1>(m8));
                    m8 = fmaxf(m8, gqa_dpp_f32<0x4E>(m8));
                    m8 = fmaxf(m8, gqa_dpp_f32<0x141>(m8));
                } else {
                    m8 = fmaxf(m8, __shfl_xor(m8, 1, 8));
                    m8 = fmaxf(m8, __shfl_xor(m8, 2, 8));
                    m8 = fmaxf(m8, __shfl_xor(m8, 4, 8));
                }

                const float old_m = running_m[qh_sm * kQueryRows + row];
                const float new_m = fmaxf(old_m, m8);
                const float alpha = old_m == -INFINITY ? 0.0f : expf(old_m - new_m);

                float pv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pv[i] = sv[i] == -INFINITY ? 0.0f : expf(sv[i] - new_m);
                }
                U32x4 packed;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    std::uint16_t lo = float_to_bf16_rne(pv[2 * w]);
                    std::uint16_t hi = float_to_bf16_rne(pv[2 * w + 1]);
#ifdef STARLIGHT_GQA_PREFILL_MUTANT
                    if (mut == 3) {
                        lo = static_cast<std::uint16_t>(__float_as_uint(pv[2 * w]) >> 16);
                        hi = static_cast<std::uint16_t>(__float_as_uint(pv[2 * w + 1]) >> 16);
                    }
#endif
                    packed[w] = static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
                }
                if constexpr (kSwz) {
                    int pidx = gqa_pr_idx(qh_sm * kQueryRows + row, jc * 8);
#ifdef STARLIGHT_GQA_PREFILL_MUTANT
                    if (mut == 4) { pidx = (qh_sm * kQueryRows + row) * 64 + (((jc ^ (row & 3)) << 3)); }
#endif
                    *reinterpret_cast<U32x4*>(&probabilities[pidx]) = packed;
                } else {
                    *reinterpret_cast<U32x4*>(&p_row[jc * 8]) = packed;
                }

                float carry = 0.0f;
                if constexpr (kDpp) {
                    float t = 0.0f;
#ifdef STARLIGHT_GQA_PREFILL_MUTANT
                    if (mut == 1) {
#pragma unroll
                        for (int i = 7; i >= 0; --i) { t += pv[i]; }
#pragma unroll
                        for (int s = 1; s < 8; ++s) {
                            t = gqa_dpp_f32<0x111>(t);
#pragma unroll
                            for (int i = 7; i >= 0; --i) { t += pv[i]; }
                        }
                    } else if (mut == 2) {
                        float local = 0.0f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) { local += pv[i]; }
                        t += local;
#pragma unroll
                        for (int s = 1; s < 8; ++s) {
                            t = gqa_dpp_f32<0x111>(t);
                            t += local;
                        }
                    } else
#endif
                    {
#pragma unroll
                        for (int i = 0; i < 8; ++i) { t += pv[i]; }
#pragma unroll
                        for (int s = 1; s < 8; ++s) {
                            t = gqa_dpp_f32<0x111>(t);
#pragma unroll
                            for (int i = 0; i < 8; ++i) { t += pv[i]; }
                        }
                    }
                    carry = t;
                } else {
#ifdef STARLIGHT_GQA_PREFILL_MUTANT
                    if (mut == 1) {
#pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            float t = carry;
#pragma unroll
                            for (int i = 7; i >= 0; --i) { t += pv[i]; }
                            carry = __shfl(t, s, 8);
                        }
                    } else if (mut == 2) {
                        float local = 0.0f;
#pragma unroll
                        for (int i = 0; i < 8; ++i) { local += pv[i]; }
#pragma unroll
                        for (int s = 0; s < 8; ++s) { carry += __shfl(local, s, 8); }
                    } else
#endif
                    {
#pragma unroll
                        for (int s = 0; s < 8; ++s) {
                            float t = carry;
#pragma unroll
                            for (int i = 0; i < 8; ++i) { t += pv[i]; }
                            carry = __shfl(t, s, 8);
                        }
                    }
                }

                if (jc == (kDpp ? 7 : 0)) {
                    block_alpha[qh_sm * kQueryRows + row] = alpha;
                    running_m[qh_sm * kQueryRows + row] = new_m;
                    running_l[qh_sm * kQueryRows + row] = running_l[qh_sm * kQueryRows + row] * alpha + carry;
                }
            }
            __syncthreads();
        }

        if (abl != 4) {
            const int key = st_key;
            const int d0 = st_d0;
            const int position = key0 + key;
            if (physical_page >= 0 && position <= max_query_position) {
                if constexpr (kSwz) {
                    gqa_stage_v_transposed_quarter_sw<kMode>(
                        v_pages, v_scales, kv_shared, d0, position % PAGE, kv_head,
                        physical_page, kv_heads, key);
                } else {
                    gqa_stage_v_transposed_quarter<kMode>(
                        v_pages, v_scales, kv_shared, d0, position % PAGE, kv_head,
                        physical_page, kv_heads, key, kKeyCols);
                }
            } else {
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    if constexpr (kSwz) { kv_shared[gqa_vt_idx(d0 + i, key)] = 0; }
                    else { kv_shared[(d0 + i) * kKeyCols + key] = 0; }
                }
            }
        }
        __syncthreads();

        const int d_base0 = (wave * 2 + 0) * 16 + (lane & 15);
        const int d_base1 = (wave * 2 + 1) * 16 + (lane & 15);
        const int q_sub = (lane >> 4) * 8;
        const int q_row_base0 = (lane & 15);

        if constexpr (kHeadMajorPv) {
            Bf16x8 bfr[4][2];
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int fragment_key = ks * 16 + (lane >> 4) * 8;
                if constexpr (kSwz) {
                    bfr[ks][0] = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base0, fragment_key)]);
                    bfr[ks][1] = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base1, fragment_key)]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        bfr[ks][0][i] = static_cast<short>(kv_shared[d_base0 * kKeyCols + fragment_key + i]);
                        bfr[ks][1][i] = static_cast<short>(kv_shared[d_base1 * kKeyCols + fragment_key + i]);
                    }
                }
            }
#pragma unroll
            for (int qh = 0; qh < kQPerKv; ++qh) {
                F32x8 acc0 = {};
                F32x8 acc1 = {};
                const std::uint16_t* p_base = &probabilities[qh * kQueryRows * kKeyCols];
#pragma unroll
                for (int ks = 0; ks < 4 && abl != 5; ++ks) {
                    const int fragment_key = ks * 16 + (lane >> 4) * 8;
                    Bf16x8 a;
                    if constexpr (kSwz) {
                        a = *reinterpret_cast<const Bf16x8*>(&probabilities[gqa_pr_idx(qh * kQueryRows + q_row_base0, fragment_key)]);
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            a[i] = static_cast<short>(p_base[q_row_base0 * kKeyCols + fragment_key + i]);
                        }
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    acc0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bfr[ks][0], acc0);
                    acc1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, bfr[ks][1], acc1);
#endif
                }
                const float* alpha_qh = &block_alpha[qh * kQueryRows];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float al = alpha_qh[q_sub + i];
                    output_accum[qh][0][i] = fmaf(output_accum[qh][0][i], al, acc0[i]);
                    output_accum[qh][1][i] = fmaf(output_accum[qh][1][i], al, acc1[i]);
                }
            }
        } else {
            F32x8 block_accum[kQPerKv][2] = {};
            for (int key_step = 0; key_step < kKeyCols && abl != 5; key_step += 16) {
                const int fragment_key = key_step + (lane >> 4) * 8;
                Bf16x8 b0, b1;
                if constexpr (kSwz) {
                    const int d_mut = mut == 5 ? 1 : 0;
                    b0 = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base0 ^ d_mut, fragment_key)]);
                    b1 = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base1, fragment_key)]);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        b0[i] = static_cast<short>(kv_shared[d_base0 * kKeyCols + fragment_key + i]);
                        b1[i] = static_cast<short>(kv_shared[d_base1 * kKeyCols + fragment_key + i]);
                    }
                }
#pragma unroll
                for (int qh = 0; qh < kQPerKv; ++qh) {
                    const std::uint16_t* p_base = &probabilities[qh * kQueryRows * kKeyCols];
                    Bf16x8 a;
                    if constexpr (kSwz) {
                        a = *reinterpret_cast<const Bf16x8*>(&probabilities[gqa_pr_idx(qh * kQueryRows + q_row_base0, fragment_key)]);
                    } else {
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            a[i] = static_cast<short>(p_base[q_row_base0 * kKeyCols + fragment_key + i]);
                        }
                    }
#if defined(__HIP_DEVICE_COMPILE__)
                    block_accum[qh][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        a, b0, block_accum[qh][0]);
                    block_accum[qh][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                        a, b1, block_accum[qh][1]);
#endif
                }
            }

#pragma unroll
            for (int qh = 0; qh < kQPerKv; ++qh) {
                const float* alpha_qh = &block_alpha[qh * kQueryRows];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float a = alpha_qh[q_sub + i];
                    output_accum[qh][0][i] = fmaf(output_accum[qh][0][i], a, block_accum[qh][0][i]);
                    output_accum[qh][1][i] = fmaf(output_accum[qh][1][i], a, block_accum[qh][1][i]);
                }
            }
        }
        __syncthreads();
    }

    const int d0 = (wave * 2 + 0) * 16 + (lane & 15);
    const int d1 = (wave * 2 + 1) * 16 + (lane & 15);
    const int q_sub = (lane >> 4) * 8;

    if (n_split == 1) {
#pragma unroll
        for (int qh = 0; qh < kQPerKv; ++qh) {
            const int q_head = q_head_base + qh;
            const float* l_qh = &running_l[qh * kQueryRows];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q_row0 = q_sub + i;
                const int token0 = query0 + q_row0;
                if (token0 < query_end) {
                    out[static_cast<std::int64_t>(token0) * q_heads * HD + q_head * HD + d0] =
                        float_to_bf16_rne(output_accum[qh][0][i] / l_qh[q_row0]);
                    out[static_cast<std::int64_t>(token0) * q_heads * HD + q_head * HD + d1] =
                        float_to_bf16_rne(output_accum[qh][1][i] / l_qh[q_row0]);
                }
            }
        }
        return;
    }

    const int width_local = width;
#pragma unroll
    for (int qh = 0; qh < kQPerKv; ++qh) {
        const int q_head = q_head_base + qh;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q_row0 = q_sub + i;
            const int token0 = query0 + q_row0;
            if (token0 < query_end) {
                float* base0 = part_acc +
                    (static_cast<std::int64_t>(blockIdx.z) * width_local + (token0 - column_begin)) *
                        (q_heads * HD) +
                    q_head * HD;
                base0[d0] = output_accum[qh][0][i];
                base0[d1] = output_accum[qh][1][i];
            }
        }
        if (tid < kQueryRows) {
            const int token = query0 + tid;
            if (token < query_end) {
                float* dst = part_ml +
                    (static_cast<std::int64_t>(blockIdx.z) * width_local + (token - column_begin)) *
                        (q_heads * 2) +
                    q_head * 2;
                dst[0] = running_m[qh * kQueryRows + tid];
                dst[1] = running_l[qh * kQueryRows + tid];
            }
        }
    }
}

struct GqaCodes { U32x4 c0, c1; float scale; };

__device__ __forceinline__ GqaCodes gqa_codes_load(const void* __restrict__ pages, const __half* __restrict__ scales, int d0,
                                                   int token_in_page, int kv_head, int physical_page, int kv_heads) {
    GqaCodes r;
    r.scale = __half2float(
        scales[cache_scale_offset(d0 / kQuantGroup, token_in_page, kv_head, physical_page, kv_heads)]);
    const std::uint8_t* src = static_cast<const std::uint8_t*>(pages) +
        cache_i4_code_offset(d0 / 2, token_in_page, kv_head, physical_page, kv_heads);
    r.c0 = *reinterpret_cast<const U32x4*>(src);
    r.c1 = *reinterpret_cast<const U32x4*>(src + 16);
    return r;
}

template <class Emit>
__device__ __forceinline__ void gqa_codes_emit(const GqaCodes& cr, const void* __restrict__ pages, int d0, int token_in_page,
                                               int kv_head, int physical_page, int kv_heads, Emit emit) {
    const std::uint32_t w[8] = {cr.c0[0], cr.c0[1], cr.c0[2], cr.c0[3], cr.c1[0], cr.c1[1], cr.c1[2], cr.c1[3]};
    if (__builtin_expect(gqa_scale_finite(cr.scale), 1)) {
#pragma unroll
        for (int widx = 0; widx < 8; ++widx) {
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const std::uint8_t byte = static_cast<std::uint8_t>(w[widx] >> (b * 8));
                const std::uint32_t rlo =
                    gqa_rne_hi_finite(static_cast<float>(static_cast<int>((byte & 0x0Fu) ^ 0x08u) - 8) * cr.scale);
                const std::uint32_t rhi =
                    gqa_rne_hi_finite(static_cast<float>(static_cast<int>((byte >> 4) ^ 0x08u) - 8) * cr.scale);
                emit(widx * 4 + b, rlo, rhi);
            }
        }
    } else {
        const std::uint8_t* src = static_cast<const std::uint8_t*>(pages) +
            cache_i4_code_offset(d0 / 2, token_in_page, kv_head, physical_page, kv_heads);
#pragma unroll 1
        for (int j = 0; j < 32; ++j) {
            const std::uint8_t byte = src[j];
            const float flo = static_cast<float>(static_cast<int>((byte & 0x0Fu) ^ 0x08u) - 8) * cr.scale;
            const float fhi = static_cast<float>(static_cast<int>((byte >> 4) ^ 0x08u) - 8) * cr.scale;
            emit(j, static_cast<std::uint32_t>(float_to_bf16_rne(flo)) << 16,
                 static_cast<std::uint32_t>(float_to_bf16_rne(fhi)) << 16);
        }
    }
}

template <bool kQEarly = false, int kQkMode = 0, bool kHackLds = false,
          bool kNativeQk = false, bool kNativePv = false, bool kHeadMajorPv = false, int kQPerKv = 6>
__launch_bounds__(256, 1) __global__ void gqa_prefill_grouped_wmma_kernel_v3(
    const std::uint16_t* __restrict__ q,
    const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ table_rows,
    const std::int32_t* __restrict__ block_tables,
    int logical_pages,
    const void* __restrict__ k_pages,
    const void* __restrict__ v_pages,
    const __half* __restrict__ k_scales,
    const __half* __restrict__ v_scales,
    int q_heads,
    int kv_heads,
    float scale,
    std::uint16_t* __restrict__ out,
    int tokens,
    int column_begin,
    int width,
    int n_split,
    float* __restrict__ part_acc,
    float* __restrict__ part_ml) {
    constexpr int kQueryRows = 16;
    constexpr int kKeyCols = 64;
    static_assert(kQPerKv == 6 || (kQPerKv == 3 && !kQEarly && kQkMode == 0 && !kHackLds));
    constexpr int kHeadGroups = 6 / kQPerKv;
    constexpr int kKStride = kWmStride;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    constexpr bool native_qk = kNativeQk;
    constexpr bool native_pv = kNativePv;
#else
    constexpr bool native_qk = false;
    constexpr bool native_pv = false;
#endif
#ifdef STARLIGHT_GQA_WMMA_ABLATE
    const int abl = gqa_dbg_prefill_ablate;
#else
    constexpr int abl = 0;
#endif
#ifdef STARLIGHT_GQA_PREFILL_MUTANT
    const int mut = gqa_dbg_prefill_mutant;
#else
    constexpr int mut = 0;
#endif
    constexpr int kKvElems = kHackLds ? kKeyCols * 132 : kKeyCols * kKStride;
    __shared__ __align__(16) std::uint16_t kv_shared[kKvElems];
    __shared__ __align__(16) float sp[kQPerKv * kQueryRows * kKeyCols];
    __shared__ float running_m[kQPerKv * kQueryRows];
    __shared__ float running_l[kQPerKv * kQueryRows];
    __shared__ float block_alpha[kQPerKv * kQueryRows];
    __shared__ int query_positions[kQueryRows];
    __shared__ int max_query_position;
    std::uint16_t* const sp16 = reinterpret_cast<std::uint16_t*>(sp);

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int kv_head = static_cast<int>(blockIdx.y) / kHeadGroups;
    const int q_head_base = kv_head * 6 + (static_cast<int>(blockIdx.y) % kHeadGroups) * kQPerKv;
    const int query0 = column_begin + static_cast<int>(blockIdx.x) * kQueryRows;
    const int query_end = column_begin + width;
    const int st_key = tid >> 2;
    const int st_d0 = (tid & 3) * 64;

    if (tid < kQueryRows) {
        const int token = query0 + tid;
        query_positions[tid] = token < query_end ? positions[token] : -1;
    }
    if (tid < kQPerKv * kQueryRows) {
        running_m[tid] = -INFINITY;
        running_l[tid] = 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        int maximum = -1;
        for (int row = 0; row < kQueryRows; ++row) {
            maximum = max(maximum, query_positions[row]);
        }
        max_query_position = maximum;
    }
    __syncthreads();

    F32x8 output_accum[kQPerKv][2] = {};

    const int key_blocks = (max_query_position + kKeyCols) / kKeyCols;
    const int spb = (key_blocks + n_split - 1) / n_split;
    const int kb_lo = static_cast<int>(blockIdx.z) * spb;
    const int kb_hi = kb_lo >= key_blocks
        ? kb_lo
        : (kb_lo + spb < key_blocks ? kb_lo + spb : key_blocks);

    const int table_row0 = table_rows[0];
    int physical_page = -1;
    if (kb_lo < kb_hi) {
        const int key0 = kb_lo * kKeyCols;
        physical_page = (key0 / PAGE) < logical_pages ? physical_page_for(block_tables, logical_pages, table_row0, key0) : -1;
    }

    const int q_row = lane & 15;
    const int q_row0 = (lane >> 4) * 8;
    const int q_token = query0 + q_row;
    const std::uint16_t* q_head_ptr = q + static_cast<std::int64_t>(q_token < query_end ? q_token : query_end - 1) * q_heads * HD +
                                      (q_head_base + (wave < kQPerKv ? wave : 0)) * HD + (lane >> 4) * 8;
    const std::uint16_t* q_head_ptr_base = q + static_cast<std::int64_t>(q_token < query_end ? q_token : query_end - 1) * q_heads * HD +
                                           q_head_base * HD + (lane >> 4) * 8;

    for (int key_block = kb_lo; key_block < kb_hi; ++key_block) {
        const int key0 = key_block * kKeyCols;

        const int position = key0 + st_key;
        const bool tvalid = physical_page >= 0 && position <= max_query_position;
        const int ld_page = tvalid ? physical_page : 0;
        const int ld_tok = tvalid ? position % PAGE : 0;
        GqaCodes kc = {}, vc = {};
        if (abl != 1) { kc = gqa_codes_load(k_pages, k_scales, st_d0, ld_tok, kv_head, ld_page, kv_heads); }
        Bf16x8 q_frag[16];
        if constexpr (kQEarly) {
        if (wave < kQPerKv && abl != 2) {
            const std::uint16_t* qp = q_head_ptr;
            {
                std::uint64_t qpv = reinterpret_cast<std::uint64_t>(qp);
                asm volatile("" : "+v"(qpv));
                qp = reinterpret_cast<const std::uint16_t*>(qpv);
            }
#pragma unroll
            for (int step = 0; step < 16; ++step) {
                if (abl != 6) {
                    *reinterpret_cast<U32x4*>(&q_frag[step]) = *reinterpret_cast<const U32x4*>(qp + step * 16);
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { q_frag[step][i] = 0; }
                }
            }
        }
        }
        int next_page = -1;
        if (key_block + 1 < kb_hi) {
            const int nkey0 = (key_block + 1) * kKeyCols;
            next_page = (nkey0 / PAGE) < logical_pages ? physical_page_for(block_tables, logical_pages, table_row0, nkey0) : -1;
        }

        if (abl != 1) {
            std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(&kv_shared[st_key * kKStride + st_d0]);
            if (tvalid) {
                gqa_codes_emit(kc, k_pages, st_d0, ld_tok, kv_head, ld_page, kv_heads,
                               [&](int j, std::uint32_t rlo, std::uint32_t rhi) {
                                   dst[j] = __builtin_amdgcn_perm(rhi, rlo, 0x07060302U);
                               });
            } else {
#pragma unroll
                for (int w = 0; w < 32; ++w) { dst[w] = 0; }
            }
        }
        __syncthreads();

        if constexpr (kQkMode == 0) {
            if (wave < kQPerKv && abl != 2) {
                if constexpr (!kQEarly && !native_qk) {
                    const std::uint16_t* qp = q_head_ptr;
                    std::uint64_t qpv = reinterpret_cast<std::uint64_t>(qp);
                    asm volatile("" : "+v"(qpv));
                    qp = reinterpret_cast<const std::uint16_t*>(qpv);
#pragma unroll
                    for (int step = 0; step < 16; ++step) {
                        *reinterpret_cast<U32x4*>(&q_frag[step]) = *reinterpret_cast<const U32x4*>(qp + step * 16);
                    }
                }
                F32x8 sacc[4] = {};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                if constexpr (native_qk) {
                    const std::uint16_t* qp = q_head_ptr - (lane >> 4) * 8;
#pragma unroll
                    for (int step = 0; step < 16; ++step) {
                        const auto a = *reinterpret_cast<const ::starlight::gfx11::s16x16*>(qp + step * 16);
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const auto* kp = &kv_shared[(t * 16 + (lane & 15)) * kKStride + step * 16];
                            union { Bf16x8 half[2]; ::starlight::gfx11::s16x16 full; } b;
                            b.half[0] = gqa_ld8_b64x2(kp);
                            b.half[1] = gqa_ld8_b64x2(kp + 8);
                            sacc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b.full, sacc[t]);
                        }
                    }
#pragma unroll
                    for (int t = 0; t < 4; ++t)
                        sacc[t] = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(sacc[t], (lane >> 4) != 0);
                } else
#endif
                {
#pragma unroll
                for (int step = 0; step < 16; ++step) {
                    const int fragment_d = step * 16 + (lane >> 4) * 8;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const Bf16x8 b = gqa_ld8_b64x2(&kv_shared[(t * 16 + (lane & 15)) * kKStride + fragment_d]);
#if defined(__HIP_DEVICE_COMPILE__)
                        sacc[t] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(q_frag[step], b, sacc[t]);
#endif
                    }
                }
                }
#pragma unroll
                for (int t = 0; t < 4; ++t) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = q_row0 + i;
                        const int key = t * 16 + (lane & 15);
                        sp[(wave * kQueryRows + row) * kKeyCols + key] =
                            query_positions[row] >= key0 + key ? sacc[t][i] * scale : -INFINITY;
                    }
                }
            }
        } else {
            if (abl != 2) {
                const int tile = wave & 3;
#pragma unroll
                for (int qpass = 0; qpass < 3; ++qpass) {
                    const int head = 2 * qpass + (wave >> 2);
                    std::uint64_t qpv = reinterpret_cast<std::uint64_t>(q_head_ptr_base + head * HD);
                    asm volatile("" : "+v"(qpv));
                    const std::uint16_t* qp = reinterpret_cast<const std::uint16_t*>(qpv);
#pragma unroll
                    for (int step = 0; step < 16; ++step) {
                        *reinterpret_cast<U32x4*>(&q_frag[step]) = *reinterpret_cast<const U32x4*>(qp + step * 16);
                    }
                    F32x8 sacc = {};
#pragma unroll
                    for (int step = 0; step < 16; ++step) {
                        const int fragment_d = step * 16 + (lane >> 4) * 8;
                        const Bf16x8 b = gqa_ld8_b64x2(&kv_shared[(tile * 16 + (lane & 15)) * kKStride + fragment_d]);
#if defined(__HIP_DEVICE_COMPILE__)
                        sacc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(q_frag[step], b, sacc);
#endif
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const int row = q_row0 + i;
                        const int key = tile * 16 + (lane & 15);
                        sp[(head * kQueryRows + row) * kKeyCols + key] =
                            query_positions[row] >= key0 + key ? sacc[i] * scale : -INFINITY;
                    }
                }
            }
        }
        __syncthreads();

        if (abl != 4) { vc = gqa_codes_load(v_pages, v_scales, st_d0, ld_tok, kv_head, ld_page, kv_heads); }
        if (abl != 3) {
#pragma unroll
            for (int round = 0; round < (kQPerKv + 1) / 2; ++round) {
                const int rh = round * 32 + (tid >> 3);
                if (rh >= kQPerKv * kQueryRows) continue;
                const int jc = tid & 7;
                const float* s_row = &sp[rh * kKeyCols];
                float sv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) { sv[i] = s_row[jc * 8 + i]; }

                float m8 = -INFINITY;
#pragma unroll
                for (int i = 0; i < 8; ++i) { m8 = fmaxf(m8, sv[i]); }
                m8 = fmaxf(m8, gqa_dpp_f32<0xB1>(m8));
                m8 = fmaxf(m8, gqa_dpp_f32<0x4E>(m8));
                m8 = fmaxf(m8, gqa_dpp_f32<0x141>(m8));

                const float old_m = running_m[rh];
                const float new_m = fmaxf(old_m, m8);
                const float alpha = old_m == -INFINITY ? 0.0f : expf(old_m - new_m);

                float pv[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    pv[i] = sv[i] == -INFINITY ? 0.0f : expf(sv[i] - new_m);
                }
                U32x4 packed;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    std::uint16_t lo = float_to_bf16_rne(pv[2 * w]);
                    std::uint16_t hi = float_to_bf16_rne(pv[2 * w + 1]);
#ifdef STARLIGHT_GQA_PREFILL_MUTANT
                    if (mut == 3) {
                        lo = static_cast<std::uint16_t>(__float_as_uint(pv[2 * w]) >> 16);
                        hi = static_cast<std::uint16_t>(__float_as_uint(pv[2 * w + 1]) >> 16);
                    }
#endif
                    packed[w] = static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
                }

                float t = 0.0f;
#ifdef STARLIGHT_GQA_PREFILL_MUTANT
                if (mut == 1) {
#pragma unroll
                    for (int i = 7; i >= 0; --i) { t += pv[i]; }
#pragma unroll
                    for (int s = 1; s < 8; ++s) {
                        t = gqa_dpp_f32<0x111>(t);
#pragma unroll
                        for (int i = 7; i >= 0; --i) { t += pv[i]; }
                    }
                } else if (mut == 2) {
                    float local = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) { local += pv[i]; }
                    t += local;
#pragma unroll
                    for (int s = 1; s < 8; ++s) {
                        t = gqa_dpp_f32<0x111>(t);
                        t += local;
                    }
                } else
#endif
                {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { t += pv[i]; }
#pragma unroll
                    for (int s = 1; s < 8; ++s) {
                        t = gqa_dpp_f32<0x111>(t);
#pragma unroll
                        for (int i = 0; i < 8; ++i) { t += pv[i]; }
                    }
                }

                int pidx = rh * 128 + ((jc ^ (rh & 7)) << 3);
#ifdef STARLIGHT_GQA_PREFILL_MUTANT
                if (mut == 4) { pidx = rh * 128 + ((jc ^ (rh & 3)) << 3); }
#endif
                *reinterpret_cast<U32x4*>(&sp16[pidx]) = packed;
                if (jc == 7) {
                    block_alpha[rh] = alpha;
                    running_m[rh] = new_m;
                    running_l[rh] = running_l[rh] * alpha + t;
                }
            }
        }

        if (abl != 4) {
            if (tvalid) {
                gqa_codes_emit(vc, v_pages, st_d0, ld_tok, kv_head, ld_page, kv_heads,
                               [&](int j, std::uint32_t rlo, std::uint32_t rhi) {
                                   kv_shared[gqa_vt_idx(st_d0 + j * 2 + 0, st_key)] = static_cast<std::uint16_t>(rlo >> 16);
                                   kv_shared[gqa_vt_idx(st_d0 + j * 2 + 1, st_key)] = static_cast<std::uint16_t>(rhi >> 16);
                               });
            } else {
#pragma unroll
                for (int i = 0; i < 64; ++i) { kv_shared[gqa_vt_idx(st_d0 + i, st_key)] = 0; }
            }
        }
        __syncthreads();

        {
            const int d_base0 = (wave * 2 + 0) * 16 + (lane & 15);
            const int d_base1 = (wave * 2 + 1) * 16 + (lane & 15);
            const int q_sub = (lane >> 4) * 8;
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            if constexpr (native_pv && kHeadMajorPv) {
#pragma unroll
                for (int qh = 0; qh < kQPerKv; ++qh) {
                    F32x8 c0 = {}, c1 = {};
                    for (int key_step = 0; key_step < kKeyCols && abl != 5; key_step += 16) {
                        union Fragment { Bf16x8 half[2]; ::starlight::gfx11::s16x16 full; } a, b0, b1;
                        const int d_mut = mut == 5 ? 1 : 0;
                        const int rh = qh * kQueryRows + q_row;
                        a.half[0] = *reinterpret_cast<const Bf16x8*>(&sp16[rh * 128 + (((key_step >> 3) ^ (rh & 7)) << 3)]);
                        a.half[1] = *reinterpret_cast<const Bf16x8*>(&sp16[rh * 128 + ((((key_step + 8) >> 3) ^ (rh & 7)) << 3)]);
                        b0.half[0] = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base0 ^ d_mut, key_step)]);
                        b0.half[1] = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base0 ^ d_mut, key_step + 8)]);
                        b1.half[0] = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base1, key_step)]);
                        b1.half[1] = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base1, key_step + 8)]);
                        c0 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.full, b0.full, c0);
                        c1 = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.full, b1.full, c1);
                    }
                    c0 = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(c0, (lane >> 4) != 0);
                    c1 = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(c1, (lane >> 4) != 0);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float a = block_alpha[qh * kQueryRows + q_sub + i];
                        output_accum[qh][0][i] = fmaf(output_accum[qh][0][i], a, c0[i]);
                        output_accum[qh][1][i] = fmaf(output_accum[qh][1][i], a, c1[i]);
                    }
                }
            } else
#endif
            {
            F32x8 block_accum[kQPerKv][2] = {};
            for (int key_step = 0; key_step < kKeyCols && abl != 5; key_step += 16) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                if constexpr (native_pv) {
                    union Fragment { Bf16x8 half[2]; ::starlight::gfx11::s16x16 full; } b0, b1;
                    const int d_mut = mut == 5 ? 1 : 0;
                    b0.half[0] = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base0 ^ d_mut, key_step)]);
                    b0.half[1] = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base0 ^ d_mut, key_step + 8)]);
                    b1.half[0] = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base1, key_step)]);
                    b1.half[1] = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base1, key_step + 8)]);
#pragma unroll
                    for (int qh = 0; qh < kQPerKv; ++qh) {
                        const int rh = qh * kQueryRows + q_row;
                        Fragment a;
                        a.half[0] = *reinterpret_cast<const Bf16x8*>(&sp16[rh * 128 + (((key_step >> 3) ^ (rh & 7)) << 3)]);
                        a.half[1] = *reinterpret_cast<const Bf16x8*>(&sp16[rh * 128 + ((((key_step + 8) >> 3) ^ (rh & 7)) << 3)]);
                        block_accum[qh][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.full, b0.full, block_accum[qh][0]);
                        block_accum[qh][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.full, b1.full, block_accum[qh][1]);
                    }
                } else
#endif
                {
                const int fragment_key = key_step + (lane >> 4) * 8;
                Bf16x8 b0, b1;
                const int d_mut = mut == 5 ? 1 : 0;
                b0 = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base0 ^ d_mut, fragment_key)]);
                b1 = *reinterpret_cast<const Bf16x8*>(&kv_shared[gqa_vt_idx(d_base1, fragment_key)]);
#pragma unroll
                for (int qh = 0; qh < kQPerKv; ++qh) {
                    const int rh = qh * kQueryRows + q_row;
                    const Bf16x8 a = *reinterpret_cast<const Bf16x8*>(&sp16[rh * 128 + (((fragment_key >> 3) ^ (rh & 7)) << 3)]);
#if defined(__HIP_DEVICE_COMPILE__)
                    block_accum[qh][0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b0, block_accum[qh][0]);
                    block_accum[qh][1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b1, block_accum[qh][1]);
#endif
                }
                }
            }
#pragma unroll
            for (int qh = 0; qh < kQPerKv; ++qh) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                if constexpr (native_pv) {
                    block_accum[qh][0] = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(block_accum[qh][0], (lane >> 4) != 0);
                    block_accum[qh][1] = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(block_accum[qh][1], (lane >> 4) != 0);
                }
#endif
                const float* alpha_qh = &block_alpha[qh * kQueryRows];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float a = alpha_qh[q_sub + i];
                    output_accum[qh][0][i] = fmaf(output_accum[qh][0][i], a, block_accum[qh][0][i]);
                    output_accum[qh][1][i] = fmaf(output_accum[qh][1][i], a, block_accum[qh][1][i]);
                }
            }
            }
        }
        __syncthreads();

        physical_page = next_page;
    }

    const int d0 = (wave * 2 + 0) * 16 + (lane & 15);
    const int d1 = (wave * 2 + 1) * 16 + (lane & 15);
    const int q_sub = (lane >> 4) * 8;

    if (n_split == 1) {
#pragma unroll
        for (int qh = 0; qh < kQPerKv; ++qh) {
            const int q_head = q_head_base + qh;
            const float* l_qh = &running_l[qh * kQueryRows];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int q_row_i = q_sub + i;
                const int token0 = query0 + q_row_i;
                if (token0 < query_end) {
                    out[static_cast<std::int64_t>(token0) * q_heads * HD + q_head * HD + d0] =
                        float_to_bf16_rne(output_accum[qh][0][i] / l_qh[q_row_i]);
                    out[static_cast<std::int64_t>(token0) * q_heads * HD + q_head * HD + d1] =
                        float_to_bf16_rne(output_accum[qh][1][i] / l_qh[q_row_i]);
                }
            }
        }
        return;
    }

    const int width_local = width;
#pragma unroll
    for (int qh = 0; qh < kQPerKv; ++qh) {
        const int q_head = q_head_base + qh;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q_row_i = q_sub + i;
            const int token0 = query0 + q_row_i;
            if (token0 < query_end) {
                float* base0 = part_acc +
                    (static_cast<std::int64_t>(blockIdx.z) * width_local + (token0 - column_begin)) *
                        (q_heads * HD) +
                    q_head * HD;
                base0[d0] = output_accum[qh][0][i];
                base0[d1] = output_accum[qh][1][i];
            }
        }
        if (tid < kQueryRows) {
            const int token = query0 + tid;
            if (token < query_end) {
                float* dst = part_ml +
                    (static_cast<std::int64_t>(blockIdx.z) * width_local + (token - column_begin)) *
                        (q_heads * 2) +
                    q_head * 2;
                dst[0] = running_m[qh * kQueryRows + tid];
                dst[1] = running_l[qh * kQueryRows + tid];
            }
        }
    }
}

template <int kMode>
__global__ __launch_bounds__(256, 1) void gqa_small_t_partial_wmma_kernel_v2(
    const std::uint16_t* __restrict__ q, const std::int32_t* __restrict__ pos,
    const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ block_tables,
    int logical_pages, const void* __restrict__ k_pages, const void* __restrict__ v_pages,
    const __half* __restrict__ k_scales, const __half* __restrict__ v_scales, float scale,
    int tokens, int full_width, int column_begin, int logical_capacity, int split_count,
    const std::int32_t* valid_columns, std::uint16_t* __restrict__ partial_acc,
    float* __restrict__ partial_m, float* __restrict__ partial_l,
    int token_offset = 0, int tokens_total = 0)
{
    constexpr int kGroup = kQHeads / kKvHeads;
#ifdef STARLIGHT_GQA_WMMA_ABLATE
    const int abl = gqa_dbg_ablate;
#else
    constexpr int abl = 0;
#endif
    const int kvh   = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int batch = static_cast<int>(blockIdx.z);
    const int tid   = static_cast<int>(threadIdx.x);
    if (kvh >= kKvHeads || tokens < 1 || tokens > 4) { return; }

    const int total_t = tokens_total > 0 ? tokens_total : tokens;
    pos += column_begin + batch * full_width + token_offset;
    q += static_cast<std::int64_t>(HD) * kQHeads * (column_begin + batch * full_width + token_offset);
    const std::int64_t batch_partial =
        static_cast<std::int64_t>(batch) * HD * kQHeads * total_t * split_count;
    const std::int64_t batch_stat =
        static_cast<std::int64_t>(batch) * kQHeads * total_t * split_count;
    partial_acc += batch_partial;
    partial_m += batch_stat;
    partial_l += batch_stat;

    int valid_tokens = tokens;
    if (valid_columns != nullptr) {
        const int remaining = valid_columns[batch] - (column_begin + token_offset);
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }
    const auto write_neutral = [&]() {
        for (int sub = 0; sub < kGroup; ++sub) {
            const int qh = kvh * kGroup + sub;
            for (int token = tid; token < tokens; token += 256) {
                const int gtok = token_offset + token;
                partial_m[gqa_partial_stat_index(qh, gtok, split, total_t)] = -INFINITY;
                partial_l[gqa_partial_stat_index(qh, gtok, split, total_t)] = 0.0f;
            }
            for (int idx = tid; idx < tokens * HD; idx += 256) {
                const int token = idx / HD;
                const int d     = idx - token * HD;
                const int gtok  = token_offset + token;
                partial_acc[gqa_partial_acc_index(qh, d, gtok, split, total_t)] = 0;
            }
        }
    };
    if (valid_tokens == 0) { write_neutral(); return; }
    const int last_pos = pos[valid_tokens - 1];
    if (pos[0] < 0 || last_pos < 0 || last_pos >= logical_capacity) { write_neutral(); return; }

    const int window     = last_pos + 1;
    int active_splits    = gqa_hip_default_splits(window);
    active_splits        = active_splits < split_count ? active_splits : split_count;
    if (split >= active_splits) { return; }

    const int logical_tiles = (window + kKeyTile - 1) / kKeyTile;
    const bool tile_split   = logical_tiles >= active_splits;
    const int units =
        tile_split ? (logical_tiles + active_splits - 1) / active_splits
                   : (window + active_splits - 1) / active_splits;
    const int unit        = tile_split ? kKeyTile : 1;
    const int split_start = split * units * unit;
    const int split_limit = split_start + units * unit;
    const int split_end   = split_limit < window ? split_limit : window;
    if (split_start >= split_end) { write_neutral(); return; }
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];

    __shared__ __align__(16) std::uint16_t q_s[kWmPad * kWmStride];
    __shared__ __align__(16) std::uint16_t kv_s[kKeyTile * kWmStride];
    __shared__ float sS[kWmRows][kKeyTile];
    __shared__ float alpha_s[kWmPad];
    __shared__ __align__(16) std::uint16_t sPh[kWmPad][kKeyTile];
    __shared__ __align__(16) std::uint16_t sPl[kWmPad][kKeyTile];
    __shared__ float run_ml[2 * kWmRows];
    __shared__ int qpos_s[kMaxSmallT];
    __shared__ int page_s[2][kKeyTile];

    for (int i = tid; i < kWmPad * HD; i += 256) {
        const int m = i / HD;
        const int d = i - m * HD;
        std::uint16_t v = 0;
        if (m < kWmRows) {
            const int sub   = m / kWmTokens;
            const int token = m - sub * kWmTokens;
            if (token < valid_tokens) {
                v = q[gqa_q_index(kvh * kGroup + sub, d, token)];
            }
        }
        q_s[m * kWmStride + d] = v;
    }
    for (int token = tid; token < kMaxSmallT; token += 256) {
        qpos_s[token] = token < valid_tokens ? pos[token] : -1;
    }
    for (int m = tid; m < kWmPad; m += 256) {
        if (m < kWmRows) {
            run_ml[m]           = -INFINITY;
            run_ml[kWmRows + m] = 0.0f;
        }
        alpha_s[m] = 0.0f;
        for (int key = 0; key < kKeyTile; ++key) { sPh[m][key] = 0; sPl[m][key] = 0; }
    }
    for (int key = tid; key < kKeyTile; key += 256) {
        page_s[0][key] =
            key < (split_end - split_start < kKeyTile ? split_end - split_start : kKeyTile)
                ? physical_page_for(block_tables, logical_pages, table_row,
                                    split_start + key)
                : -1;
    }
    __syncthreads();

    const int lane  = tid & 31;
    const int wave  = tid >> 5;
    const int qk_mt = wave / 4;
    const int qk_kt = wave - qk_mt * 4;
    const int h8    = (lane >> 4) * 8;
    const int pv_mt = wave / 4;
    const int pv_dg = wave - pv_mt * 4;
#if defined(STARLIGHT_GQA_WMMA_QKONLY) || defined(STARLIGHT_GQA_WMMA_ABLATE)
    const bool qkonly = gqa_wmma_qkonly != 0;
#else
    constexpr bool qkonly = false;
#endif

    F32x8 oacc[4];
#pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { oacc[dt][e] = 0.f; }
    }
    float tacc[kGroup][kMaxSmallT];
#pragma unroll
    for (int s2 = 0; s2 < kGroup; ++s2) {
#pragma unroll
        for (int t2 = 0; t2 < kMaxSmallT; ++t2) { tacc[s2][t2] = 0.0f; }
    }

    int tile_index = 0;
    for (int key0 = split_start; key0 < split_end; key0 += kKeyTile, ++tile_index) {
        const int buf    = tile_index & 1;
        const int tile_n = split_end - key0 < kKeyTile ? split_end - key0 : kKeyTile;
        if (key0 + kKeyTile < split_end) {
            const int next_n = split_end - (key0 + kKeyTile) < kKeyTile
                                   ? split_end - (key0 + kKeyTile)
                                   : kKeyTile;
            for (int key = tid; key < kKeyTile; key += 256) {
                page_s[buf ^ 1][key] = key < next_n
                                           ? physical_page_for(block_tables, logical_pages,
                                                               table_row,
                                                               key0 + kKeyTile + key)
                                           : -1;
            }
        }
        __syncthreads();
        if (abl != 1) {
            const int key   = tid / 4;
            const int d0    = (tid % 4) * 64;
            const int page  = key < tile_n ? page_s[buf][key] : -1;
            if (page >= 0) {
                gqa_stage_key_quarter<kMode>(k_pages, k_scales, &kv_s[key * kWmStride + d0], d0,
                                             (key0 + key) % PAGE, kvh, page, kKvHeads);
            } else {
                std::uint32_t* dst =
                    reinterpret_cast<std::uint32_t*>(&kv_s[key * kWmStride + d0]);
#pragma unroll
                for (int w = 0; w < 32; ++w) { dst[w] = 0; }
            }
        }
        __syncthreads();
        if (abl != 2) {
            Bf16x8 a{}, b{};
            F32x8 acc{};
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc[e] = 0.f; }
#pragma unroll
            for (int ks = 0; ks < HD / 16; ++ks) {
                const int db = ks * 16 + h8;
                a = gqa_ld8_b64x2(&kv_s[(qk_kt * 16 + (lane & 15)) * kWmStride + db]);
                b = gqa_ld8_b64x2(&q_s[(qk_mt * 16 + (lane & 15)) * kWmStride + db]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
            }
            const int m = qk_mt * 16 + (lane & 15);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int key = qk_kt * 16 + h8 + e;
                if (m < kWmRows) { sS[m][key] = acc[e]; }
            }
        }
        __syncthreads();
        if (abl != 3) {
            for (int i = tid; i < kWmRows * kKeyTile; i += 256) {
                const int m     = i / kKeyTile;
                const int key   = i - m * kKeyTile;
                const int sub   = m / kWmTokens;
                const int token = m - sub * kWmTokens;
                float s = -INFINITY;
                if (token < tokens && key < tile_n && qpos_s[token] >= key0 + key) {
                    s = sS[m][key] * scale;
                }
                sS[m][key] = s;
            }
        }
        __syncthreads();
        if (abl != 3) {
            const int m    = tid >> 3;
            const int c    = tid & 7;
            const bool row_ok = m < kWmRows && ((m % kWmTokens) < tokens);
            float lm = -INFINITY;
            if (row_ok) {
#pragma unroll
                for (int j = 0; j < 8; ++j) { lm = fmaxf(lm, sS[m][c * 8 + j]); }
            }
            lm = fmaxf(lm, __shfl_xor(lm, 1));
            lm = fmaxf(lm, __shfl_xor(lm, 2));
            lm = fmaxf(lm, __shfl_xor(lm, 4));
            float new_m = 0.0f, alpha = 0.0f;
            if (row_ok) {
                const float old_m = run_ml[m];
                new_m = fmaxf(old_m, lm);
                alpha = old_m == -INFINITY ? 0.0f : expf(old_m - new_m);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int key = c * 8 + j;
                    const float p = sS[m][key] == -INFINITY ? 0.0f : expf(sS[m][key] - new_m);
                    sS[m][key]    = p;
                    const std::uint16_t phi = float_to_bf16_rne(p);
                    sPh[m][key] = phi;
                    sPl[m][key] = float_to_bf16_rne(p - bf16_to_float(phi));
                }
            }
            __syncthreads();
            if (row_ok && c == 0) {
                float block_sum = 0.0f;
                for (int key = 0; key < kKeyTile; ++key) { block_sum += sS[m][key]; }
                run_ml[m]           = new_m;
                run_ml[kWmRows + m] = run_ml[kWmRows + m] * alpha + block_sum;
                alpha_s[m]          = alpha;
            }
        }
        __syncthreads();
        if (abl != 4) {
            const int key   = tid / 4;
            const int d0    = (tid % 4) * 64;
            const int page  = key < tile_n ? page_s[buf][key] : -1;
            if (page >= 0) {
                gqa_stage_v_transposed_quarter_sw<kMode>(
                    v_pages, v_scales, kv_s, d0,
                    (key0 + key) % PAGE, kvh, page, kKvHeads, key);
            } else {
#pragma unroll
                for (int i = 0; i < 64; ++i) {
                    kv_s[gqa_vt_idx(d0 + i, key)] = 0;
                }
            }
        }
        __syncthreads();
        if (qkonly) {
            const int d = tid;
#pragma unroll
            for (int sub = 0; sub < kGroup; ++sub) {
#pragma unroll
                for (int token = 0; token < kWmTokens; ++token) {
                    if (token >= tokens) { break; }
                    const int m = sub * kWmTokens + token;
                    float weighted = 0.0f;
                    for (int key = 0; key < tile_n; ++key) {
                        weighted = fmaf(sS[m][key],
                                        bf16_to_float(kv_s[gqa_vt_idx(d, key)]), weighted);
                    }
                    tacc[sub][token] = fmaf(tacc[sub][token], alpha_s[m], weighted);
                }
            }
        }
        __syncthreads();
        if (!qkonly && abl != 5) {
            const int d_base0 = (wave * 2 + 0) * 16 + (lane & 15);
            const int d_base1 = (wave * 2 + 1) * 16 + (lane & 15);
            const int q_row_base0 = 0 * 16 + (lane & 15);
            const int q_row_base1 = 1 * 16 + (lane & 15);
            F32x8 block_accum[4] = {};
            for (int key_step = 0; key_step < kKeyTile; key_step += 16) {
                const int fragment_key = key_step + (lane >> 4) * 8;
                const Bf16x8 a0 = *reinterpret_cast<const Bf16x8*>(&sPh[q_row_base0][fragment_key]);
                const Bf16x8 a1 = *reinterpret_cast<const Bf16x8*>(&sPh[q_row_base1][fragment_key]);
                const Bf16x8 b0 = *reinterpret_cast<const Bf16x8*>(&kv_s[gqa_vt_idx(d_base0, fragment_key)]);
                const Bf16x8 b1 = *reinterpret_cast<const Bf16x8*>(&kv_s[gqa_vt_idx(d_base1, fragment_key)]);
                block_accum[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a0, b0, block_accum[0]);
                block_accum[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a1, b0, block_accum[1]);
                block_accum[2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a0, b1, block_accum[2]);
                block_accum[3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a1, b1, block_accum[3]);
                const Bf16x8 al0 = *reinterpret_cast<const Bf16x8*>(&sPl[q_row_base0][fragment_key]);
                const Bf16x8 al1 = *reinterpret_cast<const Bf16x8*>(&sPl[q_row_base1][fragment_key]);
                block_accum[0] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    al0, b0, block_accum[0]);
                block_accum[1] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    al1, b0, block_accum[1]);
                block_accum[2] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    al0, b1, block_accum[2]);
                block_accum[3] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    al1, b1, block_accum[3]);
            }
            const int q_sub = (lane >> 4) * 8;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                oacc[0][i] = fmaf(oacc[0][i], alpha_s[0 + q_sub + i], block_accum[0][i]);
                oacc[1][i] = fmaf(oacc[1][i], alpha_s[16 + q_sub + i], block_accum[1][i]);
                oacc[2][i] = fmaf(oacc[2][i], alpha_s[0 + q_sub + i], block_accum[2][i]);
                oacc[3][i] = fmaf(oacc[3][i], alpha_s[16 + q_sub + i], block_accum[3][i]);
            }
        }
        __syncthreads();
    }

    (void)scale;
    if (qkonly) {
        const int d = tid;
        for (int sub = 0; sub < kGroup; ++sub) {
            const int qh = kvh * kGroup + sub;
#pragma unroll
            for (int token = 0; token < kWmTokens; ++token) {
                if (token >= tokens) { break; }
                const int gtok = token_offset + token;
                partial_m[gqa_partial_stat_index(qh, gtok, split, total_t)] =
                    run_ml[sub * kWmTokens + token];
                partial_l[gqa_partial_stat_index(qh, gtok, split, total_t)] =
                    run_ml[kWmRows + sub * kWmTokens + token];
                partial_acc[gqa_partial_acc_index(qh, d, gtok, split, total_t)] =
                    float_to_bf16_rne(tacc[sub][token]);
            }
        }
        return;
    }
    {
        const int d0 = (wave * 2 + 0) * 16 + (lane & 15);
        const int d1 = (wave * 2 + 1) * 16 + (lane & 15);
        const int q_sub = (lane >> 4) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q0 = 0 + q_sub + i;
            if (q0 < kWmRows) {
                const int sub = q0 / kWmTokens;
                const int token = q0 % kWmTokens;
                const int qh = kvh * kGroup + sub;
                if (token < tokens) {
                    const int gtok = token_offset + token;
                    partial_acc[gqa_partial_acc_index(qh, d0, gtok, split, total_t)] =
                        float_to_bf16_rne(oacc[0][i]);
                    partial_acc[gqa_partial_acc_index(qh, d1, gtok, split, total_t)] =
                        float_to_bf16_rne(oacc[2][i]);
                    if (d0 == 0) {
                        partial_m[gqa_partial_stat_index(qh, gtok, split, total_t)] = run_ml[q0];
                        partial_l[gqa_partial_stat_index(qh, gtok, split, total_t)] =
                            run_ml[kWmRows + q0];
                    }
                }
            }
            const int q1 = 16 + q_sub + i;
            if (q1 < kWmRows) {
                const int sub = q1 / kWmTokens;
                const int token = q1 % kWmTokens;
                const int qh = kvh * kGroup + sub;
                if (token < tokens) {
                    const int gtok = token_offset + token;
                    partial_acc[gqa_partial_acc_index(qh, d0, gtok, split, total_t)] =
                        float_to_bf16_rne(oacc[1][i]);
                    partial_acc[gqa_partial_acc_index(qh, d1, gtok, split, total_t)] =
                        float_to_bf16_rne(oacc[3][i]);
                    if (d0 == 0) {
                        partial_m[gqa_partial_stat_index(qh, gtok, split, total_t)] = run_ml[q1];
                        partial_l[gqa_partial_stat_index(qh, gtok, split, total_t)] =
                            run_ml[kWmRows + q1];
                    }
                }
            }
        }
    }
}

constexpr int kWideTokens  = 8;
constexpr int kWideChunk   = 4;
constexpr int kWideRows    = kWideTokens * (kQHeads / kKvHeads);
constexpr int kWideThreads = 256;
static_assert(kWideRows == 48, "three 16-row WMMA m-tiles");

#ifdef STARLIGHT_GQA_WIDE_MUTANT
__device__ int gqa_dbg_wide_mutant = 0;
#endif

struct GqaWideChunk {
    int state;
    int valid;
    int start;
    int limit;
    int end;
};

__device__ __forceinline__ GqaWideChunk gqa_wide_chunk_params(
    const std::int32_t* pos, const std::int32_t* valid_columns, int batch, int column_begin, int width, int g,
    int split, int split_count, int logical_capacity)
{
    GqaWideChunk c{0, 0, 0, 0, 0};
    const int token_offset = g * kWideChunk;
    const int tokens       = (width - token_offset) < kWideChunk ? (width - token_offset) : kWideChunk;
    int valid_tokens       = tokens;
    if (valid_columns != nullptr) {
        const int remaining = valid_columns[batch] - (column_begin + token_offset);
        valid_tokens        = remaining <= 0 ? 0 : (remaining < tokens ? remaining : tokens);
    }
    c.valid = valid_tokens;
    if (valid_tokens == 0) { c.state = 1; return c; }
    const int last_pos = pos[token_offset + valid_tokens - 1];
    if (pos[token_offset] < 0 || last_pos < 0 || last_pos >= logical_capacity) { c.state = 1; return c; }
    const int window  = last_pos + 1;
    int active_splits = gqa_hip_default_splits(window);
    active_splits     = active_splits < split_count ? active_splits : split_count;
    if (split >= active_splits) { return c; }
    const int logical_tiles = (window + kKeyTile - 1) / kKeyTile;
    const bool tile_split   = logical_tiles >= active_splits;
    const int units =
        tile_split ? (logical_tiles + active_splits - 1) / active_splits : (window + active_splits - 1) / active_splits;
    const int unit        = tile_split ? kKeyTile : 1;
    const int split_start = split * units * unit;
    const int split_limit = split_start + units * unit;
    const int split_end   = split_limit < window ? split_limit : window;
    if (split_start >= split_end) { c.state = 1; return c; }
    c.state = 2;
    c.start = split_start;
    c.limit = split_limit;
    c.end   = split_end;
    return c;
}

template <int kMode, bool kNativeQK = false, bool kNativePV = false>
__global__ __launch_bounds__(kWideThreads, 1) void gqa_small_t_partial_wmma_wide_kernel(
    const std::uint16_t* __restrict__ q, const std::int32_t* __restrict__ pos,
    const std::int32_t* __restrict__ table_rows, const std::int32_t* __restrict__ block_tables,
    int logical_pages, const void* __restrict__ k_pages, const void* __restrict__ v_pages,
    const __half* __restrict__ k_scales, const __half* __restrict__ v_scales, float scale,
    int width, int full_width, int column_begin, int logical_capacity, int split_count,
    const std::int32_t* valid_columns, std::uint16_t* __restrict__ partial_acc,
    float* __restrict__ partial_m, float* __restrict__ partial_l)
{
    static_assert(kMode == 2, "the wide verify kernel is the I4 path only");
    constexpr int kGroup = kQHeads / kKvHeads;
#ifdef STARLIGHT_GQA_WIDE_MUTANT
    const int mut = gqa_dbg_wide_mutant;
#else
    constexpr int mut = 0;
#endif
    const int kvh   = static_cast<int>(blockIdx.x);
    const int split = static_cast<int>(blockIdx.y);
    const int batch = static_cast<int>(blockIdx.z);
    const int tid   = static_cast<int>(threadIdx.x);
    if (kvh >= kKvHeads || width <= kWideChunk || width > kWideTokens) { return; }

    const int total_t = width;
    pos += column_begin + batch * full_width;
    q += static_cast<std::int64_t>(HD) * kQHeads * (column_begin + batch * full_width);
    const std::int64_t batch_partial = static_cast<std::int64_t>(batch) * HD * kQHeads * total_t * split_count;
    const std::int64_t batch_stat    = static_cast<std::int64_t>(batch) * kQHeads * total_t * split_count;
    partial_acc += batch_partial;
    partial_m += batch_stat;
    partial_l += batch_stat;

    struct BlockWideParams {
        int sw_start[2];
        int sw_end[2];
        int sw_mask[2];
        int n_sweeps;
        int chunk_state[2];
        int chunk_valid[2];
    };
    __shared__ BlockWideParams bwp;

    if (tid == 0) {
        const GqaWideChunk chunk0 = gqa_wide_chunk_params(pos, valid_columns, batch, column_begin, width, 0, split, split_count, logical_capacity);
        const GqaWideChunk chunk1 = gqa_wide_chunk_params(pos, valid_columns, batch, column_begin, width, 1, split, split_count, logical_capacity);
        bwp.chunk_state[0] = chunk0.state;
        bwp.chunk_state[1] = chunk1.state;
        bwp.chunk_valid[0] = chunk0.valid;
        bwp.chunk_valid[1] = chunk1.valid;
        const bool a_on = chunk0.state == 2;
        const bool b_on = chunk1.state == 2;
        int n_sweeps = 0;
        int sw_start0 = 0, sw_end0 = 0, sw_mask0 = 0, sw_start1 = 0, sw_end1 = 0, sw_mask1 = 0;
        if (a_on && b_on && ((chunk0.start == chunk1.start && chunk0.limit == chunk1.limit) || mut == 2)) {
            sw_start0 = chunk0.start;
            sw_end0   = mut == 3 ? (chunk0.end < chunk1.end ? chunk0.end : chunk1.end) : (chunk0.end > chunk1.end ? chunk0.end : chunk1.end);
            sw_mask0  = 3;
            n_sweeps  = 1;
        } else if (a_on && b_on) {
            sw_start0 = chunk0.start; sw_end0 = chunk0.end; sw_mask0 = 1;
            sw_start1 = chunk1.start; sw_end1 = chunk1.end; sw_mask1 = 2;
            n_sweeps  = 2;
        } else if (a_on) {
            sw_start0 = chunk0.start; sw_end0 = chunk0.end; sw_mask0 = 1;
            n_sweeps  = 1;
        } else {
            sw_start0 = chunk1.start; sw_end0 = chunk1.end; sw_mask0 = 2;
            n_sweeps  = 1;
        }
        bwp.sw_start[0] = sw_start0;
        bwp.sw_end[0]   = sw_end0;
        bwp.sw_mask[0]  = sw_mask0;
        bwp.sw_start[1] = sw_start1;
        bwp.sw_end[1]   = sw_end1;
        bwp.sw_mask[1]  = sw_mask1;
        bwp.n_sweeps    = n_sweeps;
    }
    __syncthreads();

    const auto chunk_state = [&](int g) { return bwp.chunk_state[g]; };
    const auto chunk_valid = [&](int g) { return bwp.chunk_valid[g]; };

    for (int g = 0; g < 2; ++g) {
        if (chunk_state(g) != 1 || mut == 6) { continue; }
        const int token_offset = g * kWideChunk;
        const int tokens       = (width - token_offset) < kWideChunk ? (width - token_offset) : kWideChunk;
        for (int sub = 0; sub < kGroup; ++sub) {
            const int qh = kvh * kGroup + sub;
            for (int token = tid; token < tokens; token += kWideThreads) {
                const int gtok = token_offset + token;
                partial_m[gqa_partial_stat_index(qh, gtok, split, total_t)] = -INFINITY;
                partial_l[gqa_partial_stat_index(qh, gtok, split, total_t)] = 0.0f;
            }
            for (int idx = tid; idx < tokens * HD; idx += kWideThreads) {
                const int token = idx / HD;
                const int d     = idx - token * HD;
                const int gtok  = token_offset + token;
                partial_acc[gqa_partial_acc_index(qh, d, gtok, split, total_t)] = 0;
            }
        }
    }
    const bool a_on = bwp.chunk_state[0] == 2;
    const bool b_on = bwp.chunk_state[1] == 2;
    if (!a_on && !b_on) { return; }

    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];

    __shared__ __align__(16) std::uint16_t kv_s[kKeyTile * kWmStride];
    __shared__ float sS[kWideRows][kKeyTile];
    __shared__ float alpha_s[kWideRows];
    __shared__ __align__(16) std::uint16_t sPh[kWideRows][kKeyTile];
    __shared__ __align__(16) std::uint16_t sPl[kWideRows][kKeyTile];
    __shared__ float run_ml[2 * kWideRows];
    __shared__ int qpos_s[kWideTokens];
    __shared__ int page_s[2][kKeyTile];

    for (int token = tid; token < kWideTokens; token += kWideThreads) {
        const int g  = token / kWideChunk;
        const int lt = token - g * kWideChunk;
        int pos_src  = token;
        if (mut == 9 && g == 1) { pos_src = lt; }
        qpos_s[token] = (token < width && chunk_state(g) == 2 && lt < chunk_valid(g)) ? pos[pos_src] : -1;
    }
    for (int m = tid; m < kWideRows; m += kWideThreads) {
        run_ml[m]             = -INFINITY;
        run_ml[kWideRows + m] = 0.0f;
        alpha_s[m]            = 0.0f;
    }
    for (int i = tid; i < kWideRows * kKeyTile; i += kWideThreads) {
        sPh[i / kKeyTile][i % kKeyTile] = 0;
        sPl[i / kKeyTile][i % kKeyTile] = 0;
    }

    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int h8   = (lane >> 4) * 8;
    __syncthreads();

    F32x8 oacc[2][3];
#pragma unroll
    for (int dp = 0; dp < 2; ++dp) {
#pragma unroll
        for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) { oacc[dp][mt][e] = 0.f; }
        }
    }

    for (int sweep = 0; sweep < bwp.n_sweeps; ++sweep) {
        const int s_start = bwp.sw_start[sweep];
        const int s_end   = bwp.sw_end[sweep];
        const int s_mask  = bwp.sw_mask[sweep];
        for (int key = tid; key < kKeyTile; key += kWideThreads) {
            page_s[0][key] =
                key < (s_end - s_start < kKeyTile ? s_end - s_start : kKeyTile)
                    ? physical_page_for(block_tables, logical_pages, table_row, s_start + key)
                    : -1;
        }
        int tile_index = 0;
        for (int key0 = s_start; key0 < s_end; key0 += kKeyTile, ++tile_index) {
            const int buf    = tile_index & 1;
            const int tile_n = s_end - key0 < kKeyTile ? s_end - key0 : kKeyTile;
            if (key0 + kKeyTile < s_end) {
                const int next_n = s_end - (key0 + kKeyTile) < kKeyTile ? s_end - (key0 + kKeyTile) : kKeyTile;
                for (int key = tid; key < kKeyTile; key += kWideThreads) {
                    page_s[buf ^ 1][key] =
                        key < next_n ? physical_page_for(block_tables, logical_pages, table_row, key0 + kKeyTile + key) : -1;
                }
            }
            __syncthreads();
            {
                const int key  = tid / 4;
                const int d0   = (tid % 4) * 64;
                const int page = key < tile_n ? page_s[buf][key] : -1;
                if (page >= 0) {
                    gqa_stage_key_quarter<kMode>(k_pages, k_scales, &kv_s[key * kWmStride + d0], d0,
                                                 (key0 + key) % PAGE, kvh, page, kKvHeads);
                } else {
                    std::uint32_t* dst = reinterpret_cast<std::uint32_t*>(&kv_s[key * kWmStride + d0]);
#pragma unroll
                    for (int w = 0; w < 32; ++w) { dst[w] = 0; }
                }
            }
            __syncthreads();
#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
                const int tile = wave + ti * 8;
                if (tile < 12) {
                    const int mt = tile >> 2;
                    const int kt = tile & 3;
                    const int m = mt * 16 + (lane & 15);
                    const int sub = m / kWideTokens;
                    const int token = m - sub * kWideTokens;
                    const int g = token / kWideChunk;
                    const int lt = token - g * kWideChunk;
                    const bool qok = token < width && chunk_state(g) == 2 && lt < chunk_valid(g);
                    const int q_token = (mut == 5 && g == 1) ? lt : token;
                    const std::uint16_t* qr = qok ? q + gqa_q_index(kvh * kGroup + sub, 0, q_token) : q;
                    F32x8 acc{};
#pragma unroll
                    for (int e = 0; e < 8; ++e) { acc[e] = 0.f; }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                    if constexpr (kNativeQK) {
#pragma unroll 4
                        for (int ks = 0; ks < HD / 16; ++ks) {
                            const auto* kp = &kv_s[(kt * 16 + (lane & 15)) * kWmStride + ks * 16];
                            union { Bf16x8 half[2]; ::starlight::gfx11::s16x16 full; } a, b;
                            a.half[0] = gqa_ld8_b64x2(kp);
                            a.half[1] = gqa_ld8_b64x2(kp + 8);
                            b.half[0] = qok ? *reinterpret_cast<const Bf16x8*>(qr + ks * 16) : Bf16x8{};
                            b.half[1] = qok ? *reinterpret_cast<const Bf16x8*>(qr + ks * 16 + 8) : Bf16x8{};
                            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.full, b.full, acc);
                        }
                        acc = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(acc, (lane >> 4) != 0);
                    } else
#endif
                    {
#pragma unroll 4
                        for (int ks = 0; ks < HD / 16; ++ks) {
                            const Bf16x8 a  = gqa_ld8_b64x2(&kv_s[(kt * 16 + (lane & 15)) * kWmStride + ks * 16 + h8]);
                            const Bf16x8 ql = *reinterpret_cast<const Bf16x8*>(qr + ks * 16 + h8);
                            const Bf16x8 qb = qok ? ql : Bf16x8{};
                            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, qb, acc);
                        }
                    }
#pragma unroll
                    for (int e = 0; e < 8; ++e) { sS[m][kt * 16 + h8 + e] = acc[e]; }
                }
            }
            __syncthreads();
            for (int i = tid; i < kWideRows * kKeyTile; i += kWideThreads) {
                const int m     = i / kKeyTile;
                const int key   = i - m * kKeyTile;
                const int token = m & (kWideTokens - 1);
                float s = -INFINITY;
                if (token < width && key < tile_n && qpos_s[token] >= key0 + key) {
                    s = sS[m][key] * scale;
                }
                sS[m][key] = s;
            }
            __syncthreads();
            {
                const int c = tid & 7;
#pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int m       = (tid >> 3) + pass * 32;
                    const int token   = m & (kWideTokens - 1);
                    const int g       = token >> 2;
                    const bool in_rng = m < kWideRows;
                    const bool row_ok = in_rng && token < width && (((s_mask >> g) & 1) != 0 || mut == 7);
                    float lm = -INFINITY;
                    if (row_ok) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) { lm = fmaxf(lm, sS[m][c * 8 + j]); }
                    }
                    lm = fmaxf(lm, __shfl_xor(lm, 1));
                    lm = fmaxf(lm, __shfl_xor(lm, 2));
                    lm = fmaxf(lm, __shfl_xor(lm, 4));
                    float new_m = 0.0f, alpha = 0.0f;
                    if (row_ok) {
                        const float old_m = run_ml[m];
                        new_m = fmaxf(old_m, lm);
                        alpha = old_m == -INFINITY ? 0.0f : expf(old_m - new_m);
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int key = c * 8 + j;
                            const float p = sS[m][key] == -INFINITY ? 0.0f : expf(sS[m][key] - new_m);
                            sS[m][key]    = p;
                            const std::uint16_t phi = float_to_bf16_rne(p);
                            sPh[m][key] = phi;
                            sPl[m][key] = float_to_bf16_rne(p - bf16_to_float(phi));
                        }
                    } else if (in_rng && mut != 4) {
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            sPh[m][c * 8 + j] = 0;
                            sPl[m][c * 8 + j] = 0;
                        }
                    }
                    if (c == 0 && in_rng) {
                        alpha_s[m] = row_ok ? alpha : (mut == 1 ? 0.0f : 1.0f);
                        if (row_ok) { run_ml[m] = new_m; }
                    }
                }
                __syncthreads();
                if (c == 0) {
#pragma unroll
                    for (int pass = 0; pass < 2; ++pass) {
                        const int m       = (tid >> 3) + pass * 32;
                        const int token   = m & (kWideTokens - 1);
                        const int g       = token >> 2;
                        const bool in_rng = m < kWideRows;
                        const bool row_ok = in_rng && token < width && (((s_mask >> g) & 1) != 0 || mut == 7);
                        if (row_ok) {
                            float block_sum = 0.0f;
                            for (int key = 0; key < kKeyTile; ++key) { block_sum += sS[m][key]; }
                            run_ml[kWideRows + m] = run_ml[kWideRows + m] * alpha_s[m] + block_sum;
                        }
                    }
                }
            }
            __syncthreads();
            {
                const int key  = tid / 4;
                const int d0   = (tid % 4) * 64;
                const int page = key < tile_n ? page_s[buf][key] : -1;
                if (page >= 0) {
                    gqa_stage_v_transposed_quarter_sw<kMode>(v_pages, v_scales, kv_s, d0, (key0 + key) % PAGE, kvh, page,
                                                             kKvHeads, key);
                } else {
#pragma unroll
                    for (int i = 0; i < 64; ++i) { kv_s[gqa_vt_idx(d0 + i, key)] = 0; }
                }
            }
            __syncthreads();
            {
                const int q_sub = (lane >> 4) * 8;
#pragma unroll
                for (int dp = 0; dp < 2; ++dp) {
                    const int d_base = (wave * 2 + dp) * 16 + (lane & 15);
#pragma unroll
                    for (int mt = 0; mt < 3; ++mt) {
                        F32x8 block_accum = {};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                        if constexpr (kNativePV) {
                            for (int key_step = 0; key_step < kKeyTile; key_step += 16) {
                                union { Bf16x8 half[2]; ::starlight::gfx11::s16x16 full; } b;
                                b.half[0] = *reinterpret_cast<const Bf16x8*>(&kv_s[gqa_vt_idx(d_base, key_step)]);
                                b.half[1] = *reinterpret_cast<const Bf16x8*>(&kv_s[gqa_vt_idx(d_base, key_step + 8)]);
                                union { Bf16x8 half[2]; ::starlight::gfx11::s16x16 full; } a;
                                a.half[0] = *reinterpret_cast<const Bf16x8*>(&sPh[mt * 16 + (lane & 15)][key_step]);
                                a.half[1] = *reinterpret_cast<const Bf16x8*>(&sPh[mt * 16 + (lane & 15)][key_step + 8]);
                                block_accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.full, b.full, block_accum);
                                a.half[0] = *reinterpret_cast<const Bf16x8*>(&sPl[mt * 16 + (lane & 15)][key_step]);
                                a.half[1] = *reinterpret_cast<const Bf16x8*>(&sPl[mt * 16 + (lane & 15)][key_step + 8]);
                                block_accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a.full, b.full, block_accum);
                            }
                            block_accum = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(block_accum, (lane >> 4) != 0);
                        } else
#endif
                        {
                            for (int key_step = 0; key_step < kKeyTile; key_step += 16) {
                                const int fragment_key = key_step + (lane >> 4) * 8;
                                const Bf16x8 b = *reinterpret_cast<const Bf16x8*>(&kv_s[gqa_vt_idx(d_base, fragment_key)]);
                                const Bf16x8 ah = *reinterpret_cast<const Bf16x8*>(&sPh[mt * 16 + (lane & 15)][fragment_key]);
                                block_accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(ah, b, block_accum);
                                const Bf16x8 al = *reinterpret_cast<const Bf16x8*>(&sPl[mt * 16 + (lane & 15)][fragment_key]);
                                block_accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(al, b, block_accum);
                            }
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            oacc[dp][mt][i] = fmaf(oacc[dp][mt][i], alpha_s[mt * 16 + q_sub + i], block_accum[i]);
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    {
        const int q_sub = (lane >> 4) * 8;
#pragma unroll
        for (int dp = 0; dp < 2; ++dp) {
            const int d = (wave * 2 + dp) * 16 + (lane & 15);
#pragma unroll
            for (int mt = 0; mt < 3; ++mt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int m     = mt * 16 + q_sub + i;
                    const int sub   = m / kWideTokens;
                    const int token = m & (kWideTokens - 1);
                    const int g     = token >> 2;
                    if (token < width && chunk_state(g) == 2) {
                        const int qh = kvh * kGroup + sub;
                        partial_acc[gqa_partial_acc_index(qh, d, token, split, total_t)] = float_to_bf16_rne(oacc[dp][mt][i]);
                        if (d == 0 && (mut != 8 || lane < 16)) {
                            partial_m[gqa_partial_stat_index(qh, token, split, total_t)] = run_ml[m];
                            partial_l[gqa_partial_stat_index(qh, token, split, total_t)] = run_ml[kWideRows + m];
                        }
                    }
                }
            }
        }
    }
}

__launch_bounds__(256, 1) __global__ void gqa_small_t_reduce_bf16_kernel(
    const std::uint16_t* __restrict__ partial_acc, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const std::int32_t* __restrict__ pos,
    const std::int32_t* __restrict__ valid_columns, int tokens, int full_width, int column_begin,
    int batch_size, int split_count, std::uint16_t* __restrict__ out,
    int chunk_tokens = 0) {
    constexpr int kDChunk = 64;
    const int qh          = static_cast<int>(blockIdx.x);
    const int d_start     = static_cast<int>(blockIdx.y) * kDChunk;
    const int flat        = static_cast<int>(blockIdx.z);
    const int batch       = tokens > 0 ? flat / tokens : 0;
    const int token       = tokens > 0 ? flat - batch * tokens : 0;
    const int tid         = static_cast<int>(threadIdx.x);
    if (qh >= kQHeads || token >= tokens || batch >= batch_size) { return; }

    pos += column_begin + batch * full_width;
    const std::int64_t batch_partial =
        static_cast<std::int64_t>(batch) * HD * kQHeads * tokens * split_count;
    const std::int64_t batch_stat =
        static_cast<std::int64_t>(batch) * kQHeads * tokens * split_count;
    partial_acc += batch_partial;
    partial_m += batch_stat;
    partial_l += batch_stat;

    int last_idx = 0;
    {
        const int c0 = (chunk_tokens > 0 && tokens > chunk_tokens) ? (token / chunk_tokens) * chunk_tokens : 0;
        int n        = tokens - c0;
        if (chunk_tokens > 0 && tokens > chunk_tokens && n > chunk_tokens) { n = chunk_tokens; }
        if (valid_columns != nullptr) {
            const int remaining = valid_columns[batch] - (column_begin + c0);
            n                   = remaining <= 0 ? 0 : (remaining < n ? remaining : n);
        }
        last_idx = c0 + (n > 0 ? n : 1) - 1;
    }
    const int last_pos = pos[last_idx];
    const int window   = last_pos + 1;
    int active_splits  = gqa_hip_default_splits(window);
    active_splits      = active_splits < split_count ? active_splits : split_count;

    __shared__ float reduce[256];
    float local_m = -INFINITY;
    for (int split = tid; split < active_splits; split += 256) {
        local_m = fmaxf(local_m, partial_m[gqa_partial_stat_index(qh, token, split, tokens)]);
    }
    reduce[tid] = local_m;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) { reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]); }
        __syncthreads();
    }
    const float head_m = reduce[0];
    __syncthreads();

    const int output_column = token + column_begin + batch * full_width;
    const int d             = d_start + tid;
    if (head_m == -INFINITY) {
        if (tid < kDChunk && d < HD) { out[gqa_q_index(qh, d, output_column)] = 0; }
        return;
    }

    float local_l = 0.0f;
    for (int split = tid; split < active_splits; split += 256) {
        const float tile_l = partial_l[gqa_partial_stat_index(qh, token, split, tokens)];
        if (tile_l > 0.0f) {
            local_l += tile_l * expf(partial_m[gqa_partial_stat_index(qh, token, split, tokens)] -
                                     head_m);
        }
    }
    reduce[tid] = local_l;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) { reduce[tid] += reduce[tid + stride]; }
        __syncthreads();
    }
    const float head_l = reduce[0];
    if (tid >= kDChunk || d >= HD) { return; }

    float numerator = 0.0f;
    if (head_l > 0.0f) {
        for (int split = 0; split < active_splits; ++split) {
            const float tile_l = partial_l[gqa_partial_stat_index(qh, token, split, tokens)];
            if (tile_l <= 0.0f) { continue; }
            const float weight =
                expf(partial_m[gqa_partial_stat_index(qh, token, split, tokens)] - head_m);
            numerator += bf16_to_float(partial_acc[gqa_partial_acc_index(qh, d, token, split,
                                                                        tokens)]) *
                         weight;
        }
    }
    bool valid = true;
    if (valid_columns != nullptr) {
        valid = (token + column_begin) < valid_columns[batch];
    }
    const float value                     = (valid && head_l > 0.0f) ? numerator / head_l : 0.0f;
    out[gqa_q_index(qh, d, output_column)] = float_to_bf16_rne(value);
}

void launch_small_t_split_kv(const Tensor& q, const Tensor* k, const Tensor* v,
                             const Tensor& positions, const Tensor& valid_columns,
                             const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                             GqaExecutionEnvelope envelope, std::int32_t column_begin,
                             std::int32_t width, Tensor& partial_acc, Tensor& partial_m,
                             Tensor& partial_l, Tensor& out, GpuStream stream) {
    const int batch          = q.ne[3];
    const int logical_pages  = cache.block_tables.ne[0];
    const int logical_cap    = static_cast<int>(envelope.max_visible_keys);
    const int splits         = partial_acc.ne[3] / batch;
    {
        const char* gb = std::getenv("STARLIGHT_GRAPH_BISECT");
        if (gb != nullptr && gb[0] == 'g') { return; }
    }
    if (std::getenv("STARLIGHT_GQA_TRACE") != nullptr) {
        std::fprintf(stderr,
                     "[gqa-smallt] w=%d col0=%d batch=%d env=[%u,%u] splits_ws=%d pages=%d "
                     "cap=%u qne=[%d,%d,%d,%d]\n",
                     width, column_begin, batch, envelope.min_visible_keys,
                     envelope.max_visible_keys, splits, logical_pages,
                     envelope.max_visible_keys, q.ne[0], q.ne[1], q.ne[2], q.ne[3]);
        std::fflush(stderr);
    }
    if (splits <= 0 || partial_acc.data == nullptr || partial_m.data == nullptr ||
        partial_l.data == nullptr) {
        throw std::invalid_argument("HIP GQA small-T requires split-KV workspace");
    }

    if (k != nullptr && v != nullptr) {
        const std::int32_t* append_valid =
            valid_columns.data == nullptr ? nullptr
                                          : static_cast<const std::int32_t*>(valid_columns.data);
        if (cache.dtype == DType::I4) {
            hipLaunchKernelGGL(append_prompt_kv_i4_kernel,
                               dim3(static_cast<unsigned>(kQuantGroups),
                                    static_cast<unsigned>(kKvHeads), static_cast<unsigned>(width)),
                               dim3(kQuantGroup), 0, stream,
                               static_cast<const std::uint16_t*>(k->data),
                               static_cast<const std::uint16_t*>(v->data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data),
                               logical_pages, static_cast<std::uint8_t*>(cache.k_pages.data),
                               static_cast<std::uint8_t*>(cache.v_pages.data),
                               static_cast<__half*>(cache.k_scale_pages.data),
                               static_cast<__half*>(cache.v_scale_pages.data), kKvHeads,
                               column_begin, width, append_valid);
        } else if (cache.dtype == DType::I8) {
            hipLaunchKernelGGL(append_prompt_kv_i8_kernel,
                               dim3(static_cast<unsigned>(kQuantGroups),
                                    static_cast<unsigned>(kKvHeads), static_cast<unsigned>(width)),
                               dim3(kQuantGroup), 0, stream,
                               static_cast<const std::uint16_t*>(k->data),
                               static_cast<const std::uint16_t*>(v->data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data),
                               logical_pages, static_cast<std::int8_t*>(cache.k_pages.data),
                               static_cast<std::int8_t*>(cache.v_pages.data),
                               static_cast<__half*>(cache.k_scale_pages.data),
                               static_cast<__half*>(cache.v_scale_pages.data), kKvHeads,
                               column_begin, width, append_valid);
        } else {
            constexpr int append_block = 256;
            const std::int64_t append_elements =
                static_cast<std::int64_t>(width) * HD * kKvHeads * batch;
            hipLaunchKernelGGL(append_prompt_kv_kernel,
                               dim3(static_cast<unsigned>((append_elements + append_block - 1) /
                                                          append_block)),
                               dim3(append_block), 0, stream,
                               static_cast<const std::uint16_t*>(k->data),
                               static_cast<const std::uint16_t*>(v->data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data),
                               logical_pages, static_cast<std::uint16_t*>(cache.k_pages.data),
                               static_cast<std::uint16_t*>(cache.v_pages.data), kKvHeads,
                               column_begin, width, append_valid);
        }
        STARLIGHT_GPU_CHECK(hipGetLastError());
    }

    const dim3 partial_grid(kKvHeads, static_cast<unsigned>(splits), static_cast<unsigned>(batch));
    const dim3 partial_grid_ref(kQHeads, static_cast<unsigned>(splits), static_cast<unsigned>(batch));
    const bool quantized = cache.dtype == DType::I8 || cache.dtype == DType::I4;
    const __half* k_scales = quantized
                                 ? static_cast<const __half*>(cache.k_scale_pages.data)
                                 : nullptr;
    const __half* v_scales = quantized
                                 ? static_cast<const __half*>(cache.v_scale_pages.data)
                                 : nullptr;
    const std::int32_t* valid_ptr = valid_columns.data == nullptr
                                        ? nullptr
                                        : static_cast<const std::int32_t*>(valid_columns.data);
    auto launch_partial = [&](auto mode_tag) {
        constexpr int kMode = decltype(mode_tag)::value;
        if (width <= kMaxGroupSmallT) {
            hipLaunchKernelGGL((gqa_small_t_partial_kernel<kMode>), partial_grid, dim3(256), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                               cache.k_pages.data, cache.v_pages.data, k_scales, v_scales, scale, width,
                               q.ne[2], column_begin, logical_cap, splits, valid_ptr,
                               static_cast<std::uint16_t*>(partial_acc.data),
                               static_cast<float*>(partial_m.data),
                               static_cast<float*>(partial_l.data));
        } else {
            hipLaunchKernelGGL((gqa_small_t_partial_kernel_ref<kMode>), partial_grid_ref, dim3(256), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                               cache.k_pages.data, cache.v_pages.data, k_scales, v_scales, scale, width,
                               q.ne[2], column_begin, logical_cap, splits, valid_ptr,
                               static_cast<std::uint16_t*>(partial_acc.data),
                               static_cast<float*>(partial_m.data),
                               static_cast<float*>(partial_l.data));
        }
    };
    static const int wmma_route = [] {
        const char* v = std::getenv("STARLIGHT_HIP_GQA_WMMA");
        return v == nullptr || v[0] != '0';
    }();
    constexpr int kWmmaChunkTokens = 4;
    constexpr int kWmmaMaxWidth    = 8;
    static const int wmma_chunk_route = [] {
        const char* v = std::getenv("STARLIGHT_HIP_GQA_WMMA_CHUNK");
        return v == nullptr || v[0] != '0';
    }();
    int reduce_chunk_tokens = 0;
    if (cache.dtype == DType::I4) {
        if (wmma_route && width <= (wmma_chunk_route ? kWmmaMaxWidth : kWmmaChunkTokens)) {
            if (width > kWmmaChunkTokens) { reduce_chunk_tokens = kWmmaChunkTokens; }
            static const int qkonly_env = [] {
                const char* v = std::getenv("STARLIGHT_GQA_WMMA_QKONLY");
                return v != nullptr && v[0] == '1';
            }();
            static bool qkonly_set = false;
            if (!qkonly_set) {
                STARLIGHT_GPU_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(gqa_wmma_qkonly), &qkonly_env,
                                                    sizeof(int)));
                qkonly_set = true;
            }
            static const bool wmma_v1 = [] {
                const char* v = std::getenv("STARLIGHT_HIP_GQA_WMMA_V1");
                return v != nullptr && v[0] == '1';
            }();
            auto wmma_kernel = wmma_v1 ? gqa_small_t_partial_wmma_kernel<2> : gqa_small_t_partial_wmma_kernel_v2<2>;
            static const int wmma_wide_route = [] {
                const char* v = std::getenv("STARLIGHT_HIP_GQA_WMMA_WIDE");
                const int on  = v == nullptr || v[0] != '0';
                std::fprintf(stderr, "[gqa-wide] %s\n",
                             on ? "single-launch verify for widths 5..8 ACTIVE (K27)"
                                : "single-launch verify for widths 5..8 DISABLED (STARLIGHT_HIP_GQA_WMMA_WIDE=0: K20 two-launch chain)");
                return on;
            }();
            if (wmma_wide_route && width > kWmmaChunkTokens && !wmma_v1 && !qkonly_env) {
                static const int native_wide = [] {
                    const char* v = std::getenv("STARLIGHT_GFX11_DECODE_NATIVE_WIDE");
                    const int requested = v != nullptr && v[0] == '1' ? 1 : (v != nullptr && v[0] == '2' ? 2 : 0);
                    if (requested == 0) { return 0; }
                    int device = 0;
                    hipDeviceProp_t props{};
                    STARLIGHT_GPU_CHECK(hipGetDevice(&device));
                    STARLIGHT_GPU_CHECK(hipGetDeviceProperties(&props, device));
                    if (std::strncmp(props.gcnArchName, "gfx11", 5) != 0) {
                        std::fprintf(stderr, "[gqa-wide-native] disabled: %s is not gfx11\n", props.gcnArchName);
                        return 0;
                    }
                    std::fprintf(stderr, "[gqa-wide-native] ACTIVE: %s (opt-in, legacy operands/order/partials)\n",
                                 requested == 1 ? "native QK only" : "native QK+PV");
                    return requested;
                }();
                auto wide_kernel = native_wide == 2 ? gqa_small_t_partial_wmma_wide_kernel<2, true, true>
                    : native_wide == 1 ? gqa_small_t_partial_wmma_wide_kernel<2, true, false>
                    : gqa_small_t_partial_wmma_wide_kernel<2>;
                hipLaunchKernelGGL(wide_kernel, partial_grid, dim3(kWideThreads), 0,
                                   stream, static_cast<const std::uint16_t*>(q.data),
                                   static_cast<const std::int32_t*>(positions.data),
                                   static_cast<const std::int32_t*>(table_rows.data),
                                   static_cast<const std::int32_t*>(cache.block_tables.data),
                                   logical_pages, cache.k_pages.data, cache.v_pages.data, k_scales,
                                   v_scales, scale, width, q.ne[2], column_begin, logical_cap,
                                   splits, valid_ptr,
                                   static_cast<std::uint16_t*>(partial_acc.data),
                                   static_cast<float*>(partial_m.data),
                                   static_cast<float*>(partial_l.data));
                STARLIGHT_GPU_CHECK(hipGetLastError());
            } else {
                for (int token_offset = 0; token_offset < width; token_offset += kWmmaChunkTokens) {
                    const int chunk = std::min(kWmmaChunkTokens, width - token_offset);
                    hipLaunchKernelGGL(wmma_kernel, partial_grid, dim3(256), 0,
                                       stream, static_cast<const std::uint16_t*>(q.data),
                                       static_cast<const std::int32_t*>(positions.data),
                                       static_cast<const std::int32_t*>(table_rows.data),
                                       static_cast<const std::int32_t*>(cache.block_tables.data),
                                       logical_pages, cache.k_pages.data, cache.v_pages.data, k_scales,
                                       v_scales, scale, chunk, q.ne[2], column_begin, logical_cap,
                                       splits, valid_ptr,
                                       static_cast<std::uint16_t*>(partial_acc.data),
                                       static_cast<float*>(partial_m.data),
                                       static_cast<float*>(partial_l.data),
                                       token_offset, width);
                    STARLIGHT_GPU_CHECK(hipGetLastError());
                }
            }
        } else {
            launch_partial(std::integral_constant<int, 2>{});
        }
    } else if (cache.dtype == DType::I8) {
        launch_partial(std::integral_constant<int, 1>{});
    } else {
        launch_partial(std::integral_constant<int, 0>{});
    }
    STARLIGHT_GPU_CHECK(hipGetLastError());

    const dim3 reduce_grid(kQHeads, static_cast<unsigned>(HD / 64),
                           static_cast<unsigned>(width * batch));
    hipLaunchKernelGGL(gqa_small_t_reduce_bf16_kernel, reduce_grid, dim3(256), 0, stream,
                       static_cast<const std::uint16_t*>(partial_acc.data),
                       static_cast<const float*>(partial_m.data),
                       static_cast<const float*>(partial_l.data),
                       static_cast<const std::int32_t*>(positions.data),
                       valid_columns.data == nullptr
                           ? nullptr
                           : static_cast<const std::int32_t*>(valid_columns.data),
                       width, q.ne[2], column_begin, batch, splits,
                       static_cast<std::uint16_t*>(out.data), reduce_chunk_tokens);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

int gqa_partial_share_self_test() {
    constexpr int kWindow = 1000;
    constexpr int kTokens = 4;
    constexpr int kSplits = 16;
    constexpr int kLogicalPages = (kWindow + PAGE - 1) / PAGE;
    constexpr int kPhysPages = kLogicalPages + 3;
    constexpr int kBatch = 1;
    constexpr int kCodeBytes = HD / 2;
    constexpr int kQGroup = kQHeads / kKvHeads;

    unsigned seed = 20261002u;
    auto rng = [&seed] {
        seed = seed * 1664525u + 1013904223u;
        return (seed >> 16) & 0xffffu;
    };

    auto finite_bf16 = [&rng] {
        const float v = (static_cast<float>(static_cast<int>(rng() % 63) - 31)) / 64.0f;
        const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, v);
        return static_cast<std::uint16_t>(bits >> 16);
    };
    std::vector<std::uint16_t> q(HD * kQHeads * kTokens);
    for (auto& v : q) { v = finite_bf16(); }
    const std::size_t bf16_plane =
        static_cast<std::size_t>(kPhysPages) * PAGE * HD * kKvHeads;
    std::vector<std::uint16_t> k_bf16(bf16_plane), v_bf16(bf16_plane);
    for (std::size_t i = 0; i < bf16_plane; ++i) {
        k_bf16[i] = finite_bf16();
        v_bf16[i] = finite_bf16();
    }
    const std::size_t q4_codes = static_cast<std::size_t>(kPhysPages) * PAGE * kCodeBytes * kKvHeads;
    const std::size_t q4_scales = static_cast<std::size_t>(kPhysPages) * PAGE * 4 * kKvHeads;
    std::vector<std::uint8_t> k_q4(q4_codes), v_q4(q4_codes);
    for (auto& v : k_q4) { v = static_cast<std::uint8_t>(rng() & 0xffu); }
    for (auto& v : v_q4) { v = static_cast<std::uint8_t>(rng() & 0xffu); }
    std::vector<__half> k_sc(q4_scales), v_sc(q4_scales);
    for (std::size_t i = 0; i < q4_scales; ++i) {
        k_sc[i] = __float2half(0.004f + 0.002f * static_cast<float>(rng() % 1024) / 1024.0f);
        v_sc[i] = __float2half(0.004f + 0.002f * static_cast<float>(rng() % 1024) / 1024.0f);
    }
    std::vector<std::int32_t> bt(kLogicalPages), tr(1, 0);
    std::vector<std::int32_t> pos{kWindow - kTokens, kWindow - 3, kWindow - 2, kWindow - 1};
    for (int i = 0; i < kLogicalPages; ++i) { bt[i] = (i * 7 + 3) % kPhysPages; }

    const std::size_t acc_n = static_cast<std::size_t>(HD) * kQHeads * kTokens * kSplits;
    const std::size_t stat_n = static_cast<std::size_t>(kQHeads) * kTokens * kSplits;
    std::uint16_t *d_q, *d_acc_a, *d_acc_b, *d_acc_c, *d_kb, *d_vb;
    float *d_ma, *d_la, *d_mb, *d_lb, *d_mc, *d_lc;
    __half *d_ksc, *d_vsc;
    std::int32_t *d_bt, *d_tr, *d_pos;
    std::uint8_t *d_kq4, *d_vq4;
    STARLIGHT_GPU_CHECK(hipMalloc(&d_q, q.size() * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_acc_a, acc_n * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_acc_b, acc_n * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_acc_c, acc_n * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_kb, bf16_plane * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_vb, bf16_plane * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_kq4, q4_codes));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_vq4, q4_codes));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_ma, stat_n * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_la, stat_n * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_mb, stat_n * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_lb, stat_n * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_mc, stat_n * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_lc, stat_n * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_ksc, q4_scales * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_vsc, q4_scales * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_bt, bt.size() * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_tr, 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_pos, 4));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_q, q.data(), q.size() * 2, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_kb, k_bf16.data(), bf16_plane * 2, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_vb, v_bf16.data(), bf16_plane * 2, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_kq4, k_q4.data(), q4_codes, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_vq4, v_q4.data(), q4_codes, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_ksc, k_sc.data(), q4_scales * 2, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_vsc, v_sc.data(), q4_scales * 2, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_bt, bt.data(), bt.size() * 4, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_tr, tr.data(), 4, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_pos, pos.data(), 4, hipMemcpyHostToDevice));

    int failures = 0;
    const auto run_case = [&](int mode, const void* kp, const void* vp, const __half* ks,
                              const __half* vs) {
        const dim3 ref_grid(kQHeads, kSplits, kBatch);
        const dim3 new_grid(kKvHeads, kSplits, kBatch);
        if (mode == 0) {
            hipLaunchKernelGGL((gqa_small_t_partial_kernel_ref<0>), ref_grid, dim3(256), 0, 0,
                               d_q, d_pos, d_tr, d_bt, kLogicalPages, kp, vp, nullptr, nullptr,
                               0.088f, kTokens, kTokens, 0, kWindow, kSplits, nullptr, d_acc_a, d_ma, d_la);
            hipLaunchKernelGGL((gqa_small_t_partial_kernel<0>), new_grid, dim3(256), 0, 0,
                               d_q, d_pos, d_tr, d_bt, kLogicalPages, kp, vp, nullptr, nullptr,
                               0.088f, kTokens, kTokens, 0, kWindow, kSplits, nullptr, d_acc_b, d_mb, d_lb);
            hipLaunchKernelGGL((gqa_small_t_partial_kernel_ref<0>), ref_grid, dim3(256), 0, 0,
                               d_q, d_pos, d_tr, d_bt, kLogicalPages, vp, kp, nullptr, nullptr,
                               0.088f, kTokens, kTokens, 0, kWindow, kSplits, nullptr, d_acc_c, d_mc, d_lc);
        } else {
            hipLaunchKernelGGL((gqa_small_t_partial_kernel_ref<2>), ref_grid, dim3(256), 0, 0,
                               d_q, d_pos, d_tr, d_bt, kLogicalPages, kp, vp, ks, vs,
                               0.088f, kTokens, kTokens, 0, kWindow, kSplits, nullptr, d_acc_a, d_ma, d_la);
            hipLaunchKernelGGL((gqa_small_t_partial_kernel<2>), new_grid, dim3(256), 0, 0,
                               d_q, d_pos, d_tr, d_bt, kLogicalPages, kp, vp, ks, vs,
                               0.088f, kTokens, kTokens, 0, kWindow, kSplits, nullptr, d_acc_b, d_mb, d_lb);
            hipLaunchKernelGGL((gqa_small_t_partial_kernel_ref<2>), ref_grid, dim3(256), 0, 0,
                               d_q, d_pos, d_tr, d_bt, kLogicalPages, vp, kp, ks, vs,
                               0.088f, kTokens, kTokens, 0, kWindow, kSplits, nullptr, d_acc_c, d_mc, d_lc);
        }
        STARLIGHT_GPU_CHECK(hipGetLastError());
        STARLIGHT_GPU_CHECK(hipDeviceSynchronize());
        std::vector<std::uint16_t> a(acc_n), b(acc_n), c(acc_n);
        std::vector<float> ma(stat_n), mb(stat_n);
        STARLIGHT_GPU_CHECK(hipMemcpy(a.data(), d_acc_a, acc_n * 2, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(b.data(), d_acc_b, acc_n * 2, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(c.data(), d_acc_c, acc_n * 2, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(ma.data(), d_ma, stat_n * 4, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(mb.data(), d_mb, stat_n * 4, hipMemcpyDeviceToHost));
        const bool exact = std::memcmp(a.data(), b.data(), acc_n * 2) == 0 &&
            std::memcmp(ma.data(), mb.data(), stat_n * 4) == 0;
        const bool mutate_red = std::memcmp(a.data(), c.data(), acc_n * 2) != 0;
        if (getenv("GQA_SHARE_DEBUG") != nullptr) {
            std::printf("  dbg acc_a[0..5]:");
            for (int i = 0; i < 6; ++i) {
                std::printf(" %04x", a[i]);
            }
            std::printf("\n  dbg acc_b[0..5]:");
            for (int i = 0; i < 6; ++i) {
                std::printf(" %04x", b[i]);
            }
            std::printf("\n  dbg acc_c[0..5]:");
            for (int i = 0; i < 6; ++i) {
                std::printf(" %04x", c[i]);
            }
            std::printf("\n  dbg m_a[0..3]:");
            for (int i = 0; i < 4; ++i) {
                std::printf(" %.4f", ma[i]);
            }
            std::printf("\n");
        }
        std::printf("[gqa-share] mode=%d ref-vs-new: %s | can-fail: %s\n", mode,
                    exact ? "EXACT" : "MISMATCH-FAIL", mutate_red ? "red-ok" : "NO-FAIL");
        if (!exact || !mutate_red) { ++failures; }
    };
    run_case(0, d_kb, d_vb, static_cast<const __half*>(nullptr), static_cast<const __half*>(nullptr));
    run_case(2, d_kq4, d_vq4, d_ksc, d_vsc);

    hipFree(d_q); hipFree(d_acc_a); hipFree(d_acc_b); hipFree(d_acc_c);
    hipFree(d_kb); hipFree(d_vb); hipFree(d_kq4); hipFree(d_vq4);
    hipFree(d_ma); hipFree(d_la); hipFree(d_mb); hipFree(d_lb); hipFree(d_mc); hipFree(d_lc);
    hipFree(d_ksc); hipFree(d_vsc); hipFree(d_bt); hipFree(d_tr); hipFree(d_pos);
    return failures == 0 ? 0 : 1;
}

}

int gqa_partial_share_self_test_entry() {
    return gqa_partial_share_self_test();
}

int gqa_small_t_bench_entry(int window, int tokens, int splits, int ablate, int reps) {
    if (window < 64 || tokens < 1 || tokens > kMaxSmallT || splits < 1 || splits > 128 ||
        reps < 1) {
        return 2;
    }
    const int logical_pages = (window + PAGE - 1) / PAGE;
    const int phys_pages    = logical_pages + 3;
    std::mt19937_64 rng(20261003u);

    auto finite_bf16 = [&rng] {
        const float v = (static_cast<float>(static_cast<int>(rng() % 63) - 31)) / 64.0f;
        const std::uint32_t bits = __builtin_bit_cast(std::uint32_t, v);
        return static_cast<std::uint16_t>(bits >> 16);
    };
    std::vector<std::uint16_t> q(HD * kQHeads * tokens);
    for (auto& v : q) { v = finite_bf16(); }
    const std::size_t plane =
        static_cast<std::size_t>(phys_pages) * PAGE * HD * kKvHeads;
    std::vector<std::uint8_t> kq4(plane / 2), vq4(plane / 2);
    for (auto& v : kq4) { v = static_cast<std::uint8_t>(rng() & 0xffu); }
    for (auto& v : vq4) { v = static_cast<std::uint8_t>(rng() & 0xffu); }
    const std::size_t sc_n = static_cast<std::size_t>(phys_pages) * PAGE * 4 * kKvHeads;
    std::vector<__half> ksc(sc_n), vsc(sc_n);
    for (std::size_t i = 0; i < sc_n; ++i) {
        ksc[i] = __float2half(0.004f + 0.002f * static_cast<float>(rng() % 1024) / 1024.0f);
        vsc[i] = __float2half(0.004f + 0.002f * static_cast<float>(rng() % 1024) / 1024.0f);
    }
    std::vector<std::int32_t> bt(logical_pages), tr(1, 0);
    for (int i = 0; i < logical_pages; ++i) { bt[i] = (i * 7 + 3) % phys_pages; }
    std::vector<std::int32_t> pos(static_cast<std::size_t>(tokens));
    for (int t = 0; t < tokens; ++t) { pos[t] = window - tokens + t; }

    const std::size_t acc_n = static_cast<std::size_t>(HD) * kQHeads * tokens * splits;
    const std::size_t stat_n = static_cast<std::size_t>(kQHeads) * tokens * splits;
    std::uint16_t *d_q = nullptr, *d_acc = nullptr, *d_out = nullptr;
    std::uint8_t *d_kq4 = nullptr, *d_vq4 = nullptr;
    __half *d_ksc = nullptr, *d_vsc = nullptr;
    float *d_m = nullptr, *d_l = nullptr;
    std::int32_t *d_bt = nullptr, *d_tr = nullptr, *d_pos = nullptr, *d_vc = nullptr;
    STARLIGHT_GPU_CHECK(hipMalloc(&d_q, q.size() * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_acc, acc_n * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_out, static_cast<std::size_t>(HD) * kQHeads * tokens * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_kq4, kq4.size()));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_vq4, vq4.size()));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_ksc, sc_n * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_vsc, sc_n * 2));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_m, stat_n * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_l, stat_n * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_bt, bt.size() * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_tr, 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_pos, pos.size() * 4));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_vc, 4));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_q, q.data(), q.size() * 2, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_kq4, kq4.data(), kq4.size(), hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_vq4, vq4.data(), vq4.size(), hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_ksc, ksc.data(), sc_n * 2, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_vsc, vsc.data(), sc_n * 2, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_bt, bt.data(), bt.size() * 4, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_tr, tr.data(), 4, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_pos, pos.data(), pos.size() * 4, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(gqa_dbg_splits), &splits, sizeof(int)));
    STARLIGHT_GPU_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(gqa_dbg_ablate), &ablate, sizeof(int)));

    const dim3 grid(kKvHeads, static_cast<unsigned>(splits), 1);
    const auto run_partial = [&] {
        hipLaunchKernelGGL((gqa_small_t_partial_kernel<2>), grid, dim3(256), 0, 0, d_q, d_pos,
                           d_tr, d_bt, logical_pages, d_kq4, d_vq4, d_ksc, d_vsc, 0.088f,
                           tokens, tokens, 0, window, splits, nullptr, d_acc, d_m, d_l);
    };
    const auto run_reduce = [&] {
        hipLaunchKernelGGL(gqa_small_t_reduce_bf16_kernel,
                           dim3(kQHeads, HD / 64, static_cast<unsigned>(tokens)), dim3(256), 0,
                           0, d_acc, d_m, d_l, d_pos, nullptr, tokens, tokens, 0, 1, splits,
                           d_out);
    };
    for (int i = 0; i < 3; ++i) { run_partial(); run_reduce(); }
    STARLIGHT_GPU_CHECK(hipGetLastError());
    STARLIGHT_GPU_CHECK(hipDeviceSynchronize());

    hipEvent_t e0, e1;
    STARLIGHT_GPU_CHECK(hipEventCreate(&e0));
    STARLIGHT_GPU_CHECK(hipEventCreate(&e1));
    const auto time_loop = [&](const auto& body) {
        STARLIGHT_GPU_CHECK(hipEventRecord(e0));
        for (int i = 0; i < reps; ++i) { body(); }
        STARLIGHT_GPU_CHECK(hipEventRecord(e1));
        STARLIGHT_GPU_CHECK(hipEventSynchronize(e1));
        float ms = 0.f;
        STARLIGHT_GPU_CHECK(hipEventElapsedTime(&ms, e0, e1));
        return ms * 1000.f / static_cast<float>(reps);
    };
    const float part_us = time_loop(run_partial);
    const float red_us = time_loop(run_reduce);
    std::printf(
        "[gqa-bench] window=%d tokens=%d splits=%d ablate=%d partial=%.1f us reduce=%.1f us "
        "pair=%.1f us | active-internal-splits=%d\n",
        window, tokens, splits, ablate, part_us, red_us, part_us + red_us,
        splits > 0 ? (window + 255) / 256 < splits ? (window + 255) / 256 : splits : 0);
    if (ablate == 5) {
        if (tokens > 4) { std::printf("[gqa-wmma] tokens>4 out of domain\n"); return 2; }
        std::vector<std::uint16_t> acc_w(acc_n);
        std::vector<float> m_w(stat_n), l_w(stat_n);
        const int zero = 0;
        STARLIGHT_GPU_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(gqa_wmma_qkonly), &zero, sizeof(int)));
        const auto run_wmma = [&] {
            hipLaunchKernelGGL((gqa_small_t_partial_wmma_kernel<2>), grid, dim3(256), 0, 0,
                               d_q, d_pos, d_tr, d_bt, logical_pages, d_kq4, d_vq4, d_ksc,
                               d_vsc, 0.088f, tokens, tokens, 0, window, splits, nullptr,
                               d_acc, d_m, d_l, 0, tokens);
        };
        for (int i = 0; i < 3; ++i) { run_partial(); run_wmma(); }
        STARLIGHT_GPU_CHECK(hipGetLastError());
        STARLIGHT_GPU_CHECK(hipDeviceSynchronize());
        STARLIGHT_GPU_CHECK(hipMemcpy(acc_w.data(), d_acc, acc_n * 2, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(m_w.data(), d_m, stat_n * 4, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(l_w.data(), d_l, stat_n * 4, hipMemcpyDeviceToHost));
        run_partial();
        STARLIGHT_GPU_CHECK(hipDeviceSynchronize());
        std::vector<std::uint16_t> acc_s(acc_n);
        std::vector<float> m_s(stat_n), l_s(stat_n);
        STARLIGHT_GPU_CHECK(hipMemcpy(acc_s.data(), d_acc, acc_n * 2, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(m_s.data(), d_m, stat_n * 4, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(l_s.data(), d_l, stat_n * 4, hipMemcpyDeviceToHost));
        auto bf16_host = [](std::uint16_t h) {
            const std::uint32_t b = static_cast<std::uint32_t>(h) << 16;
            float f;
            std::memcpy(&f, &b, 4);
            return f;
        };
        double mxd = 0.0;
        for (std::size_t i = 0; i < acc_n; ++i) {
            mxd = std::max(mxd, static_cast<double>(
                                    std::fabs(bf16_host(acc_s[i]) - bf16_host(acc_w[i]))));
        }
        double mxm = 0.0, mxl = 0.0;
        for (std::size_t i = 0; i < stat_n; ++i) {
            mxm = std::max(mxm, static_cast<double>(std::fabs(m_s[i] - m_w[i])));
            mxl = std::max(mxl, static_cast<double>(std::fabs(l_s[i] - l_w[i])));
        }
        const float part_us_w = time_loop(run_wmma);
        const float part_us_s = time_loop(run_partial);
        std::printf(
            "[gqa-wmma] window=%d tokens=%d splits=%d served=%.1f us wmma=%.1f us "
            "(%.2fx) | maxabs acc=%.3e m=%.3e l=%.3e -> %s\n",
            window, tokens, splits, part_us_s, part_us_w, part_us_s / part_us_w, mxd, mxm,
            mxl, mxd < 5e-2 ? "TOLERANCE-PASS" : "MISMATCH");
        return 0;
    }
    if (ablate == 0) {
        std::vector<std::uint16_t> acc_new(acc_n), acc_ref(acc_n);
        std::vector<float> m_new(stat_n), m_ref(stat_n);
        STARLIGHT_GPU_CHECK(hipMemcpy(acc_new.data(), d_acc, acc_n * 2, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(m_new.data(), d_m, stat_n * 4, hipMemcpyDeviceToHost));
        hipLaunchKernelGGL((gqa_small_t_partial_kernel_ref<2>),
                           dim3(kQHeads, static_cast<unsigned>(splits), 1), dim3(256), 0, 0,
                           d_q, d_pos, d_tr, d_bt, logical_pages, d_kq4, d_vq4, d_ksc, d_vsc,
                           0.088f, tokens, tokens, 0, window, splits, nullptr, d_acc, d_m, d_l);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        STARLIGHT_GPU_CHECK(hipDeviceSynchronize());
        STARLIGHT_GPU_CHECK(hipMemcpy(acc_ref.data(), d_acc, acc_n * 2, hipMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(hipMemcpy(m_ref.data(), d_m, stat_n * 4, hipMemcpyDeviceToHost));
        const bool exact = std::memcmp(acc_new.data(), acc_ref.data(), acc_n * 2) == 0 &&
            std::memcmp(m_new.data(), m_ref.data(), stat_n * 4) == 0;
        std::printf("[gqa-bench] ref-vs-new at this geometry: %s\n",
                    exact ? "EXACT" : "MISMATCH-FAIL");
    }
    const int zero = 0;
    STARLIGHT_GPU_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(gqa_dbg_splits), &zero, sizeof(int)));
    STARLIGHT_GPU_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(gqa_dbg_ablate), &zero, sizeof(int)));
    hipFree(d_q); hipFree(d_acc); hipFree(d_out); hipFree(d_kq4); hipFree(d_vq4);
    hipFree(d_ksc); hipFree(d_vsc); hipFree(d_m); hipFree(d_l);
    hipFree(d_bt); hipFree(d_tr); hipFree(d_pos); hipFree(d_vc);
    hipEventDestroy(e0); hipEventDestroy(e1);
    return 0;
}

int gqa_t1_split_route() {
    static const int route = [] {
        const char* v = std::getenv("STARLIGHT_GQA_T1_SPLIT");
        return !(v != nullptr && v[0] == '0');
    }();
    return route;
}

void gqa_attention_small_t_launch(
    const Tensor& q,
    const Tensor& k,
    const Tensor& v,
    const Tensor& positions,
    const Tensor& valid_columns,
    const Tensor& table_rows,
    float scale,
    PagedKVBatchLayerView cache,
    GqaExecutionEnvelope envelope,
    std::int32_t column_begin,
    std::int32_t width,
    Tensor& partial_acc,
    Tensor& partial_m,
    Tensor& partial_l,
    Tensor& out,
    GpuStream stream)
{
    if (width <= 0 || column_begin < 0 || column_begin + width > q.ne[2] ||
        k.ne[2] != q.ne[2] || k.ne[3] != q.ne[3] || v.ne[2] != q.ne[2] || v.ne[3] != q.ne[3] ||
        out.ne[2] != q.ne[2] || out.ne[3] != q.ne[3] || positions.ne[0] != q.ne[2]) {
        throw std::invalid_argument(
            "HIP GQA small-T route requires a valid token interval");
    }

    if (cache.dtype != DType::BF16 && cache.dtype != DType::I8 &&
        cache.dtype != DType::I4) {
        throw std::invalid_argument(
            "HIP GQA sequential route requires BF16, INT8, or q4_0 KV cache");
    }
    if ((cache.dtype == DType::I8 || cache.dtype == DType::I4) &&
        (cache.quant_group != kQuantGroup || cache.k_scale_pages.data == nullptr ||
         cache.v_scale_pages.data == nullptr)) {
        throw std::invalid_argument(
            "HIP GQA sequential quantized route requires group-64 scales");
    }

    if (q.ne[0] != HD ||
        k.ne[0] != HD ||
        v.ne[0] != HD ||
        out.ne[0] != HD ||
        q.ne[1] != 24 ||
        k.ne[1] != 4 ||
        v.ne[1] != 4 ||
        out.ne[1] != 24 ||
        cache.head_dim != HD ||
        cache.num_kv_heads != 4) {
        throw std::invalid_argument(
            "HIP GQA sequential route requires Qwen27 geometry");
    }

    if (positions.data == nullptr ||
        table_rows.data == nullptr ||
        cache.block_tables.data == nullptr ||
        cache.k_pages.data == nullptr ||
        cache.v_pages.data == nullptr) {
        throw std::invalid_argument(
            "HIP GQA sequential route received null storage");
    }

    const int logical_pages =
        cache.block_tables.ne[0];

    static const int t1_split = gqa_t1_split_route();

    if (width == 1 && q.ne[3] == 1 && !t1_split) {
        const std::int32_t column = column_begin;
        const auto* q_token =
            static_cast<const std::uint16_t*>(q.data) + static_cast<std::int64_t>(column) * HD * 24;
        const auto* position = static_cast<const std::int32_t*>(positions.data) + column;
        auto* out_token =
            static_cast<std::uint16_t*>(out.data) + static_cast<std::int64_t>(column) * HD * 24;
        if (cache.dtype == DType::I4) {
            hipLaunchKernelGGL(append_prompt_kv_i4_kernel,
                               dim3(static_cast<unsigned>(kQuantGroups), 4u, 1u), dim3(kQuantGroup),
                               0, stream, static_cast<const std::uint16_t*>(k.data),
                               static_cast<const std::uint16_t*>(v.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data),
                               logical_pages, static_cast<std::uint8_t*>(cache.k_pages.data),
                               static_cast<std::uint8_t*>(cache.v_pages.data),
                               static_cast<__half*>(cache.k_scale_pages.data),
                               static_cast<__half*>(cache.v_scale_pages.data), 4, column, 1,
                               nullptr );
            STARLIGHT_GPU_CHECK(hipGetLastError());
            hipLaunchKernelGGL((gqa_decode_t1_kernel<2>), dim3(24), dim3(HD), 0, stream, q_token,
                               position, static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data),
                               logical_pages, cache.k_pages.data, cache.v_pages.data,
                               static_cast<const __half*>(cache.k_scale_pages.data),
                               static_cast<const __half*>(cache.v_scale_pages.data), 24, 4, scale,
                               out_token);
        } else if (cache.dtype == DType::I8) {
            hipLaunchKernelGGL(append_prompt_kv_i8_kernel,
                               dim3(static_cast<unsigned>(kQuantGroups), 4u, 1u), dim3(kQuantGroup),
                               0, stream, static_cast<const std::uint16_t*>(k.data),
                               static_cast<const std::uint16_t*>(v.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data),
                               logical_pages, static_cast<std::int8_t*>(cache.k_pages.data),
                               static_cast<std::int8_t*>(cache.v_pages.data),
                               static_cast<__half*>(cache.k_scale_pages.data),
                               static_cast<__half*>(cache.v_scale_pages.data), 4, column, 1,
                               nullptr );
            STARLIGHT_GPU_CHECK(hipGetLastError());
            hipLaunchKernelGGL((gqa_decode_t1_kernel<1>), dim3(24), dim3(HD), 0, stream, q_token,
                               position, static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data),
                               logical_pages, cache.k_pages.data, cache.v_pages.data,
                               static_cast<const __half*>(cache.k_scale_pages.data),
                               static_cast<const __half*>(cache.v_scale_pages.data), 24, 4, scale,
                               out_token);
        } else {
            constexpr int append_block = 256;
            const int append_n         = HD * 4;
            const int append_grid      = (append_n + append_block - 1) / append_block;
            const auto* k_token = static_cast<const std::uint16_t*>(k.data) +
                                  static_cast<std::int64_t>(column) * HD * 4;
            const auto* v_token = static_cast<const std::uint16_t*>(v.data) +
                                  static_cast<std::int64_t>(column) * HD * 4;
            hipLaunchKernelGGL(append_current_kv_kernel, dim3(append_grid), dim3(append_block), 0,
                               stream, k_token, v_token, position,
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data),
                               logical_pages, static_cast<std::uint16_t*>(cache.k_pages.data),
                               static_cast<std::uint16_t*>(cache.v_pages.data), 4);
            STARLIGHT_GPU_CHECK(hipGetLastError());
            hipLaunchKernelGGL((gqa_decode_t1_kernel<0>), dim3(24), dim3(HD), 0, stream,
                               q_token, position, static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data),
                               logical_pages, cache.k_pages.data, cache.v_pages.data, nullptr,
                               nullptr, 24, 4, scale, out_token);
        }
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    if (width >= 1 && width <= kMaxSmallT) {
        const std::int32_t splits =
            gqa_attention_split_capacity(q.ne[1], width, cache.dtype, envelope);
        if (partial_acc.data == nullptr || partial_m.data == nullptr ||
            partial_l.data == nullptr) {
            throw std::invalid_argument("HIP GQA small-T requires split-KV workspace");
        }
        if (partial_acc.ne[3] < splits * q.ne[3]) {
            throw std::invalid_argument("HIP GQA small-T split workspace is too small");
        }
        launch_small_t_split_kv(q, &k, &v, positions, valid_columns, table_rows, scale, cache,
                                envelope, column_begin, width, partial_acc, partial_m, partial_l,
                                out, stream);
        return;
    }

    const int n_split = gqa_prefill_split_count(logical_pages);
    float* split_acc = nullptr;
    float* split_ml  = nullptr;
    if (n_split > 1) {
        const std::size_t acc_bytes =
            static_cast<std::size_t>(n_split) * width * 24 * HD * sizeof(float);
        const std::size_t ml_bytes =
            static_cast<std::size_t>(n_split) * width * 24 * 2 * sizeof(float);
        gqa_prefill_split_scratch_ensure(acc_bytes, ml_bytes);
        split_acc = static_cast<float*>(gqa_prefill_split_scratch().acc);
        split_ml  = static_cast<float*>(gqa_prefill_split_scratch().ml);
    }
    static const bool use_grouped = [] {
        const char* e = std::getenv("STARLIGHT_HIP_PREFILL_GROUPED");
        return (e == nullptr || std::atoi(e) != 0);
    }();
    static const bool prefill_v1 = [] {
        const char* e = std::getenv("STARLIGHT_HIP_GQA_PREFILL_V1");
        return e != nullptr && std::atoi(e) != 0;
    }();
    static const bool prefill_v2 = [] {
        const char* e = std::getenv("STARLIGHT_HIP_GQA_PREFILL_V2");
        return e != nullptr && std::atoi(e) != 0;
    }();
    static const int prefill_native_qk = [] {
        const char* e = std::getenv("STARLIGHT_GFX11_PREFILL_NATIVE_QK");
        if (e != nullptr) return std::atoi(e);
#if defined(STARLIGHT_GFX1100)
        return 4;
#else
        return 0;
#endif
    }();
    const std::int32_t* prefill_valid =
        valid_columns.data == nullptr ? nullptr
                                      : static_cast<const std::int32_t*>(valid_columns.data);
    if (cache.dtype == DType::I4) {
        hipLaunchKernelGGL(append_prompt_kv_i4_kernel,
                           dim3(static_cast<unsigned>(kQuantGroups), 4u,
                                static_cast<unsigned>(width)),
                           dim3(kQuantGroup), 0, stream, static_cast<const std::uint16_t*>(k.data),
                           static_cast<const std::uint16_t*>(v.data),
                           static_cast<const std::int32_t*>(positions.data),
                           static_cast<const std::int32_t*>(table_rows.data),
                           static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                           static_cast<std::uint8_t*>(cache.k_pages.data),
                           static_cast<std::uint8_t*>(cache.v_pages.data),
                           static_cast<__half*>(cache.k_scale_pages.data),
                           static_cast<__half*>(cache.v_scale_pages.data), 4, column_begin, width,
                           prefill_valid);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        if (use_grouped) {
            hipLaunchKernelGGL((prefill_v1 ? gqa_prefill_grouped_wmma_kernel<2>
                                           : prefill_v2 ? gqa_prefill_grouped_wmma_kernel_v2<2, true, false, true>
                                           : prefill_native_qk == 4 ? gqa_prefill_grouped_wmma_kernel_v3<false, 0, false, true, true, false, 3>
                                           : prefill_native_qk == 3 ? gqa_prefill_grouped_wmma_kernel_v3<false, 0, false, true, true, true>
                                           : prefill_native_qk == 2 ? gqa_prefill_grouped_wmma_kernel_v3<false, 0, false, true, true>
                                           : prefill_native_qk == 1 ? gqa_prefill_grouped_wmma_kernel_v3<false, 0, false, true>
                                                                   : gqa_prefill_grouped_wmma_kernel_v3<>),
                               dim3(static_cast<unsigned>((width + 15) / 16),
                                    !prefill_v1 && !prefill_v2 && prefill_native_qk == 4 ? 8u : 4u,
                                    static_cast<unsigned>(n_split)),
                               dim3(256), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                               cache.k_pages.data, cache.v_pages.data,
                               static_cast<const __half*>(cache.k_scale_pages.data),
                               static_cast<const __half*>(cache.v_scale_pages.data), 24, 4, scale,
                               static_cast<std::uint16_t*>(out.data), q.ne[2], column_begin, width,
                               n_split, split_acc, split_ml);
        } else {
            hipLaunchKernelGGL((gqa_prefill_wmma_kernel<2>),
                               dim3(static_cast<unsigned>((width + 31) / 32), 24u,
                                    static_cast<unsigned>(n_split)),
                               dim3(256), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                               cache.k_pages.data, cache.v_pages.data,
                               static_cast<const __half*>(cache.k_scale_pages.data),
                               static_cast<const __half*>(cache.v_scale_pages.data), 24, 4, scale,
                               static_cast<std::uint16_t*>(out.data), q.ne[2], column_begin, width,
                               n_split, split_acc, split_ml);
        }
    } else if (cache.dtype == DType::I8) {
        hipLaunchKernelGGL(append_prompt_kv_i8_kernel,
                           dim3(static_cast<unsigned>(kQuantGroups), 4u,
                                static_cast<unsigned>(width)),
                           dim3(kQuantGroup), 0, stream, static_cast<const std::uint16_t*>(k.data),
                           static_cast<const std::uint16_t*>(v.data),
                           static_cast<const std::int32_t*>(positions.data),
                           static_cast<const std::int32_t*>(table_rows.data),
                           static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                           static_cast<std::int8_t*>(cache.k_pages.data),
                           static_cast<std::int8_t*>(cache.v_pages.data),
                           static_cast<__half*>(cache.k_scale_pages.data),
                           static_cast<__half*>(cache.v_scale_pages.data), 4, column_begin, width,
                           prefill_valid);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        if (use_grouped) {
            hipLaunchKernelGGL((prefill_v1 ? gqa_prefill_grouped_wmma_kernel<1>
                                           : gqa_prefill_grouped_wmma_kernel_v2<1>),
                               dim3(static_cast<unsigned>((width + 15) / 16), 4u,
                                    static_cast<unsigned>(n_split)),
                               dim3(256), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                               cache.k_pages.data, cache.v_pages.data,
                               static_cast<const __half*>(cache.k_scale_pages.data),
                               static_cast<const __half*>(cache.v_scale_pages.data), 24, 4, scale,
                               static_cast<std::uint16_t*>(out.data), q.ne[2], column_begin, width,
                               n_split, split_acc, split_ml);
        } else {
            hipLaunchKernelGGL((gqa_prefill_wmma_kernel<1>),
                               dim3(static_cast<unsigned>((width + 31) / 32), 24u,
                                    static_cast<unsigned>(n_split)),
                               dim3(256), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                               cache.k_pages.data, cache.v_pages.data,
                               static_cast<const __half*>(cache.k_scale_pages.data),
                               static_cast<const __half*>(cache.v_scale_pages.data), 24, 4, scale,
                               static_cast<std::uint16_t*>(out.data), q.ne[2], column_begin, width,
                               n_split, split_acc, split_ml);
        }
    } else {
        constexpr int append_block = 256;
        const std::int64_t append_elements = static_cast<std::int64_t>(width) * HD * 4;
        hipLaunchKernelGGL(append_prompt_kv_kernel,
                           dim3(static_cast<unsigned>((append_elements + append_block - 1) /
                                                      append_block)),
                           dim3(append_block), 0, stream, static_cast<const std::uint16_t*>(k.data),
                           static_cast<const std::uint16_t*>(v.data),
                           static_cast<const std::int32_t*>(positions.data),
                           static_cast<const std::int32_t*>(table_rows.data),
                           static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                           static_cast<std::uint16_t*>(cache.k_pages.data),
                           static_cast<std::uint16_t*>(cache.v_pages.data), 4, column_begin, width,
                           prefill_valid);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        if (use_grouped) {
            hipLaunchKernelGGL((prefill_v1 ? gqa_prefill_grouped_wmma_kernel<0>
                                           : gqa_prefill_grouped_wmma_kernel_v2<0>),
                               dim3(static_cast<unsigned>((width + 15) / 16), 4u,
                                    static_cast<unsigned>(n_split)),
                               dim3(256), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                               cache.k_pages.data, cache.v_pages.data, nullptr, nullptr, 24, 4, scale,
                               static_cast<std::uint16_t*>(out.data), q.ne[2], column_begin, width,
                               n_split, split_acc, split_ml);
        } else {
            hipLaunchKernelGGL((gqa_prefill_wmma_kernel<0>),
                               dim3(static_cast<unsigned>((width + 31) / 32), 24u,
                                    static_cast<unsigned>(n_split)),
                               dim3(256), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(table_rows.data),
                               static_cast<const std::int32_t*>(cache.block_tables.data), logical_pages,
                               cache.k_pages.data, cache.v_pages.data, nullptr, nullptr, 24, 4, scale,
                               static_cast<std::uint16_t*>(out.data), q.ne[2], column_begin, width,
                               n_split, split_acc, split_ml);
        }
    }
    if (n_split > 1) {
        hipLaunchKernelGGL(gqa_prefill_split_combine_kernel,
                           dim3(static_cast<unsigned>(width * 24)), dim3(256), 0, stream,
                           split_acc, split_ml, static_cast<std::uint16_t*>(out.data), width,
                           column_begin, 24, n_split);
    }
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void gqa_attention_cached_small_t_launch(const Tensor& q, const Tensor& positions, float scale,
                                         const PagedKVLayerView& cache,
                                         GqaExecutionEnvelope envelope, Tensor& partial_acc,
                                         Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                         GpuStream stream) {
    if (q.ne[2] < 1 || q.ne[2] > 6 || q.ne[3] != 1) {
        throw std::invalid_argument("HIP cached GQA small-T requires T=1..6 and B=1");
    }
    PagedKVBatchLayerView batch_cache{
        .k_pages       = cache.k_pages,
        .v_pages       = cache.v_pages,
        .k_scale_pages = cache.k_scale_pages,
        .v_scale_pages = cache.v_scale_pages,
        .block_tables  = cache.block_table.view({cache.block_table.ne[0], 1}),
        .head_dim      = cache.head_dim,
        .num_kv_heads  = cache.num_kv_heads,
        .dtype         = cache.dtype,
        .quant_group   = cache.quant_group,
    };
    if (q.ne[2] == 1 && !gqa_t1_split_route()) {
        const int logical_pages = cache.block_table.ne[0];
        const int kv_mode = cache.dtype == DType::I4 ? 2 : (cache.dtype == DType::I8 ? 1 : 0);
        const __half* k_scales =
            kv_mode != 0 ? static_cast<const __half*>(cache.k_scale_pages.data) : nullptr;
        const __half* v_scales =
            kv_mode != 0 ? static_cast<const __half*>(cache.v_scale_pages.data) : nullptr;
        if (kv_mode == 2) {
            hipLaunchKernelGGL((gqa_decode_t1_kernel<2>), dim3(24), dim3(HD), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(nullptr),
                               static_cast<const std::int32_t*>(cache.block_table.data),
                               logical_pages, cache.k_pages.data, cache.v_pages.data, k_scales,
                               v_scales, 24, 4, scale, static_cast<std::uint16_t*>(out.data));
        } else if (kv_mode == 1) {
            hipLaunchKernelGGL((gqa_decode_t1_kernel<1>), dim3(24), dim3(HD), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(nullptr),
                               static_cast<const std::int32_t*>(cache.block_table.data),
                               logical_pages, cache.k_pages.data, cache.v_pages.data, k_scales,
                               v_scales, 24, 4, scale, static_cast<std::uint16_t*>(out.data));
        } else {
            hipLaunchKernelGGL((gqa_decode_t1_kernel<0>), dim3(24), dim3(HD), 0, stream,
                               static_cast<const std::uint16_t*>(q.data),
                               static_cast<const std::int32_t*>(positions.data),
                               static_cast<const std::int32_t*>(nullptr),
                               static_cast<const std::int32_t*>(cache.block_table.data),
                               logical_pages, cache.k_pages.data, cache.v_pages.data, k_scales,
                               v_scales, 24, 4, scale, static_cast<std::uint16_t*>(out.data));
        }
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }
    Tensor empty{};
    launch_small_t_split_kv(q, nullptr, nullptr, positions, empty, empty, scale, batch_cache,
                            envelope, 0, q.ne[2], partial_acc, partial_m, partial_l, out, stream);
}

}
