#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/gqa_attention_prefill_common.cuh"
#include "ops/kernel/nvfp4_hadamard_d256.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace starlight::ops {

inline constexpr int kNvfp4KvHeadDim    = 256;
inline constexpr int kNvfp4KvGroup      = 16;
inline constexpr int kNvfp4KvGroups     = kNvfp4KvHeadDim / kNvfp4KvGroup;
inline constexpr int kNvfp4KvCodeBytes  = kNvfp4KvHeadDim / 2;
inline constexpr int kNvfp4KvScaleBytes = kNvfp4KvGroups;
static_assert(kNvfp4KvHeadDim == kGqaPrefillHeadDim);

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_nvfp4_code_index(int physical_page, int kv_head,
                                                             int d, int page_offset) {
    return paged_kv_element_offset<kNvfp4KvCodeBytes, Geometry::KVHeads>(physical_page, kv_head,
                                                                         page_offset, d);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_nvfp4_scale_index(int physical_page, int kv_head,
                                                              int group, int page_offset) {
    return paged_kv_element_offset<kNvfp4KvScaleBytes, Geometry::KVHeads>(physical_page, kv_head,
                                                                          page_offset, group);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_nvfp4_src_index(int kv_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kNvfp4KvHeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

__device__ __forceinline__ std::uint8_t nvfp4_scale_byte(float absmax) {
    return static_cast<std::uint8_t>(
        __nv_cvt_float_to_fp8(__fdiv_rn(absmax, 6.0f), __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float nvfp4_scale_decode(std::uint8_t byte) {
    return __half2float(__nv_cvt_fp8_to_halfraw(byte, __NV_E4M3));
}

__device__ __forceinline__ int4 nvfp4_dequant_e2m1x8_from_u32(std::uint32_t raw,
                                                              std::uint8_t scale_byte) {
    const float s = nvfp4_scale_decode(scale_byte);
    unsigned packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint8_t byte = static_cast<std::uint8_t>((raw >> (i * 8)) & 0xFFu);
        const __half2 vals2 = __halves2half2(
            __nv_cvt_fp4_to_halfraw(static_cast<std::uint8_t>(byte & 0x0F), __NV_E2M1),
            __nv_cvt_fp4_to_halfraw(static_cast<std::uint8_t>(byte >> 4), __NV_E2M1));
        const float2 f2         = __half22float2(vals2);
        const __nv_bfloat162 b2 = __floats2bfloat162_rn(f2.x * s, f2.y * s);
        packed[i]               = *reinterpret_cast<const unsigned*>(&b2);
    }
    return make_int4(static_cast<int>(packed[0]), static_cast<int>(packed[1]),
                     static_cast<int>(packed[2]), static_cast<int>(packed[3]));
}

__device__ __forceinline__ int4 nvfp4_dequant_e2m1x8_from(const std::uint8_t* codes4,
                                                          std::uint8_t scale_byte) {
    return nvfp4_dequant_e2m1x8_from_u32(load_vec<std::uint32_t>(codes4), scale_byte);
}

template <typename Geometry>
__device__ __forceinline__ void nvfp4_load_row(const __nv_bfloat16* __restrict__ src,
                                               int kv_head, int token, int lane_id,
                                               float (&values)[8]) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const std::int64_t idx =
            gqa_nvfp4_src_index<Geometry>(kv_head, lane_id + 32 * r, token);
        values[r] = __bfloat162float(src[idx]);
    }
}

__device__ __forceinline__ void nvfp4_rotate_row(float (&values)[8], int lane_id) {
    nvfp4_hadamard_d256_inplace(values, lane_id);
}

template <typename Geometry>
__device__ __forceinline__ void nvfp4_quantize_and_store_row(
    float (&values)[8], int lane_id, int page, int kv_head, int page_off,
    std::uint8_t* __restrict__ cache_codes, std::uint8_t* __restrict__ cache_scales) {
    constexpr unsigned FullMask = 0xffffffffu;
    const int seg               = lane_id >> 4;
    const std::int64_t code_base =
        gqa_nvfp4_code_index<Geometry>(page, kv_head, 0, page_off);

#pragma unroll
    for (int r = 0; r < 8; ++r) {
        const int group = 2 * r + seg;

        float m = fabsf(values[r]);
#pragma unroll
        for (int span = 1; span <= 8; span <<= 1) {
            m = fmaxf(m, __shfl_xor_sync(FullMask, m, span));
        }

        const std::uint8_t scale_b = nvfp4_scale_byte(m);
        if ((lane_id & 15) == 0) {
            cache_scales[gqa_nvfp4_scale_index<Geometry>(page, kv_head, group, page_off)] =
                scale_b;
        }

        const float decoded      = nvfp4_scale_decode(scale_b);
        const float decoded_safe = decoded > 0.0f ? decoded : 1.0f;
        const float y_even       = __fdiv_rn(values[r], decoded_safe);
        const float y_odd   = __fdiv_rn(__shfl_xor_sync(FullMask, values[r], 1), decoded_safe);

        if ((lane_id & 1) != 0) { continue; }
        const int byte_j = (lane_id & 15) >> 1;
        if (scale_b == 0) {
            cache_codes[code_base + 8 * group + byte_j] = 0;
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
        cache_codes[code_base + 8 * group + byte_j] = static_cast<std::uint8_t>(packed & 0xFFu);
    }
}

template <typename Geometry, typename Metadata>
__launch_bounds__(256) __global__ void gqa_attention_prefill_fill_nvfp4_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, Metadata metadata,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    std::uint8_t* __restrict__ scale_k, std::uint8_t* __restrict__ scale_v,
    std::int32_t width) {
    constexpr int WarpsPerBlock = 8;
    const int tokens            = metadata.valid_tokens(width);
    const int warp_id           = static_cast<int>(threadIdx.x) >> 5;
    const int lane_id           = static_cast<int>(threadIdx.x) & 31;
    const int unit              = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp_id;
    const int units             = tokens * Geometry::KVHeads;
    if (unit >= units) { return; }
    const int kv_head               = unit % Geometry::KVHeads;
    const int token                 = unit / Geometry::KVHeads;
    const int position              = positions[0] + token;
    const std::int32_t* block_table = metadata.block_table();
    const int page                  = paged_kv_physical_page(block_table, position);
    const int page_off              = position & kPagedKVPageMask;

    float kvals[8];
    float vvals[8];
    nvfp4_load_row<Geometry>(k, kv_head, token, lane_id, kvals);
    nvfp4_load_row<Geometry>(v, kv_head, token, lane_id, vvals);
    nvfp4_rotate_row(kvals, lane_id);

    nvfp4_quantize_and_store_row<Geometry>(kvals, lane_id, page, kv_head, page_off, cache_k,
                                           scale_k);
    nvfp4_quantize_and_store_row<Geometry>(vvals, lane_id, page, kv_head, page_off, cache_v,
                                           scale_v);
}

}
