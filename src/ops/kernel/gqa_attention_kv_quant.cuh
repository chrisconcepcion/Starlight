#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#if !defined(__HIP__)
#include <cuda_fp8.h>
#endif

#include <cstdint>

#if !defined(__HIP__)
#include <cstdlib>
#include <mutex>
#include <unordered_set>
#endif

namespace starlight::ops {

inline constexpr int kGqaKvQuantHeadDim = 256;
inline constexpr int kGqaKvQuantGroup   = 64;
inline constexpr int kGqaKvQuantGroups  = kGqaKvQuantHeadDim / kGqaKvQuantGroup;

inline constexpr int kGqaKvQuantI4CodeBytes = kGqaKvQuantHeadDim / 2;

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_kv_quant_code_index(int physical_page, int kv_head,
                                                                int d, int page_offset) {
    return paged_kv_element_offset<kGqaKvQuantHeadDim, Geometry::KVHeads>(physical_page, kv_head,
                                                                          page_offset, d);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_kv_quant_i4_code_index(int physical_page,
                                                                   int kv_head, int d,
                                                                   int page_offset) {
    return paged_kv_element_offset<kGqaKvQuantI4CodeBytes, Geometry::KVHeads>(
        physical_page, kv_head, page_offset, d >> 1);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_kv_quant_scale_index(int physical_page, int kv_head,
                                                                 int group, int page_offset) {
    return paged_kv_element_offset<kGqaKvQuantGroups, Geometry::KVHeads>(physical_page, kv_head,
                                                                         page_offset, group);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_kv_quant_src_index(int kv_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kGqaKvQuantHeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

__device__ __forceinline__ std::int8_t gqa_kv_quant_code(float x, float inv_scale) {
    if (inv_scale == 0.0f) { return static_cast<std::int8_t>(0); }
    int q = __float2int_rn(x * inv_scale);
    q     = max(-127, min(127, q));
    return static_cast<std::int8_t>(q);
}

__device__ __forceinline__ int4 gqa_kv_dequant_i8x8_from(const std::int8_t* codes8, float s) {
    const int2 raw       = load_vec<int2>(codes8);
    const std::int8_t* c = reinterpret_cast<const std::int8_t*>(&raw);
    unsigned packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float x0 = static_cast<float>(c[2 * i]) * s;
        const float x1 = static_cast<float>(c[2 * i + 1]) * s;
        packed[i]      = pack_bf16x2(x0, x1);
    }
    return make_int4(static_cast<int>(packed[0]), static_cast<int>(packed[1]),
                     static_cast<int>(packed[2]), static_cast<int>(packed[3]));
}

__device__ __forceinline__ std::int8_t gqa_kv_quant_code_i4(float x, float inv_scale) {
    if (inv_scale == 0.0f) { return static_cast<std::int8_t>(0); }
    int q = __float2int_rn(x * inv_scale);
    q     = max(-7, min(7, q));
    return static_cast<std::int8_t>(q);
}

__device__ __forceinline__ std::uint8_t gqa_kv_pack_i4_pair(std::int8_t lo, std::int8_t hi) {
    return static_cast<std::uint8_t>((static_cast<unsigned>(hi) & 0x0Fu) << 4 |
                                     (static_cast<unsigned>(lo) & 0x0Fu));
}

__device__ __forceinline__ int gqa_kv_i4_nibble(unsigned nib) {
    return static_cast<int>(nib ^ 0x08u) - 8;
}

__device__ __forceinline__ int4 gqa_kv_dequant_i4x8_from(const std::uint8_t* codes4, float s) {
    const std::uint32_t raw = load_vec<std::uint32_t>(codes4);
    unsigned packed[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const std::uint32_t byte = (raw >> (8 * i)) & 0xFFu;
        const float x0           = static_cast<float>(gqa_kv_i4_nibble(byte & 0x0Fu)) * s;
        const float x1           = static_cast<float>(gqa_kv_i4_nibble(byte >> 4)) * s;
        packed[i]                = pack_bf16x2(x0, x1);
    }
    return make_int4(static_cast<int>(packed[0]), static_cast<int>(packed[1]),
                     static_cast<int>(packed[2]), static_cast<int>(packed[3]));
}

#if !defined(__HIP__)
static __device__ int g_attn_kv_e4m3_emu = 0;

__device__ __forceinline__ __nv_bfloat16 gqa_e4m3_roundtrip(__nv_bfloat16 x) {
    const float f = __bfloat162float(x);
    const __nv_fp8_storage_t p8 = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(p8, __NV_E4M3);
    return __float2bfloat16_rn(__half2float(__ushort_as_half(hr.x)));
}

__device__ __forceinline__ std::uint32_t gqa_e4m3_roundtrip_u32(std::uint32_t packed) {
    const __nv_bfloat162 v = *reinterpret_cast<const __nv_bfloat162*>(&packed);
    __nv_bfloat162 r;
    r.x = gqa_e4m3_roundtrip(v.x);
    r.y = gqa_e4m3_roundtrip(v.y);
    return *reinterpret_cast<const std::uint32_t*>(&r);
}

__device__ __forceinline__ int4 gqa_e4m3_roundtrip_i4x8(int4 v) {
    int4 r;
    r.x = static_cast<int>(gqa_e4m3_roundtrip_u32(static_cast<std::uint32_t>(v.x)));
    r.y = static_cast<int>(gqa_e4m3_roundtrip_u32(static_cast<std::uint32_t>(v.y)));
    r.z = static_cast<int>(gqa_e4m3_roundtrip_u32(static_cast<std::uint32_t>(v.z)));
    r.w = static_cast<int>(gqa_e4m3_roundtrip_u32(static_cast<std::uint32_t>(v.w)));
    return r;
}

inline void gqa_set_kv_e4m3_emu_once(cudaStream_t stream) {
    static const bool enabled = std::getenv("STARLIGHT_ATTN_KV_E4M3_EMU") != nullptr;
    if (!enabled) { return; }
    static std::mutex m;
    static std::unordered_set<int> done;
    std::lock_guard<std::mutex> lock(m);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { return; }
    if (done.insert(dev).second) {
        const int one = 1;
        cudaMemcpyToSymbolAsync(g_attn_kv_e4m3_emu, &one, sizeof(one), 0,
                                cudaMemcpyHostToDevice, stream);
    }
}
#endif

}
