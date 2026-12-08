#include "ops/launcher/gqa_attention.h"

#include "core/device.h"
#include "ops/common/math.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kHeadDim    = 256;
constexpr int kPageSize   = 64;
constexpr int kQuantGroup = 64;

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::int64_t cache_element_offset(int d, int token_in_page,
                                                             int kv_head, int physical_page,
                                                             int kv_heads) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kHeadDim) *
               (token_in_page +
                kPageSize * (kv_head + static_cast<std::int64_t>(kv_heads) * physical_page));
}

__device__ __forceinline__ std::int64_t cache_scale_offset(int group, int token_in_page,
                                                           int kv_head, int physical_page,
                                                           int kv_heads) {
    constexpr int kGroups = kHeadDim / kQuantGroup;
    return static_cast<std::int64_t>(group) +
           static_cast<std::int64_t>(kGroups) *
               (token_in_page +
                kPageSize * (kv_head + static_cast<std::int64_t>(kv_heads) * physical_page));
}

__device__ __forceinline__ int physical_page_for(const std::int32_t* block_table, int position) {
    return block_table[position / kPageSize];
}

__global__ void append_bf16_kernel(const std::uint16_t* __restrict__ k,
                                   const std::uint16_t* __restrict__ v,
                                   const std::int32_t* __restrict__ positions,
                                   const std::int32_t* __restrict__ block_table,
                                   std::uint16_t* __restrict__ k_pages,
                                   std::uint16_t* __restrict__ v_pages, int tokens,
                                   int kv_heads) {
    constexpr int kVecElems = 8;
    const std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t n = static_cast<std::int64_t>(tokens) * kv_heads * (kHeadDim / kVecElems);
    if (index >= n) { return; }

    const int vec     = static_cast<int>(index % (kHeadDim / kVecElems));
    const int tmp     = static_cast<int>(index / (kHeadDim / kVecElems));
    const int kv_head = tmp % kv_heads;
    const int token   = tmp / kv_heads;
    const int d       = vec * kVecElems;
    const int pos     = positions[0] + token;
    const int page    = physical_page_for(block_table, pos);
    const int slot    = pos & (kPageSize - 1);

    const std::int64_t src = static_cast<std::int64_t>(d) +
                             static_cast<std::int64_t>(kHeadDim) *
                                 (kv_head + static_cast<std::int64_t>(kv_heads) * token);
    const std::int64_t dst = cache_element_offset(d, slot, kv_head, page, kv_heads);

    const uint4 k_value = *reinterpret_cast<const uint4*>(&k[src]);
    const uint4 v_value = *reinterpret_cast<const uint4*>(&v[src]);
    *reinterpret_cast<uint4*>(&k_pages[dst]) = k_value;
    *reinterpret_cast<uint4*>(&v_pages[dst]) = v_value;
}

__device__ __forceinline__ std::int8_t quantize_i8(float x, float inv_scale) {
    const float q = nearbyintf(x * inv_scale);
    const float clamped = fminf(127.0f, fmaxf(-127.0f, q));
    return static_cast<std::int8_t>(clamped);
}

__global__ void append_i8_kernel(const std::uint16_t* __restrict__ k,
                                 const std::uint16_t* __restrict__ v,
                                 const std::int32_t* __restrict__ positions,
                                 const std::int32_t* __restrict__ block_table,
                                 std::int8_t* __restrict__ k_pages,
                                 std::int8_t* __restrict__ v_pages, __half* __restrict__ k_scales,
                                 __half* __restrict__ v_scales, int tokens, int kv_heads) {
    const int group   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int token   = static_cast<int>(blockIdx.z);
    const int lane    = static_cast<int>(threadIdx.x);
    if (group >= kHeadDim / kQuantGroup || kv_head >= kv_heads || token >= tokens ||
        lane >= kQuantGroup) {
        return;
    }

    const int d = group * kQuantGroup + lane;
    const std::int64_t src = static_cast<std::int64_t>(d) +
                             static_cast<std::int64_t>(kHeadDim) *
                                 (kv_head + static_cast<std::int64_t>(kv_heads) * token);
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

    const int pos  = positions[0] + token;
    const int page = physical_page_for(block_table, pos);
    const int slot = pos & (kPageSize - 1);

    const std::int64_t value_dst = cache_element_offset(d, slot, kv_head, page, kv_heads);
    k_pages[value_dst] = k_scale == 0.0f ? 0 : quantize_i8(k_value, k_inv);
    v_pages[value_dst] = v_scale == 0.0f ? 0 : quantize_i8(v_value, v_inv);

    if (lane == 0) {
        const std::int64_t scale_dst = cache_scale_offset(group, slot, kv_head, page, kv_heads);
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

__device__ __forceinline__ std::int64_t cache_i4_code_offset(int byte_index, int token_in_page,
                                                              int kv_head, int physical_page,
                                                              int kv_heads) {
    constexpr int kCodeBytes = kHeadDim / 2;
    return static_cast<std::int64_t>(byte_index) +
           static_cast<std::int64_t>(kCodeBytes) *
               (token_in_page +
                kPageSize * (kv_head + static_cast<std::int64_t>(kv_heads) * physical_page));
}

__global__ void append_i4_kernel(const std::uint16_t* __restrict__ k,
                                 const std::uint16_t* __restrict__ v,
                                 const std::int32_t* __restrict__ positions,
                                 const std::int32_t* __restrict__ block_table,
                                 std::uint8_t* __restrict__ k_pages,
                                 std::uint8_t* __restrict__ v_pages, __half* __restrict__ k_scales,
                                 __half* __restrict__ v_scales, int tokens, int kv_heads) {
    const int group   = static_cast<int>(blockIdx.x);
    const int kv_head = static_cast<int>(blockIdx.y);
    const int token   = static_cast<int>(blockIdx.z);
    const int lane    = static_cast<int>(threadIdx.x);
    if (group >= kHeadDim / kQuantGroup || kv_head >= kv_heads || token >= tokens ||
        lane >= kQuantGroup) {
        return;
    }

    const int d = group * kQuantGroup + lane;
    const std::int64_t src = static_cast<std::int64_t>(d) +
                             static_cast<std::int64_t>(kHeadDim) *
                                 (kv_head + static_cast<std::int64_t>(kv_heads) * token);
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

    const int pos  = positions[0] + token;
    const int page = physical_page_for(block_table, pos);
    const int slot = pos & (kPageSize - 1);
    if ((lane & 1) == 0) {
        const std::int64_t dst = cache_i4_code_offset(d / 2, slot, kv_head, page, kv_heads);
        k_pages[dst] = pack_i4_pair(k_codes[lane], k_codes[lane + 1]);
        v_pages[dst] = pack_i4_pair(v_codes[lane], v_codes[lane + 1]);
    }
    if (lane == 0) {
        const std::int64_t scale_dst = cache_scale_offset(group, slot, kv_head, page, kv_heads);
        k_scales[scale_dst] = k_scale_half;
        v_scales[scale_dst] = v_scale_half;
    }
}

}

void gqa_kv_append_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                          PagedKVLayerView cache, GpuStream stream) {
    const auto tokens   = static_cast<int>(k.ne[2]);
    const auto kv_heads = static_cast<int>(k.ne[1]);
    if (tokens <= 0) { return; }
    if (cache.dtype == DType::BF16) {
        constexpr int kBlock = 256;
        constexpr int kVecElems = 8;
        const std::int64_t elements =
            static_cast<std::int64_t>(tokens) * kv_heads * (kHeadDim / kVecElems);
        const int grid = static_cast<int>(div_up(elements, static_cast<std::int64_t>(kBlock)));
        hipLaunchKernelGGL(append_bf16_kernel, dim3(grid), dim3(kBlock), 0, stream,
                           static_cast<const std::uint16_t*>(k.data),
                           static_cast<const std::uint16_t*>(v.data),
                           static_cast<const std::int32_t*>(positions.data),
                           static_cast<const std::int32_t*>(cache.block_table.data),
                           static_cast<std::uint16_t*>(cache.k_pages.data),
                           static_cast<std::uint16_t*>(cache.v_pages.data), tokens, kv_heads);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }
    if (cache.dtype == DType::I4) {
        const dim3 grid(static_cast<unsigned>(kHeadDim / kQuantGroup),
                        static_cast<unsigned>(kv_heads), static_cast<unsigned>(tokens));
        hipLaunchKernelGGL(append_i4_kernel, grid, dim3(kQuantGroup), 0, stream,
                           static_cast<const std::uint16_t*>(k.data),
                           static_cast<const std::uint16_t*>(v.data),
                           static_cast<const std::int32_t*>(positions.data),
                           static_cast<const std::int32_t*>(cache.block_table.data),
                           static_cast<std::uint8_t*>(cache.k_pages.data),
                           static_cast<std::uint8_t*>(cache.v_pages.data),
                           static_cast<__half*>(cache.k_scale_pages.data),
                           static_cast<__half*>(cache.v_scale_pages.data), tokens, kv_heads);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }
    if (cache.dtype != DType::I8) {
        throw std::invalid_argument("HIP gqa_kv_append requires BF16, I8, or q4_0 cache");
    }
    const dim3 grid(static_cast<unsigned>(kHeadDim / kQuantGroup),
                    static_cast<unsigned>(kv_heads), static_cast<unsigned>(tokens));
    hipLaunchKernelGGL(append_i8_kernel, grid, dim3(kQuantGroup), 0, stream,
                       static_cast<const std::uint16_t*>(k.data),
                       static_cast<const std::uint16_t*>(v.data),
                       static_cast<const std::int32_t*>(positions.data),
                       static_cast<const std::int32_t*>(cache.block_table.data),
                       static_cast<std::int8_t*>(cache.k_pages.data),
                       static_cast<std::int8_t*>(cache.v_pages.data),
                       static_cast<__half*>(cache.k_scale_pages.data),
                       static_cast<__half*>(cache.v_scale_pages.data), tokens, kv_heads);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
