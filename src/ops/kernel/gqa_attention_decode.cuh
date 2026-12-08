#pragma once

#include "ops/common/math.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "core/route_print.h"
#include "ops/kernel/gqa_attention_geometry.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace starlight::ops {

inline constexpr int kGqaHeadDim = 256;

struct GqaAppendInput {
    static constexpr bool writes_cache = true;
    const __nv_bfloat16* k;
    const __nv_bfloat16* v;
};

struct GqaCachedInput {
    static constexpr bool writes_cache = false;
};

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_cache_index(int physical_page, int kv_head, int d,
                                                        int page_offset) {
    return paged_kv_element_offset<kGqaHeadDim, Geometry::KVHeads>(physical_page, kv_head,
                                                                   page_offset, d);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_q_index(int q_head, int d, int token = 0) {
    return static_cast<std::int64_t>(d) + static_cast<std::int64_t>(kGqaHeadDim) *
                                              (static_cast<std::int64_t>(q_head) +
                                               static_cast<std::int64_t>(Geometry::QHeads) * token);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_kv_new_index(int kv_head, int d, int token = 0) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kGqaHeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_partial_acc_index(int q_head, int d, int token,
                                                              int split, int tokens) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kGqaHeadDim) *
               (static_cast<std::int64_t>(q_head) +
                static_cast<std::int64_t>(Geometry::QHeads) *
                    (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(tokens) * split));
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t gqa_partial_stat_index(int q_head, int token, int split,
                                                               int tokens) {
    return static_cast<std::int64_t>(q_head) +
           static_cast<std::int64_t>(Geometry::QHeads) *
               (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(tokens) * split);
}

template <typename Geometry>
__device__ __forceinline__ bool gqa_valid_q_head(int kv_head, int q_head) {
    return kv_head >= 0 && kv_head < Geometry::KVHeads && q_head >= kv_head * Geometry::GroupSize &&
           q_head < (kv_head + 1) * Geometry::GroupSize && q_head < Geometry::QHeads;
}

template <typename Geometry>
__device__ __forceinline__ int gqa_small_t_default_splits(int window) {
    int target_keys_per_split = 480 / Geometry::DecodeSplitScale;
    if (window <= 4096) {
        target_keys_per_split = 64 / Geometry::DecodeSplitScale;
    } else if (window <= 8198) {
        target_keys_per_split = 128 / Geometry::DecodeSplitScale;
    } else if (window <= 16390) {
        target_keys_per_split = 256 / Geometry::DecodeSplitScale;
    }
    constexpr int kMinSplits = 4 * Geometry::DecodeSplitScale;
    int splits               = div_up(window, target_keys_per_split);
    splits                   = splits > kMinSplits ? splits : kMinSplits;
    return splits < Geometry::DecodeSplits ? splits : Geometry::DecodeSplits;
}

enum class GqaSplitPolicy : int { Default = 0, Wave = 1 };

template <typename Geometry>
inline constexpr GqaSplitPolicy kGqaI4SplitPolicy =
    std::is_same_v<Geometry, Gqa27Geometry> ? GqaSplitPolicy::Wave : GqaSplitPolicy::Default;

template <typename Geometry, int KBits, int VBits>
inline constexpr GqaSplitPolicy kGqaKvarnSplitPolicy =
    (std::is_same_v<Geometry, Gqa27Geometry> && KBits == 3 && VBits == 3) ? GqaSplitPolicy::Wave
                                                                         : GqaSplitPolicy::Default;

inline constexpr int kGqaWaveKeysPerSplit = 64;

template <typename Geometry>
inline std::int32_t gqa_wave_split_capacity(std::uint32_t max_visible_keys, std::int32_t resident_slots) {
    constexpr std::int32_t kMinSplits = 4 * Geometry::DecodeSplitScale;
    const std::int32_t wave =
        std::min<std::int32_t>(std::max<std::int32_t>(resident_slots / Geometry::KVHeads, kMinSplits),
                               Geometry::DecodeSplits);
    const std::int32_t need = static_cast<std::int32_t>(
        (max_visible_keys + static_cast<std::uint32_t>(kGqaWaveKeysPerSplit) - 1u) /
        static_cast<std::uint32_t>(kGqaWaveKeysPerSplit));
    return std::min(std::max(need, kMinSplits), wave);
}

template <typename Geometry, bool Int8, GqaSplitPolicy Policy = GqaSplitPolicy::Default>
__device__ __forceinline__ int gqa_small_t_active_splits(int window, int launch_capacity,
                                                         int tokens) {
    if (window <= 0) { return launch_capacity; }
    int splits = 0;
    if constexpr (Policy == GqaSplitPolicy::Wave) {
        constexpr int kMinSplits = 4 * Geometry::DecodeSplitScale;
        splits                   = div_up(window, kGqaWaveKeysPerSplit);
        splits                   = splits > kMinSplits ? splits : kMinSplits;
    } else if constexpr (Int8) {
        if (tokens == 5 && window > 128 && window <= 512) {
            splits = div_up(window, 32 / Geometry::DecodeSplitScale);
        } else if (tokens == 6 && window > 128 && window <= 160) {
            splits = div_up(window, 24 / Geometry::DecodeSplitScale);
        } else if (tokens == 6 && window > 5000 && window <= 8198) {
            splits             = div_up(window, 192 / Geometry::DecodeSplitScale);
            constexpr int kMin = 4 * Geometry::DecodeSplitScale;
            constexpr int kMax = 42 * Geometry::DecodeSplitScale;
            splits             = splits > kMin ? splits : kMin;
            splits             = splits < kMax ? splits : kMax;
        } else {
            splits = gqa_small_t_default_splits<Geometry>(window);
        }
    } else {
        splits = gqa_small_t_default_splits<Geometry>(window);
    }
    return splits < launch_capacity ? splits : launch_capacity;
}

__device__ __forceinline__ int gqa_small_t_tc_swz(int row, int col) {
    return (((col >> 3) ^ (row & 7)) << 3) | (col & 7);
}

__device__ __forceinline__ int gqa_small_t_tc_swz32(int row, int col) {
    return (((col >> 3) ^ (row & 3)) << 3) | (col & 7);
}

template <typename Geometry>
__device__ __forceinline__ void gqa_small_t_tc_row_to_qt(int row, int tokens, int kv_head,
                                                         int& q_head, int& token) {
    token             = row / Geometry::GroupSize;
    const int local_q = row - token * Geometry::GroupSize;
    q_head            = kv_head * Geometry::GroupSize + local_q;
}

template <typename Geometry, int Br, int Threads>
__device__ __forceinline__ void gqa_stage_q_tile(__nv_bfloat16* qkv_s, const __nv_bfloat16* q,
                                                 int kv_head, int tokens, int row_count, int tid) {
    constexpr int kChunksPerRow = kGqaHeadDim / 8;
    static_assert(kGqaHeadDim % 8 == 0);
#pragma unroll 4
    for (int c = tid; c < Br * kChunksPerRow; c += Threads) {
        const int row   = c / kChunksPerRow;
        const int chunk = c - row * kChunksPerRow;
        int4 value      = make_int4(0, 0, 0, 0);
        if (row < row_count) {
            int q_head = 0, token = 0;
            gqa_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            if (gqa_valid_q_head<Geometry>(kv_head, q_head)) {
                value = load_vec<int4>(q + gqa_q_index<Geometry>(q_head, chunk * 8, token));
            }
        }
        store_vec(&qkv_s[row * kGqaHeadDim + gqa_small_t_tc_swz(row, chunk * 8)], value);
    }
}

template <typename Geometry, int DChunk, bool Int8, bool MultiBatch, bool Masked, bool Offset,
          GqaSplitPolicy Policy = GqaSplitPolicy::Default>
__launch_bounds__(256) __global__ void gqa_attention_small_t_reduce_output_kernel(
    const __nv_bfloat16* partial_acc, const float* partial_m, const float* partial_l,
    const std::int32_t* positions, const std::int32_t* valid_columns, std::int32_t tokens,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t batch_size,
    std::int32_t split_count, __nv_bfloat16* out) {
    static_assert(DChunk > 0 && DChunk <= kGqaHeadDim);

    const int q_head      = static_cast<int>(blockIdx.x);
    const int d_start     = static_cast<int>(blockIdx.y) * DChunk;
    const int flat_column = static_cast<int>(blockIdx.z);
    int batch             = 0;
    int token             = flat_column;
    if constexpr (MultiBatch) {
        batch = flat_column / tokens;
        token = flat_column - batch * tokens;
    }
    const int tid = threadIdx.x;
    if (q_head >= Geometry::QHeads || token >= tokens) { return; }
    if constexpr (MultiBatch) {
        if (batch >= batch_size) { return; }
    }

    if constexpr (Offset) { positions += column_begin; }
    if constexpr (MultiBatch) { positions += batch * full_width; }
    const int last_pos = positions[tokens - 1];
    int output_column  = token;
    if constexpr (Offset) { output_column += column_begin; }
    if constexpr (MultiBatch) { output_column += batch * full_width; }

    if constexpr (MultiBatch) {
        const std::int64_t partial_acc_row = static_cast<std::int64_t>(batch) * kGqaHeadDim *
                                             Geometry::QHeads * tokens * split_count;
        const std::int64_t partial_stat_row =
            static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
        partial_acc += partial_acc_row;
        partial_m += partial_stat_row;
        partial_l += partial_stat_row;
    }

    const int window = last_pos + 1;
    const int active_split_count =
        gqa_small_t_active_splits<Geometry, Int8, Policy>(window, split_count, tokens);

    __shared__ float reduce[256];

    float local_m = -CUDART_INF_F;
    for (int split = tid; split < active_split_count; split += blockDim.x) {
        local_m = fmaxf(local_m,
                        partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)]);
    }
    reduce[tid] = local_m;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]); }
        __syncthreads();
    }
    const float head_m = reduce[0];
    __syncthreads();

    if (head_m == -CUDART_INF_F) {
        const int d = d_start + tid;
        if (tid < DChunk && d < kGqaHeadDim) {
            out[gqa_q_index<Geometry>(q_head, d, output_column)] = __float2bfloat16(0.0f);
        }
        return;
    }

    float local_l = 0.0f;
    for (int split = tid; split < active_split_count; split += blockDim.x) {
        const float tile_l =
            partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)];
        if (tile_l > 0.0f) {
            local_l +=
                tile_l *
                expf(partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] -
                     head_m);
        }
    }
    reduce[tid] = local_l;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) { reduce[tid] += reduce[tid + stride]; }
        __syncthreads();
    }
    const float head_l = reduce[0];

    const int d = d_start + tid;
    if (tid >= DChunk || d >= kGqaHeadDim) { return; }

    float numerator = 0.0f;
    if (head_l > 0.0f) {
        for (int split = 0; split < active_split_count; ++split) {
            const float tile_l =
                partial_l[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)];
            if (tile_l <= 0.0f) { continue; }
            const float weight = expf(
                partial_m[gqa_partial_stat_index<Geometry>(q_head, token, split, tokens)] - head_m);
            numerator +=
                __bfloat162float(
                    partial_acc[gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens)]) *
                weight;
        }
    }
    bool valid = true;
    if constexpr (Masked) {
        int absolute_column = token;
        if constexpr (Offset) { absolute_column += column_begin; }
        valid = absolute_column < valid_columns[batch];
    }
    const float value = (valid && head_l > 0.0f) ? numerator / head_l : 0.0f;
    out[gqa_q_index<Geometry>(q_head, d, output_column)] = __float2bfloat16(value);
}

inline constexpr int kGqaReduceStagedMaxSplits = 256;

template <typename Geometry, int DChunk, bool Int8, bool MultiBatch, bool Masked, bool Offset,
          GqaSplitPolicy Policy = GqaSplitPolicy::Default>
__launch_bounds__(256) __global__ void gqa_attention_small_t_reduce_output_staged_kernel(
    const __nv_bfloat16* partial_acc, const float* partial_m, const float* partial_l,
    const std::int32_t* positions, const std::int32_t* valid_columns, std::int32_t tokens,
    std::int32_t full_width, std::int32_t column_begin, std::int32_t batch_size,
    std::int32_t split_count, __nv_bfloat16* out) {
    static_assert(DChunk > 0 && DChunk <= kGqaHeadDim);

    const int q_head      = static_cast<int>(blockIdx.x);
    const int d_start     = static_cast<int>(blockIdx.y) * DChunk;
    const int flat_column = static_cast<int>(blockIdx.z);
    int batch             = 0;
    int token             = flat_column;
    if constexpr (MultiBatch) {
        batch = flat_column / tokens;
        token = flat_column - batch * tokens;
    }
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (q_head >= Geometry::QHeads || token >= tokens) { return; }
    if constexpr (MultiBatch) {
        if (batch >= batch_size) { return; }
    }

    if constexpr (Offset) { positions += column_begin; }
    if constexpr (MultiBatch) { positions += batch * full_width; }
    const int last_pos = positions[tokens - 1];
    int output_column  = token;
    if constexpr (Offset) { output_column += column_begin; }
    if constexpr (MultiBatch) { output_column += batch * full_width; }

    if constexpr (MultiBatch) {
        const std::int64_t partial_acc_row = static_cast<std::int64_t>(batch) * kGqaHeadDim *
                                             Geometry::QHeads * tokens * split_count;
        const std::int64_t partial_stat_row =
            static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
        partial_acc += partial_acc_row;
        partial_m += partial_stat_row;
        partial_l += partial_stat_row;
    }

    const int window = last_pos + 1;
    const int active_split_count =
        gqa_small_t_active_splits<Geometry, Int8, Policy>(window, split_count, tokens);

    __shared__ float s_w[kGqaReduceStagedMaxSplits];
    __shared__ float s_l[kGqaReduceStagedMaxSplits];
    __shared__ float s_sum[256];
    __shared__ float s_max[8];
    __shared__ float s_head_l;

    const bool has_split = tid < active_split_count;
    float m_t = -CUDART_INF_F;
    float l_t = 0.0f;
    if (has_split) {
        const std::int64_t si = gqa_partial_stat_index<Geometry>(q_head, token, tid, tokens);
        m_t                   = partial_m[si];
        l_t                   = partial_l[si];
    }

    float local_m = has_split ? fmaxf(-CUDART_INF_F, m_t) : -CUDART_INF_F;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { local_m = fmaxf(local_m, __shfl_xor_sync(0xffffffffu, local_m, o)); }
    if (lane == 0) { s_max[warp] = local_m; }
    __syncthreads();
    float head_m = s_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) { head_m = fmaxf(head_m, s_max[w]); }

    if (head_m == -CUDART_INF_F) {
        const int d = d_start + tid;
        if (tid < DChunk && d < kGqaHeadDim) {
            out[gqa_q_index<Geometry>(q_head, d, output_column)] = __float2bfloat16(0.0f);
        }
        return;
    }

    float weight  = 0.0f;
    float local_l = 0.0f;
    if (has_split) {
        if (!(l_t <= 0.0f)) { weight = expf(m_t - head_m); }
        if (l_t > 0.0f) { local_l += l_t * weight; }
        s_w[tid] = weight;
        s_l[tid] = l_t;
    }
    s_sum[tid] = local_l;
    __syncthreads();

    int pow2 = 1;
    while (pow2 < active_split_count) { pow2 <<= 1; }
    for (int stride = pow2 >> 1; stride >= 32; stride >>= 1) {
        if (tid < stride) { s_sum[tid] += s_sum[tid + stride]; }
        __syncthreads();
    }
    if (warp == 0) {
        float x = s_sum[lane];
        for (int o = (pow2 < 32 ? pow2 : 32) >> 1; o >= 1; o >>= 1) { x += __shfl_down_sync(0xffffffffu, x, o); }
        if (lane == 0) { s_head_l = x; }
    }
    __syncthreads();
    const float head_l = s_head_l;

    const int d = d_start + tid;
    if (tid >= DChunk || d >= kGqaHeadDim) { return; }

    float numerator = 0.0f;
    if (head_l > 0.0f) {
        int split = 0;
        for (; split + 4 <= active_split_count; split += 4) {
            float a[4];
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                a[u] = __bfloat162float(
                    partial_acc[gqa_partial_acc_index<Geometry>(q_head, d, token, split + u, tokens)]);
            }
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (s_l[split + u] <= 0.0f) { continue; }
                numerator += a[u] * s_w[split + u];
            }
        }
        for (; split < active_split_count; ++split) {
            if (s_l[split] <= 0.0f) { continue; }
            numerator += __bfloat162float(
                             partial_acc[gqa_partial_acc_index<Geometry>(q_head, d, token, split, tokens)]) *
                         s_w[split];
        }
    }
    bool valid = true;
    if constexpr (Masked) {
        int absolute_column = token;
        if constexpr (Offset) { absolute_column += column_begin; }
        valid = absolute_column < valid_columns[batch];
    }
    const float value = (valid && head_l > 0.0f) ? numerator / head_l : 0.0f;
    out[gqa_q_index<Geometry>(q_head, d, output_column)] = __float2bfloat16(value);
}

inline bool gqa_small_t_reduce_legacy_pinned() {
    const char* v = std::getenv("STARLIGHT_GQA_SMALLT_REDUCE");
    return v != nullptr && std::strcmp(v, "legacy") == 0;
}

inline bool gqa_small_t_reduce_staged_ok(std::int32_t split_count) {
    return split_count >= 1 && split_count <= kGqaReduceStagedMaxSplits && !gqa_small_t_reduce_legacy_pinned();
}

inline void gqa_small_t_reduce_route_banner(bool staged) {
    static std::atomic<bool> seen_staged{false};
    static std::atomic<bool> seen_legacy{false};
    if (!(staged ? seen_staged : seen_legacy).exchange(true)) {
        starlight::route_print_once("gqa small-T split reduce: kernel=%s", staged ? "staged_smem" : "legacy");
    }
}

template <typename Geometry, int DChunk, bool Int8, bool MultiBatch, bool Masked, bool Offset, GqaSplitPolicy Policy>
inline void gqa_launch_small_t_reduce(dim3 grid, cudaStream_t stream, const __nv_bfloat16* partial_acc,
                                      const float* partial_m, const float* partial_l,
                                      const std::int32_t* positions, const std::int32_t* valid_columns,
                                      std::int32_t tokens, std::int32_t full_width, std::int32_t column_begin,
                                      std::int32_t batch_size, std::int32_t split_count, __nv_bfloat16* out) {
    const bool staged = gqa_small_t_reduce_staged_ok(split_count);
    gqa_small_t_reduce_route_banner(staged);
    if (staged) {
        gqa_attention_small_t_reduce_output_staged_kernel<Geometry, DChunk, Int8, MultiBatch, Masked, Offset, Policy>
            <<<grid, 256, 0, stream>>>(partial_acc, partial_m, partial_l, positions, valid_columns, tokens,
                                       full_width, column_begin, batch_size, split_count, out);
    } else {
        gqa_attention_small_t_reduce_output_kernel<Geometry, DChunk, Int8, MultiBatch, Masked, Offset, Policy>
            <<<grid, 256, 0, stream>>>(partial_acc, partial_m, partial_l, positions, valid_columns, tokens,
                                       full_width, column_begin, batch_size, split_count, out);
    }
}

}
