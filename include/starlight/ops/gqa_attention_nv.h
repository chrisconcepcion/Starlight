#pragma once

#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::ops {

inline constexpr std::uint32_t kGqaAttentionMaximumVisibleKeys = 262144;

struct GqaExecutionEnvelope {
    std::uint32_t min_visible_keys = 0;
    std::uint32_t max_visible_keys = 0;
    bool chunk_wide_verify = false;
};

struct GqaKvarnTail {
    const void* k_tile          = nullptr;
    const void* v_tile          = nullptr;
    std::int32_t tail_count     = 0;
    std::int32_t packed_pages   = -1;
    const void* staged_k       = nullptr;
    const void* staged_v       = nullptr;
    std::int32_t staged_pages  = 0;
    const std::int32_t* lane_packed_pages = nullptr;
    const std::int32_t* lane_tail_counts = nullptr;
    std::int32_t tail_batch_elems         = 0;
    std::int32_t batch_size               = 1;
    const void* lane_table_rows    = nullptr;
    const void* lane_valid_columns = nullptr;
};

[[nodiscard]] std::size_t
gqa_attention_workspace_capacity_bytes(std::int32_t q_heads, DType cache_dtype,
                                       GqaExecutionEnvelope envelope, std::int32_t batch_size,
                                       std::int32_t min_width, std::int32_t max_width);

void gqa_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                   const Tensor& valid_columns, const Tensor& kv_table_rows, float scale,
                   PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
                   WorkspaceArena& workspace, Tensor& out, cudaStream_t stream);

void gqa_kv_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                   PagedKVLayerView cache, cudaStream_t stream);

void gqa_attention_cached(const Tensor& q, const Tensor& positions, float scale,
                          const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                          WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                          GqaKvarnTail tail = {});

void gqa_attention_cached_batched(const Tensor& q, const Tensor& positions, float scale,
                                  const Tensor& valid_columns, const Tensor& kv_table_rows,
                                  const PagedKVBatchLayerView& cache,
                                  GqaExecutionEnvelope envelope, WorkspaceArena& workspace,
                                  Tensor& out, GqaKvarnTail tail, cudaStream_t stream);

}
