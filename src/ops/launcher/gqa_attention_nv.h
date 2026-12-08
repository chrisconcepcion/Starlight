#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "starlight/ops/gqa_attention.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::ops {
struct GqaPrefillPartial;
struct GqaPrefillTileDump;
}

namespace starlight::ops::detail {

enum class GqaAttentionRoute { SmallT, ChunkedSmallT, Prompt };

struct GqaSmallTInvocation {
    const Tensor* valid_columns = nullptr;
    const Tensor* table_rows    = nullptr;
    std::int32_t full_width     = 0;
    std::int32_t column_begin   = 0;
    std::int32_t width          = 0;
    std::int32_t batch_size     = 1;
};

std::int32_t gqa_attention_split_capacity(std::int32_t q_heads, std::int32_t tokens,
                                          DType cache_dtype, GqaExecutionEnvelope envelope);

bool gqa_attention_uses_small_t(std::int32_t tokens);

std::int32_t gqa_attention_small_t_max_width(std::int32_t q_heads, DType cache_dtype);

std::int32_t gqa_attention_kvarn_small_t_max_width(std::int32_t q_heads, std::int32_t kv_heads,
                                                   std::int32_t k_bits, std::int32_t v_bits);

std::int32_t gqa_attention_kvarn_split_capacity(std::int32_t q_heads, std::int32_t kv_heads, std::int32_t tokens,
                                                std::int32_t k_bits, std::int32_t v_bits,
                                                GqaExecutionEnvelope envelope);

std::size_t gqa_attention_kvarn_capacity_bytes(std::int32_t q_heads, std::int32_t kv_heads,
                                               GqaExecutionEnvelope envelope,
                                               std::int32_t batch_size, std::int32_t min_width,
                                               std::int32_t max_width);

GqaAttentionRoute gqa_attention_resolve_route(std::int32_t q_heads, std::int32_t width,
                                              std::int32_t batch_size, DType cache_dtype,
                                              GqaExecutionEnvelope envelope);

const char* gqa_attention_route_name(GqaAttentionRoute route);

void gqa_attention_small_t_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& positions, const Tensor& valid_columns,
                                  const Tensor& table_rows, float scale,
                                  PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
                                  std::int32_t column_begin, std::int32_t width,
                                  Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
                                  Tensor& out, cudaStream_t stream);

void gqa_attention_cached_small_t_launch(const Tensor& q, const Tensor& positions, float scale,
                                         const PagedKVLayerView& cache,
                                         GqaExecutionEnvelope envelope, Tensor& partial_acc,
                                         Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                         cudaStream_t stream);

void gqa_attention_prompt_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                 const Tensor& positions, const Tensor& valid_columns,
                                 const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                                 Tensor& out, cudaStream_t stream);

void gqa_kv_append_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                          PagedKVLayerView cache, cudaStream_t stream);

void gqa_attention_prompt_attention_launch(const Tensor& q, const Tensor& positions, float scale,
                                           const PagedKVLayerView& cache, Tensor& out,
                                           cudaStream_t stream);

void gqa_attention_prompt_attention_launch_partial(
    const Tensor& q, const Tensor& positions, float scale, const void* cache_k_bf16,
    const void* cache_v_bf16, const std::int32_t* batch_block_table, Tensor& out,
    cudaStream_t stream, int key_block_begin, int key_block_end, GqaPrefillPartial partial);

void gqa_attention_prompt_attention_launch_range_dump(
    const Tensor& q, const Tensor& positions, float scale, const void* cache_k_bf16,
    const void* cache_v_bf16, const std::int32_t* batch_block_table, Tensor& out,
    cudaStream_t stream, int key_block_begin, int key_block_end, GqaPrefillTileDump* dump);

void gqa_attention_kvarn_cached_launch(const Tensor& q, const Tensor& positions, float scale,
                                       const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                                       WorkspaceArena& workspace, Tensor& out, GqaKvarnTail tail,
                                       cudaStream_t stream);

void gqa_attention_kvarn_cached_batched_launch(const Tensor& q, const Tensor& positions, float scale,
                                               const Tensor& valid_columns,
                                               const Tensor& kv_table_rows,
                                               const PagedKVBatchLayerView& cache,
                                               GqaExecutionEnvelope envelope,
                                               WorkspaceArena& workspace, Tensor& out,
                                               GqaKvarnTail tail, cudaStream_t stream);

}
