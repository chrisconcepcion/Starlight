#pragma once

#include "core/gpu_runtime.h"

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace starlight::ops {

struct GqaContextExecutionEnvelope {
    std::uint32_t min_context = 0;
    std::uint32_t max_context = 0;
};

void bidirectional_gqa_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                 const Tensor& context_lengths, const Tensor& valid_columns,
                                 const Tensor& table_rows, float scale,
                                 const PagedKVBatchLayerView& context,
                                 GqaContextExecutionEnvelope envelope, WorkspaceArena& workspace,
                                 Tensor& out, GpuStream stream);

[[nodiscard]] std::size_t bidirectional_gqa_attention_workspace_capacity_bytes(
    GqaContextExecutionEnvelope envelope, std::int32_t min_tokens, std::int32_t max_tokens,
    std::int32_t batch_size);

}
