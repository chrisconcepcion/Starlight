#include "starlight/ops/gqa_attention.h"

#include "core/device.h"
#include "core/layout.h"
#include "ops/launcher/gqa_attention.h"
#include "ops/shape/tier_shape_table.h"

#include <cuda_runtime.h>
#include <cstring>
#include <cstdio>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace starlight::ops {
namespace {

constexpr std::int32_t kHeadDim                      = 256;
constexpr std::int32_t kQuantGroup                   = 64;
constexpr float kExpectedScale                       = 0.0625f;
constexpr std::int32_t kSmallTChunkTokens            = 6;
constexpr std::int32_t kMaximumVerifyTokens          = 16;
constexpr std::int32_t kMaximumBatchSize             = 8;
constexpr std::uint32_t kTwoChunkPromptVisibleKeys   = 512;
constexpr std::uint32_t kThreeChunkPromptVisibleKeys = 1024;

constexpr std::int32_t kKvarnLegacyKBits = 4;
constexpr std::int32_t kKvarnLegacyVBits = 2;

std::int32_t kv_heads_for_q_heads(std::int32_t q_heads, const char* op) {
    if (const auto* h = shape_table::head_geom_for_q(q_heads)) {
        return h->kv_local;
    }
    throw std::invalid_argument(std::string(op) + ": unsupported Q/KV head geometry (q_heads=" +
                                std::to_string(q_heads) + " matches no served family/world in "
                                "tier_shape_table; add the FACT to the generator, not an arm here)");
}

void require_kv_heads(std::int32_t kv_heads, const char* op) {
    if (!shape_table::kv_heads_served(kv_heads)) {
        throw std::invalid_argument(std::string(op) + ": unsupported KV head geometry (kv_heads=" +
                                    std::to_string(kv_heads) + " not a served per-rank value)");
    }
}

void require_shape(const Tensor& tensor, std::int32_t n0, std::int32_t n1, std::int32_t n2,
                   std::int32_t n3, const char* op, const char* name) {
    if (tensor.ne[0] != n0 || tensor.ne[1] != n1 || tensor.ne[2] != n2 || tensor.ne[3] != n3) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

void require_contiguous_nonnull(const Tensor& tensor, const char* op, const char* name) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

std::uint32_t validate_cache(const PagedKVLayerView& cache, std::int32_t kv_heads, const char* op) {    if (cache.dtype != DType::BF16 && cache.dtype != DType::I8 &&
        cache.dtype != DType::KVARN_K4V2 && cache.dtype != DType::I4 &&
        cache.dtype != DType::NVFP4_G16) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or dtype");
    }
    if (cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or dtype");
    }
    if (cache.dtype == DType::BF16 && cache.quant_group != 0) {
        throw std::invalid_argument(std::string(op) + ": BF16 KV cache must not have quant_group");
    }
    if (cache.dtype == DType::I8 && cache.quant_group != kQuantGroup) {
        throw std::invalid_argument(std::string(op) + ": I8 KV cache must use quant_group 64");
    }
    if (cache.dtype == DType::I4 && cache.quant_group != kQuantGroup) {
        throw std::invalid_argument(std::string(op) + ": int4 KV cache must use quant_group 64");
    }
    if (cache.dtype == DType::NVFP4_G16 && cache.quant_group != 16) {
        throw std::invalid_argument(std::string(op) + ": NVFP4 KV cache must use quant_group 16");
    }
    if (cache.dtype == DType::KVARN_K4V2 && cache.quant_group != kQuantGroup) {
        throw std::invalid_argument(std::string(op) + ": KVarN KV cache must use quant_group 64");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_table.ne[0];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }

    if (cache.block_table.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block table must be I32");
    }
    require_shape(cache.block_table, logical_pages, 1, 1, 1, op, "block table");
    require_contiguous_nonnull(cache.block_table, op, "block table");

    if (cache.dtype == DType::KVARN_K4V2) {
        if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8) {
            throw std::invalid_argument(std::string(op) + ": KVarN code planes must be U8");
        }
        const std::int32_t kb = cache.kvarn_k_bits > 0 ? cache.kvarn_k_bits : kKvarnLegacyKBits;
        const std::int32_t vb = cache.kvarn_v_bits > 0 ? cache.kvarn_v_bits : kKvarnLegacyVBits;
        require_shape(cache.k_pages, kHeadDim * kb / 8, kPagedKVPageSize, kv_heads, physical_pages,
                      op, "cache k pages");
        require_shape(cache.v_pages, kHeadDim * vb / 8, kPagedKVPageSize, kv_heads, physical_pages,
                      op, "cache v pages");
        require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
        require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
        const bool k4v4_scales = cache.kvarn_scale_pages.dtype == DType::U8;
        const bool scales_ok =
            cache.kvarn_scale_pages.data != nullptr &&
            (k4v4_scales
                 ? cache.kvarn_scale_pages.ne[3] == 972
                 : (cache.kvarn_scale_pages.dtype == DType::FP16 &&
                    cache.kvarn_scale_pages.ne[3] == 1152));
        if (!scales_ok) {
            throw std::invalid_argument(std::string(op) + ": KVarN scale table is missing");
        }
        if (cache.kvarn_scale_pages.ne[1] != kv_heads || cache.kvarn_scale_pages.ne[2] != physical_pages) {
            throw std::invalid_argument(std::string(op) + ": invalid KVarN scale table shape");
        }
        require_contiguous_nonnull(cache.kvarn_scale_pages, op, "kvarn scale pages");
        return static_cast<std::uint32_t>(capacity);
    }

    if (cache.dtype == DType::NVFP4_G16) {
        if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8) {
            throw std::invalid_argument(std::string(op) + ": NVFP4 code planes must be U8");
        }
        require_shape(cache.k_pages, kHeadDim / 2, kPagedKVPageSize, kv_heads, physical_pages, op,
                      "cache k pages");
        require_shape(cache.v_pages, kHeadDim / 2, kPagedKVPageSize, kv_heads, physical_pages, op,
                      "cache v pages");
        require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
        require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
        constexpr std::int32_t nv_groups = kHeadDim / 16;
        if (cache.k_scale_pages.dtype != DType::U8 || cache.v_scale_pages.dtype != DType::U8) {
            throw std::invalid_argument(std::string(op) + ": NVFP4 scale planes must be U8");
        }
        require_shape(cache.k_scale_pages, nv_groups, kPagedKVPageSize, kv_heads, physical_pages,
                      op, "cache k scale pages");
        require_shape(cache.v_scale_pages, nv_groups, kPagedKVPageSize, kv_heads, physical_pages,
                      op, "cache v scale pages");
        require_contiguous_nonnull(cache.k_scale_pages, op, "cache k scale pages");
        require_contiguous_nonnull(cache.v_scale_pages, op, "cache v scale pages");
        return static_cast<std::uint32_t>(capacity);
    }

    if (cache.dtype == DType::I4) {
        if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8) {
            throw std::invalid_argument(std::string(op) + ": int4 code planes must be U8");
        }
        require_shape(cache.k_pages, kHeadDim / 2, kPagedKVPageSize, kv_heads, physical_pages, op,
                      "cache k pages");
        require_shape(cache.v_pages, kHeadDim / 2, kPagedKVPageSize, kv_heads, physical_pages, op,
                      "cache v pages");
        require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
        require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    } else {
    const DType code_dtype = cache.dtype == DType::I8 ? DType::I8 : DType::BF16;
    if (cache.k_pages.dtype != code_dtype || cache.v_pages.dtype != code_dtype) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache code dtype");
    }
    require_shape(cache.k_pages, kHeadDim, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache k pages");
    require_shape(cache.v_pages, kHeadDim, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache v pages");
    require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
    require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    }

    if (cache.dtype == DType::BF16) {
        if (cache.k_scale_pages.data != nullptr || cache.v_scale_pages.data != nullptr) {
            throw std::invalid_argument(std::string(op) + ": BF16 KV cache must not have scales");
        }
        return static_cast<std::uint32_t>(capacity);
    }

    constexpr std::int32_t groups = kHeadDim / kQuantGroup;
    if (cache.k_scale_pages.dtype != DType::FP16 || cache.v_scale_pages.dtype != DType::FP16) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache scale dtype");
    }
    require_shape(cache.k_scale_pages, groups, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache k scale pages");
    require_shape(cache.v_scale_pages, groups, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache v scale pages");
    require_contiguous_nonnull(cache.k_scale_pages, op, "cache k scale pages");
    require_contiguous_nonnull(cache.v_scale_pages, op, "cache v scale pages");
    return static_cast<std::uint32_t>(capacity);
}

std::uint32_t validate_batch_cache(const PagedKVBatchLayerView& cache, std::int32_t kv_heads,
                                  const char* op) {
    if (cache.dtype != DType::BF16 && cache.dtype != DType::I8 &&
        cache.dtype != DType::KVARN_K4V2 && cache.dtype != DType::I4 &&
        cache.dtype != DType::NVFP4_G16) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache geometry or dtype");
    }
    if (cache.num_kv_heads != kv_heads || cache.head_dim != kHeadDim) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    if (cache.dtype == DType::BF16 && cache.quant_group != 0) {
        throw std::invalid_argument(std::string(op) + ": BF16 KV cache must not have quant_group");
    }
    if (cache.dtype == DType::I8 && cache.quant_group != kQuantGroup) {
        throw std::invalid_argument(std::string(op) + ": I8 KV cache must use quant_group 64");
    }
    if (cache.dtype == DType::I4 && cache.quant_group != kQuantGroup) {
        throw std::invalid_argument(std::string(op) + ": int4 KV cache must use quant_group 64");
    }
    if (cache.dtype == DType::NVFP4_G16 && cache.quant_group != 16) {
        throw std::invalid_argument(std::string(op) + ": NVFP4 KV cache must use quant_group 16");
    }

    const std::int32_t physical_pages = cache.k_pages.ne[3];
    const std::int32_t logical_pages  = cache.block_tables.ne[0];
    const std::int32_t table_rows     = cache.block_tables.ne[1];
    const std::int64_t capacity       = static_cast<std::int64_t>(logical_pages) * kPagedKVPageSize;
    if (physical_pages <= 0 || logical_pages <= 0 || table_rows <= 0 ||
        capacity > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache capacity");
    }

    const DType code_dtype = cache.dtype == DType::I8 ? DType::I8 : DType::BF16;
    if (cache.dtype == DType::NVFP4_G16) {
        if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8) {
            throw std::invalid_argument(std::string(op) + ": NVFP4 code planes must be U8");
        }
        require_shape(cache.k_pages, kHeadDim / 2, kPagedKVPageSize, kv_heads, physical_pages, op,
                      "cache k pages");
        require_shape(cache.v_pages, kHeadDim / 2, kPagedKVPageSize, kv_heads, physical_pages, op,
                      "cache v pages");
        require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
        require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
        constexpr std::int32_t nv_groups = kHeadDim / 16;
        if (cache.k_scale_pages.dtype != DType::U8 || cache.v_scale_pages.dtype != DType::U8) {
            throw std::invalid_argument(std::string(op) + ": NVFP4 scale planes must be U8");
        }
        require_shape(cache.k_scale_pages, nv_groups, kPagedKVPageSize, kv_heads, physical_pages,
                      op, "cache k scale pages");
        require_shape(cache.v_scale_pages, nv_groups, kPagedKVPageSize, kv_heads, physical_pages,
                      op, "cache v scale pages");
        require_contiguous_nonnull(cache.k_scale_pages, op, "cache k scale pages");
        require_contiguous_nonnull(cache.v_scale_pages, op, "cache v scale pages");
    } else if (cache.dtype == DType::I4) {
        if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8) {
            throw std::invalid_argument(std::string(op) + ": int4 code planes must be U8");
        }
        require_shape(cache.k_pages, kHeadDim / 2, kPagedKVPageSize, kv_heads, physical_pages, op,
                      "cache k pages");
        require_shape(cache.v_pages, kHeadDim / 2, kPagedKVPageSize, kv_heads, physical_pages, op,
                      "cache v pages");
        require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
        require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    } else if (cache.dtype != DType::KVARN_K4V2) {
        if (cache.k_pages.dtype != code_dtype || cache.v_pages.dtype != code_dtype) {
            throw std::invalid_argument(std::string(op) + ": invalid KV cache code dtype");
        }
        require_shape(cache.k_pages, kHeadDim, kPagedKVPageSize, kv_heads, physical_pages, op,
                      "cache k pages");
        require_shape(cache.v_pages, kHeadDim, kPagedKVPageSize, kv_heads, physical_pages, op,
                      "cache v pages");
        require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
        require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    } else {
        if (cache.k_pages.dtype != DType::U8 || cache.v_pages.dtype != DType::U8) {
            throw std::invalid_argument(std::string(op) + ": KVarN code planes must be U8");
        }
        if (cache.kvarn_scale_pages.data == nullptr) {
            throw std::invalid_argument(std::string(op) + ": KVarN requires kvarn_scale_pages");
        }
        const bool k4v4_scales_b = cache.kvarn_scale_pages.dtype == DType::U8;
        if (k4v4_scales_b
                ? cache.kvarn_scale_pages.ne[3] != 972
                : cache.kvarn_scale_pages.dtype != DType::FP16) {
            throw std::invalid_argument(std::string(op) + ": KVarN requires kvarn_scale_pages");
        }
        const std::int32_t kb = cache.kvarn_k_bits > 0 ? cache.kvarn_k_bits : kKvarnLegacyKBits;
        const std::int32_t vb = cache.kvarn_v_bits > 0 ? cache.kvarn_v_bits : kKvarnLegacyVBits;
        require_shape(cache.k_pages, kHeadDim * kb / 8, kPagedKVPageSize, kv_heads, physical_pages,
                      op, "cache k pages");
        require_shape(cache.v_pages, kHeadDim * vb / 8, kPagedKVPageSize, kv_heads, physical_pages,
                      op, "cache v pages");
        require_contiguous_nonnull(cache.k_pages, op, "cache k pages");
        require_contiguous_nonnull(cache.v_pages, op, "cache v pages");
    }
    if (cache.block_tables.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": block tables must be I32");
    }
    require_shape(cache.block_tables, logical_pages, table_rows, 1, 1, op, "block tables");
    require_contiguous_nonnull(cache.block_tables, op, "block tables");

    if (cache.dtype == DType::BF16) {
        if (cache.k_scale_pages.data != nullptr || cache.v_scale_pages.data != nullptr) {
            throw std::invalid_argument(std::string(op) + ": BF16 KV cache must not have scales");
        }
        return static_cast<std::uint32_t>(capacity);
    }

    if (cache.dtype == DType::KVARN_K4V2) {
        return static_cast<std::uint32_t>(capacity);
    }
    if (cache.dtype == DType::NVFP4_G16) {
        return static_cast<std::uint32_t>(capacity);
    }
    constexpr std::int32_t groups = kHeadDim / kQuantGroup;
    if (cache.k_scale_pages.dtype != DType::FP16 || cache.v_scale_pages.dtype != DType::FP16) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache scale dtype");
    }
    require_shape(cache.k_scale_pages, groups, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache k scale pages");
    require_shape(cache.v_scale_pages, groups, kPagedKVPageSize, kv_heads, physical_pages, op,
                  "cache v scale pages");
    require_contiguous_nonnull(cache.k_scale_pages, op, "cache k scale pages");
    require_contiguous_nonnull(cache.v_scale_pages, op, "cache v scale pages");
    return static_cast<std::uint32_t>(capacity);
}

void validate_envelope(GqaExecutionEnvelope envelope, const PagedKVLayerView& cache,
                       std::int32_t tokens, const char* op) {
    const std::uint32_t capacity = validate_cache(cache, cache.num_kv_heads, op);
    if (envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kGqaAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys > capacity) {
        throw std::invalid_argument(std::string(op) + ": invalid execution envelope");
    }
    if (envelope.max_visible_keys < static_cast<std::uint32_t>(tokens)) {
        throw std::invalid_argument(std::string(op) + ": execution envelope is shorter than T");
    }
}

void validate_attention_tensors(const Tensor& q, const Tensor& positions, const Tensor& out,
                                const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                                float scale, const char* op) {
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": q/out must be BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument(std::string(op) + ": positions must be I32");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(256)");
    }
    const std::int32_t q_heads  = q.ne[1];
    const std::int32_t kv_heads = kv_heads_for_q_heads(q_heads, op);
    const std::int32_t tokens   = q.ne[2];
    if (tokens <= 0) { throw std::invalid_argument(std::string(op) + ": T must be positive"); }
    require_shape(q, kHeadDim, q_heads, tokens, 1, op, "q");
    require_shape(positions, tokens, 1, 1, 1, op, "positions");
    require_shape(out, kHeadDim, q_heads, tokens, 1, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(positions, op, "positions");
    require_contiguous_nonnull(out, op, "out");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    validate_envelope(envelope, cache, tokens, op);
}

void validate_batched_attention_tensors(const Tensor& q, const Tensor& positions,
                                        const Tensor& valid_columns, const Tensor& kv_table_rows,
                                        const Tensor& out, const PagedKVBatchLayerView& cache,
                                        GqaExecutionEnvelope envelope, float scale,
                                        const char* op) {
    if (q.dtype != DType::BF16 || out.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": q/out must be BF16");
    }
    const bool masked = valid_columns.data != nullptr;
    if (positions.dtype != DType::I32 || kv_table_rows.dtype != DType::I32 ||
        (masked && valid_columns.dtype != DType::I32)) {
        throw std::invalid_argument(std::string(op) + ": batch metadata must be I32");
    }
    if (!std::isfinite(scale) || std::abs(scale - kExpectedScale) > 1.0e-6f) {
        throw std::invalid_argument(std::string(op) + ": scale must be 1/sqrt(256)");
    }
    const std::int32_t q_heads  = q.ne[1];
    const std::int32_t kv_heads = kv_heads_for_q_heads(q_heads, op);
    const std::int32_t width    = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    if (width <= 0 || batch <= 0 || batch > kMaximumBatchSize ||
        (batch > 1 && width > kMaximumVerifyTokens)) {
        throw std::invalid_argument(std::string(op) + ": unsupported B/W domain");
    }
    require_shape(q, kHeadDim, q_heads, width, batch, op, "q");
    require_shape(positions, width, batch, 1, 1, op, "positions");
    if (masked) { require_shape(valid_columns, batch, 1, 1, 1, op, "valid columns"); }
    require_shape(kv_table_rows, batch, 1, 1, 1, op, "KV table rows");
    require_shape(out, kHeadDim, q_heads, width, batch, op, "out");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(positions, op, "positions");
    if (masked) { require_contiguous_nonnull(valid_columns, op, "valid columns"); }
    require_contiguous_nonnull(kv_table_rows, op, "KV table rows");
    require_contiguous_nonnull(out, op, "out");
    if (cache.num_kv_heads != kv_heads) {
        throw std::invalid_argument(std::string(op) + ": invalid KV cache head geometry");
    }
    const std::uint32_t capacity = validate_batch_cache(cache, kv_heads, op);
    if (cache.block_tables.ne[1] < batch || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kGqaAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys > capacity ||
        envelope.max_visible_keys < static_cast<std::uint32_t>(width)) {
        throw std::invalid_argument(std::string(op) + ": invalid execution envelope or table");
    }
}

struct SmallTWorkspace {
    Tensor acc;
    Tensor m;
    Tensor l;
};

template <class Allocator>
SmallTWorkspace allocate_small_t_workspace(Allocator& workspace, std::int32_t q_heads,
                                           std::int32_t tokens, std::int32_t splits,
                                           std::int32_t batch_size = 1) {
    return {
        workspace.alloc(DType::BF16, {kHeadDim, q_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {q_heads, tokens, splits * batch_size}),
        workspace.alloc(DType::FP32, {q_heads, tokens, splits * batch_size}),
    };
}

std::int32_t small_t_chunk_tokens(std::int32_t q_heads, DType cache_dtype,
                                  const GqaExecutionEnvelope& envelope) {
    if (!envelope.chunk_wide_verify) { return kSmallTChunkTokens; }
    return std::max(kSmallTChunkTokens,
                    detail::gqa_attention_small_t_max_width(q_heads, cache_dtype));
}

template <typename Launch>
void for_each_small_t_chunk(const Tensor& q, const Tensor& positions, WorkspaceArena& workspace,
                            DType cache_dtype, GqaExecutionEnvelope envelope, Tensor& out,
                            Launch&& launch) {
    const std::int32_t chunk_tokens = small_t_chunk_tokens(q.ne[1], cache_dtype, envelope);
    for (std::int32_t begin = 0; begin < q.ne[2]; begin += chunk_tokens) {
        const std::int32_t count = std::min(chunk_tokens, q.ne[2] - begin);
        auto chunk_scope         = workspace.scope();
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], count, cache_dtype, envelope);
        SmallTWorkspace partial = allocate_small_t_workspace(workspace, q.ne[1], count, splits);
        Tensor q_chunk          = q.slice(2, begin, count);
        Tensor position_chunk   = positions.slice(0, begin, count);
        Tensor out_chunk        = out.slice(2, begin, count);
        launch(begin, count, q_chunk, position_chunk, partial, out_chunk);
    }
}

void launch_chunked_small_t(const Tensor& q, const Tensor& k, const Tensor& v,
                            const Tensor& positions, const Tensor& valid_columns,
                            const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                            GqaExecutionEnvelope envelope, WorkspaceArena& workspace, Tensor& out,
                            cudaStream_t stream) {
    const std::int32_t chunk_tokens = small_t_chunk_tokens(q.ne[1], cache.dtype, envelope);
    for (std::int32_t begin = 0; begin < q.ne[2]; begin += chunk_tokens) {
        const std::int32_t count = std::min(chunk_tokens, q.ne[2] - begin);
        auto chunk_scope         = workspace.scope();
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], count, cache.dtype, envelope);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], count, splits, q.ne[3]);
        detail::gqa_attention_small_t_launch(q, k, v, positions, valid_columns, table_rows, scale,
                                             cache, envelope, begin, count, partial.acc, partial.m,
                                             partial.l, out, stream);
    }
}

void launch_cached_chunked_small_t(const Tensor& q, const Tensor& positions, float scale,
                                   const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                                   WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    for_each_small_t_chunk(
        q, positions, workspace, cache.dtype, envelope, out,
        [&](std::int32_t, std::int32_t, const Tensor& q_chunk, const Tensor& position_chunk,
            SmallTWorkspace& partial, Tensor& out_chunk) {
            detail::gqa_attention_cached_small_t_launch(q_chunk, position_chunk, scale, cache,
                                                        envelope, partial.acc, partial.m, partial.l,
                                                        out_chunk, stream);
        });
}

}

namespace detail {

GqaAttentionRoute gqa_attention_resolve_route(std::int32_t q_heads, std::int32_t width,
                                              std::int32_t batch_size, DType cache_dtype,
                                              GqaExecutionEnvelope envelope) {
    if (width >= 1 && width <= kSmallTChunkTokens) { return GqaAttentionRoute::SmallT; }
    if (batch_size > 1) { return GqaAttentionRoute::ChunkedSmallT; }
    if (envelope.chunk_wide_verify && width > gqa_attention_small_t_max_width(q_heads, cache_dtype) &&
        width <= kMaximumVerifyTokens) {
        return GqaAttentionRoute::ChunkedSmallT;
    }
    if (width >= 1 && width <= gqa_attention_small_t_max_width(q_heads, cache_dtype)) {
        return GqaAttentionRoute::SmallT;
    }
    const std::uint32_t prompt_visible_keys =
        width <= 2 * kSmallTChunkTokens ? kTwoChunkPromptVisibleKeys : kThreeChunkPromptVisibleKeys;
    if ((q_heads == 16 || q_heads == 8) && width <= kMaximumVerifyTokens &&
        envelope.max_visible_keys > prompt_visible_keys) {
        return GqaAttentionRoute::ChunkedSmallT;
    }
    return GqaAttentionRoute::Prompt;
}

const char* gqa_attention_route_name(GqaAttentionRoute route) {
    switch (route) {
    case GqaAttentionRoute::SmallT:
        return "small_t";
    case GqaAttentionRoute::ChunkedSmallT:
        return "chunked_small_t";
    case GqaAttentionRoute::Prompt:
        return "prompt";
    }
    return "unknown";
}

}

std::size_t gqa_attention_workspace_capacity_bytes(std::int32_t q_heads, DType cache_dtype,
                                                   GqaExecutionEnvelope envelope,
                                                   std::int32_t batch_size, std::int32_t min_width,
                                                   std::int32_t max_width) {
    const std::int32_t kv_heads = kv_heads_for_q_heads(q_heads, "gqa_attention workspace");
    if (cache_dtype == DType::KVARN_K4V2) {
        return detail::gqa_attention_kvarn_capacity_bytes(q_heads, kv_heads, envelope, batch_size,
                                                          min_width, max_width);
    }
    if ((cache_dtype != DType::BF16 && cache_dtype != DType::I8 &&
         cache_dtype != DType::I4 && cache_dtype != DType::NVFP4_G16) ||
        batch_size <= 0 ||
        batch_size > kMaximumBatchSize || min_width <= 0 || max_width < min_width ||
        (batch_size > 1 && max_width > kMaximumVerifyTokens) || envelope.min_visible_keys == 0 ||
        envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kGqaAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys < static_cast<std::uint32_t>(max_width)) {
        throw std::invalid_argument("gqa_attention workspace: invalid profile or interval");
    }

    const auto chunk_capacity = [&](std::int32_t width) {
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q_heads, width, cache_dtype, envelope);
        WorkspaceLayoutBuilder layout;
        (void)allocate_small_t_workspace(layout, q_heads, width, splits, batch_size);
        return layout.peak_bytes(1);
    };
    const auto exact_capacity = [&](std::int32_t width) {
        const detail::GqaAttentionRoute route =
            detail::gqa_attention_resolve_route(q_heads, width, batch_size, cache_dtype, envelope);
        if (route == detail::GqaAttentionRoute::Prompt) { return std::size_t{0}; }
        if (route == detail::GqaAttentionRoute::SmallT) { return chunk_capacity(width); }
        std::size_t maximum              = 0;
        const std::int32_t chunk_tokens = small_t_chunk_tokens(q_heads, cache_dtype, envelope);
        for (std::int32_t begin = 0; begin < width; begin += chunk_tokens) {
            maximum = std::max(maximum, chunk_capacity(std::min(chunk_tokens, width - begin)));
        }
        return maximum;
    };

    std::size_t maximum = 0;
    if (min_width <= kMaximumVerifyTokens) {
        const std::int32_t last = std::min(max_width, kMaximumVerifyTokens);
        for (std::int32_t width = min_width; width <= last; ++width) {
            maximum = std::max(maximum, exact_capacity(width));
        }
    }
    return maximum;
}

void gqa_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& positions,
                   const Tensor& valid_columns, const Tensor& kv_table_rows, float scale,
                   PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
                   WorkspaceArena& workspace, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "gqa_attention";
    if (cache.dtype == DType::KVARN_K4V2) {
        throw std::invalid_argument(
            "gqa_attention: KVarN does not fused-append; use gqa_kv_append_kvarn then "
            "gqa_attention_cached");
    }
    validate_batched_attention_tensors(q, positions, valid_columns, kv_table_rows, out, cache,
                                       envelope, scale, op);
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("gqa_attention: k/v must be BF16");
    }
    const std::int32_t width    = q.ne[2];
    const std::int32_t batch    = q.ne[3];
    const std::int32_t kv_heads = kv_heads_for_q_heads(q.ne[1], op);
    require_shape(k, kHeadDim, kv_heads, width, batch, op, "k");
    require_shape(v, kHeadDim, kv_heads, width, batch, op, "v");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");

    auto scope = workspace.scope();
    const detail::GqaAttentionRoute route =
        detail::gqa_attention_resolve_route(q.ne[1], width, batch, cache.dtype, envelope);
    if (route == detail::GqaAttentionRoute::ChunkedSmallT) {
        launch_chunked_small_t(q, k, v, positions, valid_columns, kv_table_rows, scale, cache,
                               envelope, workspace, out, stream);
        return;
    }
    if (route == detail::GqaAttentionRoute::SmallT) {
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], width, cache.dtype, envelope);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], width, splits, batch);
        detail::gqa_attention_small_t_launch(q, k, v, positions, valid_columns, kv_table_rows,
                                             scale, cache, envelope, 0, width, partial.acc,
                                             partial.m, partial.l, out, stream);
        if (const char* ph_env = std::getenv("STARLIGHT_MB_PARTHASH")) {
            if (std::string(ph_env) != "0") {
                const char* hpt = std::getenv("STARLIGHT_MB_HASHPT");
                FILE* phf = std::fopen(hpt != nullptr ? hpt : ph_env, "a");
                if (phf != nullptr) {
                    const int H = q.ne[1];
                    const std::size_t SB = static_cast<std::size_t>(splits) * batch;
                    std::vector<std::uint16_t> abits(static_cast<std::size_t>(kHeadDim) * H * width * SB);
                    std::vector<float> mbits(static_cast<std::size_t>(H) * width * SB);
                    std::vector<float> lbits(mbits.size());
                    std::vector<std::uint16_t> obits(out.numel());
                    CUDA_CHECK(cudaMemcpyAsync(abits.data(), partial.acc.data, abits.size() * 2,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(mbits.data(), partial.m.data, mbits.size() * 4,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(lbits.data(), partial.l.data, lbits.size() * 4,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(obits.data(), out.data, obits.size() * 2,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    auto fnv = [](const void* data, std::size_t bytes) {
                        std::uint64_t h = 1469598103934665603ull;
                        const auto* p = static_cast<const unsigned char*>(data);
                        for (std::size_t i = 0; i < bytes; ++i) { h ^= p[i]; h *= 1099511628211ull; }
                        return h;
                    };
                    const std::size_t acc_slab = static_cast<std::size_t>(kHeadDim) * H * width;
                    const std::size_t st_slab  = static_cast<std::size_t>(H) * width;
                    for (int j = 0; j < batch; ++j) {
                        for (int t = 0; t < width; ++t) {
                            const std::size_t obase =
                                (static_cast<std::size_t>(t) + j * width) * static_cast<std::size_t>(H) * kHeadDim;
                            std::fprintf(phf, "point=PO j=%d t=%d hash=%016llx\n", j, t,
                                         (unsigned long long)fnv(obits.data() + obase,
                                                                 static_cast<std::size_t>(H) * kHeadDim * 2));
                        }
                        for (int sp = 0; sp < splits; ++sp) {
                            const std::size_t sb = static_cast<std::size_t>(sp) * batch + j;
                            std::fprintf(phf,
                                         "point=PH j=%d sp=%d acc=%016llx m=%016llx l=%016llx\n",
                                         j, sp,
                                         (unsigned long long)fnv(abits.data() + acc_slab * sb, acc_slab * 2),
                                         (unsigned long long)fnv(mbits.data() + st_slab * sb, st_slab * 4),
                                         (unsigned long long)fnv(lbits.data() + st_slab * sb, st_slab * 4));
                        }
                    }
                    std::fclose(phf);
                }
            }
        }
        return;
    }
    if (route == detail::GqaAttentionRoute::SmallT) {
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], width, cache.dtype, envelope);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], width, splits, batch);
        detail::gqa_attention_small_t_launch(q, k, v, positions, valid_columns, kv_table_rows,
                                             scale, cache, envelope, 0, width, partial.acc,
                                             partial.m, partial.l, out, stream);
        if (const char* ph_env = std::getenv("STARLIGHT_MB_PARTHASH")) {
            if (std::string(ph_env) != "0") {
                const char* hpt = std::getenv("STARLIGHT_MB_HASHPT");
                FILE* phf = std::fopen(hpt != nullptr ? hpt : ph_env, "a");
                if (phf != nullptr) {
                    const int H = q.ne[1];
                    std::vector<float> mbits(static_cast<std::size_t>(H) * width * splits * batch);
                    std::vector<float> lbits(mbits.size());
                    std::vector<std::uint16_t> obits(out.numel());
                    CUDA_CHECK(cudaMemcpyAsync(mbits.data(), partial.m.data, mbits.size() * 4,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(lbits.data(), partial.l.data, lbits.size() * 4,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(obits.data(), out.data, obits.size() * 2,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (int j = 0; j < batch; ++j) {
                        for (int t = 0; t < width; ++t) {
                            std::uint64_t ho = 1469598103934665603ull;
                            const std::size_t obase = (static_cast<std::size_t>(t) + j * width) * static_cast<std::size_t>(H) * kHeadDim;
                            for (std::size_t i = 0; i < static_cast<std::size_t>(H) * kHeadDim; ++i) {
                                ho ^= obits[obase + i]; ho *= 1099511628211ull;
                            }
                            for (int sp = 0; sp < splits; ++sp) {
                                const std::size_t stat = static_cast<std::size_t>(t) * (static_cast<std::size_t>(splits) * batch) + static_cast<std::size_t>(sp) * batch + j;
                                unsigned m_raw, l_raw;
                                std::memcpy(&m_raw, &mbits[stat], 4);
                                std::memcpy(&l_raw, &lbits[stat], 4);
                                std::fprintf(phf,
                                             "point=PH j=%d t=%d sp=%d m=%08x l=%08x ohash=%016llx\n",
                                             j, t, sp, m_raw, l_raw, (unsigned long long)ho);
                            }
                        }
                    }
                    std::fclose(phf);
                }
            }
        }
        return;
    }
    if (route == detail::GqaAttentionRoute::SmallT) {
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], width, cache.dtype, envelope);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], width, splits, batch);
        detail::gqa_attention_small_t_launch(q, k, v, positions, valid_columns, kv_table_rows,
                                             scale, cache, envelope, 0, width, partial.acc,
                                             partial.m, partial.l, out, stream);
        if (const char* ph_env = std::getenv("STARLIGHT_MB_PARTHASH")) {
            if (std::string(ph_env) != "0") {
                const char* hpt = std::getenv("STARLIGHT_MB_HASHPT");
                FILE* phf = std::fopen(hpt != nullptr ? hpt : ph_env, "a");
                if (phf != nullptr) {
                    auto fnv = [](const void* data, std::size_t bytes) {
                        std::uint64_t h = 1469598103934665603ull;
                        const auto* p = static_cast<const unsigned char*>(data);
                        for (std::size_t i = 0; i < bytes; ++i) {
                            h ^= p[i]; h *= 1099511628211ull;
                        }
                        return h;
                    };
                    std::vector<std::uint16_t> abits(partial.acc.numel());
                    std::vector<float> mbits(partial.m.numel());
                    std::vector<float> lbits(partial.l.numel());
                    std::vector<std::uint16_t> obits(out.numel());
                    CUDA_CHECK(cudaMemcpyAsync(abits.data(), partial.acc.data, abits.size() * 2,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(mbits.data(), partial.m.data, mbits.size() * 4,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(lbits.data(), partial.l.data, lbits.size() * 4,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(obits.data(), out.data, obits.size() * 2,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    std::fprintf(phf,
                                 "point=WH batch=%d width=%d splits=%d acc=%016llx m=%016llx l=%016llx out=%016llx\n",
                                 batch, width, splits, (unsigned long long)fnv(abits.data(), abits.size() * 2),
                                 (unsigned long long)fnv(mbits.data(), mbits.size() * 4),
                                 (unsigned long long)fnv(lbits.data(), lbits.size() * 4),
                                 (unsigned long long)fnv(obits.data(), obits.size() * 2));
                    std::fclose(phf);
                }
            }
        }
        return;
    }
    if (route == detail::GqaAttentionRoute::SmallT) {
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], width, cache.dtype, envelope);
        SmallTWorkspace partial =
            allocate_small_t_workspace(workspace, q.ne[1], width, splits, batch);
        detail::gqa_attention_small_t_launch(q, k, v, positions, valid_columns, kv_table_rows,
                                             scale, cache, envelope, 0, width, partial.acc,
                                             partial.m, partial.l, out, stream);
        if (const char* ph_env = std::getenv("STARLIGHT_MB_PARTHASH")) {
            if (std::string(ph_env) != "0") {
                const char* hpt = std::getenv("STARLIGHT_MB_HASHPT");
                FILE* phf = std::fopen(hpt != nullptr ? hpt : ph_env, "a");
                if (phf != nullptr) {
                    const int D = kHeadDim;
                    const int H = q.ne[1];
                    std::vector<std::uint16_t> abits(static_cast<std::size_t>(D) * H * width * splits * batch);
                    std::vector<float> mbits(static_cast<std::size_t>(H) * width * splits * batch);
                    std::vector<float> lbits(mbits.size());
                    CUDA_CHECK(cudaMemcpyAsync(abits.data(), partial.acc.data, abits.size() * 2,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(mbits.data(), partial.m.data, mbits.size() * 4,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaMemcpyAsync(lbits.data(), partial.l.data, lbits.size() * 4,
                                               cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                    for (int j = 0; j < batch; ++j) {
                        for (int t = 0; t < width; ++t) {
                            const std::size_t col = static_cast<std::size_t>(t) + j * width;
                            for (int sp = 0; sp < splits; ++sp) {
                                std::uint64_t ha = 1469598103934665603ull;
                                std::uint64_t hm = 1469598103934665603ull;
                                const std::size_t stat = static_cast<std::size_t>(t) * (static_cast<std::size_t>(splits) * batch) + static_cast<std::size_t>(sp) * batch + j;
                                std::memcpy(&hm, &mbits[stat], 4);
                                std::uint64_t hl = 1469598103934665603ull;
                                std::memcpy(&hl, &lbits[stat], 4);
                                for (int h = 0; h < H; ++h) {
                                    const std::size_t base = (static_cast<std::size_t>(h) * width + t) * (static_cast<std::size_t>(splits) * batch) + static_cast<std::size_t>(sp) * batch + j;
                                    for (int d = 0; d < D; ++d) {
                                        const std::size_t idx = static_cast<std::size_t>(d) * H * width * splits * batch + base;
                                        ha ^= abits[idx]; ha *= 1099511628211ull;
                                    }
                                }
                                std::fprintf(phf,
                                             "point=PH col=%d lane=%d split=%d acc=%016llx m=%016llx l=%016llx\n",
                                             j * width + t, j, sp, (unsigned long long)ha,
                                             (unsigned long long)hm, (unsigned long long)hl);
                            }
                        }
                    }
                    std::fclose(phf);
                }
            }
        }
        return;
    }
    detail::gqa_attention_prompt_launch(q, k, v, positions, valid_columns, kv_table_rows, scale,
                                        cache, out, stream);
}

void gqa_kv_append(const Tensor& k, const Tensor& v, const Tensor& positions,
                   PagedKVLayerView cache, cudaStream_t stream) {
    constexpr const char* op = "gqa_kv_append";
    if (k.dtype != DType::BF16 || v.dtype != DType::BF16) {
        throw std::invalid_argument("gqa_kv_append: k/v must be BF16");
    }
    if (positions.dtype != DType::I32) {
        throw std::invalid_argument("gqa_kv_append: positions must be I32");
    }
    const std::int32_t kv_heads = k.ne[1];
    require_kv_heads(kv_heads, op);
    const std::int32_t tokens = k.ne[2];
    if (tokens <= 0) { throw std::invalid_argument("gqa_kv_append: T must be positive"); }
    require_shape(k, kHeadDim, kv_heads, tokens, 1, op, "k");
    require_shape(v, kHeadDim, kv_heads, tokens, 1, op, "v");
    require_shape(positions, tokens, 1, 1, 1, op, "positions");
    require_contiguous_nonnull(k, op, "k");
    require_contiguous_nonnull(v, op, "v");
    require_contiguous_nonnull(positions, op, "positions");
    const std::uint32_t capacity = validate_cache(cache, kv_heads, op);
    if (static_cast<std::uint32_t>(tokens) > capacity) {
        throw std::invalid_argument("gqa_kv_append: T exceeds KV cache capacity");
    }
    detail::gqa_kv_append_launch(k, v, positions, cache, stream);
}

void gqa_attention_cached(const Tensor& q, const Tensor& positions, float scale,
                          const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                          WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                          GqaKvarnTail tail) {
    constexpr const char* op = "gqa_attention_cached";
    validate_attention_tensors(q, positions, out, cache, envelope, scale, op);

    if (cache.dtype == DType::KVARN_K4V2) {
        auto scope = workspace.scope();
        if (envelope.chunk_wide_verify) {
            const std::int32_t chunk_tokens = detail::gqa_attention_kvarn_small_t_max_width(
                q.ne[1], cache.num_kv_heads, cache.kvarn_k_bits, cache.kvarn_v_bits);
            if (q.ne[2] > chunk_tokens && q.ne[2] <= kMaximumVerifyTokens) {
                for (std::int32_t begin = 0; begin < q.ne[2]; begin += chunk_tokens) {
                    const std::int32_t count = std::min(chunk_tokens, q.ne[2] - begin);
                    auto chunk_scope         = workspace.scope();
                    Tensor q_chunk           = q.slice(2, begin, count);
                    Tensor position_chunk    = positions.slice(0, begin, count);
                    Tensor out_chunk         = out.slice(2, begin, count);
                    detail::gqa_attention_kvarn_cached_launch(q_chunk, position_chunk, scale, cache,
                                                              envelope, workspace, out_chunk, tail,
                                                              stream);
                }
                return;
            }
        }
        detail::gqa_attention_kvarn_cached_launch(q, positions, scale, cache, envelope, workspace,
                                                  out, tail, stream);
        return;
    }

    auto scope = workspace.scope();
    const detail::GqaAttentionRoute route =
        detail::gqa_attention_resolve_route(q.ne[1], q.ne[2], 1, cache.dtype, envelope);
    if (route == detail::GqaAttentionRoute::ChunkedSmallT) {
        launch_cached_chunked_small_t(q, positions, scale, cache, envelope, workspace, out, stream);
        return;
    }
    if (route == detail::GqaAttentionRoute::SmallT) {
        const std::int32_t splits =
            detail::gqa_attention_split_capacity(q.ne[1], q.ne[2], cache.dtype, envelope);
        SmallTWorkspace partial = allocate_small_t_workspace(workspace, q.ne[1], q.ne[2], splits);
        detail::gqa_attention_cached_small_t_launch(q, positions, scale, cache, envelope,
                                                    partial.acc, partial.m, partial.l, out, stream);
        return;
    }
    detail::gqa_attention_prompt_attention_launch(q, positions, scale, cache, out, stream);
}

void gqa_attention_cached_batched(const Tensor& q, const Tensor& positions, float scale,
                                  const Tensor& valid_columns, const Tensor& kv_table_rows,
                                  const PagedKVBatchLayerView& cache,
                                  GqaExecutionEnvelope envelope, WorkspaceArena& workspace,
                                  Tensor& out, GqaKvarnTail tail, cudaStream_t stream) {
    constexpr const char* op = "gqa_attention_cached_batched";
    if (valid_columns.data == nullptr) {
        throw std::invalid_argument(
            "gqa_attention_cached_batched: valid_columns is required (the MultiBatch kernel "
            "masks per lane); null lanes would be read as full windows");
    }
    validate_batched_attention_tensors(q, positions, valid_columns, kv_table_rows, out, cache,
                                       envelope, scale, op);
    if (cache.dtype != DType::KVARN_K4V2) {
        throw std::invalid_argument(
            "gqa_attention_cached_batched: only KVarN is supported here; bf16/int8 use "
            "gqa_attention (fused-append)");
    }
    auto scope = workspace.scope();
    if (envelope.chunk_wide_verify && q.ne[3] == 1 && q.ne[2] > kSmallTChunkTokens && q.ne[2] <= kMaximumVerifyTokens) {
        for (std::int32_t begin = 0; begin < q.ne[2]; begin += kSmallTChunkTokens) {
            const std::int32_t count = std::min(kSmallTChunkTokens, q.ne[2] - begin);
            Tensor q_chunk           = q.slice(2, begin, count);
            Tensor position_chunk    = positions.slice(0, begin, count);
            Tensor out_chunk         = out.slice(2, begin, count);
            detail::gqa_attention_kvarn_cached_batched_launch(q_chunk, position_chunk, scale, valid_columns, kv_table_rows, cache, envelope, workspace, out_chunk, tail,
                                                              stream);
        }
        return;
    }
    detail::gqa_attention_kvarn_cached_batched_launch(
        q, positions, scale, valid_columns, kv_table_rows, cache, envelope, workspace, out, tail,
        stream);
}

}
