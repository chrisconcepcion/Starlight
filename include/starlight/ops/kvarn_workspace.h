#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

namespace starlight::ops {

inline constexpr std::int32_t kKvarnScalesPerTile = 1152;
inline constexpr std::int32_t kKvarnHeadDim       = 256;
inline constexpr std::int32_t kKvarnHeadsMax      = 8;
inline constexpr std::int32_t kKvarnKCodeBytes    = 256 * 32;
inline constexpr std::int32_t kKvarnVCodeBytes    = 64 * 64;
inline constexpr std::size_t kKvarnStagedBudgetBytes = 1344ull * 1024ull * 1024ull;

struct KvarnLayerWorkspace {
    Tensor k_tile;
    Tensor v_tile;
    std::int32_t kv_heads         = 0;
    std::int32_t tail_count       = 0;
    std::int32_t tile_page        = -1;
    std::int32_t committed_pages  = 0;
    bool is_mtp                   = false;
};

struct KvarnStagedLayer {
    Tensor k_pages;
    Tensor v_pages;
};

struct KvarnSequenceWorkspace {
    std::vector<KvarnLayerWorkspace> text;
    KvarnLayerWorkspace mtp;
    Tensor q_k_scratch;
    Tensor q_v_scratch;
    Tensor scale_scratch;
    bool has_mtp = false;

    std::vector<KvarnStagedLayer> staged_text;
    KvarnStagedLayer staged_mtp;
    Tensor staged_block_table;
    std::int32_t staged_pages = 0;
    bool has_staged           = false;
    mutable std::uint64_t commit_dbg_mask_ = 0;
    std::int32_t dbg_lane_ = -1;
    std::int32_t dbg_row0_ = -1;
    KvarnLayerWorkspace stage_scratch;
};

struct KvarnPrefixSnapshot {
    bool valid                = false;
    std::int32_t token_count  = 0;
    std::vector<Tensor> text_k;
    std::vector<Tensor> text_v;
    std::vector<std::int32_t> text_tail;
    std::vector<std::int32_t> text_page;
    Tensor mtp_k;
    Tensor mtp_v;
    std::int32_t mtp_tail     = 0;
    std::int32_t mtp_page     = -1;
    Tensor ar_hidden;
    std::int32_t d0           = 0;
};

[[nodiscard]] inline std::size_t kvarn_sequence_workspace_bytes(std::int32_t n_text_layers,
                                                                std::int32_t kv_heads,
                                                                bool with_mtp) noexcept {
    if (n_text_layers < 0 || kv_heads <= 0) { return 0; }
    const std::size_t layers =
        static_cast<std::size_t>(n_text_layers) + (with_mtp ? 1ULL : 0ULL);
    const std::size_t tile = 2ULL * 256ULL * 64ULL * static_cast<std::size_t>(kv_heads) * 2ULL;
    return layers * tile + 2ULL * 2048ULL * 8ULL + 4ULL * 1152ULL * 8ULL + 4096ULL;
}

[[nodiscard]] inline std::size_t kvarn_prefix_snapshot_bytes(std::int32_t n_text_layers,
                                                             std::int32_t kv_heads, bool with_mtp,
                                                             std::int32_t hidden = 5120) noexcept {
    if (n_text_layers < 0 || kv_heads <= 0) { return 0; }
    const std::size_t tile =
        2ULL * 256ULL * 64ULL * static_cast<std::size_t>(kv_heads) * 2ULL;
    const std::size_t layers =
        static_cast<std::size_t>(n_text_layers) + (with_mtp ? 1ULL : 0ULL);
    return layers * tile + static_cast<std::size_t>(hidden) * 2ULL;
}

[[nodiscard]] inline std::size_t kvarn_staged_bytes(std::int32_t n_text_layers, std::int32_t kv_heads,
                                                    std::int32_t stage_pages, bool with_mtp) noexcept {
    if (stage_pages <= 0 || n_text_layers < 0 || kv_heads <= 0) { return 0; }
    const std::size_t layers =
        static_cast<std::size_t>(n_text_layers) + (with_mtp ? 1ULL : 0ULL);
    const std::size_t per_layer_page =
        2ULL * 256ULL * 64ULL * static_cast<std::size_t>(kv_heads) * 2ULL;
    return layers * per_layer_page * static_cast<std::size_t>(stage_pages) +
           static_cast<std::size_t>(stage_pages) * sizeof(std::int32_t) +
           2ULL * 256ULL * 64ULL * static_cast<std::size_t>(kv_heads) * 2ULL;
}

[[nodiscard]] inline std::int32_t kvarn_staged_page_capacity(std::int32_t n_text_layers,
                                                              std::int32_t kv_heads, bool with_mtp,
                                                              std::int32_t pool_pages) noexcept {
    if (pool_pages <= 0) { return 0; }
    const std::size_t layers =
        static_cast<std::size_t>(std::max(n_text_layers, 0)) + (with_mtp ? 1ULL : 0ULL);
    if (layers == 0 || kv_heads <= 0) { return 0; }
    const std::size_t per_layer_page =
        2ULL * 256ULL * 64ULL * static_cast<std::size_t>(kv_heads) * 2ULL;
    const std::size_t per_page = layers * per_layer_page;
    const auto fit = static_cast<std::int32_t>(kKvarnStagedBudgetBytes / per_page);
    return std::max(0, std::min(pool_pages, fit));
}

void kvarn_bind_sequence_workspace(KvarnSequenceWorkspace& ws, WorkspaceArena& arena,
                                   std::int32_t n_text_layers, std::int32_t kv_heads,
                                   bool with_mtp);

std::int32_t kvarn_bind_batched_workspace(KvarnSequenceWorkspace* ws, WorkspaceArena& arena,
                                          std::int32_t n_text_layers, std::int32_t kv_heads,
                                          std::int32_t batch, bool with_mtp);

void gqa_kv_append_kvarn_batched(const Tensor& k, const Tensor& v, const Tensor& positions,
                                 KvarnSequenceWorkspace* ws, std::int32_t batch,
                                 PagedKVBatchLayerView cache, std::int32_t layer_index,
                                 std::int32_t* lane_packed_pages_dev, cudaStream_t stream,
                                 const std::int32_t* host_positions = nullptr,
                                 const std::int32_t* lane_ids = nullptr,
                                 std::int32_t append_width = 0);

void kvarn_bind_staged_shadow(KvarnSequenceWorkspace& ws, WorkspaceArena& arena,
                              std::int32_t n_text_layers, std::int32_t kv_heads,
                              std::int32_t stage_pages, bool with_mtp);

void gqa_kv_append_kvarn(const Tensor& k, const Tensor& v, const Tensor& positions,
                         KvarnLayerWorkspace& workspace, cudaStream_t stream);

void gqa_kvarn_commit_completed(KvarnLayerWorkspace& workspace, KvarnSequenceWorkspace& scratch,
                                PagedKVLayerView cache, std::int32_t layer_index,
                                cudaStream_t stream);

void gqa_kvarn_discard_partial(KvarnLayerWorkspace& workspace) noexcept;

void gqa_kvarn_rewind_tail(KvarnLayerWorkspace& workspace, std::int32_t keep) noexcept;

void gqa_kvarn_rewind_to_token_count(KvarnSequenceWorkspace& ws, std::int32_t token_count,
                                     bool rewind_mtp) noexcept;

void gqa_kvarn_reset_inflight(KvarnSequenceWorkspace& ws, bool reset_mtp) noexcept;

void gqa_kvarn_zero_tiles(KvarnSequenceWorkspace& ws, bool zero_mtp, cudaStream_t stream);

void gqa_kv_append_kvarn_and_commit(const Tensor& k, const Tensor& v, const Tensor& positions,
                                    KvarnLayerWorkspace& workspace,
                                    KvarnSequenceWorkspace& scratch, PagedKVLayerView cache,
                                    std::int32_t layer_index, cudaStream_t stream,
                                    const std::int32_t* host_positions = nullptr);

void gqa_kvarn_hydrate_page(KvarnLayerWorkspace& workspace, KvarnSequenceWorkspace& scratch,
                            PagedKVLayerView cache, std::int32_t layer_index,
                            std::int32_t logical_page, std::int32_t keep_tokens,
                            cudaStream_t stream);

void gqa_kvarn_prepare_page_for_append(KvarnLayerWorkspace& workspace, KvarnSequenceWorkspace& scratch,
                                       PagedKVLayerView cache, std::int32_t layer_index,
                                       std::int32_t page, std::int32_t slot, cudaStream_t stream);

void gqa_kvarn_stage_from_tile(const KvarnLayerWorkspace& workspace, KvarnStagedLayer& staged,
                               std::int32_t logical_page, cudaStream_t stream);

void gqa_kvarn_stage_from_codes(KvarnSequenceWorkspace& scratch, PagedKVLayerView cache,
                                KvarnStagedLayer& staged, std::int32_t layer_index,
                                std::int32_t logical_page, cudaStream_t stream);

void gqa_kvarn_stage_pages(KvarnSequenceWorkspace& scratch, PagedKVLayerView cache,
                           KvarnStagedLayer& staged, std::int32_t layer_index,
                           std::int32_t page_count, cudaStream_t stream);

[[nodiscard]] PagedKVLayerView gqa_kvarn_staged_layer_view(const KvarnSequenceWorkspace& ws,
                                                           std::int32_t layer_index);

void kvarn_bind_prefix_snapshot(KvarnPrefixSnapshot& snap, WorkspaceArena& arena,
                                std::int32_t n_text_layers, std::int32_t kv_heads, bool with_mtp,
                                std::int32_t hidden = 5120);

void kvarn_capture_prefix_snapshot(KvarnPrefixSnapshot& snap, const KvarnSequenceWorkspace& ws,
                                   std::int32_t token_count, const Tensor& ar_hidden,
                                   std::int32_t d0, cudaStream_t stream);

void kvarn_restore_prefix_snapshot(KvarnSequenceWorkspace& ws, const KvarnPrefixSnapshot& snap,
                                   cudaStream_t stream);

}
