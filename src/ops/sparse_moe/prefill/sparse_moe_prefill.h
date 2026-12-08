#pragma once
#include "core/gpu_runtime.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "starlight/ops/sparse_moe.h"
#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

inline constexpr std::int32_t kSparseMoePrefillWorkspaceMin = 20;
inline constexpr std::int32_t kSparseMoePrefillQ4Q5Min      = 47;
inline constexpr std::int32_t kSparseMoePrefillQ4Q6Min      = 47;
inline constexpr std::int32_t kSparseMoePrefillW8W8Min      = 20;
inline constexpr std::int32_t kSparseMoePrefillWideMin      = 768;
inline constexpr std::int32_t kSparseMoePrefillSliceMax     = 4096;
inline constexpr std::int32_t kSparseMoeRouteTileTokens     = 8;
inline constexpr std::int32_t kSparseMoeRouterScoreRows = 260;

struct SparseMoePrefillPlan {
    std::int32_t tokens         = 0;
    std::int32_t slice_tokens   = 0;
    std::size_t workspace_bytes = 0;
};

struct SparseMoePrefillWorkspace {
    Tensor token_ids;
    Tensor token_alpha;
    Tensor packed_index;
    Tensor shared_scale;
    Tensor tile_counts;
    Tensor tile_bases;
    Tensor expert_offsets;
    Tensor route_job_experts;
    Tensor route_job_columns;
    Tensor route_job_count;

    Tensor score_storage;
    Tensor shared_activation;
    Tensor grouped_io;
    Tensor routed_storage;
    Tensor routed_sum;
};

template <class Arena>
SparseMoePrefillWorkspace allocate_sparse_moe_prefill_workspace(Arena& arena,
                                                                std::int32_t capacity_tokens) {
    SparseMoePrefillWorkspace out;
    const std::int32_t assignments = 8 * capacity_tokens;
    const std::int32_t route_tiles =
        (capacity_tokens + kSparseMoeRouteTileTokens - 1) / kSparseMoeRouteTileTokens;

    out.token_ids      = arena.alloc(DType::I32, {assignments}, 256);
    out.token_alpha    = arena.alloc(DType::FP32, {assignments}, 256);
    out.packed_index   = arena.alloc(DType::I32, {assignments}, 256);
    out.shared_scale   = arena.alloc(DType::FP32, {capacity_tokens}, 256);
    out.tile_counts    = arena.alloc(DType::I32, {256, route_tiles}, 256);
    out.tile_bases     = arena.alloc(DType::I32, {256, route_tiles}, 256);
    out.expert_offsets = arena.alloc(DType::I32, {257}, 256);
    const std::int32_t max_route_jobs = assignments / 32 + 256;
    out.route_job_experts             = arena.alloc(DType::I32, {max_route_jobs}, 256);
    out.route_job_columns             = arena.alloc(DType::I32, {max_route_jobs}, 256);
    out.route_job_count               = arena.alloc(DType::I32, {1}, 256);

    out.score_storage = arena.alloc(DType::FP32, {kSparseMoeRouterScoreRows, capacity_tokens}, 256);
    out.shared_activation = Tensor(out.score_storage.data, DType::BF16, {512, capacity_tokens});

    out.grouped_io = arena.alloc(DType::BF16, {2048, assignments}, 256);

    out.routed_storage = arena.alloc(DType::BF16, {512, assignments}, 256);
    out.routed_sum     = Tensor(out.routed_storage.data, DType::FP32, {2048, capacity_tokens});
    return out;
}

[[nodiscard]] bool sparse_moe_uses_prefill(std::int32_t tokens, QType routed_gate_up,
                                           QType routed_down) noexcept;
[[nodiscard]] std::size_t sparse_moe_prefill_workspace_bytes(std::int32_t max_tokens);
[[nodiscard]] SparseMoePrefillPlan
resolve_sparse_moe_prefill_plan(std::int32_t tokens, QType routed_gate_up, QType routed_down);

void sparse_moe_prefill_launch(const Tensor& x, const SparseMoeWeights& weights,
                               Tensor& destination, const SparseMoePrefillPlan& plan,
                               const SparseMoePrefillWorkspace& workspace, GpuStream stream);

}
