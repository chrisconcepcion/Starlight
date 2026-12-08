#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"
#include "starlight/ops/sampling.h"


#include <cstdint>

namespace starlight::ops {

[[nodiscard]] std::size_t speculative_accept_greedy_drafts_workspace_capacity_bytes(
    std::int32_t token_domain, std::int32_t min_drafts, std::int32_t max_drafts,
    std::int32_t min_batch, std::int32_t max_batch);

void speculative_prepare_verify_inputs(const Tensor& anchors, const Tensor& drafts,
                                       const Tensor& base_positions, const Tensor& current_extents,
                                       Tensor& verify_ids, Tensor& positions, GpuStream stream);

void speculative_prepare_verify_ids(const Tensor& anchors, const Tensor& drafts,
                                    const Tensor& current_extents, Tensor& verify_ids,
                                    GpuStream stream);

inline constexpr std::int32_t kSpeculativeProposalWidth = 16;
struct SpeculativeProposal {
    const Tensor* ids   = nullptr;
    const Tensor* probs = nullptr;
    bool block_verify   = false;
};

void speculative_accept_greedy_drafts(const Tensor& target_tokens, const Tensor& logits,
                                      const Tensor& drafts, const Tensor& current_extents,
                                      Tensor& lengths, Tensor& anchors, Tensor& licensed_tokens,
                                      Tensor& licensed_counts, Tensor& accepted,
                                      std::int32_t token_domain, const SamplingConfig* configs,
                                      WorkspaceArena& workspace, GpuStream stream,
                                      const SpeculativeProposal* proposal = nullptr);

void speculative_select_accepted_hidden(const Tensor& hidden, const Tensor& selectors, Tensor& out,
                                        GpuStream stream);

void proposal_remap_token_ids(Tensor& proposal_tokens, const std::int32_t* id_map,
                              std::int32_t count, GpuStream stream);

}
