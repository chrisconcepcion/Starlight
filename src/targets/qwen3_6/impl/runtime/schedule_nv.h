#pragma once
#include "targets/qwen3_6/impl/runtime/instance.h"

#include "core/arena.h"
#include "core/device.h"
#include "starlight/ops/sampling.h"
#include "starlight/ops/bidirectional_gqa_attention.h"
#include "starlight/ops/kv_cache_append_prefix.h"
#include "starlight/ops/kvarn_workspace.h"
#include "starlight/ops/swa.h"
#include "core/decode_graph.h"
#include "runtime/contract/transient_region.h"
#include <starlight/targets/qwen3_6/prepared_prompt.h>
#include <starlight/targets/qwen3_6/decoder_state.h>
#include "targets/qwen3_6/impl/runtime/text_context.h"
#include "targets/qwen3_6/impl/runtime/dflash_context.h"
#include "targets/qwen3_6/impl/runtime/vision_context.h"
#include "targets/qwen3_6/impl/runtime/vision_prefill.h"
#include "targets/qwen3_6/impl/runtime/stack_extend.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <functional>
#include <optional>
#include <span>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {

using qwen3_6::PreparedPromptData;
using qwen3_6::PromptModality;

struct ExecutionCore {
    DeviceContext& device;
    const LoadedModelData& model;
    WorkspaceArena& work;
    LinearAttentionStatePool& linear_attention;
    const GdnReplayRecords* replay_records;
    qwen3_6::RoundState& io;
    Tensor& prefill_hidden;
    std::uint32_t prefill_chunk;
    ProposalHead proposal_head;
    ops::KvarnSequenceWorkspace* kvarn_ws = nullptr;
};

struct PrefillContext {
    ExecutionCore execution;
    qwen3_6::PagedKVCacheView text_kv;
    qwen3_6::PagedKVCacheView mtp_kv;
    const qwen3_6::PagedKVCache& text_cache;
    const qwen3_6::PagedKVCache* mtp_cache;
    DFlashPersistentState* dflash;
    std::uint32_t text_kv_base;
    const ops::SamplingConfig* sampling;
    Tensor* rewrite_checkpoint_hidden;
    std::int32_t current_state_slot                         = 0;
    std::int32_t rewrite_checkpoint_state_slot              = 0;
    std::uint32_t mtp_proposal_extent                       = 0;
    const qwen3_6::DFlashDecodeIngress* dflash_host_ingress = nullptr;
    DFlash2PersistentState* dflash2 = nullptr;
};

struct OrdinaryBatchContext {
    ExecutionCore execution;
    const qwen3_6::PagedKVCache& text_cache;
    qwen3_6::OrdinaryDecodeState& frame;
    const qwen3_6::OrdinaryDecodeIngress& host_ingress;
    qwen3_6::OrdinaryDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    qwen3_6::PagedKVCacheView single_seq_kv;
    qwen3_6::PagedKVCacheView single_seq_mtp_kv;
};

struct MtpBatchContext {
    ExecutionCore execution;
    const qwen3_6::PagedKVCache& text_cache;
    const qwen3_6::PagedKVCache& mtp_cache;
    qwen3_6::MtpDecodeState& frame;
    const qwen3_6::MtpDecodeIngress& host_ingress;
    qwen3_6::MtpDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    qwen3_6::PagedKVCacheView single_seq_kv;
    qwen3_6::PagedKVCacheView single_seq_mtp_kv;
};

struct DFlashBatchContext {
    ExecutionCore execution;
    const qwen3_6::PagedKVCache& text_cache;
    DFlashPersistentState& dflash;
    qwen3_6::DFlashDecodeState& frame;
    const qwen3_6::DFlashDecodeIngress& host_ingress;
    qwen3_6::DFlashDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    qwen3_6::PagedKVCacheView single_seq_kv;
    qwen3_6::PagedKVCacheView single_seq_mtp_kv;
};

struct DFlashAppendContext {
    ExecutionCore execution;
    DFlashPersistentState& dflash;
};

struct MtpGqaEnvelopes {
    ops::GqaExecutionEnvelope target_verify;
    ops::GqaExecutionEnvelope batch;
    std::array<ops::GqaExecutionEnvelope, kMaximumMtpDraftTokens - 1> ar;
};

struct DFlashEnvelopes {
    ops::SwaContextExecutionEnvelope local;
    ops::GqaContextExecutionEnvelope full;
    ops::KVCacheAppendPrefixExecutionEnvelope append;
};

struct TargetVerifyFrameView {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor lanes;
    Tensor target_hidden;
    Tensor target_logits;
    Tensor target_tokens;
    Tensor drafts;
    Tensor current_extents;
    Tensor frontiers;
    Tensor anchors;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor selected_hidden;
    const GdnReplayRecords* replay_records = nullptr;
    const ops::SamplingConfig* sampling    = nullptr;
    DFlashFeatureSink* feature_sink        = nullptr;
    Tensor proposal_ids;
    Tensor proposal_probs;
};

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling, std::int32_t current_state_slot,
                         std::int32_t rewrite_checkpoint_state_slot,
                         std::uint32_t mtp_proposal_extent);
void target_verify_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TextContext& card, TargetVerifyFrameView frame,
                          ops::GqaExecutionEnvelope envelope);

[[nodiscard]] PrefillChunkResult prefill_text_chunk(
    PrefillContext& state, std::span<const TokenId> ids, std::uint32_t nominal_length,
    std::optional<std::uint32_t> rewrite_checkpoint_capture_frontier, bool finalize_at_end,
    std::int32_t rope_delta);

[[nodiscard]] PrefillChunkResult
prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                         VisionPrefillSession& vision, std::uint32_t nominal_length,
                         std::optional<std::uint32_t> rewrite_checkpoint_capture_frontier,
                         bool finalize_at_end);

struct MtpBridgeInput {
    const Tensor* previous_hidden = nullptr;
    std::int32_t position         = 0;
    std::array<std::int32_t, 3> rope_position{};
};

void sample_from_hidden(PrefillContext& state, const Tensor& hidden, std::int32_t absolute_position,
                        std::int32_t purpose);
void mtp_bridge_and_propose(PrefillContext& state, const Tensor& next_token,
                            const Tensor& previous_hidden, std::int32_t position,
                            std::span<const std::int32_t> rope_position, bool build_proposal,
                            const Tensor* next_embedding = nullptr);
void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge);

void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::GqaExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition);
void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::GqaExecutionEnvelope envelope, DecodeGraphExecutable* executable);

void capture_mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              MtpGqaEnvelopes envelopes, DecodeGraphDefinition& definition);
void mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                      MtpGqaEnvelopes envelopes, DecodeGraphExecutable* executable);

[[nodiscard]] DFlashFeatureSink
dflash_feature_sink(PrefillContext& state, DFlashFeatureSink::PrefillConsumer consume_prefill = {});
void dflash_append_context(DFlashAppendContext& state, const Tensor& features,
                           const Tensor& positions, const Tensor& commit_counts,
                           const Tensor& lanes, const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void dflash_append_context(PrefillContext& state, const Tensor& features, const Tensor& positions,
                           const Tensor& commit_counts, const Tensor& lanes,
                           const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void capture_dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, DFlashEnvelopes envelopes,
                                 ops::GqaExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition);
void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes, ops::GqaExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable);

struct DFlash2BatchContext;
[[nodiscard]] DFlashFeatureSink dflash2_feature_sink(PrefillContext& state);
void dflash2_append_prefill_context(PrefillContext& state, const Tensor& features,
                                    const Tensor& positions);
void capture_dflash2_verify_batch(DFlash2BatchContext& state, std::int32_t batch_size,
                                  std::uint32_t k, ops::GqaExecutionEnvelope target_envelope,
                                  DecodeGraphDefinition& definition);
[[nodiscard]] int dflash2_fallback_extent();

inline StackExtendConfig resolve_and_announce_stack_extension(const char* world_default) {
    const char* v = std::getenv("STARLIGHT_D2_STACK_EXT");
    const StackExtendConfig c =
        parse_stack_extension(v == nullptr ? world_default : v, static_cast<long>(qwen3_6::kDFlashDecodeMaximumDrafts) - 7);
    const std::uint32_t cap = parse_stack_extension_ctx_cap(std::getenv("STARLIGHT_D2_STACK_EXT_CTX"));
    if (c.min_match > 0) {
        if (cap > 0) {
            std::fprintf(stderr, "[d2-ext] stack extension armed: policy=%u:%u (%s) ctx_cap=%u\n", c.min_match,
                         c.max_extra, v == nullptr ? "default" : "env", cap);
        } else {
            std::fprintf(stderr, "[d2-ext] stack extension armed: policy=%u:%u (%s) ctx_cap=none\n", c.min_match,
                         c.max_extra, v == nullptr ? "default" : "env");
        }
    } else {
        std::fprintf(stderr, "[d2-ext] stack extension disabled (STARLIGHT_D2_STACK_EXT='%s')\n", v == nullptr ? "" : v);
    }
    return c;
}
inline StackExtendConfig dflash2_stack_extension() {
    static const StackExtendConfig cfg = resolve_and_announce_stack_extension(kStackExtendDefaultPolicy);
    return cfg;
}
inline constexpr const char* kStackExtendDefaultPolicyTp2 = "6:8";
inline StackExtendConfig dflash2_stack_extension_tp2() {
    static const StackExtendConfig cfg = resolve_and_announce_stack_extension(kStackExtendDefaultPolicyTp2);
    return cfg;
}
inline std::uint32_t dflash2_stack_extension_ctx_cap() {
    static const std::uint32_t cap = parse_stack_extension_ctx_cap(std::getenv("STARLIGHT_D2_STACK_EXT_CTX"));
    return cap;
}
inline bool dflash2_stack_extension_log() {
    static const bool on = [] {
        const char* v = std::getenv("STARLIGHT_D2_EXT_LOG");
        return (v != nullptr && v[0] == '1') || std::getenv("STARLIGHT_D2_PROF") != nullptr;
    }();
    return on;
}
inline bool dflash2_wide_gqa_chunk() {
    static const bool on = [] {
        const char* v = std::getenv("STARLIGHT_D2_WIDE_GQA_CHUNK");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}
inline int dflash2_stack_extension_probe_mode() {
    static const int mode = [] {
        const char* v = std::getenv("STARLIGHT_D2_STACK_EXT_PROBE");
        if (v == nullptr) { return 0; }
        return v[0] == '1' ? 1 : (v[0] == '2' ? 2 : (v[0] == '3' ? 3 : 0));
    }();
    return mode;
}
inline bool dflash2_stack_extension_probe() { return dflash2_stack_extension_probe_mode() != 0; }

void dflash2_decode_batch(DFlash2BatchContext& state, std::int32_t batch_size, std::uint32_t k,
                          std::uint32_t chain_window, ops::GqaExecutionEnvelope target_envelope,
                          ops::GqaExecutionEnvelope extended_envelope, std::uint32_t prompt_frontier,
                          DecodeGraphExecutable* executable = nullptr,
                          DecodeGraphExecutable* fallback_executable = nullptr);

}
