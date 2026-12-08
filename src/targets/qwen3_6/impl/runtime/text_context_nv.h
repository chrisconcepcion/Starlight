#pragma once
#include "targets/qwen3_6/impl/runtime/instance.h"

#include "targets/qwen3_6/impl/runtime/linear_state_slots.h"

#include "core/arena.h"
#include "core/device.h"
#include "core/gdn_replay_records.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "starlight/ops/sampling.h"
#include "starlight/ops/gqa_attention.h"
#include "starlight/ops/kvarn_workspace.h"
#include <starlight/targets/qwen3_6/decoder_state.h>
#include <starlight/targets/qwen3_6/prepared_prompt.h>
#include <starlight/targets/qwen3_6/round_state.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::multi_gpu {
class TpGroup;
}

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {

struct ModelConfig {
    static constexpr int hidden              = TextConfig::hidden;
    static constexpr int n_layers            = TextConfig::layers;
    static constexpr int intermediate        = TextConfig::intermediate;
    static constexpr int vocab               = TextConfig::output_rows;
    static constexpr int token_domain        = TextConfig::token_domain;
    static constexpr int gdn_k_heads         = TextConfig::gdn_key_heads;
    static constexpr int gdn_k_dim           = TextConfig::gdn_key_head_dim;
    static constexpr int gdn_v_heads         = TextConfig::gdn_value_heads;
    static constexpr int gdn_v_dim           = TextConfig::gdn_value_head_dim;
    static constexpr int n_q                 = TextConfig::query_heads;
    static constexpr int n_kv                = TextConfig::kv_heads;
    static constexpr int head_dim            = TextConfig::head_dim;
    static constexpr int rotary_dim          = TextConfig::rotary_dim;
    static constexpr int key_dim             = TextConfig::key_dim;
    static constexpr int value_dim           = TextConfig::value_dim;
    static constexpr int conv_dim            = TextConfig::convolution_dim;
    static constexpr int q_size              = TextConfig::query_size;
    static constexpr int kv_size             = TextConfig::kv_size;
    static constexpr int mtp_fc_in           = TextConfig::mtp_input_rows;
    static constexpr int mtp_attn_in         = TextConfig::mtp_attention_input_rows;
    static constexpr int mtp_mlp_gateup_rows = TextConfig::mtp_mlp_gate_up_rows;
    static constexpr float rms_eps           = TextConfig::rms_epsilon;
    static constexpr float rope_theta        = TextConfig::rope_theta;
    static constexpr int mtp_layers          = TextConfig::mtp_layers;

    [[nodiscard]] static constexpr bool is_full(int layer) {
        return TextConfig::is_full_attention(layer);
    }

    [[nodiscard]] static constexpr int n_full() { return TextConfig::full_attention_layers(); }

    [[nodiscard]] static constexpr int n_gdn() { return TextConfig::gdn_layers(); }

    [[nodiscard]] static constexpr int full_idx(int layer) {
        return TextConfig::full_attention_index(layer);
    }

    [[nodiscard]] static constexpr int gdn_idx(int layer) { return TextConfig::gdn_index(layer); }
};

inline constexpr ModelConfig kCfg{};
inline constexpr float kAttnScale                     = kAttentionScale;
inline constexpr std::uint32_t kPrefillChunkAlignment = 128;

struct MlpW {
    const MlpWeights* payload = nullptr;
};

struct FullLayerW {
    const Tensor* input_norm                         = nullptr;
    const FullAttentionProjectionWeights* projection = nullptr;
    const Weight* o_proj                             = nullptr;
    const Tensor* q_norm                             = nullptr;
    const Tensor* k_norm                             = nullptr;
    const Tensor* post_attn_norm                     = nullptr;
    MlpW mlp;
};

struct GdnLayerW {
    const Tensor* input_norm               = nullptr;
    const GdnProjectionWeights* projection = nullptr;
    const Tensor* conv1d                   = nullptr;
    const Tensor* gdn_norm                 = nullptr;
    const Weight* out_proj                 = nullptr;
    const Tensor* post_attn_norm           = nullptr;
    MlpW mlp;
};

struct MtpW {
    const MtpWeights* payload           = nullptr;
    const Weight* fc                    = nullptr;
    const Tensor* pre_fc_norm_embedding = nullptr;
    const Tensor* pre_fc_norm_hidden    = nullptr;
    const Tensor* input_norm            = nullptr;
    const Tensor* q_norm                = nullptr;
    const Tensor* k_norm                = nullptr;
    const Weight* o_proj                = nullptr;
    const Tensor* post_attn_norm        = nullptr;
    const Tensor* norm                  = nullptr;
};

using Phase = qwen3_6::TextPhase;

enum class GdnStateAction : std::uint8_t {
    UpdateInPlace,
    RecordForReplay,
};

struct NullTap {
    static constexpr bool enabled = false;
};

struct HashTap {
    int rank = -1;
    static constexpr bool enabled = true;

    void begin(const Tensor& value);
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream);
    void capture_positions(const Tensor& source, cudaStream_t stream) { (void)source; (void)stream; }
};

struct PrefillChunkResult {
    std::uint32_t processed_tokens = 0;
    bool finalized                 = false;
};

struct DFlashFeatureSink {
    static constexpr bool enabled = true;
    using PrefillConsumer         = std::function<void(const Tensor&, const Tensor&, bool)>;

    Tensor* features                  = nullptr;
    Tensor* positions                 = nullptr;
    Tensor* batch_features            = nullptr;
    const Tensor* batch_lanes         = nullptr;
    const Tensor* batch_valid_columns = nullptr;
    std::int32_t batch_width          = 0;
    std::int32_t batch_size           = 0;
    std::span<const int> layers;
    PrefillConsumer consume_prefill;
    std::uint32_t captured_mask = 0;
    std::int32_t active_tokens  = 0;

    void begin(const Tensor& value);
    void capture_layer(int layer, const Tensor& value, cudaStream_t stream);
    void capture_positions(const Tensor& source, cudaStream_t stream);
    void consume_prefill_chunk(std::int32_t tokens, bool rewrite_checkpoint);
};

class VisionPrefillSession;

class TextContext {
public:
    TextContext(DeviceContext& ctx, const LoadedModelData& weights, WorkspaceArena& work,
                qwen3_6::PagedKVCacheView kv, LinearAttentionStatePool& state,
                qwen3_6::RoundState& io, Tensor& prefill_hidden, std::uint32_t prefill_chunk,
                std::uint32_t text_kv_base,
                qwen3_6::PagedKVCacheView mtp_kv           = qwen3_6::PagedKVCacheView(),
                const qwen3_6::PagedKVCache* batch_text_kv = nullptr,
                const qwen3_6::PagedKVCache* batch_mtp_kv  = nullptr,
                std::int32_t first_layer                   = 0,
                std::int32_t last_layer                    = 0);
    ~TextContext();

    TextContext(const TextContext&)            = delete;
    TextContext& operator=(const TextContext&) = delete;

    void set_proposal_head(const Weight* weight, const std::int32_t* ids, int count) noexcept {
        proposal_head_     = weight;
        proposal_head_ids_ = ids;
        proposal_head_n_   = count;
    }

    void set_sampling(const ops::SamplingConfig* config) noexcept { sampling_config_ = config; }

    void set_prefill_sampled(bool sampled) noexcept { prefill_sampled_ = sampled; }

    void set_tp(multi_gpu::TpGroup* group, int rank, int world = 1) noexcept {
        tp_group_ = group;
        tp_rank_  = rank;
        tp_world_ = world;
    }
    void set_text_kv_base(std::uint32_t base) noexcept { text_kv_base_ = base; }

    void set_text_rope_delta(std::int32_t delta) noexcept { text_rope_delta_ = delta; }

    void set_prefill_rewrite_checkpoint_frontier(std::int64_t position) noexcept {
        prefill_rewrite_checkpoint_frontier_ = position;
    }

    void set_rewrite_checkpoint_hidden_output(Tensor* output) noexcept {
        rewrite_checkpoint_hidden_output_ = output;
    }

    void set_prefill_hidden_override(Tensor* override_tensor) noexcept {
        prefill_hidden_override_ = override_tensor;
    }

    void set_mtp_proposal_extent(std::uint32_t extent) noexcept { mtp_proposal_extent_ = extent; }

    void set_kvarn_workspaces(ops::KvarnSequenceWorkspace* text_ws,
                              ops::KvarnSequenceWorkspace* mtp_ws = nullptr) noexcept {
        kvarn_text_ws_ = text_ws;
        kvarn_mtp_ws_  = mtp_ws;
    }

    void set_kvarn_batched_workspaces(ops::KvarnSequenceWorkspace* lane_ws, int batch,
                                      int tail_batch_elems) noexcept {
        kvarn_lane_ws_    = lane_ws;
        kvarn_batch_      = batch;
        kvarn_tail_elems_ = tail_batch_elems;
    }

    void set_kv_view(const qwen3_6::PagedKVCacheView& kv) noexcept { kv_ = kv; }
    void set_mtp_view(const qwen3_6::PagedKVCacheView& kv) noexcept { mtp_kv_ = kv; }

    void set_kvarn_batch_host_positions(const std::int32_t* host_positions) noexcept {
        kvarn_batch_host_pos_ = host_positions;
    }
    void set_kvarn_mtp_append_width(std::int32_t columns) noexcept { kvarn_mtp_append_width_ = columns; }
    void set_kvarn_batch_lane_ids(const std::int32_t* lane_ids) noexcept {
        kvarn_batch_lane_ids_ = lane_ids;
    }
    void set_kvarn_batched_active(bool on) noexcept { kvarn_batched_active_ = on; }
    void set_kvarn_batch_valid_columns(const Tensor* vc) noexcept {
        kvarn_batch_valid_columns_ = vc;
    }
    void clear_kvarn_batched_bindings() noexcept {
        kvarn_batched_active_      = false;
        kvarn_batch_lane_ids_      = nullptr;
        kvarn_batch_host_pos_      = nullptr;
        kvarn_batch_valid_columns_ = nullptr;
        kvarn_mtp_append_width_    = 0;
    }
    class BatchedBindingScope {
      public:
        BatchedBindingScope(TextContext& ctx, const qwen3_6::PagedKVCacheView& single_seq_kv,
                            const qwen3_6::PagedKVCacheView& single_seq_mtp_kv) noexcept
            : ctx_(ctx), kv_(single_seq_kv), mtp_kv_(single_seq_mtp_kv) {}
        ~BatchedBindingScope() noexcept {
            ctx_.clear_kvarn_batched_bindings();
            ctx_.set_kv_view(kv_);
            ctx_.set_mtp_view(mtp_kv_);
            ctx_.set_linear_state_slots(0, 1);
        }
        BatchedBindingScope(const BatchedBindingScope&)            = delete;
        BatchedBindingScope& operator=(const BatchedBindingScope&) = delete;

      private:
        TextContext& ctx_;
        const qwen3_6::PagedKVCacheView& kv_;
        const qwen3_6::PagedKVCacheView& mtp_kv_;
    };
    void set_decode_step(int step) noexcept { decode_step_ = step; }
    void set_kvarn_lane_packed_pages_dev(std::int32_t* dev) noexcept {
        kvarn_lane_packed_pages_dev_ = dev;
    }
    void set_kvarn_mtp_lane_packed_pages_dev(std::int32_t* dev) noexcept {
        kvarn_mtp_lpp_dev_ = dev;
    }
    void set_kvarn_lane_tail_counts_dev(std::int32_t* dev) noexcept {
        kvarn_lane_tail_dev_ = dev;
    }
    void set_kvarn_mtp_lane_tail_counts_dev(std::int32_t* dev) noexcept {
        kvarn_mtp_tail_dev_ = dev;
    }
    void mb_decode_hash_flush(cudaStream_t stream);
    void mb_decode_hash_capture_pre(const Tensor& q, const Tensor& k, const Tensor& v,
                                    const Tensor& positions, const Tensor& valid_columns,
                                    const Tensor& kv_table_rows, const PagedKVBatchLayerView& bcache,
                                    int fidx, int batch, cudaStream_t stream);
    void mb_decode_hash_capture_post(const Tensor& out, int fidx, int batch,
                                     cudaStream_t stream);

    void kvarn_rewind_lane(std::int32_t lane, std::int32_t keep_tokens, bool mtp) noexcept {
        if (kvarn_lane_ws_ == nullptr) { return; }
        if (lane < 0 || lane >= kvarn_batch_) {
            std::fprintf(stderr,
                         "FATAL: kvarn_rewind_lane: batch column resolved to a lane with no "
                         "workspace (lane=%d keep=%d mtp=%d bound_lanes=%d) -- lane/workspace "
                         "identity disagreement\n",
                         static_cast<int>(lane), static_cast<int>(keep_tokens), static_cast<int>(mtp),
                         kvarn_batch_);
            std::fflush(stderr);
            std::abort();
        }
        ops::gqa_kvarn_rewind_to_token_count(kvarn_lane_ws_[lane], keep_tokens, mtp);
    }

    void kvarn_rewind_text(std::int32_t keep_tokens) noexcept {
        if (kvarn_text_ws_ != nullptr) {
            ops::gqa_kvarn_rewind_to_token_count(*kvarn_text_ws_, keep_tokens, false);
        }
    }
    void kvarn_rewind_mtp(std::int32_t keep_tokens) noexcept {
        if (kvarn_mtp_ws_ != nullptr) {
            ops::gqa_kvarn_rewind_to_token_count(*kvarn_mtp_ws_, keep_tokens, true);
        }
    }
    void kvarn_reset_inflight() noexcept {
        if (kvarn_text_ws_ != nullptr) {
            ops::gqa_kvarn_reset_inflight(*kvarn_text_ws_, false);
        }
        if (kvarn_mtp_ws_ != nullptr) {
            ops::gqa_kvarn_reset_inflight(*kvarn_mtp_ws_, true);
        }
    }

    void set_linear_state_slots(std::int32_t current_slot, std::int32_t rewrite_checkpoint_slot);
    void set_gdn_state_action(GdnStateAction action, const GdnReplayRecords* replay_records);

    [[nodiscard]] const Weight* lm_head() const noexcept { return lm_head_; }
    [[nodiscard]] const Tensor* final_norm() const noexcept { return final_norm_; }
    [[nodiscard]] const Weight* proposal_head() const noexcept { return proposal_head_; }

    [[nodiscard]] const std::int32_t* proposal_head_ids() const noexcept {
        return proposal_head_ids_;
    }

    [[nodiscard]] int proposal_head_n() const noexcept { return proposal_head_n_; }

    [[nodiscard]] std::uint32_t prefill_chunk() const noexcept { return prefill_chunk_; }

    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult prefill_chunk(std::span<const int> full_ids,
                                                   std::uint32_t begin,
                                                   std::uint32_t nominal_length,
                                                   bool finalize_at_end, DFlashFeatureSink& sink);
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(const qwen3_6::PreparedPromptData& input, std::uint32_t begin,
                  std::uint32_t nominal_length, VisionPrefillSession& vision, bool finalize_at_end);
    [[nodiscard]] PrefillChunkResult
    prefill_chunk(const qwen3_6::PreparedPromptData& input, std::uint32_t begin,
                  std::uint32_t nominal_length, VisionPrefillSession& vision, bool finalize_at_end,
                  DFlashFeatureSink& sink);
    void ordinary_decode_batch(const Tensor& ids, const Tensor& cache_positions,
                               const Tensor& rope_positions, const Tensor& kv_table_rows,
                               const Tensor& linear_state_slots, ops::GqaExecutionEnvelope envelope,
                               Tensor& hidden, Tensor& logits);

    void stage_head_decode(const Tensor& ids, const Tensor& cache_positions,
                           const Tensor& rope_positions, const Tensor& kv_table_rows,
                           const Tensor& linear_state_slots, ops::GqaExecutionEnvelope envelope,
                           Tensor& hidden);
    void stage_tail_decode(const Tensor& hidden_in, const Tensor& cache_positions,
                           const Tensor& rope_positions, const Tensor& kv_table_rows,
                           const Tensor& linear_state_slots, ops::GqaExecutionEnvelope envelope,
                           Tensor& hidden, Tensor& logits);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_slots,
                             ops::GqaExecutionEnvelope envelope, Tensor& hidden, Tensor& logits,
                             Tensor& target_tokens);
    void target_verify_batch(const Tensor& ids, const Tensor& cache_positions,
                             const Tensor& rope_positions, const Tensor& valid_columns,
                             const Tensor& kv_table_rows, const Tensor& linear_state_slots,
                             ops::GqaExecutionEnvelope envelope, Tensor& hidden, Tensor& logits,
                             Tensor& target_tokens, DFlashFeatureSink& sink);
    void mtp_forward_decode_batch(const Tensor& ids, const Tensor& hidden,
                                  const Tensor& cache_positions, const Tensor& rope_positions,
                                  const Tensor& valid_columns, const Tensor& kv_table_rows,
                                  ops::GqaExecutionEnvelope envelope, Tensor& mtp_hidden);
    void mtp_propose_batch(const Tensor& hidden, Tensor& logits, Tensor& draft_tokens);
    void mtp_forward_batch(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                           ops::GqaExecutionEnvelope envelope, Tensor& mtp_hidden,
                           int logits_column, Tensor* logits, Tensor* draft_token,
                           const Tensor* explicit_rope_positions = nullptr,
                           const Tensor* input_embeddings        = nullptr);
    void mtp_forward_ar_step(const Tensor& token, const Tensor& previous_hidden,
                             const Tensor& position, ops::GqaExecutionEnvelope envelope,
                             Tensor& mtp_hidden, Tensor& logits, Tensor& draft_token);
private:
    void bind();

    [[nodiscard]] bool mtp_enabled() const noexcept {
        return mtp_kv_.valid() || batch_mtp_kv_ != nullptr;
    }

    [[nodiscard]] const MtpW& mtp_weights() const;
    void attn_mix(const FullLayerW& weights, Tensor& x, int index, Phase phase);
    void attn_mix_tp(const FullLayerW& weights, Tensor& x, int index, int T, cudaStream_t stream);
    void gdn_mix(const GdnLayerW& weights, Tensor& x, int index, Phase phase);
    void gdn_mix_tp(const GdnLayerW& weights, Tensor& x, int index, Phase phase);
    void mlp_tail(const Tensor* post_norm, const MlpW& weights, Tensor& x, Phase phase);
    static constexpr int kArHintWeights = 2;
    void ar_hint_weights(const Weight* const* weights, int count);
    void ar_hint_mlp_gate_up(const MlpW& mlp);
    [[nodiscard]] int stage_input_weights_of_layer(int layer, const Weight* (&out)[kArHintWeights]) const;
    void run_layers(Tensor& x, Phase phase);
    template <class Tap>
    void run_layers(Tensor& x, Phase phase, Tap& tap);
    [[nodiscard]] bool run_layers_grouped(Tensor& x, const Tensor& positions, const Tensor& rope_positions, std::int32_t visible_base);
    [[nodiscard]] int ar_overlap_group_len(int len) const;
    Tensor tp_partial(int T);
    void tp_allreduce_fold(Tensor& partial, Tensor& x);
    void ar_wait_group(int group);
    template <class Tap>
    void target_verify_batch_impl(const Tensor& ids, const Tensor& cache_positions,
                                  const Tensor& rope_positions, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows, const Tensor& linear_state_slots,
                                  ops::GqaExecutionEnvelope envelope, Tensor& hidden,
                                  Tensor& logits, Tensor& target_tokens, Tap& tap);

    void mtp_forward_stem(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                          Tensor& x, Tensor& ah);
    void mtp_forward_tail(Tensor& x, const Tensor& ah, const Tensor& positions,
                          const Tensor& rope_positions, ops::GqaExecutionEnvelope envelope,
                          Tensor& mtp_hidden);
    void mtp_forward_core(const Tensor& ids, const Tensor& hidden, const Tensor& positions,
                          const Tensor& rope_positions, ops::GqaExecutionEnvelope envelope,
                          Tensor& mtp_hidden, const Tensor* input_embeddings);
    void mtp_prefill_chunk(const Tensor& ids, const Tensor& hidden, const Tensor* input_embeddings,
                           const Tensor& positions, const Tensor& rope_positions,
                           ops::GqaExecutionEnvelope envelope, bool final_chunk,
                           Tensor* final_hidden, Tensor* logits, Tensor* draft_token);
    void proposal_argmax(const Tensor& hidden, Tensor& logits, Tensor& proposal_tokens);

    [[nodiscard]] bool kvarn_text_enabled() const noexcept {
        return kvarn_text_ws_ != nullptr && kv_.valid();
    }
    [[nodiscard]] bool kvarn_mtp_enabled() const noexcept {
        return kvarn_mtp_ws_ != nullptr && mtp_kv_.valid();
    }
    void validate_batch_lane_ids(std::int32_t batch) const {
        if (kvarn_batch_lane_ids_ == nullptr) { return; }
        for (std::int32_t b = 0; b < batch; ++b) {
            const std::int32_t lane = kvarn_batch_lane_ids_[static_cast<std::size_t>(b)];
            if (lane < 0 || lane >= kvarn_batch_) {
                throw std::logic_error(
                    "KVarN batched attend: batch column -> lane map is out of range"
                    " (column=" + std::to_string(b) + " lane=" + std::to_string(lane) +
                    " bound_lanes=" + std::to_string(kvarn_batch_) +
                    "); a stale batched-runner binding leaked across runs");
            }
        }
    }
    void kvarn_attend_text(const Tensor& q, const Tensor& k, const Tensor& v,
                           const Tensor& positions, int fidx, ops::GqaExecutionEnvelope envelope,
                           Tensor& out, cudaStream_t stream);
    void kvarn_attend_text_batched(const Tensor& q, const Tensor& k, const Tensor& v,
                                   const Tensor& positions, const Tensor& valid_columns,
                                   const Tensor& kv_table_rows, int fidx,
                                   ops::GqaExecutionEnvelope envelope, Tensor& out,
                                   cudaStream_t stream);
    void kvarn_attend_mtp(const Tensor& q, const Tensor& k, const Tensor& v,
                          const Tensor& positions, ops::GqaExecutionEnvelope envelope, Tensor& out,
                          cudaStream_t stream);
    void kvarn_attend_mtp_batched(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& positions, const Tensor& valid_columns,
                                  const Tensor& kv_table_rows,
                                  ops::GqaExecutionEnvelope envelope, Tensor& out,
                                  cudaStream_t stream);

    struct MultimodalPrefill {
        std::span<const int> token_ids;
        std::span<const std::int32_t> positions;
        VisionPrefillSession* vision = nullptr;
        std::uint32_t begin          = 0;
        std::int32_t rope_delta      = 0;
    };

    struct TextPrefill {
        std::span<const int> token_ids;
        std::uint32_t begin = 0;
    };

    template <class Tap>
    [[nodiscard]] PrefillChunkResult
    prefill_impl(std::span<const int> ids, const TextPrefill* text_prefill,
                 const MultimodalPrefill* multimodal, Tap& tap, bool finalize_at_end);
    DeviceContext& ctx_;
    const LoadedModelData& weights_;
    WorkspaceArena& work_;
    qwen3_6::PagedKVCacheView kv_;
    qwen3_6::PagedKVCacheView mtp_kv_;
    const qwen3_6::PagedKVCache* batch_text_kv_ = nullptr;
    ops::KvarnSequenceWorkspace* kvarn_lane_ws_ = nullptr;
    int kvarn_batch_      = 0;
    int kvarn_tail_elems_ = 0;
    const std::int32_t* kvarn_batch_host_pos_ = nullptr;
    const std::int32_t* kvarn_batch_lane_ids_ = nullptr;
    std::int32_t kvarn_mtp_append_width_ = 0;
    bool kvarn_batched_active_ = false;
    const Tensor* kvarn_batch_valid_columns_ = nullptr;
    std::int32_t* kvarn_lpp_dev_   = nullptr;
    std::int32_t* kvarn_lpp_own_   = nullptr;
    std::size_t kvarn_lpp_bytes_ = 0;
    std::int32_t* kvarn_lane_packed_pages_dev_ = nullptr;
    std::int32_t* kvarn_mtp_lpp_dev_ = nullptr;
    std::int32_t* kvarn_lane_tail_dev_ = nullptr;
    std::int32_t* kvarn_mtp_tail_dev_ = nullptr;
    std::int32_t* kvarn_publish_pin(std::size_t offset_ints);

    std::int32_t* kvarn_pub_pin_ = nullptr;
    std::int32_t* prefill_input_dev(std::size_t slot, std::size_t ints);
    std::int32_t* prefill_in_dev_ = nullptr;
    bool gdn_dbg_done_ = false;
    int tail_dbg_count_ = 0;
    int decode_step_ = 0;
    bool seq_tail_dbg_ = false;
    const qwen3_6::PagedKVCache* batch_mtp_kv_  = nullptr;
    ops::KvarnSequenceWorkspace* kvarn_text_ws_ = nullptr;
    ops::KvarnSequenceWorkspace* kvarn_mtp_ws_  = nullptr;
    LinearAttentionStatePool& state_;
    qwen3_6::RoundState& io_;
    Tensor& prefill_hidden_;
    std::uint32_t prefill_chunk_;
    std::uint32_t text_kv_base_;
    const Tensor* active_cache_positions_                 = nullptr;
    const Tensor* active_rope_positions_                  = nullptr;
    const Tensor* active_kv_table_rows_                   = nullptr;
    const Tensor* active_linear_state_slots_              = nullptr;
    const Tensor* active_valid_columns_                   = nullptr;
    const Tensor* active_backend_kv_table_rows_           = nullptr;
    const ops::GqaExecutionEnvelope* active_gqa_envelope_ = nullptr;
    std::int32_t active_sequence_batch_                   = 0;
    std::int32_t active_sequence_width_                   = 0;
    bool vlhash_batched_verify_scope_                     = false;
    std::int32_t rope_delta_                              = 0;
    std::int32_t text_rope_delta_                         = 0;
    std::int32_t linear_state_current_slot_               = 0;
    std::int32_t linear_state_rewrite_checkpoint_slot_    = 0;
    GdnStateAction gdn_state_action_                      = GdnStateAction::UpdateInPlace;
    const GdnReplayRecords* replay_records_               = nullptr;
    std::int64_t prefill_rewrite_checkpoint_frontier_     = -1;
    Tensor* rewrite_checkpoint_hidden_output_             = nullptr;
    Tensor* prefill_hidden_override_                      = nullptr;
    std::uint32_t mtp_proposal_extent_                    = 0;

    multi_gpu::TpGroup* tp_group_               = nullptr;
    int tp_rank_                                = -1;
    int tp_world_                               = 1;
    const Weight* ar_next_stage_weights_[kArHintWeights] = {};
    int ar_next_stage_count_                    = 0;
    struct ArOverlap {
        bool active                      = false;
        int group                        = 0;
        cudaEvent_t pending[2]           = {nullptr, nullptr};
        void* partial_dev                = nullptr;
        std::size_t partial_cap_tokens   = 0;
        bool failed                      = false;
    } ar_overlap_;

    std::int32_t stage_first_layer_             = 0;
    std::int32_t stage_last_layer_              = 0;
    std::size_t full_base_                      = 0;
    std::size_t gdn_base_                       = 0;

    const Weight* embed_                        = nullptr;
    const Tensor* final_norm_                   = nullptr;
    const Weight* lm_head_                      = nullptr;
    const Weight* proposal_head_                = nullptr;
    const std::int32_t* proposal_head_ids_      = nullptr;
    int proposal_head_n_                        = 0;
    const ops::SamplingConfig* sampling_config_ = nullptr;
    bool prefill_sampled_                       = false;
    int vocab_rows_                             = TextConfig::output_rows;
    int token_domain_                           = TextConfig::token_domain;
    MtpW mtp_;
    std::array<FullLayerW, TextConfig::full_attention_layers()> full_{};
    std::array<GdnLayerW, TextConfig::gdn_layers()> gdn_{};
    std::array<Weight, TextConfig::gdn_layers()> gdn_in_a_{};
    std::array<Weight, TextConfig::gdn_layers()> gdn_in_b_{};
    std::array<Tensor, TextConfig::gdn_layers()> gdn_conv1d_views_{};
};

}
