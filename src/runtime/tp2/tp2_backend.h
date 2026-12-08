#pragma once

#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/multi_gpu/rank_index.h"
#include "core/multi_gpu/tp_group.h"
#include "core/multi_gpu/weight_shard.h"
#include "core/paged_kv_cache.h"
#include "starlight/ops/kvarn_workspace.h"
#include "starlight/types.h"
#include "runtime/tp2/lane_cache_entry.h"
#include "runtime/tp2/pool_geometry.h"
#include "runtime/tp2/vocab_output_counter.h"
#include "targets/qwen3_6/impl/frontend/tokenizer.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"
#include "targets/qwen3_6_27b/impl/variant.h"

#include <starlight/targets/qwen3_6/decoder_state.h>
#include <starlight/targets/qwen3_6/round_state.h>
#include <starlight/targets/qwen3_6_27b/package.h>
#include "runtime/tp2/mtp_ngram_mod.h"

#include <cstdint>
#include <deque>
#include <limits>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::ops {
struct SamplingConfig;
}

namespace starlight::targets::qwen3_6 {
struct PreparedPromptData;
struct VisionControl;
}

namespace starlight::targets::qwen3_6::detail::qwen3_6_27b_runtime::schedule {
class TextContext;
}

namespace starlight::targets::qwen3_6::detail::qwen3_6_27b_runtime {
struct DFlash2PersistentState;
}

namespace starlight::runtime::tp2 {

using namespace starlight::targets::qwen3_6;
using namespace starlight::targets::qwen3_6_27b::detail;
using starlight::artifact::Reader;
using starlight::DeviceContext;
using starlight::DeviceSpan;

struct TpRankState {
    explicit TpRankState(DeviceContext& c, std::size_t ws, std::size_t staging_bytes = 48ULL * 1024 * 1024);
    ~TpRankState();

    DeviceContext& ctx;
    std::string tokenizer_json;
    std::string tokenizer_config_json;
    std::string chat_template_jinja;
    std::string generation_config_json;
    std::unique_ptr<LoadedModelData> model;
    WorkspaceArena work;
    WorkspaceArena persistent;
    WorkspaceArena staging;
    starlight::DeviceBuffer vision_out;
    std::unique_ptr<DecoderState> decoder;
    PagedKVAllocation kv_alloc;
    PagedKVCacheView kv_view;
    int lanes = 1;
    std::uint32_t pages_per_lane = 0;
    bool pool_shared = false;
    bool mtp_pool_shared = false;
    std::uint32_t pool_pages = 0;
    std::uint32_t pool_row_pages = 0;
    std::uint32_t pool_slack_tokens = 0;
    std::deque<PagedKVAllocation> lane_allocs;
    std::vector<PagedKVCacheView> lane_views;
    PagedKVAllocation mtp_kv_alloc;
    PagedKVCacheView mtp_view;
    std::deque<PagedKVAllocation> mtp_lane_allocs;
    std::vector<PagedKVCacheView> mtp_lane_views;
    struct MtpCkptArena {
        bool on                         = false;
        std::uint32_t pages             = 0;
        std::uint32_t stage_pages       = 0;
        void* plane[5]                  = {nullptr, nullptr, nullptr, nullptr, nullptr};
        void* stage[5]                  = {nullptr, nullptr, nullptr, nullptr, nullptr};
        std::size_t page_bytes[5]       = {0, 0, 0, 0, 0};
        int kvarn_heads                 = 0;
        std::size_t kvarn_chunk         = 0;
    } mtp_arena;
    std::unique_ptr<RoundState> round;
    Tensor prefill_dummy;
    std::unique_ptr<starlight::targets::qwen3_6::detail::qwen3_6_27b_runtime::schedule::TextContext> text;
    starlight::ops::KvarnSequenceWorkspace kvarn_ws;
    std::unique_ptr<starlight::ops::KvarnSequenceWorkspace[]> kvarn_lane_ws;
    int kvarn_tail_elems = 0;
    std::int32_t* kvarn_lpp_dev = nullptr;
    std::int32_t* kvarn_mtp_lpp_dev = nullptr;
    std::int32_t* kvarn_tailcnt_dev = nullptr;
    std::int32_t* kvarn_mtp_tailcnt_dev = nullptr;

    Tensor ids, cpos, rpos, kvr, slt;
    Tensor hidden, logits;
    Tensor full_logits;
    Tensor token;

    Tensor ar_hidden;
    std::vector<Tensor> ar_mhs;
    Tensor mtp_logits;
    Tensor drafts1;
    Tensor d0;
    std::vector<Tensor> ar_drafts;
    Tensor anchor, base_pos, ar_pos;
    Tensor extents, lengths;
    Tensor licensed_counts, accepted;
    Tensor valid_v, kv_rows_v, state_slots;
    Tensor verify_ids, verify_pos;
    Tensor verify_rope;
    Tensor verify_hidden;
    Tensor verify_logits;
    Tensor verify_logits_full;
    Tensor target_tokens;
    Tensor licensed;
    Tensor alignment_ids;
    Tensor alignment_hidden;
    Tensor next_extents;
    Tensor remaining_budgets;
    Tensor updated_frontiers;
    Tensor rope_deltas;
    Tensor ar_positions;
    Tensor ar_rope_positions;
    Tensor ar_valid_columns;
    Tensor proposal_logits;
    Tensor local_val;
    Tensor local_tok;
    starlight::ops::SamplingConfig* sample_cfg = nullptr;
    std::size_t accept_ws_bytes        = 0;
    Weight draft_head;
    bool has_draft_head = false;
    std::vector<int> draft_vocab_ids;
    Tensor dev_draft_vocab;
    const int* dev_draft_vocab_ptr = nullptr;
    DeviceSpan decoder_state_span;
    std::vector<LaneCacheEntry> lane_cache;
    Tensor rewrite_checkpoint_hidden;
    DeviceBuffer dflash2_backing;
    std::unique_ptr<starlight::targets::qwen3_6::detail::qwen3_6_27b_runtime::DFlash2PersistentState>
        dflash2;
    int dflash2_width = 0;
    starlight::DeviceBuffer batched_chain_backing;
    std::unique_ptr<starlight::DeviceArena> batched_chain_arena;
    DeviceBuffer kvarn_snap_backing;
    std::unique_ptr<DeviceArena> kvarn_snap_arena;
    int dflash2_lanes = 0;
    DeviceBuffer dflash2_weight_backing;
    std::unique_ptr<DeviceArena> dflash2_weight_arena;
};

struct TpBackendOptions {
    std::vector<int> devices{0, 1};
    std::uint64_t workspace_bytes = 1ULL * 1024 * 1024 * 1024;
    int mtp_k = 3;
    starlight::SpeculativeBackend speculative_backend = starlight::SpeculativeBackend::None;
    int max_context = 8192;
    std::uint32_t prefill_chunk = 1024;
    int kv_capacity = 0;
    int prefix_cache_capacity = std::numeric_limits<int>::max();
    bool prefix_cache = true;
    bool mb_prefix_cache = true;
    std::uint64_t host_kv_mib = 0;
    std::size_t host_state_slots = 8;
    std::uint32_t host_kv_min_pages = 1;
    int max_concurrency = 1;
    starlight::KvCacheStorage kv_cache = starlight::KvCacheStorage::BFloat16;
    std::string draft_vocab = "";
    std::string draft_head_quant = "w8";
    int kvarn_k_bits = 0;
    int kvarn_v_bits = 0;
    bool mtp_adaptive = false;
    int mtp_draft_max = 12;
    int mtp_draft_min_adaptive = 3;
    bool mtp_ngram_mod = false;
    int ngram_mod_n_min = 48;
    int ngram_mod_n_max = 64;
    std::string ngram_mod_seed;
    std::filesystem::path dflash2_sidecar;
    bool vision = false;
    std::uint32_t vision_max_tokens = 2048;
    int d2_mb_band_cols = 0;
    bool kv_pool_shared = true;
};
class TpBackend {
public:
    static std::unique_ptr<TpBackend> create(const std::string& artifact_path,
                                             TpBackendOptions options);

    [[nodiscard]] static std::size_t planned_decoder_state_bytes(const TpBackendOptions& options,
                                                                 int world, int lanes,
                                                                 int cap_tokens);

    [[nodiscard]] static std::uint64_t planned_lane_state_bytes(const TpBackendOptions& options,
                                                                int world, int lanes);

    [[nodiscard]] static std::uint64_t planned_base_state_excess_bytes(const TpBackendOptions& options,
                                                                       int world,
                                                                       std::uint64_t base_charged_bytes);

    [[nodiscard]] static constexpr bool materializes_mtp_weights(const TpBackendOptions& options) noexcept {
        return options.mtp_k > 0;
    }

    [[nodiscard]] static int dflash2_mb_band_cols(const std::string& artifact_path);

    struct PlannedBootCache {
        std::uint64_t gdn_slab_bytes       = 0;
        std::uint64_t sidecar_bytes        = 0;
        std::uint64_t park_bytes_per_token = 0;
        std::uint64_t park_tensors         = 0;
        std::uint64_t granule_bytes        = 2ULL * 1024 * 1024;
        [[nodiscard]] std::uint64_t fixed_bytes(std::uint64_t lanes) const {
            if (lanes == 0) { lanes = 1; }
            return (lanes - 1) * gdn_slab_bytes +
                   lanes * (sidecar_bytes + park_tensors * granule_bytes);
        }
    };
    [[nodiscard]] static PlannedBootCache planned_boot_cache(const TpBackendOptions& options, int world);

    ~TpBackend();

    [[nodiscard]] const TpBackendOptions& options() const noexcept { return options_; }
    [[nodiscard]] starlight::multi_gpu::TpGroup& group() noexcept { return *group_; }
    [[nodiscard]] TpRankState& rank(int r) {
        return *ranks_[starlight::multi_gpu::checked_rank_index(r, ranks_.size())];
    }
    [[nodiscard]] int world() const noexcept { return static_cast<int>(ranks_.size()); }
    [[nodiscard]] DeviceContext& ctx(int r) { return group_->ctx(r); }

    [[nodiscard]] const starlight::targets::qwen3_6::VocabDomain& vocab_domain() const noexcept {
        return plan_->vocab_domain;
    }

    [[nodiscard]] const std::string& model_id() const noexcept { return model_id_; }
    [[nodiscard]] const FrontendResources& frontend_resources() const noexcept { return frontend_resources_; }
    [[nodiscard]] const std::string& tokenizer_json() const noexcept { return frontend_resources_.tokenizer_json; }
    [[nodiscard]] const std::string& tokenizer_config_json() const noexcept { return frontend_resources_.tokenizer_config_json; }
    [[nodiscard]] const std::string& chat_template_jinja() const noexcept { return frontend_resources_.chat_template_jinja; }
    [[nodiscard]] const std::string& generation_config_json() const noexcept { return frontend_resources_.generation_config_json; }

    [[nodiscard]] std::size_t vram_per_rank_bytes() const noexcept;
    [[nodiscard]] std::uint32_t kv_capacity_tokens() const noexcept;
    [[nodiscard]] starlight::runtime::tp2::Tp2PoolGeometry pool_geometry() const noexcept;
    [[nodiscard]] std::uint32_t request_pool_pages(std::size_t prompt_tokens, int max_output_tokens, int max_context) const noexcept;
    [[nodiscard]] int prefix_context_tokens() const noexcept;

    void validate_media_request(const starlight::targets::qwen3_6::PreparedPromptData& prompt,
                                const starlight::targets::qwen3_6::VisionControl& control) const;

    [[nodiscard]] MtpNgramMod* ngram_mod_pool() const noexcept {
        return ngram_mod_pool_.get();
    }

    VocabOutputCounter vocab_counter;

    static void launch_draft_head(const TpRankState& st, const Tensor& hid, Tensor& logits, cudaStream_t s);

private:
    TpBackend(TpBackendOptions options,
              std::unique_ptr<starlight::multi_gpu::TpGroup> group,
              std::unique_ptr<Reader> reader,
              std::unique_ptr<BindingPlan> plan,
              std::vector<std::unique_ptr<TpRankState>> ranks,
              std::string model_id,
              FrontendResources frontend_resources,
              std::size_t vram_bytes,
              std::shared_ptr<MtpNgramMod> ngram_pool);

    TpBackendOptions options_;
    std::unique_ptr<starlight::multi_gpu::TpGroup> group_;
    std::unique_ptr<Reader> reader_;
    std::unique_ptr<BindingPlan> plan_;
    std::vector<std::unique_ptr<TpRankState>> ranks_;
    std::string model_id_;
    FrontendResources frontend_resources_;
    std::size_t vram_capacity_bytes_ = 0;
    std::shared_ptr<MtpNgramMod> ngram_mod_pool_;
};

}
