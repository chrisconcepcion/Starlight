#include "targets/qwen3_6/impl/runtime/instance.h"
#include "targets/qwen3_6/impl/runtime/schedule.h"
#include "targets/qwen3_6/impl/runtime/dflash_context.h"
#include "targets/qwen3_6/impl/runtime/layouts.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "starlight/ops/argmax.h"
#include "starlight/ops/embedding.h"
#include "starlight/ops/linear.h"
#include "starlight/ops/rmsnorm.h"
#include "starlight/ops/scalar.h"
#include "starlight/ops/speculative_round.h"
#include "runtime/tp2/dflash2_idspace.h"
#include "runtime/tp2/dflash2_round.h"
#include "runtime/tp2/dflash2_context_append.cuh"
#include "targets/qwen3_6_27b/impl/config.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <stdexcept>
#include <vector>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {

struct DFlash2BatchContext {
    ExecutionCore execution;
    const qwen3_6::PagedKVCache& text_cache;
    DFlash2PersistentState& dflash2;
    qwen3_6::DFlashDecodeState& frame;
    const qwen3_6::DFlashDecodeIngress& host_ingress;
    qwen3_6::DFlashDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    qwen3_6::PagedKVCacheView single_seq_kv;
    std::span<const TokenId> token_history{};
    std::uint32_t ext_appended_rows{0};
};

[[nodiscard]] constexpr std::uint32_t dflash2_pool_window() noexcept {
    return static_cast<std::uint32_t>(targets::qwen3_6_27b::detail::DFlash2Config::sliding_window);
}

namespace {

using D2Cfg = targets::qwen3_6_27b::detail::DFlash2Config;
namespace d2 = starlight::ops::dflash2;
using runtime::tp2::DFlash2PoolView;

constexpr int kD2Hidden    = D2Cfg::hidden;
constexpr int kD2Blocks    = D2Cfg::block_count;
constexpr int kD2BlockSize = D2Cfg::block_size;

int env_int(const char* name, int fallback) {
    const char* v = std::getenv(name);
    return v != nullptr ? std::atoi(v) : fallback;
}
float env_float(const char* name, float fallback) {
    const char* v = std::getenv(name);
    return v != nullptr ? static_cast<float>(std::atof(v)) : fallback;
}

const bool s_lookup_enabled = [] {
    const char* v = std::getenv("RADIANCE_LOOKUP_DRAFT");
    return v == nullptr || v[0] != '0';
}();
const int s_enter_match = env_int("RADIANCE_LOOKUP_ENTER", 8);
const int s_stay_match  = env_int("RADIANCE_LOOKUP_STAY", 3);
const int s_hot_min     = env_int("RADIANCE_LOOKUP_HOT", 3);
const int s_d2_window = [] {
    const int v = env_int("STARLIGHT_DFLASH2_WINDOW", 0);
    return v > 0 ? std::min(v, static_cast<int>(D2Cfg::sliding_window))
                 : static_cast<int>(D2Cfg::sliding_window);
}();
const int s_min_dist  = env_int("RADIANCE_LOOKUP_MIN_DIST", s_d2_window);
const int s_max_match = env_int("RADIANCE_LOOKUP_MAXL", 24);
const float s_walk_gamma = env_float("STARLIGHT_D2_WALK_GAMMA", 0.0f);
const float s_walk_tau   = env_float("STARLIGHT_D2_WALK_TAU", 1.0f);
const float s_stoch_scale = qwen3_6::dflash2_stochastic_scale();
const bool s_stoch_noprop = qwen3_6::dflash2_stochastic_config().noprop;
[[maybe_unused]] const bool s_block_verify_latch = qwen3_6::dflash2_block_verify();
const bool s_d2_prof     = std::getenv("STARLIGHT_D2_PROF") != nullptr;

struct PromptLookupTracker {
    bool prev_used         = false;
    std::uint32_t prev_len = 0;
};

std::uint32_t apply_prompt_lookup_draft(std::span<const TokenId> history, std::span<int> drafts,
                                        std::uint32_t k, PromptLookupTracker& tracker,
                                        std::uint32_t last_accepted, std::uint32_t min_dist,
                                        int enter_match, int stay_match, int hot_min,
                                        int max_match) {
    const std::uint32_t length = static_cast<std::uint32_t>(history.size());
    if (length <= min_dist + static_cast<std::uint32_t>(enter_match)) {
        tracker.prev_used = false;
        return 0;
    }

    const bool cont     = (tracker.prev_len + last_accepted) == length;
    const bool resolved = cont && tracker.prev_used;
    const bool hot      = resolved && (last_accepted >= static_cast<std::uint32_t>(hot_min));
    const int need      = hot ? stay_match : enter_match;

    int best_m                 = 0;
    std::uint32_t best_p       = 0;
    const std::uint32_t max_p  = length - min_dist;
    for (std::uint32_t p = 1; p <= max_p; ++p) {
        if (history[p - 1] != history[length - 1]) { continue; }
        int m = 1;
        while (m < max_match && (p - 1 >= static_cast<std::uint32_t>(m)) &&
               history[p - 1 - m] == history[length - 1 - m]) {
            ++m;
        }
        if (m >= need && (m > best_m || (m == best_m && p > best_p))) {
            best_m = m;
            best_p = p;
        }
    }

    if (best_m >= need && best_p > 0) {
        const std::uint32_t clen = std::min<std::uint32_t>(length - best_p, k);
        for (std::uint32_t i = 0; i < clen; ++i) {
            drafts[i] = static_cast<int>(history[best_p + i]);
        }
        if (s_d2_prof) {
            std::fprintf(stderr, "[D2-LOOKUP] HIT len=%u best_m=%d need=%d p=%u clen=%u\n", length,
                         best_m, need, best_p, clen);
        }
        tracker.prev_used = true;
        tracker.prev_len  = length;
        return clen;
    }

    if (s_d2_prof && best_m > 0) {
        std::fprintf(stderr, "[D2-LOOKUP] miss len=%u best_m=%d need=%d\n", length, best_m, need);
    }
    tracker.prev_used = false;
    tracker.prev_len  = length;
    return 0;
}

void require_dflash2(const DFlash2BatchContext& state) {
    if (!D2Cfg::supported || !state.execution.model.dflash2.has_value()) {
        throw std::logic_error("DFlash2 schedule requires sidecar-bound dflash2 weights");
    }
}

void fill_pool_views(const DFlash2PersistentState& dflash2,
                     std::array<DFlash2PoolView, kD2Blocks>& pools) {
    for (int l = 0; l < kD2Blocks; ++l) {
        const auto lv                                      = dflash2.local_layer(static_cast<std::uint32_t>(l));
        pools[static_cast<std::size_t>(l)].k               = lv.k;
        pools[static_cast<std::size_t>(l)].v               = lv.v;
        pools[static_cast<std::size_t>(l)].capacity        = static_cast<std::int32_t>(lv.capacity);
        pools[static_cast<std::size_t>(l)].num_kv_heads    = lv.num_kv_heads;
        pools[static_cast<std::size_t>(l)].head_dim        = lv.head_dim;
        pools[static_cast<std::size_t>(l)].lane_capacity   = lv.lane_capacity;
    }
}

void dflash2_fuse(const DFlash2BatchContext& state, std::int32_t lane, Tensor& fused,
                  std::int32_t cols) {
    const auto& d2w = *state.execution.model.dflash2;
    auto scope      = state.execution.work.scope();
    Tensor projected = state.execution.work.alloc(DType::BF16, {D2Cfg::hidden, cols});
    Tensor taps      = state.dflash2.pending_features.slice(2, lane, 1)
                           .slice(1, 0, cols)
                           .view({D2Cfg::feature_rows, cols});
    ops::linear(taps, d2w.fc, projected, state.execution.device.stream);
    ops::rmsnorm(projected, d2w.enc_output_norm, D2Cfg::rms_eps, false, fused,
                 state.execution.device.stream);
}

struct PinnedH2DBufs {
    std::int32_t* app_pos  = nullptr;
    std::int32_t* app_cnt  = nullptr;
    std::int32_t* drafts   = nullptr;
    std::int32_t* extents  = nullptr;
    std::int32_t* val_cols = nullptr;
    std::int32_t* q_ids = nullptr;
    float* q_probs      = nullptr;

    PinnedH2DBufs() {
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&app_pos), 64 * sizeof(std::int32_t),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&app_cnt), 64 * sizeof(std::int32_t),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&drafts), 64 * sizeof(std::int32_t),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&extents), 64 * sizeof(std::int32_t),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&val_cols), 64 * sizeof(std::int32_t),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&q_ids), 256 * sizeof(std::int32_t),
                                 cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&q_probs), 256 * sizeof(float),
                                 cudaHostAllocDefault));
    }
    PinnedH2DBufs(const PinnedH2DBufs&)            = delete;
    PinnedH2DBufs& operator=(const PinnedH2DBufs&) = delete;
    ~PinnedH2DBufs() {
        if (app_pos != nullptr) { (void)cudaFreeHost(app_pos); }
        if (app_cnt != nullptr) { (void)cudaFreeHost(app_cnt); }
        if (drafts != nullptr) { (void)cudaFreeHost(drafts); }
        if (extents != nullptr) { (void)cudaFreeHost(extents); }
        if (val_cols != nullptr) { (void)cudaFreeHost(val_cols); }
        if (q_ids != nullptr) { (void)cudaFreeHost(q_ids); }
        if (q_probs != nullptr) { (void)cudaFreeHost(q_probs); }
    }
};

}

int dflash2_fallback_extent() {
    static const int value = env_int("STARLIGHT_D2_FALLBACK_EXTENT", 0);
    return value;
}

void dflash2_append_prefill_context(PrefillContext& state, const Tensor& features,
                                    const Tensor& positions) {
    if (!state.dflash2 || !state.execution.model.dflash2.has_value()) { return; }
    const auto& d2w   = *state.execution.model.dflash2;
    std::int32_t cols = features.ne[1];
    if (cols <= 0) { return; }
    Tensor features_tail  = features;
    Tensor positions_tail = positions;
    if (cols > static_cast<std::int32_t>(D2Cfg::sliding_window)) {
        const std::int32_t offset = cols - static_cast<std::int32_t>(D2Cfg::sliding_window);
        cols                      = static_cast<std::int32_t>(D2Cfg::sliding_window);
        features_tail             = features.slice(1, offset, cols);
        positions_tail            = positions.slice(0, offset, cols);
    }
    if (s_d2_prof) {
        std::fprintf(stderr, "[dflash2-prefill-tap] appending cols=%d (chunk cols=%d)\n", cols,
                     features.ne[1]);
    }
    auto& work = state.execution.work;
    auto scope = work.scope();
    Tensor projected = work.alloc(DType::BF16, {D2Cfg::hidden, cols});
    ops::linear(features_tail.view({D2Cfg::feature_rows, cols}), d2w.fc, projected,
                state.execution.device.stream);
    Tensor fused = work.alloc(DType::BF16, {D2Cfg::hidden, cols});
    ops::rmsnorm(projected, d2w.enc_output_norm, D2Cfg::rms_eps, false, fused,
                 state.execution.device.stream);
    Tensor counts_dev = work.alloc(DType::I32, {1});
    ops::set_i32_scalar(counts_dev, cols, state.execution.device.stream);

    std::array<DFlash2PoolView, kD2Blocks> pools{};
    fill_pool_views(*state.dflash2, pools);
    runtime::tp2::dflash2_context_append(runtime::tp2::DFlash2ContextAppendInputs{
        .weights        = d2w,
        .fused          = fused,
        .positions      = static_cast<const std::int32_t*>(positions_tail.data),
        .counts_device  = static_cast<const std::int32_t*>(counts_dev.data),
        .pools          = pools.data(),
        .committed_cols = cols,
        .lanes          = 1,
        .rank           = 0,
        .staging        = work,
        .stream         = state.execution.device.stream});
    if (s_d2_prof) {
        std::fprintf(stderr, "[dflash2-prefill-tap] workspace peak=%zu B\n", work.peak_used());
    }
}

DFlashFeatureSink dflash2_feature_sink(PrefillContext& state) {
    if (!state.dflash2 || !state.execution.model.dflash2.has_value()) {
        throw std::logic_error("DFlash2 prefill controls are unavailable");
    }
    return dflash2_prefill_feature_sink<Variant>(
        *state.dflash2,
        [&state](const Tensor& features, const Tensor& positions, bool ) {
            dflash2_append_prefill_context(state, features, positions);
        });
}

namespace {

auto dflash2_verify_batch_body(DFlash2BatchContext& state, std::int32_t batch_size,
                               std::uint32_t k, ops::GqaExecutionEnvelope target_envelope) {
    return [&state, batch_size, k, target_envelope] {
        qwen3_6::DFlashDecodeState& frame = state.frame;
        const std::int32_t width          = static_cast<std::int32_t>(k) + 1;
        auto& device                      = state.execution.device;
        auto& work                        = state.execution.work;

        Tensor anchors          = frame.anchors.slice(0, 0, batch_size);
        Tensor frontiers        = frame.execution_frontiers.slice(0, 0, batch_size);
        Tensor extents          = frame.proposal_extents.slice(0, 0, batch_size);
        Tensor valid_columns    = frame.target_valid_columns.slice(0, 0, batch_size);
        Tensor text_rows        = frame.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor lanes            = frame.lanes.slice(0, 0, batch_size);
        Tensor drafts           = frame.draft_tokens.slice(1, 0, batch_size)
                                      .slice(0, 0, static_cast<std::int32_t>(k));
        Tensor proposal_ids{};
        Tensor proposal_probs{};
        if (frame.draft_proposal_ids.data != nullptr && frame.draft_proposal_probs.data != nullptr) {
            proposal_ids   = frame.draft_proposal_ids.slice(2, 0, batch_size)
                                 .slice(1, 0, static_cast<std::int32_t>(k));
            proposal_probs = frame.draft_proposal_probs.slice(2, 0, batch_size)
                                 .slice(1, 0, static_cast<std::int32_t>(k));
        }
        Tensor verify_ids       = frame.verify_ids.slice(1, 0, batch_size).slice(0, 0, width);
        Tensor target_positions = frame.proposal_positions.slice(1, 0, batch_size)
                                      .slice(0, 0, width);
        Tensor target_tokens    = frame.target_argmax.slice(1, 0, batch_size).slice(0, 0, width);
        Tensor target_logits    = frame.target_logits.slice(2, 0, batch_size).slice(1, 0, width);
        Tensor target_hidden    = frame.target_hidden.slice(2, 0, batch_size).slice(1, 0, width);
        Tensor selected_hidden  = frame.target_continuation_hidden.slice(1, 0, batch_size);
        Tensor licensed_tokens  = frame.licensed_tokens.slice(1, 0, batch_size).slice(0, 0, width);
        Tensor licensed_counts  = frame.licensed_counts.slice(0, 0, batch_size);
        Tensor accepted         = frame.accepted_drafts.slice(0, 0, batch_size);

        ops::speculative_prepare_verify_inputs(anchors, drafts, frontiers, extents, verify_ids,
                                               target_positions, device.stream);
        Tensor rope_positions = frame.proposal_rope_positions.slice(1, 0, batch_size)
                                    .slice(0, 0, width);
        ops::offset_i32_positions(target_positions, state.execution.io.rope_delta, rope_positions,
                                  device.stream);

        TextContext card(device, state.execution.model, work, state.single_seq_kv,
                         state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache);
        if (state.execution.kvarn_ws != nullptr) {
            card.set_kvarn_workspaces(state.execution.kvarn_ws,
                                      state.execution.kvarn_ws->has_mtp
                                          ? state.execution.kvarn_ws
                                          : nullptr);
        }
        Tensor pending_plane   = state.dflash2.pending_features.slice(1, 0, width);
        DFlashFeatureSink sink = dflash2_batch_feature_sink<Variant>(
            state.dflash2, lanes, valid_columns, width, batch_size);
        sink.batch_features = &pending_plane;
        target_verify_accept(state.execution, state.continuation_hidden_store, card,
                             TargetVerifyFrameView{
                                 .ids             = verify_ids,
                                 .cache_positions = target_positions,
                                 .rope_positions  = rope_positions,
                                 .valid_columns   = valid_columns,
                                 .kv_table_rows   = text_rows,
                                 .lanes           = lanes,
                                 .target_hidden   = target_hidden,
                                 .target_logits   = target_logits,
                                 .target_tokens   = target_tokens,
                                 .drafts          = drafts,
                                 .current_extents = extents,
                                 .frontiers       = frontiers,
                                 .anchors         = anchors,
                                 .licensed_tokens = licensed_tokens,
                                 .licensed_counts = licensed_counts,
                                 .accepted_drafts = accepted,
                                 .selected_hidden = selected_hidden,
                                 .replay_records  = state.execution.replay_records,
                                 .sampling        = frame.sampling,
                                 .feature_sink    = &sink,
                                 .proposal_ids    = proposal_ids,
                                 .proposal_probs  = proposal_probs,
                             },
                             target_envelope);
        logit_witness("dflash2-verify", target_logits,
                      static_cast<std::int32_t>(state.execution.model.vocab_domain.valid), 8,
                      device.stream);
        CUDA_CHECK(cudaMemcpyAsync(&state.host_egress, frame.egress.data,
                                   sizeof(qwen3_6::DFlashDecodeEgress), cudaMemcpyDeviceToHost,
                                   device.stream));
    };
}

}

void capture_dflash2_verify_batch(DFlash2BatchContext& state, std::int32_t batch_size,
                                  std::uint32_t k, ops::GqaExecutionEnvelope target_envelope,
                                  DecodeGraphDefinition& definition) {
    auto body = dflash2_verify_batch_body(state, batch_size, k, target_envelope);
    capture_graph(state, definition, body);
}

void dflash2_decode_batch(DFlash2BatchContext& state, std::int32_t batch_size, std::uint32_t k,
                          std::uint32_t chain_window, ops::GqaExecutionEnvelope target_envelope,
                          ops::GqaExecutionEnvelope extended_envelope,
                          std::uint32_t prompt_frontier, DecodeGraphExecutable* executable,
                          DecodeGraphExecutable* fallback_executable) {
    if (batch_size != 1) {
        throw std::logic_error("DFlash2 program route is single-lane (one sequence per round)");
    }
    const std::uint32_t kc = chain_window;
    state.ext_appended_rows = 0;
    if (kc == 0 || kc > static_cast<std::uint32_t>(kD2BlockSize - 1)) {
        throw std::logic_error("DFlash2 decode chain window outside [1,7]");
    }
    if (k < kc || k > kDFlashDecodeMaximumDrafts) {
        throw std::logic_error("DFlash2 decode verify capacity outside [chain window, 15]");
    }
    require_dflash2(state);
    qwen3_6::DFlashDecodeState& frame = state.frame;
    const std::int32_t width          = static_cast<std::int32_t>(k) + 1;
    const auto& d2w                   = *state.execution.model.dflash2;
    auto& device                      = state.execution.device;
    auto& work                        = state.execution.work;
    const std::int32_t lane           = state.host_ingress.lanes[0];

    CUDA_CHECK(cudaMemcpyAsync(frame.ingress.data, &state.host_ingress,
                               sizeof(qwen3_6::DFlashDecodeIngress), cudaMemcpyHostToDevice,
                               device.stream));

    Tensor drafts        = frame.draft_tokens.slice(1, 0, batch_size);
    Tensor extents       = frame.proposal_extents.slice(0, 0, batch_size);
    Tensor valid_columns = frame.target_valid_columns.slice(0, 0, batch_size);
    Tensor anchors       = frame.anchors.slice(0, 0, batch_size);

    const std::uint32_t frontier_now =
        static_cast<std::uint32_t>(state.host_ingress.execution_frontiers[0]);
    const std::uint32_t context_prev =
        static_cast<std::uint32_t>(state.host_ingress.context_frontiers[0]);
    const std::uint32_t append_count = frontier_now - context_prev;
    if (append_count > static_cast<std::uint32_t>(width)) {
        throw std::logic_error("DFlash2 append span exceeds the verify width");
    }
    const std::int32_t ingest_cols = drafter_append_columns(append_count, kc, width);
    const StackExtendConfig ext_cfg = dflash2_stack_extension();
    const std::uint32_t ext_cap     = dflash2_stack_extension_ctx_cap();

    work.reset();

    const auto t0 = std::chrono::steady_clock::now();
    static thread_local PinnedH2DBufs s_pinned_h2d;
    if (append_count > 0) {
        auto append_scope = work.scope();
        Tensor fused      = work.alloc(DType::BF16, {kD2Hidden, ingest_cols});
        dflash2_fuse(state, lane, fused, ingest_cols);
        Tensor app_positions = work.alloc(DType::I32, {ingest_cols});
        Tensor app_counts    = work.alloc(DType::I32, {batch_size});
        for (std::int32_t t = 0; t < ingest_cols; ++t) {
            s_pinned_h2d.app_pos[t] = static_cast<std::int32_t>(context_prev) + t;
        }
        for (std::int32_t b = 0; b < batch_size; ++b) {
            s_pinned_h2d.app_cnt[b] = static_cast<std::int32_t>(append_count);
        }
        CUDA_CHECK(cudaMemcpyAsync(app_positions.data, s_pinned_h2d.app_pos,
                                   static_cast<std::size_t>(ingest_cols) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        CUDA_CHECK(cudaMemcpyAsync(app_counts.data, s_pinned_h2d.app_cnt,
                                   static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, device.stream));
        std::array<DFlash2PoolView, kD2Blocks> pools{};
        fill_pool_views(state.dflash2, pools);
        runtime::tp2::dflash2_context_append(runtime::tp2::DFlash2ContextAppendInputs{
            .weights        = d2w,
            .fused          = fused,
            .positions      = static_cast<const std::int32_t*>(app_positions.data),
            .counts_device  = static_cast<const std::int32_t*>(app_counts.data),
            .pools          = pools.data(),
            .committed_cols = ingest_cols,
            .lanes          = batch_size,
            .rank           = 0,
            .staging        = work,
            .stream         = device.stream});
    }

    const auto t1 = std::chrono::steady_clock::now();
    const std::int32_t effective_mask_id = runtime::tp2::dflash2_effective_mask_id(
        state.execution.model.vocab_domain.rows, D2Cfg::mask_token_id);

    std::vector<int> chain_drafts(static_cast<std::size_t>(k), effective_mask_id);
    std::uint32_t produced = 0;
    double ms_bs = 0, ms_lin = 0, ms_sel = 0;

    const ops::SamplingConfig& req_sampling = state.host_ingress.sampling[0];
    const bool stochastic_round =
        s_stoch_scale > 0.0f && frame.draft_proposal_ids.data != nullptr &&
        frame.draft_proposal_probs.data != nullptr && req_sampling.temperature > 0.0f &&
        req_sampling.top_k != 1;
    constexpr int kProposalWidth = ops::kSpeculativeProposalWidth;
    constexpr std::size_t kProposalSlots = 16;
    std::array<std::int32_t, kProposalWidth * kProposalSlots> q_ids_host{};
    std::array<float, kProposalWidth * kProposalSlots> q_probs_host{};
    q_ids_host.fill(-1);
    bool have_proposal_rows = false;

    {
        auto chain_scope = work.scope();
        std::array<DFlash2PoolView, kD2Blocks> pools{};
        fill_pool_views(state.dflash2, pools);

        auto* ring = runtime::tp2::dflash2_lookup_ring_acquire();
        if (append_count == 0) { runtime::tp2::dflash2_lookup_ring_reset(ring, device.stream); }
        runtime::tp2::DFlash2ChainStaging chain_staging{};
        chain_staging.mask_id = effective_mask_id;
        for (int j = 0; j < kD2BlockSize; ++j) {
            chain_staging.positions[j] = static_cast<std::int32_t>(frontier_now) + j;
        }
        const std::int32_t hi = static_cast<std::int32_t>(frontier_now);
        const std::int32_t lo =
            std::max(static_cast<std::int32_t>(prompt_frontier), hi - s_d2_window);
        if (s_d2_prof && append_count == 0) {
            std::fprintf(stderr,
                         "[dflash2-decode] first round frontier=%u pool_floor=%u lo=%d hi=%d "
                         "(window=%d configured=%d)\n",
                         frontier_now, prompt_frontier, lo, hi, hi - lo, s_d2_window);
        }
        chain_staging.hist_lo     = lo;
        chain_staging.hist_hi     = hi;
        chain_staging.chain_front = 0;

        runtime::tp2::dflash2_lookup_ring_write_chain_staging(ring, chain_staging);
        runtime::tp2::dflash2_lookup_ring_upload_chain_staging(ring, device.stream);
        const auto* chain_dev = runtime::tp2::dflash2_lookup_ring_chain_device(ring);

        const int vocab_rows = state.execution.model.vocab_domain.rows > 0
                                   ? state.execution.model.vocab_domain.rows
                                   : static_cast<int>(state.execution.model.output_head.n);

        Tensor out_final;
        Tensor chain_logits;

        Tensor mask_id(const_cast<std::int32_t*>(&chain_dev->mask_id), DType::I32, {1});
        Tensor mask_emb = work.alloc(DType::BF16, {kD2Hidden, 1});
        ops::embedding(mask_id, state.execution.model.token_embedding, mask_emb, device.stream);
        Tensor anchor_emb = work.alloc(DType::BF16, {kD2Hidden, batch_size});
        ops::embedding(anchors, state.execution.model.token_embedding, anchor_emb, device.stream);

        if (s_d2_prof) { device.synchronize(); }
        const auto t_bs0 = std::chrono::steady_clock::now();
        Tensor dummy_fused{};
        runtime::tp2::dflash2_block_stack(
            runtime::tp2::DFlash2BlockStackInputs{.pools            = pools.data(),
                                                  .weights          = d2w,
                                                  .fused            = dummy_fused,
                                                  .mask_embedding   = mask_emb,
                                                  .anchor_embedding = anchor_emb,
                                                  .staging          = work,
                                                  .frontier         = &chain_dev->chain_front,
                                                  .positions        = chain_dev->positions,
                                                  .hist_lo          = &chain_dev->hist_lo,
                                                  .hist_hi          = &chain_dev->hist_hi,
                                                  .lanes            = batch_size,
                                                  .rank             = 0,
                                                  .stream           = device.stream},
            out_final);

        if (s_d2_prof) { device.synchronize(); }
        const auto t_lin0 = std::chrono::steady_clock::now();
        ms_bs             = std::chrono::duration<double, std::milli>(t_lin0 - t_bs0).count();

        chain_logits = work.alloc(DType::BF16, {vocab_rows, kD2BlockSize});
        ops::linear(out_final, state.execution.model.output_head, chain_logits, device.stream);

        if (s_d2_prof) { device.synchronize(); }
        const auto t_sel0 = std::chrono::steady_clock::now();
        ms_lin            = std::chrono::duration<double, std::milli>(t_sel0 - t_lin0).count();

        runtime::tp2::DFlash2SelectResult sel;
        runtime::tp2::dflash2_select_candidates(
            runtime::tp2::DFlash2SelectInputs{.weights    = d2w,
                                              .logits     = chain_logits,
                                              .final_norm = out_final,
                                              .staging    = work,
                                              .anchors    = static_cast<const std::int32_t*>(anchors.data),
                                              .lanes      = batch_size,
                                              .max_drafts = static_cast<int>(kc),
                                              .stream     = device.stream,
                                              .rank       = 0,
                                              .gamma      = s_walk_gamma,
                                              .tau        = s_walk_tau,
                                              .sample_tau = stochastic_round
                                                                ? s_stoch_scale * req_sampling.temperature
                                                                : 0.0f,
                                              .sample_top_p    = req_sampling.top_p,
                                              .sample_seed     = req_sampling.seed,
                                              .sample_pos_base = static_cast<int>(frontier_now),
                                              .sample_round_key =
                                                  qwen3_6::dflash2_block_verify()
                                                      ? static_cast<unsigned int>(frontier_now) + 1u
                                                      : 0u},
            sel);
        for (int i = 0; i < static_cast<int>(kc); ++i) {
            chain_drafts[static_cast<std::size_t>(i)] =
                i < static_cast<int>(sel.drafts.size()) ? sel.drafts[static_cast<std::size_t>(i)]
                                                        : effective_mask_id;
        }
        if (stochastic_round && sel.q_ids.size() >= static_cast<std::size_t>(kc) * kProposalWidth &&
            sel.q_probs.size() >= static_cast<std::size_t>(kc) * kProposalWidth) {
            std::copy_n(sel.q_ids.begin(), static_cast<std::size_t>(kc) * kProposalWidth,
                        q_ids_host.begin());
            std::copy_n(sel.q_probs.begin(), static_cast<std::size_t>(kc) * kProposalWidth,
                        q_probs_host.begin());
            have_proposal_rows = true;
        }
        if (!sel.per_lane.empty()) {
            produced = static_cast<std::uint32_t>(
                std::min<int>(sel.per_lane[0], static_cast<int>(kc)));
        }
        ms_sel = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                           t_sel0)
                     .count();
        if (s_d2_prof) {
            std::fprintf(stderr, "[D2-WORKSPACE] chain peak=%zu B\n", work.peak_used());
        }
    }

    static thread_local PromptLookupTracker s_lookup_tracker;
    if (append_count == 0) { s_lookup_tracker = PromptLookupTracker{}; }
    const int fallback_extent = dflash2_fallback_extent();
    if (s_lookup_enabled && !state.token_history.empty()) {
        const std::uint32_t last_acc =
            append_count == 0
                ? 0U
                : static_cast<std::uint32_t>(std::max(0, state.host_egress.accepted_drafts[0]));
        const std::uint32_t override_count = apply_prompt_lookup_draft(
            state.token_history, std::span<int>(chain_drafts.data(), kc), kc, s_lookup_tracker,
            last_acc, static_cast<std::uint32_t>(s_min_dist), s_enter_match, s_stay_match,
            s_hot_min, s_max_match);
        if (override_count > 0 && have_proposal_rows) {
            const std::size_t wiped = std::min<std::size_t>(override_count, kc);
            for (std::size_t i = 0; i < wiped; ++i) {
                for (int w = 0; w < kProposalWidth; ++w) {
                    q_ids_host[i * kProposalWidth + static_cast<std::size_t>(w)]   = -1;
                    q_probs_host[i * kProposalWidth + static_cast<std::size_t>(w)] = 0.0f;
                }
            }
        }
        if (override_count > 0) {
            produced = (fallback_extent > 0 &&
                        override_count < static_cast<std::uint32_t>(fallback_extent))
                           ? static_cast<std::uint32_t>(fallback_extent)
                           : override_count;
        } else if (fallback_extent > 0) {
            produced = std::min<std::uint32_t>(produced,
                                               static_cast<std::uint32_t>(fallback_extent));
        }
    } else if (fallback_extent > 0) {
        produced = std::min<std::uint32_t>(produced, static_cast<std::uint32_t>(fallback_extent));
    }

    std::uint32_t extent = std::min<std::uint32_t>(
        static_cast<std::uint32_t>(state.host_ingress.proposal_extents[0]), produced);

    std::uint32_t ext_appended = 0;
    std::uint32_t ext_match    = 0;
    std::uint32_t ext_source   = 0;
    if (ext_cfg.min_match > 0 && stack_extension_round_allowed(frontier_now, ext_cap) && k > kc &&
        extent == kc && produced >= kc) {
        const std::uint32_t budget_cap =
            std::min<std::uint32_t>(static_cast<std::uint32_t>(state.host_ingress.proposal_extents[0]), k);
        if (budget_cap > kc) {
            StackExtendConfig cfg = ext_cfg;
            cfg.max_extra         = std::min<std::uint32_t>({cfg.max_extra, k - kc, budget_cap - kc});
            std::array<std::int32_t, kDFlashDecodeMaximumDrafts> tail{};
            const StackExtendResult r =
                stack_extend(state.token_history, std::span<const std::int32_t>(chain_drafts.data(), kc), cfg,
                             std::span<std::int32_t>(tail.data(), cfg.max_extra));
            ext_appended = r.appended;
            ext_match    = r.match;
            ext_source   = r.source;
            if (dflash2_stack_extension_probe()) {
                const int probe_mode = dflash2_stack_extension_probe_mode();
                const std::int32_t pad =
                    probe_mode >= 2 && state.execution.model.vocab_domain.rows > 0
                        ? static_cast<std::int32_t>(state.execution.model.vocab_domain.rows - 1)
                        : chain_drafts[kc - 1];
                if (probe_mode == 3) { ext_appended = 0; }
                for (std::uint32_t i = ext_appended; i < cfg.max_extra; ++i) { tail[i] = pad; }
                ext_appended = cfg.max_extra;
            }
            for (std::uint32_t i = 0; i < ext_appended; ++i) { chain_drafts[kc + i] = tail[i]; }
            extent += ext_appended;
            produced += ext_appended;
        }
        state.ext_appended_rows = ext_appended;
        if (dflash2_stack_extension_log()) {
            std::fprintf(stderr, "[D2-EXT] n=%u match=%u src=%u extent=%u\n", ext_appended, ext_match, ext_source,
                         extent);
        }
    }
    if (s_d2_prof) {
        std::fprintf(stderr, "[D2-DRAFT] extent=%u anchor=%d drafts=[", extent,
                     state.host_ingress.anchors[0]);
        for (std::size_t i = 0; i < extent; ++i) {
            std::fprintf(stderr, "%s%d", i ? " " : "", chain_drafts[i]);
        }
        std::fprintf(stderr, "]\n");
    }

    for (std::size_t i = 0; i < chain_drafts.size(); ++i) {
        s_pinned_h2d.drafts[i] = chain_drafts[i];
    }
    CUDA_CHECK(cudaMemcpyAsync(drafts.data, s_pinned_h2d.drafts,
                               chain_drafts.size() * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                               device.stream));
    if (stochastic_round) {
        const std::size_t count = static_cast<std::size_t>(k) * kProposalWidth;
        const bool hand_rows = have_proposal_rows && !s_stoch_noprop;
        for (std::size_t i = 0; i < count; ++i) {
            s_pinned_h2d.q_ids[i]   = hand_rows ? q_ids_host[i] : -1;
            s_pinned_h2d.q_probs[i] = hand_rows ? q_probs_host[i] : 0.0f;
        }
        CUDA_CHECK(cudaMemcpyAsync(frame.draft_proposal_ids.data, s_pinned_h2d.q_ids,
                                   count * sizeof(std::int32_t), cudaMemcpyHostToDevice,
                                   device.stream));
        CUDA_CHECK(cudaMemcpyAsync(frame.draft_proposal_probs.data, s_pinned_h2d.q_probs,
                                   count * sizeof(float), cudaMemcpyHostToDevice, device.stream));
    }
    for (std::int32_t b = 0; b < batch_size; ++b) {
        s_pinned_h2d.extents[b]  = static_cast<std::int32_t>(extent);
        s_pinned_h2d.val_cols[b] = static_cast<std::int32_t>(extent) + 1;
    }
    CUDA_CHECK(cudaMemcpyAsync(extents.data, s_pinned_h2d.extents,
                               static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, device.stream));
    CUDA_CHECK(cudaMemcpyAsync(valid_columns.data, s_pinned_h2d.val_cols,
                               static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                               cudaMemcpyHostToDevice, device.stream));

    work.reset();
    const auto t_ver0 = std::chrono::steady_clock::now();
    const std::uint32_t actual_k = std::max(1U, std::min(k, extent));
    auto verify_body = dflash2_verify_batch_body(state, batch_size, actual_k,
                                                 actual_k > kc ? extended_envelope : target_envelope);
    DecodeGraphExecutable* target_exec = nullptr;
    if (actual_k == kc) {
        target_exec = executable;
    } else if (actual_k == static_cast<std::uint32_t>(fallback_extent)) {
        target_exec = fallback_executable;
    }
    run_prepared(state, target_exec, verify_body);
    const auto t_ver1 = std::chrono::steady_clock::now();
    if (s_d2_prof) {
        device.synchronize();
        const auto t_sync = std::chrono::steady_clock::now();
        std::fprintf(stderr,
                     "[D2-PROF] app=%.2fms bs=%.2fms lin=%.2fms sel=%.2fms ver_launch=%.2fms "
                     "ver_wait=%.2fms is_graph=%d actual_k=%u ext=%u verify_ws_peak=%zu\n",
                     std::chrono::duration<double, std::milli>(t1 - t0).count(), ms_bs, ms_lin,
                     ms_sel, std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count(),
                     std::chrono::duration<double, std::milli>(t_sync - t_ver1).count(),
                     target_exec != nullptr ? 1 : 0, actual_k, ext_appended, work.peak_used());
    }
}

}
