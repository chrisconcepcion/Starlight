#pragma once
#include "core/gpu_runtime.h"
#include "backend/hip/ops/q4g64_gemv.h"

#include "targets/qwen3_6/impl/runtime/instance.h"
#include "targets/qwen3_6/impl/runtime/schedule.h"
#include "targets/qwen3_6/impl/runtime/dflash_context.h"
#include "targets/qwen3_6/impl/runtime/layouts.h"
#include "targets/qwen3_6/impl/runtime/dflash2_lane_view.h"

#include "core/arena.h"
#include "core/tensor.h"
#include "starlight/ops/argmax.h"
#include "starlight/ops/embedding.h"
#include "starlight/ops/gdn_gating_proj.h"
#include "starlight/ops/linear.h"
#include "starlight/ops/rmsnorm.h"
#include "starlight/ops/scalar.h"
#include "starlight/ops/speculative_round.h"
#include "runtime/tp2/dflash2_round.h"
#include "runtime/tp2/dflash2_context_append.cuh"
#include "runtime/tp2/d2_xdump.h"
#include "ops/draft_head/draft_head_int2.h"
#include "targets/qwen3_6_27b/impl/config.h"

#include <array>
#include <optional>
#include <stdexcept>
#include <vector>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {

using starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::DFlash2PersistentState;

struct DFlash2BatchContext {
    ExecutionCore execution;
    const qwen3_6::PagedKVCache& text_cache;
    DFlash2PersistentState& dflash2;
    qwen3_6::DFlashDecodeState& frame;
    const qwen3_6::DFlashDecodeIngress& host_ingress;
    qwen3_6::DFlashDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    std::span<const TokenId> token_history{};
    std::int32_t proposed_extent = -1;
};

namespace {

using targets::qwen3_6_27b::detail::DFlash2Config;
namespace d2 = starlight::ops::dflash2;
using runtime::tp2::DFlash2PoolView;

constexpr int kD2Hidden   = DFlash2Config::hidden;
constexpr int kD2Blocks   = DFlash2Config::block_count;
constexpr int kD2BlockSize = DFlash2Config::block_size;

struct PromptLookupTracker {
    bool prev_used = false;
    std::uint32_t prev_len = 0;
};

inline std::uint32_t apply_prompt_lookup_draft(
    std::span<const TokenId> history,
    std::span<int> drafts,
    std::uint32_t k,
    PromptLookupTracker& tracker,
    std::uint32_t last_accepted,
    std::uint32_t min_dist,
    int enter_match,
    int stay_match,
    int hot_min,
    int max_match) {

    const std::uint32_t length = static_cast<std::uint32_t>(history.size());
    if (length <= min_dist + static_cast<std::uint32_t>(enter_match)) {
        tracker.prev_used = false;
        return 0;
    }

    const bool cont = (tracker.prev_len + last_accepted) == length;
    const bool resolved = cont && tracker.prev_used;
    const bool hot = resolved && (last_accepted >= static_cast<std::uint32_t>(hot_min));
    const int need = hot ? stay_match : enter_match;

    int best_m = 0;
    std::uint32_t best_p = 0;
    const std::uint32_t max_p = length - min_dist;

    for (std::uint32_t p = 1; p <= max_p; ++p) {
        if (history[p - 1] != history[length - 1]) {
            continue;
        }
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
        std::fprintf(stderr, "[D2-LOOKUP] HIT! len=%u best_m=%d need=%d p=%u clen=%u\n",
                     length, best_m, need, best_p, clen);
        tracker.prev_used = true;
        tracker.prev_len = length;
        return clen;
    }

    if (best_m > 0) {
        std::fprintf(stderr, "[D2-LOOKUP] miss: len=%u best_m=%d need=%d\n", length, best_m, need);
    }
    tracker.prev_used = false;
    tracker.prev_len = length;
    return 0;
}

void require_dflash2(const DFlash2BatchContext& state) {
    if (!state.execution.model.dflash2.has_value()) {
        throw std::logic_error("DFlash2 schedule requires sidecar-bound dflash2 weights");
    }
}

void fill_pool_views(const DFlash2PersistentState& dflash2,
                     std::array<DFlash2PoolView, kD2Blocks>& pools) {
    for (int l = 0; l < kD2Blocks; ++l) {
        const auto lv = dflash2.local_layer(static_cast<std::uint32_t>(l));
        pools[static_cast<std::size_t>(l)].k             = lv.k;
        pools[static_cast<std::size_t>(l)].v             = lv.v;
        pools[static_cast<std::size_t>(l)].capacity      = static_cast<std::int32_t>(lv.capacity);
        pools[static_cast<std::size_t>(l)].num_kv_heads  = lv.num_kv_heads;
        pools[static_cast<std::size_t>(l)].head_dim      = lv.head_dim;
        pools[static_cast<std::size_t>(l)].lane_capacity = lv.lane_capacity;
    }
}

DFlashFeatureSink dflash2_batch_feature_sink(DFlash2PersistentState& dflash2,
                                             const Tensor& lanes,
                                             const Tensor& valid_columns,
                                             std::int32_t width, std::int32_t batch_size) {
    return DFlashFeatureSink{
        .batch_features      = &dflash2.pending_features,
        .batch_lanes         = &lanes,
        .batch_valid_columns = &valid_columns,
        .batch_width         = width,
        .batch_size          = batch_size,
        .layers              = std::span<const int>(starlight::d2x::tap_layers(DFlash2Config::target_feature_layers)),
    };
}

void dflash2_fuse(const DFlash2BatchContext& state, Tensor& fused, std::int32_t cols) {
    const auto& d2w = *state.execution.model.dflash2;
    auto scope      = state.execution.work.scope();
    Tensor projected =
        state.execution.work.alloc(DType::BF16, {DFlash2Config::hidden, cols});
    ops::linear(pending_feature_prefix(state.dflash2.pending_features, DFlash2Config::feature_rows, cols),
                d2w.fc, projected, state.execution.device.stream);
    ops::rmsnorm(projected, d2w.enc_output_norm, DFlash2Config::rms_eps, false, fused,
                 state.execution.device.stream);
}

}

void dflash2_append_prefill_context(PrefillContext& state, const Tensor& features,
                                    const Tensor& positions) {
    if (!state.dflash2 || !state.execution.model.dflash2.has_value()) {
        return;
    }
    const auto& d2w = *state.execution.model.dflash2;
    std::int32_t cols = features.ne[1];
    if (cols <= 0) {
        return;
    }
    std::fprintf(stderr, "[dflash2-prefill-tap] appending cols=%d (positions.ne[0]=%d)\n",
                 cols, positions.ne[0]);
    if (starlight::d2x::on()) {
        static int s_prefill_call = 0;
        const std::string c = std::to_string(s_prefill_call++);
        starlight::d2x::write_tensor("prefill_" + c + "_taps.bf16", features, state.execution.device.stream);
        starlight::d2x::write_tensor("prefill_" + c + "_pos.i32", positions, state.execution.device.stream);
        starlight::d2x::append_line("prefill.txt", "call=" + c + " cols=" + std::to_string(cols) +
                                                    " rows=" + std::to_string(features.ne[0]));
    }
    Tensor features_tail = dflash2_lane_features(features, state.current_state_slot);
    Tensor positions_tail = positions;
    if (cols > static_cast<std::int32_t>(DFlash2Config::sliding_window)) {
        const std::int32_t offset = cols - static_cast<std::int32_t>(DFlash2Config::sliding_window);
        cols = static_cast<std::int32_t>(DFlash2Config::sliding_window);
        features_tail = features.slice(1, offset, cols);
        positions_tail = positions.slice(0, offset, cols);
    }
    auto& work = state.execution.work;
    auto scope = work.scope();
    Tensor projected = work.alloc(DType::BF16, {DFlash2Config::hidden, cols});
    ops::linear(features_tail.view({DFlash2Config::feature_rows, cols}), d2w.fc, projected,
                state.execution.device.stream);
    Tensor fused = work.alloc(DType::BF16, {DFlash2Config::hidden, cols});
    ops::rmsnorm(projected, d2w.enc_output_norm, DFlash2Config::rms_eps, false, fused,
                 state.execution.device.stream);
    Tensor counts_dev = work.alloc(DType::I32, {1});
    ops::set_i32_scalar(counts_dev, cols, state.execution.device.stream);

    std::array<runtime::tp2::DFlash2PoolView, kD2Blocks> pools{};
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
}

DFlashFeatureSink dflash2_feature_sink(PrefillContext& state) {
    if (!state.dflash2 || !state.execution.model.dflash2.has_value()) {
        throw std::logic_error("DFlash2 prefill controls are unavailable");
    }
    return DFlashFeatureSink{
        .features = &state.dflash2->prefill_features,
        .positions = &state.dflash2->prefill_positions,
        .layers = std::span<const int>(starlight::d2x::tap_layers(DFlash2Config::target_feature_layers)),
        .consume_prefill = [&state](const Tensor& features, const Tensor& positions, bool ) {
            dflash2_append_prefill_context(state, features, positions);
        },
    };
}

namespace {
static const bool s_d2_device_walk = [] {
    const char* v = std::getenv("STARLIGHT_D2_DEVICE_WALK");
    return v != nullptr && v[0] == '1';
}();
static bool s_d2_device_walk_banner = false;
static bool s_d2_round_graph_banner = false;
static const bool s_lookup_enabled = [] {
    const char* v = std::getenv("RADIANCE_LOOKUP_DRAFT");
    return v == nullptr || v[0] != '0';
}();
static const int s_enter_match = [] {
    const char* v = std::getenv("RADIANCE_LOOKUP_ENTER");
    return v ? std::atoi(v) : 8;
}();
static const int s_stay_match = [] {
    const char* v = std::getenv("RADIANCE_LOOKUP_STAY");
    return v ? std::atoi(v) : 3;
}();
static const int s_hot_min = [] {
    const char* v = std::getenv("RADIANCE_LOOKUP_HOT");
    return v ? std::atoi(v) : 3;
}();
static const int s_d2_window = [] {
    const char* v = std::getenv("STARLIGHT_DFLASH2_WINDOW");
    if (v != nullptr && std::atoi(v) > 0) {
        return std::min(std::atoi(v), static_cast<int>(DFlash2Config::sliding_window));
    }
    return 768;
}();
static const int s_min_dist = [] {
    const char* v = std::getenv("RADIANCE_LOOKUP_MIN_DIST");
    return v ? std::atoi(v) : s_d2_window;
}();
static const int s_max_match = [] {
    const char* v = std::getenv("RADIANCE_LOOKUP_MAXL");
    return v ? std::atoi(v) : 24;
}();
static const bool s_draft_int2_enabled = [] {
    const char* v = std::getenv("STARLIGHT_INT2_DRAFT_HEAD");
    return v != nullptr && v[0] == '1';
}();
static const int s_rerank_candidates = [] {
    const char* v = std::getenv("RADIANCE_DRAFT_RERANK");
    return v ? std::atoi(v) : 32;
}();
static bool s_int2_head_banner = false;
static const int s_fallback_extent = dflash2_fallback_extent();
static const float s_walk_gamma = [] {
    const char* v = std::getenv("STARLIGHT_D2_WALK_GAMMA");
    return v ? static_cast<float>(std::atof(v)) : 0.28f;
}();
static const float s_walk_tau = [] {
    const char* v = std::getenv("STARLIGHT_D2_WALK_TAU");
    if (v) return static_cast<float>(std::atof(v));
#if defined(STARLIGHT_GFX1100)
    return 0.15f;
#else
    return 1.0f;
#endif
}();
static const bool s_d2_prof = (std::getenv("STARLIGHT_D2_PROF") != nullptr);
static const float s_stoch_scale = qwen3_6::dflash2_stochastic_scale();
static const bool s_stoch_noprop = qwen3_6::dflash2_stochastic_config().noprop;

struct PinnedH2DBufs {
    std::int32_t* app_pos = nullptr;
    std::int32_t* app_cnt = nullptr;
    std::int32_t* drafts  = nullptr;
    std::int32_t* extents = nullptr;
    std::int32_t* val_cols = nullptr;
    std::int32_t* q_ids = nullptr;
    float* q_probs = nullptr;

    PinnedH2DBufs() {
        (void)cudaHostAlloc(reinterpret_cast<void**>(&app_pos), 64 * sizeof(std::int32_t), cudaHostAllocDefault);
        (void)cudaHostAlloc(reinterpret_cast<void**>(&app_cnt), 64 * sizeof(std::int32_t), cudaHostAllocDefault);
        (void)cudaHostAlloc(reinterpret_cast<void**>(&drafts),  64 * sizeof(std::int32_t), cudaHostAllocDefault);
        (void)cudaHostAlloc(reinterpret_cast<void**>(&extents), 64 * sizeof(std::int32_t), cudaHostAllocDefault);
        (void)cudaHostAlloc(reinterpret_cast<void**>(&val_cols), 64 * sizeof(std::int32_t), cudaHostAllocDefault);
        if (s_stoch_scale > 0.0f) {
            STARLIGHT_GPU_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&q_ids),
                                              256 * sizeof(std::int32_t), cudaHostAllocDefault));
            STARLIGHT_GPU_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&q_probs),
                                              256 * sizeof(float), cudaHostAllocDefault));
        }
    }
    PinnedH2DBufs(const PinnedH2DBufs&) = delete;
    PinnedH2DBufs& operator=(const PinnedH2DBufs&) = delete;
    ~PinnedH2DBufs() {
        if (app_pos)  { (void)cudaFreeHost(app_pos); }
        if (app_cnt)  { (void)cudaFreeHost(app_cnt); }
        if (drafts)   { (void)cudaFreeHost(drafts); }
        if (extents)  { (void)cudaFreeHost(extents); }
        if (val_cols) { (void)cudaFreeHost(val_cols); }
        if (q_ids)   { (void)cudaFreeHost(q_ids); }
        if (q_probs) { (void)cudaFreeHost(q_probs); }
    }
};
}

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
        Tensor drafts           = frame.draft_tokens.slice(1, 0, batch_size).slice(0, 0, static_cast<std::int32_t>(k));
        Tensor proposal_ids{};
        Tensor proposal_probs{};
        const ops::SamplingConfig& scope_sampling = state.host_ingress.sampling[0];
        const bool scope_draws = s_stoch_scale > 0.0f && scope_sampling.temperature > 0.0f &&
                                 scope_sampling.top_k != 1;
        if (scope_draws && frame.draft_proposal_ids.data != nullptr &&
            frame.draft_proposal_probs.data != nullptr) {
            proposal_ids = frame.draft_proposal_ids.slice(2, 0, batch_size)
                               .slice(1, 0, static_cast<std::int32_t>(k));
            proposal_probs = frame.draft_proposal_probs.slice(2, 0, batch_size)
                                 .slice(1, 0, static_cast<std::int32_t>(k));
        }
        Tensor verify_ids       = frame.verify_ids.slice(1, 0, batch_size).slice(0, 0, width);
        Tensor target_positions = frame.proposal_positions.slice(1, 0, batch_size).slice(0, 0, width);
        Tensor target_tokens    = frame.target_argmax.slice(1, 0, batch_size).slice(0, 0, width);
        Tensor target_logits    = frame.target_logits.slice(2, 0, batch_size).slice(1, 0, width);
        Tensor target_hidden    = frame.target_hidden.slice(2, 0, batch_size).slice(1, 0, width);
        Tensor selected_hidden  = frame.target_continuation_hidden.slice(1, 0, batch_size);
        Tensor licensed_tokens  = frame.licensed_tokens.slice(1, 0, batch_size).slice(0, 0, width);
        Tensor licensed_counts  = frame.licensed_counts.slice(0, 0, batch_size);
        Tensor accepted         = frame.accepted_drafts.slice(0, 0, batch_size);

        ops::speculative_prepare_verify_inputs(anchors, drafts, frontiers, extents,
                                               verify_ids, target_positions,
                                               device.stream);
        Tensor rope_positions = frame.proposal_rope_positions.slice(1, 0, batch_size).slice(0, 0, width);
        ops::offset_i32_positions(target_positions, state.execution.io.rope_delta, rope_positions,
                                  device.stream);

        TextContext card(device, state.execution.model, work, {}, state.execution.linear_attention,
                         state.execution.io, state.execution.prefill_hidden,
                         state.execution.prefill_chunk, 0, {}, &state.text_cache);
        DFlashFeatureSink sink =
            dflash2_batch_feature_sink(state.dflash2, lanes, valid_columns, width, batch_size);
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
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(&state.host_egress, frame.egress.data,
                                   sizeof(qwen3_6::DFlashDecodeEgress), GpuMemcpyDeviceToHost,
                                   device.stream));
    };
}

void capture_dflash2_verify_batch(DFlash2BatchContext& state, std::int32_t batch_size,
                                  std::uint32_t k, ops::GqaExecutionEnvelope target_envelope,
                                  DecodeGraphDefinition& definition) {
    auto body = dflash2_verify_batch_body(state, batch_size, k, target_envelope);
    capture_graph(state, definition, body);
}

auto dflash2_round_batch_body(DFlash2BatchContext& state, std::int32_t batch_size,
                              std::uint32_t k, ops::GqaExecutionEnvelope target_envelope) {
    return [&state, batch_size, k, target_envelope] {
        qwen3_6::DFlashDecodeState& frame = state.frame;
        const std::int32_t width          = static_cast<std::int32_t>(k) + 1;
        const auto& d2w                   = *state.execution.model.dflash2;
        auto& device                      = state.execution.device;
        auto& work                        = state.execution.work;
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(frame.ingress.data, &state.host_ingress,
                                   sizeof(qwen3_6::DFlashDecodeIngress), GpuMemcpyHostToDevice,
                                   device.stream));

        Tensor drafts        = frame.draft_tokens.slice(1, 0, batch_size);
        Tensor extents       = frame.proposal_extents.slice(0, 0, batch_size);
        Tensor valid_columns = frame.target_valid_columns.slice(0, 0, batch_size);
        Tensor anchors       = frame.anchors.slice(0, 0, batch_size);

        auto* ring = runtime::tp2::dflash2_lookup_ring_acquire();
        runtime::tp2::dflash2_lookup_ring_upload_chain_staging(ring, device.stream);
        const auto* chain_dev = runtime::tp2::dflash2_lookup_ring_chain_device(ring);
        runtime::tp2::dflash2_lookup_ring_upload_params(ring, device.stream);

        std::array<DFlash2PoolView, kD2Blocks> pools{};
        fill_pool_views(state.dflash2, pools);

        Tensor mask_id(const_cast<std::int32_t*>(&chain_dev->mask_id), DType::I32, {1});
        Tensor mask_emb = work.alloc(DType::BF16, {kD2Hidden, 1});
        ops::embedding(mask_id, state.execution.model.token_embedding, mask_emb,
                       device.stream);
        Tensor anchor_emb = work.alloc(DType::BF16, {kD2Hidden, batch_size});
        ops::embedding(anchors, state.execution.model.token_embedding, anchor_emb,
                       device.stream);

        Tensor dummy_fused{};
        Tensor out_final;
        runtime::tp2::dflash2_block_stack(runtime::tp2::DFlash2BlockStackInputs{
            .pools            = pools.data(),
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
            .stream           = device.stream}, out_final);

        const int vocab_rows = state.execution.model.vocab_domain.rows > 0
                                   ? state.execution.model.vocab_domain.rows
                                   : static_cast<int>(state.execution.model.output_head.n);
        Tensor chain_logits{};
        Tensor direct_cand_ids{};
        Tensor direct_unary{};

        if (s_draft_int2_enabled) {
            if (!s_int2_head_banner) {
                s_int2_head_banner = true;
                std::fprintf(stderr,
                             "[D2-INT2-HEAD] 2-bit coarse head + top-%d rerank + direct ingress active\n",
                             s_rerank_candidates);
            }
            const auto& int2_w = ops::detail::get_or_init_draft_head_int2(
                state.execution.model.output_head, device.stream);
            const int nblk = (vocab_rows + 64 - 1) / 64;
            Tensor block_maxes = work.alloc(DType::FP32, {nblk * 8, kD2BlockSize});
            Tensor block_indices = work.alloc(DType::I32, {nblk * 8, kD2BlockSize});
            Tensor selected_indices = work.alloc(DType::I32, {s_rerank_candidates, kD2BlockSize});
            Tensor reranked_logits = work.alloc(DType::FP32, {s_rerank_candidates, kD2BlockSize});

            ops::detail::launch_draft_head_int2_coarse(
                out_final, int2_w, block_maxes, block_indices, nullptr, device.stream);

            ops::detail::launch_draft_head_select_top_r(
                block_maxes, block_indices, selected_indices, s_rerank_candidates, device.stream);

            ops::detail::launch_draft_head_rerank_exact(
                out_final, state.execution.model.output_head, selected_indices, reranked_logits,
                s_rerank_candidates, device.stream);

            direct_cand_ids = work.alloc(DType::I32, {16, kD2BlockSize});
            direct_unary    = work.alloc(DType::BF16, {16, kD2BlockSize});
            ops::detail::launch_draft_head_direct_lattice_candidates(
                selected_indices, reranked_logits, direct_cand_ids, direct_unary,
                s_rerank_candidates, 16, device.stream);
        } else {
            chain_logits = work.alloc(DType::BF16, {vocab_rows, kD2BlockSize});
            ops::detail::mxfp4_act_quant_reset();
            ops::linear(out_final, state.execution.model.output_head, chain_logits,
                        device.stream);
        }

        runtime::tp2::DFlash2DeviceSelect dsel;
        runtime::tp2::dflash2_select_device_round(runtime::tp2::DFlash2SelectInputs{
            .weights         = d2w,
            .logits          = chain_logits,
            .final_norm      = out_final,
            .staging         = work,
            .anchors         = static_cast<const std::int32_t*>(anchors.data),
            .lanes           = batch_size,
            .max_drafts      = static_cast<int>(k),
            .stream          = device.stream,
            .rank            = 0,
            .direct_cand_ids = direct_cand_ids,
            .direct_unary    = direct_unary}, dsel,
            static_cast<std::int32_t*>(drafts.data));

        runtime::tp2::launch_dflash2_lookup(
            runtime::tp2::DFlash2LookupLaunch{
                .history = runtime::tp2::dflash2_lookup_ring_device(ring),
                .params  = runtime::tp2::dflash2_lookup_ring_params(ring),
                .tracker = runtime::tp2::dflash2_lookup_ring_tracker(ring),
                .drafts  = static_cast<std::int32_t*>(drafts.data),
                .per_lane = static_cast<std::int32_t*>(dsel.per_lane.data)},
            device.stream);

        runtime::tp2::launch_dflash2_extents(
            runtime::tp2::dflash2_lookup_ring_params(ring),
            static_cast<const std::int32_t*>(dsel.per_lane.data),
            static_cast<std::int32_t*>(extents.data),
            static_cast<std::int32_t*>(valid_columns.data), batch_size, device.stream);

        Tensor frontiers        = frame.execution_frontiers.slice(0, 0, batch_size);
        Tensor text_rows        = frame.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor lanes            = frame.lanes.slice(0, 0, batch_size);
        Tensor verify_ids       = frame.verify_ids.slice(1, 0, batch_size);
        Tensor target_positions = frame.proposal_positions.slice(1, 0, batch_size);
        Tensor target_tokens    = frame.target_argmax.slice(1, 0, batch_size);
        Tensor target_logits    = frame.target_logits.slice(2, 0, batch_size);
        Tensor target_hidden    = frame.target_hidden.slice(2, 0, batch_size);
        Tensor selected_hidden  = frame.target_continuation_hidden.slice(1, 0, batch_size);
        Tensor licensed_tokens  = frame.licensed_tokens.slice(1, 0, batch_size);
        Tensor licensed_counts  = frame.licensed_counts.slice(0, 0, batch_size);
        Tensor accepted         = frame.accepted_drafts.slice(0, 0, batch_size);

        ops::speculative_prepare_verify_inputs(anchors, drafts, frontiers, extents,
                                               verify_ids, target_positions,
                                               device.stream);
        Tensor rope_positions = frame.proposal_rope_positions.slice(1, 0, batch_size);
        ops::offset_i32_positions(target_positions, state.execution.io.rope_delta, rope_positions,
                                  device.stream);

        TextContext card(device, state.execution.model, work, {}, state.execution.linear_attention,
                         state.execution.io, state.execution.prefill_hidden,
                         state.execution.prefill_chunk, 0, {}, &state.text_cache);
        DFlashFeatureSink sink =
            dflash2_batch_feature_sink(state.dflash2, lanes, valid_columns, width, batch_size);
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
                             },
                             target_envelope);
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(&state.host_egress, frame.egress.data,
                                   sizeof(qwen3_6::DFlashDecodeEgress), GpuMemcpyDeviceToHost,
                                   device.stream));
    };
}

void capture_dflash2_round_batch(DFlash2BatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, ops::GqaExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition) {
    auto body = dflash2_round_batch_body(state, batch_size, k, target_envelope);
    capture_graph(state, definition, body);
}

WorkspaceArena& dflash2_drafter_arena() {
    static WorkspaceArena arena(16 * 1024 * 1024);
    return arena;
}

void dflash2_decode_batch(DFlash2BatchContext& state, std::int32_t batch_size, std::uint32_t k,
                          ops::GqaExecutionEnvelope target_envelope,
                          ops::GqaExecutionEnvelope extended_envelope,
                          std::uint32_t prompt_frontier,
                          DecodeGraphExecutable* executable,
                          bool is_round_graph,
                          DecodeGraphExecutable* fallback_executable) {
    if (batch_size != 1) {
        throw std::logic_error("DFlash2 program route is single-lane (one sequence per round)");
    }
    const StackExtendConfig ext_cfg = dflash2_stack_extension();
    const std::uint32_t ext_cap     = dflash2_stack_extension_ctx_cap();
    const std::uint32_t kc          = std::min<std::uint32_t>(k, kD2BlockSize - 1);
    if (k == 0 || k > kDFlashDecodeMaximumDrafts || k > kc + ext_cfg.max_extra) {
        throw std::logic_error("DFlash2 decode draft window outside [1,7] + stack extension");
    }
    require_dflash2(state);
    qwen3_6::DFlashDecodeState& frame = state.frame;
    const std::int32_t width          = static_cast<std::int32_t>(k) + 1;
    const auto& d2w                   = *state.execution.model.dflash2;
    auto& device                      = state.execution.device;
    auto& work                        = state.execution.work;
    ops::detail::mxfp4_act_quant_reset();

    STARLIGHT_GPU_CHECK(gpu_memcpy_async(frame.ingress.data, &state.host_ingress,
                               sizeof(qwen3_6::DFlashDecodeIngress), GpuMemcpyHostToDevice,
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
    const ops::SamplingConfig& req_sampling = state.host_ingress.sampling[0];
    const bool stochastic_round = s_stoch_scale > 0.0f &&
        req_sampling.temperature > 0.0f && req_sampling.top_k != 1;
    if (stochastic_round && (frame.draft_proposal_ids.data == nullptr ||
                             frame.draft_proposal_probs.data == nullptr)) {
        throw std::logic_error("stochastic DFlash2 armed without proposal storage");
    }
    if (stochastic_round && s_d2_device_walk) {
        throw std::invalid_argument("AMD stochastic DFlash2 requires the host walk; disable the device walk");
    }
    const bool round_graph_round = is_round_graph && !stochastic_round;

    work.reset();

    static int s_xdump_round = 0;
    const int xr = starlight::d2x::on() ? s_xdump_round++ : -1;
    if (xr >= 0) {
        starlight::d2x::append_line(
            "rounds.txt",
            "round=" + std::to_string(xr) + " frontier=" + std::to_string(frontier_now) +
                " context_prev=" + std::to_string(context_prev) +
                " append=" + std::to_string(append_count) +
                " anchor=" + std::to_string(state.host_ingress.anchors[0]) +
                " k=" + std::to_string(k) +
                " licensed=" + std::to_string(state.host_ingress.proposal_extents[0]) +
                " window=" + std::to_string(s_d2_window) +
                " prompt_frontier=" + std::to_string(prompt_frontier));
        if (append_count > 0) {
            starlight::d2x::write_tensor(
                "round_" + std::to_string(xr) + "_taps.bf16",
                state.dflash2.pending_features.view({DFlash2Config::feature_rows, width}),
                device.stream);
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    static thread_local PinnedH2DBufs s_pinned_h2d;
    if (append_count > 0) {
        auto append_scope = work.scope();
        const std::int32_t append_cols = drafter_append_columns(append_count, kc, width);
        Tensor fused = work.alloc(DType::BF16, {kD2Hidden, append_cols});
        dflash2_fuse(state, fused, append_cols);
        Tensor app_positions = work.alloc(DType::I32, {append_cols});
        Tensor app_counts    = work.alloc(DType::I32, {batch_size});
        {
            for (std::int32_t t = 0; t < append_cols; ++t) {
                s_pinned_h2d.app_pos[t] = static_cast<std::int32_t>(context_prev) + t;
            }
            for (std::int32_t b = 0; b < batch_size; ++b) {
                s_pinned_h2d.app_cnt[b] = static_cast<std::int32_t>(append_count);
            }
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(app_positions.data, s_pinned_h2d.app_pos,
                                       static_cast<std::size_t>(append_cols) * sizeof(std::int32_t),
                                       GpuMemcpyHostToDevice, device.stream));
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(app_counts.data, s_pinned_h2d.app_cnt,
                                       static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                                       GpuMemcpyHostToDevice, device.stream));
        }
        std::array<DFlash2PoolView, kD2Blocks> pools{};
        fill_pool_views(state.dflash2, pools);
        runtime::tp2::dflash2_context_append(runtime::tp2::DFlash2ContextAppendInputs{
            .weights        = d2w,
            .fused          = fused,
            .positions      = static_cast<const std::int32_t*>(app_positions.data),
            .counts_device  = static_cast<const std::int32_t*>(app_counts.data),
            .pools          = pools.data(),
            .committed_cols = append_cols,
            .lanes          = batch_size,
            .rank           = 0,
            .staging        = work,
            .stream         = device.stream});
    }

    auto t1 = std::chrono::steady_clock::now();
    const std::int32_t effective_mask_id =
        (state.execution.model.vocab_domain.rows > 0 &&
         state.execution.model.vocab_domain.rows <= 141312)
            ? 141141
            : DFlash2Config::mask_token_id;

    if (round_graph_round) {
        if (!s_d2_round_graph_banner) {
            s_d2_round_graph_banner = true;
            std::fprintf(stderr,
                         "[D2-ROUNDGRAPH] full-round graph ENGAGED: drafter+walk+lookup+verify "
                         "in single graph (work order Phase B)\n");
        }
        auto* ring = runtime::tp2::dflash2_lookup_ring_acquire();
        if (append_count == 0) {
            runtime::tp2::dflash2_lookup_ring_reset(ring, device.stream);
        }
        runtime::tp2::DFlash2ChainStaging chain_staging{};
        chain_staging.mask_id = effective_mask_id;
        for (int j = 0; j < kD2BlockSize; ++j) {
            chain_staging.positions[j] = static_cast<std::int32_t>(frontier_now) + j;
        }
        const std::int32_t hi = static_cast<std::int32_t>(frontier_now);
        const std::int32_t lo =
            std::max(static_cast<std::int32_t>(prompt_frontier),
                     hi - s_d2_window);
        chain_staging.hist_lo = lo;
        chain_staging.hist_hi = hi;
        chain_staging.chain_front = 0;
        runtime::tp2::dflash2_lookup_ring_write_chain_staging(ring, chain_staging);

        const std::uint32_t last_acc =
            append_count == 0 ? 0U : static_cast<std::uint32_t>(std::max(0, state.host_egress.accepted_drafts[0]));
        if (s_lookup_enabled && !state.token_history.empty()) {
            runtime::tp2::dflash2_lookup_ring_mirror(
                ring, state.token_history.data(), state.token_history.size(),
                device.stream);
            runtime::tp2::dflash2_lookup_ring_write_params(
                ring,
                runtime::tp2::DFlash2RoundParamsDev{
                    .lookup        = {static_cast<std::uint32_t>(s_min_dist),
                                      static_cast<std::uint32_t>(s_enter_match),
                                      static_cast<std::uint32_t>(s_stay_match),
                                      static_cast<std::uint32_t>(s_hot_min),
                                      static_cast<std::uint32_t>(s_max_match),
                                      kc},
                    .length        = static_cast<std::uint32_t>(state.token_history.size()),
                    .last_accepted = last_acc,
                    .licensed      = std::min<std::int32_t>(state.host_ingress.proposal_extents[0],
                                                            static_cast<std::int32_t>(kc)),
                    .fallback_extent = static_cast<std::int32_t>(s_fallback_extent)});
        } else {
            runtime::tp2::dflash2_lookup_ring_write_params(
                ring,
                runtime::tp2::DFlash2RoundParamsDev{
                    .lookup        = {0, 0, 0, 0, 0, kc},
                    .length        = 0,
                    .last_accepted = 0,
                    .licensed      = std::min<std::int32_t>(state.host_ingress.proposal_extents[0],
                                                            static_cast<std::int32_t>(kc)),
                    .fallback_extent = static_cast<std::int32_t>(s_fallback_extent)});
        }

        work.reset();
        auto round_body = dflash2_round_batch_body(state, batch_size, kc, target_envelope);
        run_prepared(state, executable, round_body);
        return;
    }

    std::vector<int> chain_drafts(static_cast<std::size_t>(k), effective_mask_id);
    std::uint32_t produced = 0;
    double ms_bs = 0, ms_lin = 0, ms_sel = 0;
    constexpr int kProposalWidth = ops::kSpeculativeProposalWidth;
    constexpr std::size_t kProposalSlots = 16;
    std::array<std::int32_t, kProposalWidth * kProposalSlots> q_ids_host{};
    std::array<float, kProposalWidth * kProposalSlots> q_probs_host{};
    q_ids_host.fill(-1);
    bool have_proposal_rows = false;

    {
        auto chain_scope = work.scope();
        const hip_backend::ops::Q4DrafterV1Scope drafter_v1_scope;
        std::array<DFlash2PoolView, kD2Blocks> pools{};
        fill_pool_views(state.dflash2, pools);

        auto* ring = runtime::tp2::dflash2_lookup_ring_acquire();
        if (append_count == 0) {
            runtime::tp2::dflash2_lookup_ring_reset(ring, device.stream);
        }
        runtime::tp2::DFlash2ChainStaging chain_staging{};
        chain_staging.mask_id = effective_mask_id;
        for (int j = 0; j < kD2BlockSize; ++j) {
            chain_staging.positions[j] = static_cast<std::int32_t>(frontier_now) + j;
        }
        const std::int32_t hi = static_cast<std::int32_t>(frontier_now);
        const std::int32_t lo =
            std::max(static_cast<std::int32_t>(prompt_frontier),
                     hi - s_d2_window);
        if (append_count == 0) {
            std::fprintf(stderr, "[dflash2-decode] seed round frontier=%u prompt_frontier=%u lo=%d hi=%d (window=%d configured=%d)\n",
                         frontier_now, prompt_frontier, lo, hi, hi - lo, s_d2_window);
        }
        chain_staging.hist_lo = lo;
        chain_staging.hist_hi = hi;
        chain_staging.chain_front = 0;

        runtime::tp2::dflash2_lookup_ring_write_chain_staging(ring, chain_staging);
        runtime::tp2::dflash2_lookup_ring_upload_chain_staging(ring, device.stream);
        const auto* chain_dev = runtime::tp2::dflash2_lookup_ring_chain_device(ring);

        static const bool s_drafter_graph_enabled = [] {
            const char* v = std::getenv("STARLIGHT_D2_DRAFTER_GRAPH");
            return v != nullptr && v[0] == '1';
        }();
        static DecodeGraphDefinition s_drafter_graph_def;
        static DecodeGraphExecutable s_drafter_graph_exec;
        static bool s_drafter_graph_captured = false;
        static Tensor s_saved_out_final;
        static Tensor s_saved_chain_logits;

        Tensor out_final;
        Tensor chain_logits;
        Tensor direct_cand_ids{};
        Tensor direct_unary{};

        const int vocab_rows = state.execution.model.vocab_domain.rows > 0
                                   ? state.execution.model.vocab_domain.rows
                                   : static_cast<int>(state.execution.model.output_head.n);

        auto t_sel0 = std::chrono::steady_clock::now();

        if (s_drafter_graph_enabled && !s_draft_int2_enabled) {
            if (!s_drafter_graph_captured) {
                std::fprintf(stderr, "[D2-DRAFTER-GRAPH] Capturing dedicated drafter graph (110 kernels)\n");
                WorkspaceArena& s_drafter_arena = dflash2_drafter_arena();
                s_drafter_arena.reset();
                Tensor mask_emb = s_drafter_arena.alloc(DType::BF16, {kD2Hidden, 1});
                Tensor anchor_emb = s_drafter_arena.alloc(DType::BF16, {kD2Hidden, batch_size});
                Tensor dummy_fused{};
                Tensor g_out_final;
                Tensor g_chain_logits = s_drafter_arena.alloc(DType::BF16, {vocab_rows, kD2BlockSize});

                s_drafter_graph_def.capture(device.stream, [&] {
                    Tensor mask_id(const_cast<std::int32_t*>(&chain_dev->mask_id), DType::I32, {1});
                    ops::embedding(mask_id, state.execution.model.token_embedding, mask_emb, device.stream);
                    ops::embedding(anchors, state.execution.model.token_embedding, anchor_emb, device.stream);
                    runtime::tp2::dflash2_block_stack(runtime::tp2::DFlash2BlockStackInputs{
                        .pools            = pools.data(),
                        .weights          = d2w,
                        .fused            = dummy_fused,
                        .mask_embedding   = mask_emb,
                        .anchor_embedding = anchor_emb,
                        .staging          = s_drafter_arena,
                        .frontier         = &chain_dev->chain_front,
                        .positions        = chain_dev->positions,
                        .hist_lo          = &chain_dev->hist_lo,
                        .hist_hi          = &chain_dev->hist_hi,
                        .lanes            = batch_size,
                        .rank             = 0,
                        .stream           = device.stream}, g_out_final);
                    ops::detail::mxfp4_act_quant_reset();
                    ops::linear(g_out_final, state.execution.model.output_head, g_chain_logits, device.stream);
                });
                s_drafter_graph_exec.instantiate(s_drafter_graph_def);
                s_saved_out_final = g_out_final;
                s_saved_chain_logits = g_chain_logits;
                s_drafter_graph_captured = true;
                std::fprintf(stderr, "[D2-DRAFTER-GRAPH] Dedicated drafter graph ready\n");
            }

            static const bool d2_prof_sync = (std::getenv("STARLIGHT_D2_PROF") != nullptr);
            if (d2_prof_sync) { device.synchronize(); }
            auto t_bs0 = std::chrono::steady_clock::now();

            s_drafter_graph_exec.launch(device.stream);
            out_final = s_saved_out_final;
            chain_logits = s_saved_chain_logits;

            if (d2_prof_sync) { device.synchronize(); }
            auto t_lin0 = std::chrono::steady_clock::now();
            ms_bs = std::chrono::duration<double, std::milli>(t_lin0 - t_bs0).count();
            ms_lin = 0.0;
            t_sel0 = t_lin0;
        } else {
            Tensor mask_id(const_cast<std::int32_t*>(&chain_dev->mask_id), DType::I32, {1});
            Tensor mask_emb = work.alloc(DType::BF16, {kD2Hidden, 1});
            ops::embedding(mask_id, state.execution.model.token_embedding, mask_emb,
                           device.stream);
            Tensor anchor_emb = work.alloc(DType::BF16, {kD2Hidden, batch_size});
            ops::embedding(anchors, state.execution.model.token_embedding, anchor_emb,
                           device.stream);

            static const bool d2_prof_sync = (std::getenv("STARLIGHT_D2_PROF") != nullptr);
            if (d2_prof_sync) { device.synchronize(); }
            auto t_bs0 = std::chrono::steady_clock::now();
            Tensor dummy_fused{};
            runtime::tp2::dflash2_block_stack(runtime::tp2::DFlash2BlockStackInputs{
                .pools            = pools.data(),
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
                .stream           = device.stream}, out_final);

            if (d2_prof_sync) { device.synchronize(); }
            auto t_lin0 = std::chrono::steady_clock::now();
            ms_bs = std::chrono::duration<double, std::milli>(t_lin0 - t_bs0).count();

            if (s_draft_int2_enabled) {
                if (!s_int2_head_banner) {
                    s_int2_head_banner = true;
                    std::fprintf(stderr,
                                 "[D2-INT2-HEAD] 2-bit coarse head + top-%d rerank + direct ingress active\n",
                                 s_rerank_candidates);
                }
                const auto& int2_w = ops::detail::get_or_init_draft_head_int2(
                    state.execution.model.output_head, device.stream);
                const int nblk = (vocab_rows + 64 - 1) / 64;
                Tensor block_maxes = work.alloc(DType::FP32, {nblk * 8, kD2BlockSize});
                Tensor block_indices = work.alloc(DType::I32, {nblk * 8, kD2BlockSize});
                Tensor selected_indices = work.alloc(DType::I32, {s_rerank_candidates, kD2BlockSize});
                Tensor reranked_logits = work.alloc(DType::FP32, {s_rerank_candidates, kD2BlockSize});

                ops::detail::launch_draft_head_int2_coarse(
                    out_final, int2_w, block_maxes, block_indices, nullptr, device.stream);

                ops::detail::launch_draft_head_select_top_r(
                    block_maxes, block_indices, selected_indices, s_rerank_candidates, device.stream);

                ops::detail::launch_draft_head_rerank_exact(
                    out_final, state.execution.model.output_head, selected_indices, reranked_logits,
                    s_rerank_candidates, device.stream);

                direct_cand_ids = work.alloc(DType::I32, {16, kD2BlockSize});
                direct_unary    = work.alloc(DType::BF16, {16, kD2BlockSize});
                ops::detail::launch_draft_head_direct_lattice_candidates(
                    selected_indices, reranked_logits, direct_cand_ids, direct_unary,
                    s_rerank_candidates, 16, device.stream);
            } else {
                chain_logits = work.alloc(DType::BF16, {vocab_rows, kD2BlockSize});
                ops::detail::mxfp4_act_quant_reset();
                ops::linear(out_final, state.execution.model.output_head, chain_logits,
                            device.stream);
            }

            if (d2_prof_sync) { device.synchronize(); }
            t_sel0 = std::chrono::steady_clock::now();
            ms_lin = std::chrono::duration<double, std::milli>(t_sel0 - t_lin0).count();
        }

        const std::uint32_t last_acc =
            append_count == 0 ? 0U : static_cast<std::uint32_t>(std::max(0, state.host_egress.accepted_drafts[0]));

        if (s_d2_device_walk) {
            if (!s_d2_device_walk_banner) {
                s_d2_device_walk_banner = true;
                std::fprintf(stderr,
                             "[D2-DEVWALK] device arm ENGAGED: walk+lookup+extents "
                             "on-device, no mid-round D2H (work order Phase A1/A2)\n");
            }
            runtime::tp2::DFlash2DeviceSelect dsel;
            runtime::tp2::dflash2_select_device_round(runtime::tp2::DFlash2SelectInputs{
                .weights         = d2w,
                .logits          = chain_logits,
                .final_norm      = out_final,
                .staging         = work,
                .anchors         = static_cast<const std::int32_t*>(anchors.data),
                .lanes           = batch_size,
                .max_drafts      = static_cast<int>(kc),
                .stream          = device.stream,
                .rank            = 0,
                .direct_cand_ids = direct_cand_ids,
                .direct_unary    = direct_unary,
                .gamma           = s_walk_gamma,
                .tau             = s_walk_tau}, dsel,
                static_cast<std::int32_t*>(drafts.data));

            if (s_lookup_enabled && !state.token_history.empty()) {
                auto* ring = runtime::tp2::dflash2_lookup_ring_acquire();
                if (append_count == 0) {
                    runtime::tp2::dflash2_lookup_ring_reset(ring, device.stream);
                }
                runtime::tp2::dflash2_lookup_ring_mirror(
                    ring, state.token_history.data(), state.token_history.size(),
                    device.stream);
                runtime::tp2::dflash2_lookup_ring_set_params(
                    ring,
                    runtime::tp2::DFlash2RoundParamsDev{
                        .lookup        = {static_cast<std::uint32_t>(s_min_dist),
                                           static_cast<std::uint32_t>(s_enter_match),
                                           static_cast<std::uint32_t>(s_stay_match),
                                           static_cast<std::uint32_t>(s_hot_min),
                                           static_cast<std::uint32_t>(s_max_match),
                                           kc},
                        .length        = static_cast<std::uint32_t>(
                            state.token_history.size()),
                        .last_accepted = last_acc,
                        .licensed      = std::min<std::int32_t>(
                            state.host_ingress.proposal_extents[0], static_cast<std::int32_t>(kc)),
                        .fallback_extent = static_cast<std::int32_t>(s_fallback_extent)},
                    device.stream);
                runtime::tp2::launch_dflash2_lookup(
                    runtime::tp2::DFlash2LookupLaunch{
                        .history = runtime::tp2::dflash2_lookup_ring_device(ring),
                        .params  = runtime::tp2::dflash2_lookup_ring_params(ring),
                        .tracker = runtime::tp2::dflash2_lookup_ring_tracker(ring),
                        .drafts  = static_cast<std::int32_t*>(drafts.data),
                        .per_lane = static_cast<std::int32_t*>(dsel.per_lane.data)},
                    device.stream);
            } else {
                auto* ring = runtime::tp2::dflash2_lookup_ring_acquire();
                runtime::tp2::dflash2_lookup_ring_set_params(
                    ring,
                    runtime::tp2::DFlash2RoundParamsDev{
                        .lookup        = {0, 0, 0, 0, 0, kc},
                        .length        = 0,
                        .last_accepted = 0,
                        .licensed      = std::min<std::int32_t>(
                            state.host_ingress.proposal_extents[0], static_cast<std::int32_t>(kc)),
                        .fallback_extent = static_cast<std::int32_t>(s_fallback_extent)},
                    device.stream);
            }
            runtime::tp2::launch_dflash2_extents(
                runtime::tp2::dflash2_lookup_ring_params(
                    runtime::tp2::dflash2_lookup_ring_acquire()),
                static_cast<const std::int32_t*>(dsel.per_lane.data),
                static_cast<std::int32_t*>(extents.data),
                static_cast<std::int32_t*>(valid_columns.data), batch_size, device.stream);
        } else {
            runtime::tp2::DFlash2SelectResult sel;
            runtime::tp2::dflash2_select_candidates(runtime::tp2::DFlash2SelectInputs{
                .weights         = d2w,
                .logits          = chain_logits,
                .final_norm      = out_final,
                .staging         = work,
                .anchors         = static_cast<const std::int32_t*>(anchors.data),
                .lanes           = batch_size,
                .max_drafts      = static_cast<int>(kc),
                .stream          = device.stream,
                .rank            = 0,
                .direct_cand_ids = direct_cand_ids,
                .direct_unary    = direct_unary,
                .gamma           = s_walk_gamma,
                .tau             = s_walk_tau,
                .sample_tau      = stochastic_round ? s_stoch_scale * req_sampling.temperature : 0.0f,
                .sample_top_p    = req_sampling.top_p,
                .sample_seed     = req_sampling.seed,
                .sample_pos_base = static_cast<int>(frontier_now),
                .sample_round_key = qwen3_6::dflash2_block_verify() ? frontier_now + 1u : 0u}, sel);
            produced = 0;
            for (int i = 0; i < static_cast<int>(kc); ++i) {
                chain_drafts[static_cast<std::size_t>(i)] =
                    i < static_cast<int>(sel.drafts.size())
                        ? sel.drafts[static_cast<std::size_t>(i)]
                        : effective_mask_id;
            }
            if (stochastic_round) {
                const std::size_t count = static_cast<std::size_t>(kc) * kProposalWidth;
                if (sel.q_ids.size() < count || sel.q_probs.size() < count) {
                    throw std::logic_error("stochastic DFlash2 selector did not produce proposal rows");
                }
                std::copy_n(sel.q_ids.begin(), count, q_ids_host.begin());
                std::copy_n(sel.q_probs.begin(), count, q_probs_host.begin());
                have_proposal_rows = true;
            }
            if (!sel.per_lane.empty()) {
                produced = static_cast<std::uint32_t>(
                    std::min<int>(sel.per_lane[0], static_cast<int>(kc)));
            }
        }

        ms_sel = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_sel0).count();
    }

    std::uint32_t extent = kc;

    if (!s_d2_device_walk) {
        static thread_local PromptLookupTracker s_lookup_tracker;
        if (append_count == 0) {
            s_lookup_tracker = PromptLookupTracker{};
        }
        if (s_d2_prof) {
            std::fprintf(stderr, "[D2-LOOKUP-CALL] enabled=%d hist_len=%zu\n",
                         s_lookup_enabled, state.token_history.size());
        }
        if (s_lookup_enabled && !state.token_history.empty()) {
            const std::uint32_t last_acc =
                append_count == 0 ? 0U : static_cast<std::uint32_t>(std::max(0, state.host_egress.accepted_drafts[0]));
            const std::uint32_t override_count = apply_prompt_lookup_draft(
                state.token_history,
                std::span<int>(chain_drafts.data(), kc),
                kc,
                s_lookup_tracker,
                last_acc,
                static_cast<std::uint32_t>(s_min_dist),
                s_enter_match,
                s_stay_match,
                s_hot_min,
                s_max_match);
            if (override_count > 0 && have_proposal_rows) {
                const std::size_t wiped = std::min<std::size_t>(override_count, kc);
                for (std::size_t i = 0; i < wiped; ++i) {
                    for (int w = 0; w < kProposalWidth; ++w) {
                        q_ids_host[i * kProposalWidth + w] = -1;
                        q_probs_host[i * kProposalWidth + w] = 0.0f;
                    }
                }
            }
            if (override_count > 0) {
                produced = (s_fallback_extent > 0 && override_count < static_cast<std::uint32_t>(s_fallback_extent))
                               ? static_cast<std::uint32_t>(s_fallback_extent)
                               : override_count;
            } else if (s_fallback_extent > 0) {
                produced = std::min<std::uint32_t>(produced, static_cast<std::uint32_t>(s_fallback_extent));
            }
        } else if (s_fallback_extent > 0) {
            produced = std::min<std::uint32_t>(produced, static_cast<std::uint32_t>(s_fallback_extent));
        }

        extent = std::min<std::uint32_t>(
            static_cast<std::uint32_t>(state.host_ingress.proposal_extents[0]),
            produced);

        std::uint32_t ext_appended = 0;
        std::uint32_t ext_match    = 0;
        std::uint32_t ext_source   = 0;
        if (ext_cfg.min_match > 0 && stack_extension_round_allowed(frontier_now, ext_cap) && !round_graph_round && k > kc &&
            extent == kc && produced >= kc) {
            const std::uint32_t budget_cap =
                std::min<std::uint32_t>(static_cast<std::uint32_t>(state.host_ingress.proposal_extents[0]), k);
            if (budget_cap > kc) {
                StackExtendConfig cfg = ext_cfg;
                cfg.max_extra         = std::min<std::uint32_t>({cfg.max_extra, k - kc, budget_cap - kc});
                std::array<std::int32_t, kDFlashDecodeMaximumDrafts> tail{};
                const StackExtendResult r = stack_extend(
                    state.token_history, std::span<const std::int32_t>(chain_drafts.data(), kc), cfg,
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
                    for (std::uint32_t i = ext_appended; i < cfg.max_extra; ++i) {
                        tail[i] = pad;
                    }
                    ext_appended = cfg.max_extra;
                }
                for (std::uint32_t i = 0; i < ext_appended; ++i) { chain_drafts[kc + i] = tail[i]; }
                extent += ext_appended;
                produced += ext_appended;
            }
            if (dflash2_stack_extension_log()) {
                std::fprintf(stderr, "[D2-EXT] n=%u match=%u src=%u extent=%u\n", ext_appended, ext_match,
                             ext_source, extent);
            }
        }
        state.proposed_extent = static_cast<std::int32_t>(extent);
        if (xr >= 0) {
            std::string ds;
            for (std::size_t i = 0; i < chain_drafts.size(); ++i) {
                ds += (i != 0 ? "," : "") + std::to_string(chain_drafts[i]);
            }
            std::string line = "round=" + std::to_string(xr) + " produced=" + std::to_string(produced) +
                               " extent=" + std::to_string(extent) + " drafts=" + ds;
            if (ext_cfg.min_match > 0) {
                line += " ext=" + std::to_string(ext_appended) + " extm=" + std::to_string(ext_match);
            }
            starlight::d2x::append_line("drafts.txt", line);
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
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(drafts.data, s_pinned_h2d.drafts,
                                   chain_drafts.size() * sizeof(std::int32_t),
                                   GpuMemcpyHostToDevice, device.stream));
        if (stochastic_round) {
            const std::size_t count = static_cast<std::size_t>(k) * kProposalWidth;
            const bool hand_rows = have_proposal_rows && !s_stoch_noprop;
            std::size_t live_entries = 0;
            for (std::size_t i = 0; i < count; ++i) {
                s_pinned_h2d.q_ids[i] = hand_rows ? q_ids_host[i] : -1;
                s_pinned_h2d.q_probs[i] = hand_rows ? q_probs_host[i] : 0.0f;
                live_entries += s_pinned_h2d.q_probs[i] > 0.0f;
            }
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(frame.draft_proposal_ids.data, s_pinned_h2d.q_ids,
                                                 count * sizeof(std::int32_t), GpuMemcpyHostToDevice,
                                                 device.stream));
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(frame.draft_proposal_probs.data, s_pinned_h2d.q_probs,
                                                 count * sizeof(float), GpuMemcpyHostToDevice,
                                                 device.stream));
            if (const char* witness = std::getenv("STARLIGHT_D2_STOCH_WITNESS");
                witness != nullptr && witness[0] != '\0' && witness[0] != '0') {
                std::fprintf(stderr, "[d2-proposal] sampled=1 have_rows=%d hand_rows=%d live_entries=%zu frontier=%u\n",
                             have_proposal_rows, hand_rows, live_entries, frontier_now);
            }
        }
        {
            for (std::int32_t b = 0; b < batch_size; ++b) {
                s_pinned_h2d.extents[b] = static_cast<std::int32_t>(extent);
                s_pinned_h2d.val_cols[b] = static_cast<std::int32_t>(extent) + 1;
            }
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(extents.data, s_pinned_h2d.extents,
                                       static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                                       GpuMemcpyHostToDevice, device.stream));
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(valid_columns.data, s_pinned_h2d.val_cols,
                                       static_cast<std::size_t>(batch_size) * sizeof(std::int32_t),
                                       GpuMemcpyHostToDevice, device.stream));
        }
    }

    work.reset();
    auto t_ver0 = std::chrono::steady_clock::now();
    const std::uint32_t actual_k = std::max(1U, std::min(k, extent));
    auto verify_body = dflash2_verify_batch_body(state, batch_size, actual_k,
                                                 actual_k > kc ? extended_envelope : target_envelope);
    DecodeGraphExecutable* target_exec = nullptr;
    if (actual_k == kc) {
        target_exec = executable;
    } else if (actual_k == static_cast<std::uint32_t>(s_fallback_extent)) {
        target_exec = fallback_executable;
    }
    std::optional<ops::GdnGatingSmallTScope> wide_gating;
    if (actual_k > kc && target_exec == nullptr) { wide_gating.emplace(static_cast<std::int32_t>(actual_k) + 1); }
    run_prepared(state, target_exec, verify_body);
    wide_gating.reset();
    auto t_ver1 = std::chrono::steady_clock::now();
    device.synchronize();
    auto t_sync = std::chrono::steady_clock::now();

    if (s_d2_device_walk) {
        std::vector<std::int32_t> mir(static_cast<std::size_t>(kc) + 1);
        STARLIGHT_GPU_CHECK(gpu_memcpy(
            mir.data(), static_cast<const std::int32_t*>(drafts.data),
            static_cast<std::size_t>(kc) * sizeof(std::int32_t),
            GpuMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(gpu_memcpy(
            mir.data() + kc, static_cast<const std::int32_t*>(extents.data),
            sizeof(std::int32_t), GpuMemcpyDeviceToHost));
        const std::uint32_t dev_extent = static_cast<std::uint32_t>(mir[kc]);
        std::fprintf(stderr, "[D2-DRAFT-DEV] extent=%u anchor=%d drafts=[", dev_extent,
                     state.host_ingress.anchors[0]);
        for (std::uint32_t i = 0; i < dev_extent && i < static_cast<std::uint32_t>(kc); ++i) {
            std::fprintf(stderr, "%s%d", i ? " " : "", mir[i]);
        }
        std::fprintf(stderr, "]\n");
    }

    double ms_app = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double ms_launch = std::chrono::duration<double, std::milli>(t_ver1 - t_ver0).count();
    double ms_wait = std::chrono::duration<double, std::milli>(t_sync - t_ver1).count();
    if (s_d2_prof) {
        std::fprintf(stderr, "[D2-PROF] app=%.1fms bs=%.1fms lin=%.1fms sel=%.1fms ver_launch=%.1fms ver_wait=%.1fms is_graph=%d actual_k=%u\n",
                     ms_app, ms_bs, ms_lin, ms_sel, ms_launch, ms_wait, (target_exec != nullptr ? 1 : 0), actual_k);
    }
}


}

