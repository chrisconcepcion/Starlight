#include "core/layout.h"
#include <starlight/targets/qwen3_6/decoder_state.h>
#include <starlight/targets/qwen3_6/hybrid_topology.h>
#include <starlight/targets/qwen3_6/mtp_alignment.h>
#include <starlight/targets/qwen3_6/round_state.h>
#include <starlight/targets/qwen3_6/vision_control.h>

#include "targets/qwen3_6/impl/runtime/checkpoint_policy.h"
#include "targets/qwen3_6/impl/runtime/prefix_identity.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <string_view>
#include <vector>

namespace {

namespace q36 = starlight::targets::qwen3_6;

int failures = 0;

void expect(bool condition, std::string_view message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

void test_topology() {
    static_assert(q36::kHybridAttentionInterval == 4);
    static_assert(q36::full_attention_layers(64) == 16);
    static_assert(q36::gdn_layers(64) == 48);
    for (std::int32_t layer = 0; layer < 64; ++layer) {
        expect(q36::is_full_attention_layer(layer) == ((layer + 1) % 4 == 0), "hybrid layer kind");
        if (q36::is_full_attention_layer(layer)) {
            expect(q36::full_attention_index(layer) == layer / 4, "full-attention index");
        } else {
            expect(q36::gdn_index(layer) == layer - layer / 4, "GDN index");
        }
    }
}

q36::DecoderStateSpec decoder_spec(starlight::DType dtype, bool mtp) {
    return q36::DecoderStateSpec{
        .full_attention_layers     = 2,
        .mtp_layers                = 1,
        .capacity                  = 129,
        .kv_heads                  = 2,
        .attention_head_dim        = 64,
        .kv_dtype                  = dtype,
        .kv_quant_group            = dtype == starlight::DType::I8 ? q36::kKvQuantGroup : 0,
        .enable_mtp                = mtp,
        .text_physical_page_groups = 5,
        .mtp_physical_page_groups  = mtp ? 4U : 0U,
        .linear_attention =
            {
                .layers         = 3,
                .conv_channels  = 10,
                .conv_width     = 3,
                .value_heads    = 4,
                .value_head_dim = 5,
                .key_head_dim   = 6,
                .slot_count     = 4,
                .conv_dtype     = starlight::DType::BF16,
            },
    };
}

void test_decoder_layout() {
    starlight::LayoutBuilder bf16_builder;
    const q36::DecoderStateLayout bf16 =
        q36::plan_decoder_state(bf16_builder, decoder_spec(starlight::DType::BF16, false));
    (void)bf16_builder.finish(256);
    expect(bf16.text_kv.pool.planes.size() == 4, "BF16 Text KV has K/V planes per layer");
    expect(bf16.text_kv.pool.spec.page_group_count == 5 &&
               bf16.text_kv.pool.spec.logical_page_capacity == 3 &&
               bf16.text_kv.pool.spec.table_rows == 1,
           "Text KV separates five physical pages from three logical pages");
    expect(std::all_of(bf16.text_kv.pool.planes.begin(), bf16.text_kv.pool.planes.end(),
                       [](const starlight::PagedKVPlaneLayout& plane) {
                           return plane.spec.dtype == starlight::DType::BF16;
                       }),
           "BF16 KV has no scale planes");
    expect(!bf16.mtp_kv.has_value(), "disabled MTP omits KV storage");
    expect(bf16.linear_attention.conv.size() == 3 && bf16.linear_attention.recurrent.size() == 3,
           "Linear Attention layer storage");
    expect(bf16.linear_attention.spec.slot_count == 4, "Linear Attention slot geometry");
    expect(bf16.kv_payload_bytes() == bf16.text_kv.payload_bytes(), "BF16 KV payload accounting");

    starlight::LayoutBuilder int8_builder;
    const q36::DecoderStateLayout int8 =
        q36::plan_decoder_state(int8_builder, decoder_spec(starlight::DType::I8, true));
    (void)int8_builder.finish(256);
    expect(int8.text_kv.pool.planes.size() == 8 &&
               int8.text_kv.pool.planes[2].spec.dtype == starlight::DType::FP16 &&
               int8.text_kv.pool.planes[3].spec.dtype == starlight::DType::FP16,
           "INT8 Text KV has code and scale planes per layer");
    expect(int8.mtp_kv.has_value() && int8.mtp_kv->layers == 1 &&
               int8.mtp_kv->pool.planes.size() == 4 &&
               int8.mtp_kv->pool.spec.page_group_count == 4 &&
               int8.mtp_kv->pool.spec.logical_page_capacity == 3,
           "enabled MTP has one paged KV layer");
    expect(int8.mtp_kv && int8.mtp_kv->pool.planes[2].spec.dtype == starlight::DType::FP16 &&
               int8.mtp_kv->pool.planes[3].spec.dtype == starlight::DType::FP16,
           "INT8 MTP KV has scale planes");
    expect(int8.kv_payload_bytes() == int8.text_kv.payload_bytes() + int8.mtp_kv->payload_bytes(),
           "INT8 Text/MTP KV payload accounting");

    const q36::DecoderStateSpec kvarn_spec = [] {
        auto s = decoder_spec(starlight::DType::KVARN_K4V2, true);
        s.attention_head_dim   = 256;
        s.kv_quant_group       = q36::kKvQuantGroup;
        s.mtp_kv_heads         = 0;
        return s;
    }();
    starlight::LayoutBuilder kvarn_builder;
    const q36::DecoderStateLayout kvarn =
        q36::plan_decoder_state(kvarn_builder, kvarn_spec);
    (void)kvarn_builder.finish(256);
    expect(kvarn.text_kv.pool.planes.size() == 4 &&
               kvarn.text_kv.pool.planes[0].spec.dtype == starlight::DType::U8 &&
               kvarn.text_kv.pool.planes[0].spec.leading_extent == 128 &&
               kvarn.text_kv.pool.planes[1].spec.dtype == starlight::DType::U8 &&
               kvarn.text_kv.pool.planes[1].spec.leading_extent == 64,
           "KVarN Text KV has K/V code planes (D/2, D/4) per layer");
    expect(kvarn.text_kv.kvarn_scales.has_value() &&
               kvarn.text_kv.kvarn_scales->shape[0] == 2 &&
               kvarn.text_kv.kvarn_scales->shape[1] == 2 &&
               kvarn.text_kv.kvarn_scales->shape[2] == 5 &&
               kvarn.text_kv.kvarn_scales->shape[3] == 1152,
           "KVarN per-tile scale side table is [layers, heads, pages, 1152]");
    expect(kvarn.mtp_kv.has_value() && kvarn.mtp_kv->pool.planes.size() == 2 &&
               kvarn.mtp_kv->kvarn_scales.has_value() &&
               kvarn.mtp_kv->kvarn_scales->shape[2] == 4,
           "KVarN MTP KV has code planes and its own scale table");
}

void test_round_layout() {
    starlight::LayoutBuilder builder;
    q36::RoundStateLayout round = q36::begin_round_state_layout(
        builder, q36::RoundStateSpec{
                     .hidden = 32, .output_rows = 128, .draft_window = 5, .enable_mtp = true});
    const starlight::TensorRegion exact_prefill =
        builder.add_tensor(starlight::DType::BF16, {32, 16}, 256, "exact prefill hidden");
    q36::complete_round_state_layout(builder, round);
    (void)builder.finish(256);
    expect(round.complete, "round layout completes");
    expect(round.logits.shape[0] == 128 && round.logits.shape[1] == 1, "round logits shape");
    expect(round.mtp.has_value() && round.mtp->draft_tokens.shape[0] == 5 &&
               round.mtp->target_input_ids.shape[0] == 6,
           "MTP prefill scratch shapes");
    expect(round.logits.region.offset < exact_prefill.region.offset &&
               exact_prefill.region.offset < round.mtp->draft_tokens.region.offset,
           "exact prefill extension retains established round-region order");
    expect(round.mtp.has_value() && round.mtp->position.shape[0] == 1,
           "MTP prefill scratch is explicit");
    expect(round.mtp_decode.has_value() && round.mtp_decode->alignment_ids.shape[0] == 6 &&
               round.mtp_decode->alignment_ids.shape[1] == 1,
           "MTP decode frame is explicit");

    starlight::LayoutBuilder speculative_builder;
    q36::RoundStateLayout dflash = q36::begin_round_state_layout(
        speculative_builder,
        q36::RoundStateSpec{
            .hidden = 32, .output_rows = 128, .draft_window = 15, .enable_dflash = true});
    q36::complete_round_state_layout(speculative_builder, dflash);
    (void)speculative_builder.finish(256);
    expect(dflash.logits.shape[1] == 1 && dflash.dflash_prefill.has_value() &&
               dflash.dflash_prefill->produced_count.shape[0] == 1 &&
               dflash.dflash_decode.has_value() &&
               dflash.dflash_decode->draft_tokens.shape[0] == 15,
           "K=15 DFlash storage is backend-owned");
    expect(!dflash.mtp.has_value() && !dflash.mtp_decode.has_value(),
           "DFlash layout does not allocate MTP storage");
}

void test_mtp_alignment() {
    const std::vector<std::int32_t> scatter{2, 4, 7};
    const q36::MtpAlignmentWindow first = q36::plan_mtp_alignment_window(8, 0, 4);
    expect(first.hidden_begin == 0 && first.position_begin == 0 &&
               first.shifted_embedding_begin == 1 && first.columns == 4 &&
               !first.final_column_uses_generated_token,
           "non-final MTP alignment window");
    const q36::MtpVisualOverlap first_visual = q36::shifted_visual_overlap(scatter, 8, first);
    expect(first_visual.source_begin == 0 &&
               first_visual.destination_columns == std::vector<std::int32_t>({1, 3}),
           "non-final shifted visual overlap");

    const q36::MtpAlignmentWindow final = q36::plan_mtp_alignment_window(8, 4, 4);
    expect(final.shifted_embedding_begin == 5 && final.final_column_uses_generated_token,
           "final MTP alignment window");
    const q36::MtpVisualOverlap final_visual = q36::shifted_visual_overlap(scatter, 8, final);
    expect(final_visual.source_begin == 2 &&
               final_visual.destination_columns == std::vector<std::int32_t>({2}),
           "final shifted visual overlap excludes generated-token column");
}

void test_vision_control() {
    q36::PreparedPromptData prompt;
    prompt.token_ids.resize(7);
    prompt.token_types           = {0, static_cast<std::uint8_t>(q36::PromptModality::Image),
                                    0, static_cast<std::uint8_t>(q36::PromptModality::Video),
                                    0, static_cast<std::uint8_t>(q36::PromptModality::Video),
                                    0};
    prompt.prepare.media_items   = 2;
    prompt.prepare.raw_patches   = 12;
    prompt.prepare.vision_tokens = 3;
    prompt.vision_items          = {
        q36::VisionItem{.modality    = q36::PromptModality::Image,
                                 .grid        = {.temporal = 1, .height = 2, .width = 2},
                                 .patch_begin = 0,
                                 .patch_count = 4,
                                 .token_spans = {{.begin = 1, .count = 1}}},
        q36::VisionItem{.modality    = q36::PromptModality::Video,
                                 .grid        = {.temporal = 2, .height = 2, .width = 2},
                                 .patch_begin = 4,
                                 .patch_count = 8,
                                 .token_spans = {{.begin = 3, .count = 1}, {.begin = 5, .count = 1}}},
    };

    const q36::VisionControl control = q36::build_vision_control(prompt);
    expect(control.items.size() == 2, "Vision per-item control count");
    expect(control.items[0].patch_begin == 0 && control.items[0].patch_count == 4 &&
               control.items[0].merged_count == 1 && control.items[0].segment_length == 4 &&
               control.items[0].segment_count == 1 &&
               control.items[0].cu_seqlens == std::vector<std::int32_t>({0, 4}) &&
               control.items[0].scatter_indices == std::vector<std::int32_t>({1}) &&
               control.items[0].position_ids.size() == 8 &&
               control.items[0].position_table_indices.size() == 16 &&
               control.items[0].position_table_weights.size() == 16,
           "image item control offsets");
    expect(control.items[1].patch_begin == 4 && control.items[1].patch_count == 8 &&
               control.items[1].merged_count == 2 && control.items[1].segment_length == 4 &&
               control.items[1].segment_count == 2 &&
               control.items[1].cu_seqlens == std::vector<std::int32_t>({0, 4, 8}) &&
               control.items[1].scatter_indices == std::vector<std::int32_t>({3, 5}) &&
               control.items[1].position_ids.size() == 16 &&
               control.items[1].position_table_indices.size() == 32 &&
               control.items[1].position_table_weights.size() == 32,
           "video item control offsets");
}

q36::PreparedPromptData identity_prompt(std::uint8_t digest_byte = 1) {
    q36::PreparedPromptData prompt;
    prompt.token_ids   = {10, 248056, 248056, 11};
    prompt.token_types = {0, static_cast<std::uint8_t>(q36::PromptModality::Image),
                          static_cast<std::uint8_t>(q36::PromptModality::Image), 0};
    prompt.positions   = {0, 1, 1, 3, 0, 1, 1, 3, 0, 1, 2, 3};
    prompt.rope_delta  = 0;
    q36::VisionItem item{.modality    = q36::PromptModality::Image,
                         .grid        = {.temporal = 1, .height = 2, .width = 4},
                         .patch_begin = 0,
                         .patch_count = 8,
                         .token_spans = {{.begin = 1, .count = 2}}};
    item.content_digest.fill(digest_byte);
    prompt.vision_items.push_back(std::move(item));
    return prompt;
}

void append_text_token(q36::PreparedPromptData& prompt, starlight::TokenId token,
                       std::int32_t position) {
    const std::size_t old_tokens = prompt.token_ids.size();
    std::vector<std::int32_t> positions;
    positions.reserve(3 * (old_tokens + 1));
    for (std::size_t axis = 0; axis < 3; ++axis) {
        const auto begin =
            prompt.positions.begin() + static_cast<std::ptrdiff_t>(axis * old_tokens);
        positions.insert(positions.end(), begin, begin + static_cast<std::ptrdiff_t>(old_tokens));
        positions.push_back(position);
    }
    prompt.token_ids.push_back(token);
    prompt.token_types.push_back(0);
    prompt.positions = std::move(positions);
}

void test_prefix_identity() {
    q36::PreparedPromptData original    = identity_prompt();
    std::vector<starlight::TokenId> ledger = original.token_ids;
    q36::detail::ResidentPrefixIdentity resident;
    resident.reserve(16);
    resident.assign(original);

    expect(q36::detail::prefix_matches(original, ledger, resident, original.token_ids.size()),
           "identical multimodal prefix identity");

    q36::PreparedPromptData changed_media = identity_prompt(2);
    expect(!q36::detail::prefix_matches(changed_media, ledger, resident,
                                        changed_media.token_ids.size()),
           "different media content must not reuse placeholder tokens");
    expect(q36::detail::prefix_matches(changed_media, ledger, resident, 1),
           "media wholly after the frontier does not affect prefix identity");
    expect(!q36::detail::prefix_matches(original, ledger, resident, 2),
           "frontier must not divide one Vision item");

    q36::PreparedPromptData changed_position = identity_prompt();
    changed_position.positions[0] += 1;
    expect(!q36::detail::prefix_matches(changed_position, ledger, resident,
                                        changed_position.token_ids.size()),
           "different MRoPE positions must not reuse resident state");

    resident.append_generated(1, original.rope_delta);
    ledger.push_back(12);
    append_text_token(original, 12, 4);
    expect(q36::detail::prefix_matches(original, ledger, resident, ledger.size()),
           "generated multimodal continuation identity");

    const q36::PreparedPromptData prompt_only = identity_prompt();
    resident.truncate(prompt_only.token_ids.size());
    ledger.resize(prompt_only.token_ids.size());
    expect(q36::detail::prefix_matches(prompt_only, ledger, resident, ledger.size()),
           "truncated multimodal continuation identity");
}

void test_checkpoint_policy() {
    using q36::RewriteCheckpointKind;
    using q36::RewriteCheckpointSpec;
    constexpr std::uint32_t kTile = 64;
    const auto spec = [](RewriteCheckpointKind kind, std::uint32_t frontier) {
        return std::optional<RewriteCheckpointSpec>(RewriteCheckpointSpec{kind, frontier});
    };

    expect(!q36::detail::tile_aligned_rewrite_checkpoint(std::nullopt, kTile).has_value(),
           "no checkpoint stays no checkpoint");
    expect(!q36::detail::tile_aligned_rewrite_checkpoint(std::nullopt, 0).has_value(),
           "no checkpoint stays no checkpoint (no tile)");

    const auto cut = q36::detail::tile_aligned_rewrite_checkpoint(
        spec(RewriteCheckpointKind::TurnClosure, 10001), kTile);
    expect(cut.has_value() && cut->frontier == 9984, "10001 cuts to 9984 = 156 tiles");
    expect(cut.has_value() && cut->kind == RewriteCheckpointKind::TurnClosure, "kind preserved");
    const auto cut_replay = q36::detail::tile_aligned_rewrite_checkpoint(
        spec(RewriteCheckpointKind::ResponseReplay, 10001), kTile);
    expect(cut_replay.has_value() && cut_replay->kind == RewriteCheckpointKind::ResponseReplay,
           "ResponseReplay kind preserved");

    for (std::uint32_t frontier = 1; frontier <= 8 * kTile + 1; ++frontier) {
        for (const auto kind :
             {RewriteCheckpointKind::TurnClosure, RewriteCheckpointKind::ResponseReplay}) {
            const auto in = spec(kind, frontier);
            const auto same = q36::detail::tile_aligned_rewrite_checkpoint(in, 0);
            expect(same.has_value() && same->frontier == frontier && same->kind == kind,
                   "tile-less tier keeps the frontend's frontier");
            const auto out = q36::detail::tile_aligned_rewrite_checkpoint(in, kTile);
            if (frontier < kTile) {
                expect(!out.has_value(), "frontier below one tile keeps no checkpoint");
                continue;
            }
            if (!out.has_value()) {
                expect(false, "frontier of at least one tile keeps a checkpoint");
                continue;
            }
            expect(out->frontier % kTile == 0, "tile tier checkpoint lies on a tile boundary");
            expect(out->frontier <= frontier, "checkpoint never beyond the requested frontier");
            expect(frontier - out->frontier < kTile, "checkpoint loses less than one tile");
            expect(out->kind == kind, "kind preserved across alignment");
            const auto again = q36::detail::tile_aligned_rewrite_checkpoint(out, kTile);
            expect(again.has_value() && again->frontier == out->frontier,
                   "alignment is idempotent (plan and start agree)");
            if (frontier % kTile == 0) {
                expect(out->frontier == frontier, "an aligned frontier is kept as asked");
            }
        }
    }

    expect(q36::detail::checkpoint_alignment(512, 0) == 512, "tile-less tier cuts on the chunk");
    expect(q36::detail::checkpoint_alignment(512, 64) == 512, "KVarN tile (64) divides the 512 chunk");
    expect(q36::detail::checkpoint_alignment(0, 64) == 64, "no chunk known: the tile alone");
    expect(q36::detail::checkpoint_alignment(0, 0) == 0, "neither: no alignment (spec untouched)");
    expect(q36::detail::checkpoint_alignment(96, 64) == 192, "a chunk that is not a tile multiple: the least common multiple");
    const auto chunk_cut = q36::detail::tile_aligned_rewrite_checkpoint(
        spec(RewriteCheckpointKind::TurnClosure, 41091), q36::detail::checkpoint_alignment(512, 0));
    expect(chunk_cut.has_value() && chunk_cut->frontier == 40960, "41091 cuts to 40960 on a 512 chunk");
    expect(!q36::detail::tile_aligned_rewrite_checkpoint(spec(RewriteCheckpointKind::TurnClosure, 511),
                                                         q36::detail::checkpoint_alignment(512, 0)).has_value(),
           "a frontier inside the first chunk keeps no checkpoint (it cannot restore wrong)");
    for (std::uint32_t frontier = 1; frontier <= 3 * 512 + 1; ++frontier) {
        const auto out = q36::detail::tile_aligned_rewrite_checkpoint(spec(RewriteCheckpointKind::TurnClosure, frontier),
                                                                      q36::detail::checkpoint_alignment(512, 64));
        if (frontier < 512) { expect(!out.has_value(), "below one chunk: none"); continue; }
        expect(out.has_value() && out->frontier % 512 == 0 && out->frontier <= frontier && frontier - out->frontier < 512,
               "chunk alignment: on a chunk boundary, never past the frontier, loses less than one chunk");
    }
}

struct ChatModel {
    std::uint32_t ledger_end = 0;
    std::uint32_t checkpoint = 0;
};

std::uint32_t chat_model_turn(ChatModel& state, std::uint32_t prompt_end, std::uint32_t reply, bool apply_rule) {
    constexpr std::uint32_t kChunk = 512;
    constexpr std::uint32_t kOpener = 7;
    const std::uint32_t desired = prompt_end > kOpener ? (prompt_end - kOpener) / kChunk * kChunk : 0;
    const std::optional<std::uint32_t> want = desired != 0 ? std::optional<std::uint32_t>(desired) : std::nullopt;
    const std::optional<std::uint32_t> usable =
        state.checkpoint != 0 ? std::optional<std::uint32_t>(state.checkpoint) : std::nullopt;
    const bool restore = apply_rule && q36::detail::append_would_strand_checkpoint(want, state.ledger_end, usable, prompt_end);
    if (!want) {
        state.checkpoint = 0;
    } else if (restore) {
        state.checkpoint = desired;
    } else if (desired > state.ledger_end) {
        state.checkpoint = desired;
    }
    state.ledger_end = prompt_end + reply;
    return prompt_end - state.checkpoint;
}

void test_append_vs_restore() {
    using q36::detail::append_would_strand_checkpoint;
    const auto some = [](std::uint32_t v) { return std::optional<std::uint32_t>(v); };
    const std::optional<std::uint32_t> none;

    constexpr std::uint32_t kEnd = 11070;
    expect(!append_would_strand_checkpoint(none, 11000, some(10240), kEnd), "no checkpoint wanted: nothing to maintain, append");
    expect(!append_would_strand_checkpoint(some(10752), 11000, none, kEnd), "no usable checkpoint: a full reset would be worse, append");
    expect(!append_would_strand_checkpoint(some(10752), 11000, some(10752), kEnd), "the checkpoint already is the wanted boundary: append");
    expect(!append_would_strand_checkpoint(some(10752), 11000, some(11264), kEnd), "the checkpoint is beyond the wanted boundary: append");
    expect(!append_would_strand_checkpoint(some(11264), 11000, some(10240), kEnd), "the boundary lies past the append base: captured in the suffix, append");
    expect(!append_would_strand_checkpoint(some(11001), 11000, some(10240), kEnd), "one past the append base: still inside the suffix, append");
    expect(append_would_strand_checkpoint(some(11000), 11000, some(10240), kEnd), "boundary exactly at the append base: behind the live state, restore");
    expect(append_would_strand_checkpoint(some(10752), 11000, some(10240), kEnd), "boundary behind the live frontier, checkpoint behind it: restore");
    expect(append_would_strand_checkpoint(some(10752), 11000, some(10240), 11001), "one new token is enough to move the frontier: restore");
    expect(!append_would_strand_checkpoint(some(10752), 11000, some(10240), 11000), "an exact hit adds no staleness: append (nothing to replay for nothing)");
    expect(!append_would_strand_checkpoint(some(10752), 11000, some(10240), 10900), "a prompt shorter than the base is not an append at all: not stranded by this rule");
    expect(append_would_strand_checkpoint(some(512), 600, some(1), 700), "smallest case: restore");
    for (std::uint32_t desired = 0; desired <= 8; ++desired) {
        for (std::uint32_t base = 0; base <= 8; ++base) {
            for (std::uint32_t checkpoint = 0; checkpoint <= 8; ++checkpoint) {
                for (std::uint32_t prompt = 0; prompt <= 10; ++prompt) {
                    const auto want = desired != 0 ? some(desired) : none;
                    const auto have = checkpoint != 0 ? some(checkpoint) : none;
                    const bool expected = desired != 0 && checkpoint != 0 && checkpoint < desired && desired <= base && prompt > base;
                    expect(append_would_strand_checkpoint(want, base, have, prompt) == expected, "append_would_strand_checkpoint truth table");
                }
            }
        }
    }

    for (const bool apply_rule : {true, false}) {
        for (std::uint32_t seed = 1; seed <= 8; ++seed) {
            std::uint32_t rng = seed * 2654435761U;
            const auto next = [&rng](std::uint32_t lo, std::uint32_t hi) {
                rng = rng * 1664525U + 1013904223U;
                return lo + (rng >> 8) % (hi - lo + 1);
            };
            ChatModel state;
            std::uint32_t prompt = 8000 + next(0, 4000);
            state.checkpoint = (prompt - 7) / 512 * 512;
            state.ledger_end = prompt + next(20, 1500);
            std::uint32_t worst = 0;
            for (int turn = 2; turn <= 400; ++turn) {
                const std::uint32_t reply = next(20, 1500);
                prompt = state.ledger_end + next(20, 600);
                worst = std::max(worst, chat_model_turn(state, prompt, reply, apply_rule));
            }
            if (apply_rule) {
                expect(worst <= 512 + 7, "with the rule every turn leaves the checkpoint within one chunk and the opener of its prompt end");
            } else {
                expect(worst > 4096, "without the rule the chat drifts thousands of tokens from its checkpoint (the test has teeth)");
            }
        }
    }
}

}

int main() {
    test_topology();
    test_decoder_layout();
    test_round_layout();
    test_mtp_alignment();
    test_vision_control();
    test_prefix_identity();
    test_checkpoint_policy();
    test_append_vs_restore();
    if (failures != 0) {
        std::cerr << failures << " Qwen3.6 runtime mechanism checks failed\n";
        return 1;
    }
    std::cout << "Qwen3.6 runtime mechanism checks passed\n";
    return 0;
}
