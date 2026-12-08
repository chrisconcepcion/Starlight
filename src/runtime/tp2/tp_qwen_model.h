#pragma once

#include "runtime/contract/types.h"
#include "runtime/tp2/limit_words.h"
#include "runtime/tp2/media_ledger.h"
#include "runtime/tp2/tp2_request.h"
#include "runtime/tp2/tp_lane_reports.h"
#include "runtime/tp2/tp_qwen_plan.h"
#include "runtime/tp2/tp_request_build.h"

#include <starlight/targets/qwen3_6/prepared_prompt.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace starlight::runtime::tp2 {

[[nodiscard]] inline std::vector<int> prompt_ledger_of(const starlight::targets::qwen3_6::PreparedPromptData& data, const std::vector<int>& ids) {
    std::vector<MediaLedgerItem> items;
    items.reserve(data.vision_items.size());
    for (const auto& item : data.vision_items) {
        MediaLedgerItem li;
        li.digest     = item.content_digest;
        li.modality   = static_cast<std::uint8_t>(item.modality);
        li.grid_t     = static_cast<std::int32_t>(item.grid.temporal);
        li.grid_h     = static_cast<std::int32_t>(item.grid.height);
        li.grid_w     = static_cast<std::int32_t>(item.grid.width);
        li.timestamps = item.timestamps;
        for (const auto& span : item.token_spans) { li.spans.emplace_back(span.begin, span.count); }
        items.push_back(std::move(li));
    }
    return media_ledger_tokens(ids, items);
}

[[nodiscard]] inline TpPromptFacts prompt_facts_of(const starlight::targets::qwen3_6::PreparedPromptData& data) {
    TpPromptFacts f;
    f.ids.assign(data.token_ids.begin(), data.token_ids.end());
    f.has_media = data.has_media();
    if (f.has_media) {
        f.media  = std::make_shared<const starlight::targets::qwen3_6::PreparedPromptData>(data);
        f.ledger = prompt_ledger_of(data, f.ids);
    }
    if (data.identity.rewrite_checkpoint.has_value()) { f.rewrite_frontier = data.identity.rewrite_checkpoint->frontier; }
    f.stable_prefix_tokens = data.identity.stable_prefix_tokens;
    return f;
}

[[nodiscard]] inline bool repair_cut_is_dropped(bool kvarn_keeps_whole, const std::optional<std::uint32_t>& stable_prefix_tokens, std::size_t prompt_tokens) noexcept {
    return kvarn_keeps_whole && stable_prefix_tokens.has_value() && *stable_prefix_tokens > 0 && *stable_prefix_tokens < prompt_tokens;
}

struct TpQwenModelHooks {
    std::function<MemorySummary()> memory;
    std::function<void()> reset_peaks;
    std::function<void(const std::string&)> say;
    std::function<std::shared_ptr<const starlight::targets::qwen3_6::VisionControl>(const starlight::targets::qwen3_6::PreparedPromptData&)> media_control;
};

template <class PreparedPrompt, class Reader>
class TpQwenModelOf {
public:
    TpQwenModelOf(TpQwenPlanner planner, TpLaneReports& reports, TpQwenModelHooks hooks) : planner_(std::move(planner)), reports_(reports), hooks_(std::move(hooks)) {}

    TpQwenModelOf(const TpQwenModelOf&)            = delete;
    TpQwenModelOf& operator=(const TpQwenModelOf&) = delete;

    [[nodiscard]] TpQwenPlan plan_base(const PreparedPrompt& prompt, const ResolvedExecutionOptions& options) {
        TpPromptFacts facts = Reader::facts(prompt);
        if (facts.has_media) {
            if (!hooks_.media_control || facts.media == nullptr) { throw RequestError(RequestErrorKind::Unavailable, "this start does not take pictures"); }
            facts.media_control = hooks_.media_control(*facts.media);
        }
        TpQwenPlan plan = planner_.base(facts, options);
        if (hooks_.say && repair_cut_is_dropped(planner_.kvarn_keeps_whole, facts.stable_prefix_tokens, facts.ids.size())) { hooks_.say(limit_repair_whole_line()); }
        return plan;
    }

    [[nodiscard]] TpQwenPlan plan_lane(std::uint32_t lane, const PreparedPrompt&, const TpQwenPlan& base) { return planner_.for_lane(lane, base); }

    [[nodiscard]] std::shared_ptr<void> begin_payload(PreparedPrompt&&, TpQwenPlan&& plan) {
        TpRequestConfig request = build_request_config(TpQwenPlanner::request_facts(plan));
        if (request.mtp_k > 0) { request.use_lookup = false; }
        request.rewrite_checkpoint_frontier.reset();
        return std::make_shared<TpRequestConfig>(std::move(request));
    }

    [[nodiscard]] GenerationTimings timings(std::uint32_t lane) const noexcept { return reports_.timings(lane); }
    [[nodiscard]] SpeculativeStats stats(std::uint32_t lane) const noexcept { return reports_.stats(lane); }

    [[nodiscard]] MemorySummary memory_summary() const noexcept {
        try {
            return hooks_.memory ? hooks_.memory() : MemorySummary{};
        } catch (...) {
            return MemorySummary{};
        }
    }
    void reset_memory_peaks() noexcept {
        try {
            if (hooks_.reset_peaks) { hooks_.reset_peaks(); }
        } catch (...) {
        }
    }

private:
    TpQwenPlanner planner_;
    TpLaneReports& reports_;
    TpQwenModelHooks hooks_;
};

}
