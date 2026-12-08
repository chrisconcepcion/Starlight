#pragma once

#include "runtime/contract/types.h"
#include "runtime/engine/kv_pool_admission.h"
#include "runtime/tp2/request_limits.h"
#include "runtime/tp2/cache_cut.h"
#include "runtime/tp2/tp_lane_mirror.h"
#include "runtime/tp2/tp_request_build.h"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace starlight::runtime::tp2 {

struct TpPromptFacts {
    std::vector<int> ids;
    bool has_media = false;
    std::optional<std::uint32_t> rewrite_frontier;
    std::optional<std::uint32_t> stable_prefix_tokens;
    std::vector<int> ledger;
    std::shared_ptr<const starlight::targets::qwen3_6::PreparedPromptData> media;
    std::shared_ptr<const starlight::targets::qwen3_6::VisionControl> media_control;
};

struct TpQwenPlan {
    RequestPlanSummary value;
    std::shared_ptr<const std::vector<int>> ids;
    int max_tokens                 = 0;
    std::uint32_t max_context      = 0;
    bool reuse_allowed             = true;
    SamplingOptions sampling;
    std::optional<std::uint32_t> rewrite_frontier;
    std::uint32_t cache_prefix_tokens = 0;
    bool use_lookup                = false;
    int mtp_k                      = 0;
    std::optional<std::uint32_t> lane;
    std::shared_ptr<const std::vector<int>> ledger;
    std::shared_ptr<const starlight::targets::qwen3_6::PreparedPromptData> media;
    std::shared_ptr<const starlight::targets::qwen3_6::VisionControl> media_control;
    [[nodiscard]] const RequestPlanSummary& summary() const noexcept { return value; }
    [[nodiscard]] const std::vector<int>& key() const noexcept { return ledger != nullptr ? *ledger : *ids; }
};

struct TpQwenPlanner {
    RequestWindow window;
    std::function<KvLanePages(std::size_t prompt_tokens, int max_tokens, std::uint32_t max_context)> pages;
    const TpLaneMirror* mirror = nullptr;
    bool server_keeps_chats    = true;
    std::uint32_t read_chunk   = 2048;
    bool kvarn_keeps_whole     = false;
    bool use_lookup            = false;
    int mtp_k                  = 0;

    [[nodiscard]] TpQwenPlan base(const TpPromptFacts& prompt, const ResolvedExecutionOptions& options) const {
        if (prompt.has_media && (prompt.media == nullptr || prompt.media_control == nullptr || prompt.ledger.size() != prompt.ids.size())) {
            throw RequestError(RequestErrorKind::Unavailable, "a request with pictures reached its plan without its pictures, their control or their ledger");
        }
        const std::uint32_t prompt_tokens = static_cast<std::uint32_t>(prompt.ids.size());
        check_prompt_fits(window, prompt_tokens);
        const int asked_tokens = resolve_output_tokens(options.requested_output_tokens);
        check_total_fits(window, prompt_tokens, asked_tokens);
        check_sampling(options.sampling);
        const std::uint32_t limit = effective_limit(window, prompt_tokens);
        int max_tokens            = asked_tokens;
        if (mtp_k > 0) {
            const long long room = static_cast<long long>(limit) - static_cast<long long>(prompt_tokens) - (static_cast<long long>(mtp_k) + 1);
            if (room < max_tokens) { max_tokens = static_cast<int>(room < 1 ? 1 : room); }
        }

        TpQwenPlan plan;
        plan.ids                 = std::make_shared<const std::vector<int>>(prompt.ids);
        if (prompt.has_media) {
            plan.ledger        = std::make_shared<const std::vector<int>>(prompt.ledger);
            plan.media         = prompt.media;
            plan.media_control = prompt.media_control;
        }
        plan.max_tokens          = max_tokens;
        plan.max_context         = limit;
        plan.reuse_allowed       = options.allow_prefix_reuse && server_keeps_chats;
        plan.sampling            = SamplingOptions{
            .temperature       = options.sampling.temperature,
            .top_k             = options.sampling.top_k,
            .top_p             = options.sampling.top_p,
            .min_p             = options.sampling.min_p,
            .presence_penalty  = options.sampling.presence_penalty,
            .frequency_penalty = options.sampling.frequency_penalty,
            .seed              = options.sampling.seed,
        };
        plan.rewrite_frontier    = prompt.rewrite_frontier;
        plan.cache_prefix_tokens = cut_request_cache_prefix(prompt.stable_prefix_tokens, prompt.ids.size(), kvarn_keeps_whole);
        plan.use_lookup          = use_lookup;
        plan.mtp_k               = mtp_k;
        RequestPlanSummary& s    = plan.value;
        s.prompt_tokens          = prompt_tokens;
        s.requested_output_tokens = options.requested_output_tokens;
        s.effective_output_tokens = static_cast<std::uint32_t>(max_tokens);
        s.effective_limit_reason  = FinishReason::OutputLimit;
        s.transient_bytes         = 0;
        s.transient_alignment     = 1;
        const KvLanePages pages_held = pages ? pages(prompt.ids.size(), max_tokens, plan.max_context) : KvLanePages{};
        s.admission               = AdmissionResources{1, pages_held.text, pages_held.backend};
        s.service_work_quanta     = work_quanta(prompt_tokens, static_cast<std::uint32_t>(max_tokens));
        return plan;
    }

    [[nodiscard]] TpQwenPlan for_lane(std::uint32_t lane, const TpQwenPlan& base_plan) const {
        TpQwenPlan plan = base_plan;
        plan.lane       = lane;
        std::uint32_t reusable = 0;
        if (base_plan.reuse_allowed && mirror != nullptr && base_plan.ids != nullptr && plan.value.prompt_tokens > 0) {
            reusable = std::min<std::uint32_t>(mirror->claim(lane, base_plan.key()), plan.value.prompt_tokens - 1U);
        }
        plan.value.reusable_prompt_tokens = reusable;
        plan.value.service_work_quanta    = work_quanta(plan.value.prompt_tokens, plan.value.effective_output_tokens);
        return plan;
    }

    [[nodiscard]] static TpRequestFacts request_facts(const TpQwenPlan& plan) {
        TpRequestFacts f;
        if (plan.ids != nullptr) { f.prompt_ids = *plan.ids; }
        f.max_tokens                    = plan.max_tokens;
        f.max_context                   = plan.max_context;
        f.mtp_k                         = plan.mtp_k;
        f.use_lookup                    = plan.use_lookup;
        f.prefix_cache                  = plan.reuse_allowed;
        f.sampling                      = plan.sampling;
        f.rewrite_checkpoint_frontier   = plan.rewrite_frontier;
        f.cache_prefix_tokens           = plan.cache_prefix_tokens;
        if (plan.media != nullptr) {
            f.media        = plan.media;
            f.media_control = plan.media_control;
            if (plan.ledger != nullptr) { f.ledger_tokens = *plan.ledger; }
        }
        return f;
    }

private:
    [[nodiscard]] std::uint64_t work_quanta(std::uint32_t prompt_tokens, std::uint32_t words) const noexcept {
        const std::uint32_t chunk = std::max<std::uint32_t>(1U, read_chunk);
        const std::uint64_t read_steps = std::max<std::uint64_t>(1U, (static_cast<std::uint64_t>(prompt_tokens) + chunk - 1U) / chunk);
        return 1U + read_steps + words;
    }
};

}
