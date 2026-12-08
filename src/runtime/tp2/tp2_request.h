#pragma once

#include <barrier>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

namespace starlight::targets::qwen3_6 {
struct PreparedPromptData;
struct VisionControl;
}

namespace starlight::runtime::tp2 {

struct SamplingOptions {
    float temperature          = 0.0f;
    int top_k                  = 0;
    float top_p                = 1.0f;
    float min_p                = 0.0f;
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    unsigned long long seed    = 0;
};

struct TpRequestConfig {
    std::vector<int> prompt_tokens;
    int max_output_tokens = 512;
    int max_context = 8192;
    int mtp_k = 3;
    bool use_lookup = false;
    bool prefix_cache = true;
    bool noverify = false;
    bool fakeaccept = false;
    std::vector<int> stop_token_ids;
    SamplingOptions sampling;
    std::optional<std::uint32_t> rewrite_checkpoint_frontier;
    std::function<void(int done, int total)> prefill_progress;
    std::shared_ptr<const starlight::targets::qwen3_6::PreparedPromptData> media;
    std::shared_ptr<const starlight::targets::qwen3_6::VisionControl> media_control;
    std::vector<int> ledger_tokens;
    std::uint32_t cache_prefix_tokens = 0;
};

[[nodiscard]] inline const std::vector<int>& request_ledger(const TpRequestConfig& req) {
    return (req.media != nullptr && !req.ledger_tokens.empty()) ? req.ledger_tokens : req.prompt_tokens;
}

struct TpRequestState {
    TpRequestState(int k, int ranks);
    ~TpRequestState();

    TpRequestState(const TpRequestState&) = delete;
    TpRequestState& operator=(const TpRequestState&) = delete;

    int k = 3;
    int world_ranks = 0;
    std::vector<int*> accept_res_pinned;
    std::vector<int*> plain_tok_pinned;
};

}
