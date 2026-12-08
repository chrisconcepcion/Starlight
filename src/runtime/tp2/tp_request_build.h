#pragma once

#include "runtime/tp2/tp2_request.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

namespace starlight::runtime::tp2 {

struct TpRequestFacts {
    std::vector<int> prompt_ids;
    int max_tokens                = 0;
    std::uint32_t max_context     = 0;
    int mtp_k                     = 0;
    bool use_lookup               = false;
    bool prefix_cache             = false;
    SamplingOptions sampling;
    std::optional<std::uint32_t> rewrite_checkpoint_frontier;
    std::uint32_t cache_prefix_tokens = 0;
    std::shared_ptr<const starlight::targets::qwen3_6::PreparedPromptData> media;
    std::shared_ptr<const starlight::targets::qwen3_6::VisionControl> media_control;
    std::vector<int> ledger_tokens;
};

[[nodiscard]] inline TpRequestConfig build_request_config(TpRequestFacts&& f) {
    TpRequestConfig req;
    req.prompt_tokens               = std::move(f.prompt_ids);
    req.max_output_tokens           = f.max_tokens;
    req.max_context                 = static_cast<int>(f.max_context);
    req.mtp_k                       = f.mtp_k;
    req.use_lookup                  = f.use_lookup;
    req.prefix_cache                = f.prefix_cache;
    req.sampling                    = f.sampling;
    req.rewrite_checkpoint_frontier = f.rewrite_checkpoint_frontier;
    req.cache_prefix_tokens = f.cache_prefix_tokens;
    if (std::getenv("STARLIGHT_NO_FRONTIER")) { req.rewrite_checkpoint_frontier.reset(); }
    if (f.media) {
        if (std::getenv("STARLIGHT_TP2_MEDIA_PLAIN") != nullptr) { req.mtp_k = 0; }
        req.use_lookup    = false;
        req.media         = std::move(f.media);
        req.media_control = std::move(f.media_control);
        if (std::getenv("STARLIGHT_TP2_MEDIA_NOCACHE") != nullptr) {
            req.prefix_cache = false;
            req.rewrite_checkpoint_frontier.reset();
        } else {
            req.ledger_tokens = std::move(f.ledger_tokens);
        }
    }
    return req;
}

}
