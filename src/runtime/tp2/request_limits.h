#pragma once

#include "starlight/types.h"

#include <cstdint>
#include <string>

namespace starlight::runtime::tp2 {

struct RequestWindow {
    std::uint32_t kv_capacity = 0;
    std::uint32_t max_context = 0;
    bool pooled               = false;
};

inline constexpr int kDefaultOutputTokens = 512;

[[nodiscard]] inline std::string prompt_exceeds_error(std::uint32_t prompt_tokens, std::uint32_t limit, const char* what) {
    return "prepared prompt has " + std::to_string(prompt_tokens) + " tokens, exceeding TPEngine " + what + " " + std::to_string(limit);
}

inline void check_prompt_fits(const RequestWindow& w, std::uint32_t prompt_tokens) {
    if (prompt_tokens > w.kv_capacity) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded, prompt_exceeds_error(prompt_tokens, w.kv_capacity, "kv capacity"));
    }
}

[[nodiscard]] inline std::uint32_t effective_limit(const RequestWindow& w, std::uint32_t prompt_tokens) noexcept {
    return w.pooled ? w.kv_capacity : (prompt_tokens > w.max_context ? w.kv_capacity : w.max_context);
}

[[nodiscard]] inline int resolve_output_tokens(std::uint32_t requested) noexcept {
    return requested > 0 ? static_cast<int>(requested) : kDefaultOutputTokens;
}

inline void check_total_fits(const RequestWindow& w, std::uint32_t prompt_tokens, int max_tokens) {
    const std::uint32_t limit = effective_limit(w, prompt_tokens);
    const std::uint32_t total = prompt_tokens + static_cast<std::uint32_t>(max_tokens);
    if (total > limit) {
        throw RequestError(RequestErrorKind::ContextLengthExceeded,
                           "prompt tokens (" + std::to_string(prompt_tokens) + ") + max_tokens (" + std::to_string(max_tokens) + ") exceed " + (prompt_tokens > w.max_context ? "kv capacity " : "max_context ") +
                               std::to_string(limit));
    }
}

[[nodiscard]] inline starlight::ModelSamplingDefaults tp2_sampling_defaults() noexcept {
    starlight::SamplingPreset greedy;
    greedy.temperature       = 0.0F;
    greedy.top_k             = 0;
    greedy.top_p             = 1.0F;
    greedy.min_p             = 0.0F;
    greedy.presence_penalty  = 0.0F;
    greedy.frequency_penalty = 0.0F;
    starlight::ModelSamplingDefaults defaults;
    defaults.thinking     = greedy;
    defaults.non_thinking = greedy;
    return defaults;
}

inline void check_sampling(const ResolvedSamplingParameters& s) {
    if (s.temperature < 0.0f) { throw RequestError(RequestErrorKind::Unavailable, "temperature must be non-negative"); }
    if (s.top_k < 0) { throw RequestError(RequestErrorKind::Unavailable, "top_k must be non-negative"); }
    if (s.top_p <= 0.0f || s.top_p > 1.0f) { throw RequestError(RequestErrorKind::Unavailable, "top_p must be in (0, 1]"); }
    if (s.min_p < 0.0f || s.min_p >= 1.0f) { throw RequestError(RequestErrorKind::Unavailable, "min_p must be in [0, 1)"); }
}

}
