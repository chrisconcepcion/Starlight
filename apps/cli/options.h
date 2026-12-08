#pragma once

#include "starlight/types.h"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace starlight::cli {

struct Options {
    bool help_requested = false;

    std::filesystem::path artifact_path;
    std::string prompt;
    std::filesystem::path messages_path;
    std::filesystem::path prompts_path;

#if defined(STARLIGHT_USE_HIP)
    std::uint32_t max_new        = 192;
#else
    std::uint32_t max_new        = 128;
#endif
    std::uint32_t max_context    = 2048;
    KvCapacityPolicy kv_capacity = KvCapacityPolicy::explicit_capacity(2048);
    std::uint32_t prefill_chunk  = 1024;
    int device                   = 0;

#if defined(STARLIGHT_USE_HIP)
    KvCacheStorage kv_cache = KvCacheStorage::Int4Group64;
#else
    KvCacheStorage kv_cache = KvCacheStorage::BFloat16;
#endif
    SpeculativeOptions speculative;
    std::filesystem::path dflash2_sidecar;
    bool enable_vision  = false;
#if defined(STARLIGHT_USE_HIP)
    bool embedding_host_mapped = true;
#else
    bool embedding_host_mapped = false;
#endif
    bool kv_host_tier          = false;
    std::uint32_t kv_host_tier_pages = 0;
    bool use_cuda_graph = true;

    bool raw_output      = false;
    bool print_token_ids = false;
    bool enable_thinking = true;
    std::optional<ReasoningEffort> reasoning_effort;

    std::vector<TokenId> stop_token_ids;
    std::vector<StopString> stop_strings;

    SamplingOverrides sampling;
    bool greedy = false;
};

[[nodiscard]] Options parse_options(int argc, char** argv);
[[nodiscard]] std::string usage_text(const char* argv0);

}
