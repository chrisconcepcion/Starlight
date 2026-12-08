#pragma once

#include "starlight/types.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace starlight::serve {

inline constexpr int kDefaultMaxTokens                    = 65536;
inline constexpr std::size_t kDefaultMaxRequestBytes      = 384ULL << 20;
inline constexpr std::size_t kDefaultResponseStoreRecords = 1024;
inline constexpr std::size_t kDefaultResponseStoreBytes   = 256ULL << 20;

struct ServeOptions {
    bool help_requested = false;
    std::string artifact_path;
    std::string host = "127.0.0.1";
    int port         = 8080;
    std::string api_key;
    std::string api_keys_file;
    std::string admin_key;
    std::optional<std::string> model_id_override;
    std::string request_log_jsonl;
    std::uint32_t max_context              = 8192;
    bool max_context_explicit              = false;
    KvCapacityPolicy kv_capacity           = KvCapacityPolicy::automatic();
    std::uint32_t max_concurrency          = 1;
    std::uint32_t max_pending_requests     = 16;
    std::uint32_t pending_timeout_ms       = 1800000;
    std::uint32_t tool_loop_chars          = 8192;
    std::uint32_t prefill_chunk            = 512;
    std::uint32_t log_stats_interval_ms    = 5000;
    std::size_t max_request_bytes          = kDefaultMaxRequestBytes;
    std::size_t media_cache_bytes          = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes           = kDefaultMediaLiveBytes;
    std::uint32_t media_preprocess_threads = 0;
    std::size_t response_store_max_records = kDefaultResponseStoreRecords;
    std::size_t response_store_max_bytes   = kDefaultResponseStoreBytes;
    int device                             = 0;
    std::vector<int> devices               = {0};
#if defined(STARLIGHT_USE_HIP)
    KvCacheStorage kv_cache                = KvCacheStorage::Int4Group64;
#else
    KvCacheStorage kv_cache                = KvCacheStorage::BFloat16;
#endif
    SpeculativeOptions speculative;
    std::filesystem::path dflash2_sidecar;
    bool enable_vision      = false;
#if defined(STARLIGHT_USE_HIP)
    bool embedding_host_mapped = true;
#else
    bool embedding_host_mapped = false;
#endif
    bool kv_host_tier                         = false;
    std::uint32_t kv_host_tier_pages          = 0;
    std::size_t kv_host_tier_headroom_bytes   = std::size_t{128} << 20;
    std::uint32_t vision_max_tokens = 2048;
    bool use_cuda_graph     = true;
    bool allow_prefix_reuse = true;
    bool enable_thinking =
        true;
    bool preserve_thinking = true;
    std::optional<ReasoningEffort> reasoning_effort;
    int default_max_tokens = kDefaultMaxTokens;
    bool enable_cors       = false;
    bool no_dashboard      = false;
    std::size_t history_limit     = 512;
    std::size_t history_max_bytes = 64ULL << 20;
    bool expose            = false;
    SamplingOverrides sampling_overrides;
    bool greedy = false;
    std::optional<float> spec_keep_p;
    bool lookup = false;
    bool prefix_cache = true;
    std::uint32_t prefix_cache_capacity = starlight::kPrefixCacheCapacityUnclamped;
    bool mb_prefix_cache = true;
    std::uint64_t host_kv_mib = 0;
    std::size_t host_state_slots = 8;
    std::uint32_t host_kv_min_pages = 1;
    std::uint32_t prefix_checkpoint_stride   = 4096;
    std::uint32_t prefix_checkpoint_host_mib = 8192;
    int cache_type_k_bits = 0;
    int cache_type_v_bits = 0;

    std::vector<std::string> startup_argv;
};

ServeOptions parse_serve_options(int argc, char** argv);
std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_id);
std::string serve_usage_text(const char* argv0);

}
