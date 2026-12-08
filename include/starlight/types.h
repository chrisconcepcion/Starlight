#pragma once

#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace starlight {

using TokenId = std::int32_t;

inline constexpr std::uint32_t kMaximumConcurrency = 8;
inline constexpr std::size_t kMaximumPromptMediaBytes = 256ULL << 20;
inline constexpr std::size_t kDefaultMediaCacheBytes  = 1ULL << 30;
inline constexpr std::size_t kDefaultMediaLiveBytes   = 2ULL << 30;

enum class KvCacheStorage : std::uint8_t {
    BFloat16,
    Int8Group64,
    KvarnK4V2,
    Int4Group64,
    KvarnK5V4,
    KvarnK4V4,
    KvarnK3V3,
    Nvfp4Group16,
};

struct KvarnTierWidths {
    int k_bits;
    int v_bits;
};

[[nodiscard]] inline constexpr std::optional<KvarnTierWidths>
kvarn_tier_widths(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::KvarnK4V2: return KvarnTierWidths{4, 2};
    case KvCacheStorage::KvarnK5V4: return KvarnTierWidths{5, 4};
    case KvCacheStorage::KvarnK4V4: return KvarnTierWidths{4, 4};
    case KvCacheStorage::KvarnK3V3: return KvarnTierWidths{3, 3};
    default:                        return std::nullopt;
    }
}

[[nodiscard]] inline constexpr bool is_kvarn_storage(KvCacheStorage storage) noexcept {
    return kvarn_tier_widths(storage).has_value();
}

[[nodiscard]] inline std::optional<KvCacheStorage> kv_cache_from_name(std::string_view name) {
    std::string v;
    v.reserve(name.size());
    for (const char ch : name) {
        v.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (v == "bf16") { return KvCacheStorage::BFloat16; }
    if (v == "int8" || v == "i8" || v == "q8" || v == "q8_0") { return KvCacheStorage::Int8Group64; }
    if (v == "kvarn" || v == "kvarn_k4v2" || v == "k4v2") { return KvCacheStorage::KvarnK4V2; }
    if (v == "int4" || v == "i4" || v == "q4" || v == "q4_0") { return KvCacheStorage::Int4Group64; }
    if (v == "kvarn_k5v4" || v == "k5v4") { return KvCacheStorage::KvarnK5V4; }
    if (v == "kvarn_k4v4" || v == "k4v4") { return KvCacheStorage::KvarnK4V4; }
    if (v == "kvarn_k3v3" || v == "k3v3") { return KvCacheStorage::KvarnK3V3; }
    if (v == "nvfp4") { return KvCacheStorage::Nvfp4Group16; }
    return std::nullopt;
}

[[nodiscard]] inline constexpr const char* kv_cache_storage_name(KvCacheStorage storage) noexcept {
    switch (storage) {
    case KvCacheStorage::BFloat16:    return "bf16";
    case KvCacheStorage::Int8Group64: return "int8";
    case KvCacheStorage::KvarnK4V2:   return "kvarn_k4v2";
    case KvCacheStorage::Int4Group64: return "q4_0";
    case KvCacheStorage::KvarnK5V4:   return "kvarn_k5v4";
    case KvCacheStorage::KvarnK4V4:   return "kvarn_k4v4";
    case KvCacheStorage::KvarnK3V3:   return "kvarn_k3v3";
    case KvCacheStorage::Nvfp4Group16: return "nvfp4";
    }
    return "?";
}

[[nodiscard]] inline constexpr bool is_registered_kvarn_widths(int k_bits, int v_bits) noexcept {
    return (k_bits == 4 && v_bits == 2) || (k_bits == 5 && v_bits == 4) ||
           (k_bits == 4 && v_bits == 4) || (k_bits == 3 && v_bits == 3);
}

enum class KvCapacityMode : std::uint8_t {
    Explicit,
    Automatic,
};

inline constexpr std::size_t kDefaultKvCapacityHeadroomBytes = 1024ULL * 1024ULL * 1024ULL;

struct KvCapacityPolicy {
    KvCapacityMode mode                  = KvCapacityMode::Explicit;
    std::uint32_t explicit_tokens        = 2048;
    std::size_t automatic_headroom_bytes = 0;

    [[nodiscard]] static constexpr KvCapacityPolicy
    explicit_capacity(std::uint32_t tokens) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Explicit, tokens, 0};
    }

    [[nodiscard]] static constexpr KvCapacityPolicy
    automatic(std::size_t headroom_bytes = kDefaultKvCapacityHeadroomBytes) noexcept {
        return KvCapacityPolicy{KvCapacityMode::Automatic, 0, headroom_bytes};
    }
};

enum class ProposalHead : std::uint8_t {
    Full,
    Optimized,
};

enum class SpeculativeBackend : std::uint8_t {
    None,
    Mtp,
    DFlash,
    DFlash2,
};

struct SpeculativeOptions {
    SpeculativeBackend backend = SpeculativeBackend::None;
    std::uint32_t draft_tokens = 0;
    ProposalHead proposal_head = ProposalHead::Full;
    bool mtp_adaptive = false;
    std::uint32_t mtp_draft_max = 12;
    std::uint32_t mtp_draft_min_adaptive = 3;
    bool mtp_ngram_mod = false;
    std::uint32_t ngram_mod_n_min = 48;
    std::uint32_t ngram_mod_n_max = 64;
    std::string ngram_mod_seed;
};

struct LoadProgress {
    std::function<void(std::string_view phase, std::uint64_t done, std::uint64_t total)> callback;
};

inline constexpr std::uint32_t kPrefixCacheCapacityUnclamped = 0x7fffffffu;

struct EngineOptions {
    std::filesystem::path artifact_path;
    int device                         = 0;
    std::vector<int> devices           = {0};
    std::uint32_t max_context          = 2048;
    bool max_context_explicit          = false;
    KvCapacityPolicy kv_capacity       = KvCapacityPolicy::explicit_capacity(2048);
    std::uint32_t max_concurrency      = 1;
    std::uint32_t max_pending_requests = 16;
    std::uint32_t pending_timeout_ms   = 30000;
    std::uint32_t prefill_chunk        = 1024;
#if defined(STARLIGHT_USE_HIP)
    KvCacheStorage kv_cache            = KvCacheStorage::Int4Group64;
#else
    KvCacheStorage kv_cache            = KvCacheStorage::BFloat16;
#endif
    SpeculativeOptions speculative;
    std::filesystem::path dflash2_sidecar;
    std::size_t media_cache_bytes = kDefaultMediaCacheBytes;
    std::size_t media_live_bytes  = kDefaultMediaLiveBytes;
    std::uint32_t vision_max_tokens = 2048;
    std::uint32_t media_preprocess_threads = 0;
    bool enable_vision                     = false;
    bool embedding_host_mapped             = false;
    bool kv_host_tier                      = false;
    std::uint32_t kv_host_tier_pages       = 0;
    std::size_t kv_host_tier_headroom_bytes = std::size_t{128} << 20;
    bool use_cuda_graph                    = true;
    bool lookup                            = false;
    bool prefix_cache                      = true;
    std::uint32_t prefix_cache_capacity    = kPrefixCacheCapacityUnclamped;
    bool mb_prefix_cache = true;
    std::uint64_t host_kv_mib = 0;
    std::size_t host_state_slots = 8;
    std::uint32_t host_kv_min_pages = 1;
    std::uint32_t prefix_checkpoint_stride   = 0;
    std::uint32_t prefix_checkpoint_host_mib = 8192;
    int cache_type_k_bits                  = 0;
    int cache_type_v_bits                  = 0;
    LoadProgress load_progress;
};

enum class SamplingMode : std::uint8_t {
    Thinking,
    NonThinking,
};

struct SamplingPreset {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
};

struct ModelSamplingDefaults {
    SamplingPreset thinking;
    SamplingPreset non_thinking;

    [[nodiscard]] constexpr const SamplingPreset& for_mode(SamplingMode mode) const noexcept {
        return mode == SamplingMode::Thinking ? thinking : non_thinking;
    }
};

struct SamplingOverrides {
    std::optional<float> temperature;
    std::optional<std::int32_t> top_k;
    std::optional<float> top_p;
    std::optional<float> min_p;
    std::optional<float> presence_penalty;
    std::optional<float> frequency_penalty;
    std::optional<std::uint64_t> seed;
};

struct ResolvedSamplingParameters {
    float temperature       = 0.0F;
    std::int32_t top_k      = 0;
    float top_p             = 1.0F;
    float min_p             = 0.0F;
    float presence_penalty  = 0.0F;
    float frequency_penalty = 0.0F;
    std::uint64_t seed      = 0;
};

enum class OutputChannel : std::uint8_t {
    Content,
    Reasoning,
};

struct StopString {
    std::string text;
    OutputChannel channel  = OutputChannel::Content;
    bool include_in_output = false;
};

struct StopPolicy {
    std::vector<TokenId> token_ids;
    std::vector<StopString> strings;
    bool include_model_defaults = true;
    bool publish_stop_token     = false;
};

struct ExecutionOptions {
    SamplingOverrides sampling;
    std::uint32_t requested_output_tokens = 0;
    bool allow_prefix_reuse               = true;
    bool lookup                           = false;
};

struct OutputOptions {
    bool raw                     = false;
    bool preserve_special_tokens = false;
};

struct GenerationProgress {
    bool prefill        = false;
    std::uint32_t phase_done  = 0;
    std::uint32_t phase_total = 0;
};

struct RequestOptions {
    ExecutionOptions execution;
    StopPolicy stop;
    OutputOptions output;
    std::function<void(const GenerationProgress&)> progress;
};

enum class MediaKind : std::uint8_t {
    Image,
    Video,
};

struct OwnedMedia {
    MediaKind kind = MediaKind::Image;
    std::vector<std::uint8_t> bytes;
    std::string media_type;
    std::string source_name;
};

struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct GeneratedToolCall {
    std::string name;
    std::string arguments_json;
};

enum class ImageResizePolicy : std::uint8_t {
    Downsize,
    RejectOversized,
};

enum class PromptContinuationMode : std::uint8_t {
    NewAssistantTurn,
    ContinueFinalAssistant,
};

enum class PromptCacheMarkerKind : std::uint8_t {
    SharedStablePrefix,
    PrivateLongAnchor,
};

enum class SharedCandidateEvidence : std::uint8_t {
    None               = 0,
    ExplicitBoundary   = 1U << 0U,
    RequestedAutomatic = 1U << 1U,
    DefaultAutomatic   = 1U << 2U,
    EngineStructural   = 1U << 3U,
    EngineObserved     = 1U << 4U,
};

[[nodiscard]] constexpr SharedCandidateEvidence operator|(SharedCandidateEvidence left,
                                                          SharedCandidateEvidence right) noexcept {
    return static_cast<SharedCandidateEvidence>(static_cast<std::uint8_t>(left) |
                                                static_cast<std::uint8_t>(right));
}

constexpr SharedCandidateEvidence& operator|=(SharedCandidateEvidence& left,
                                              SharedCandidateEvidence right) noexcept {
    left = left | right;
    return left;
}

[[nodiscard]] constexpr bool has_shared_candidate_evidence(SharedCandidateEvidence value,
                                                           SharedCandidateEvidence evidence) {
    return (static_cast<std::uint8_t>(value) & static_cast<std::uint8_t>(evidence)) != 0;
}

enum class PromptCacheMarkerLocation : std::uint8_t {
    MessageBoundary,
    MessagePartBoundary,
    LeadingInstructionBoundary,
    ToolBoundary,
};

struct PromptCacheMarker {
    std::uint32_t after_message_count  = 0;
    PromptCacheMarkerKind kind         = PromptCacheMarkerKind::SharedStablePrefix;
    SharedCandidateEvidence evidence   = SharedCandidateEvidence::ExplicitBoundary;
    PromptCacheMarkerLocation location = PromptCacheMarkerLocation::MessageBoundary;
    std::uint32_t leading_instruction_bytes = 0;
    std::uint32_t after_tool_count          = 0;
    std::uint32_t after_message_part_count = 0;

    [[nodiscard]] friend constexpr bool operator==(PromptCacheMarker,
                                                   PromptCacheMarker) noexcept = default;
};

enum class ChatRole : std::uint8_t {
    System,
    Developer,
    User,
    Assistant,
    Tool,
};

enum class MessagePartKind : std::uint8_t {
    Text,
    Media,
};

struct MessagePart {
    MessagePartKind kind = MessagePartKind::Text;
    std::string text;
    OwnedMedia media;
};

struct ChatMessage {
    ChatRole role = ChatRole::User;
    std::vector<MessagePart> parts;
    std::string reasoning_content;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

enum class ReasoningEffort : std::uint8_t {
    Low,
    Medium,
    XHigh,
};

struct ReasoningEffortCapabilities {
    bool low    = false;
    bool medium = false;
    bool xhigh  = false;
    std::optional<ReasoningEffort> default_effort;

    [[nodiscard]] constexpr bool supports(ReasoningEffort effort) const noexcept {
        switch (effort) {
        case ReasoningEffort::Low:
            return low;
        case ReasoningEffort::Medium:
            return medium;
        case ReasoningEffort::XHigh:
            return xhigh;
        }
        return false;
    }
};

struct PromptCapabilities {
    bool enable_thinking = false;
    ReasoningEffortCapabilities reasoning_effort;
};

struct PromptOptions {
    bool add_generation_prompt = true;
    PromptContinuationMode continuation = PromptContinuationMode::NewAssistantTurn;
    bool enable_thinking       = true;
    std::optional<ReasoningEffort> reasoning_effort;
    bool preserve_thinking = false;
    bool add_vision_id     = false;
    std::vector<std::string> tool_jsons;
    std::optional<std::uint32_t> cache_prefix_messages;
};

struct PromptInput {
    std::vector<ChatMessage> messages;
    PromptOptions options;
};

enum class RequestErrorKind : std::uint8_t {
    ContextLengthExceeded,
    MediaBudgetExceeded,
    Overloaded,
    QueueTimeout,
    Cancelled,
    Unavailable,
    CapacityRefusal,
};

class RequestError final : public std::invalid_argument {
public:
    RequestError(RequestErrorKind kind, std::string message)
        : std::invalid_argument(std::move(message)), kind_(kind) {}

    [[nodiscard]] RequestErrorKind kind() const noexcept { return kind_; }

private:
    RequestErrorKind kind_;
};

struct PromptSummary {
    std::uint32_t prompt_tokens = 0;
    bool has_media              = false;
};

struct PromptPreparationStats {
    double seconds                       = 0.0;
    double media_preprocess_seconds      = 0.0;
    double media_preprocess_work_seconds = 0.0;
    double tokenize_seconds              = 0.0;
    std::size_t media_items              = 0;
    std::size_t media_bytes              = 0;
    std::uint64_t raw_patches            = 0;
    std::uint64_t vision_tokens          = 0;
    std::size_t patch_bytes              = 0;
    std::size_t media_cache_hits         = 0;
    std::size_t media_cache_misses       = 0;
    std::size_t media_singleflight_waits = 0;
    std::size_t built_patch_bytes        = 0;
    std::size_t reused_patch_bytes       = 0;
};

struct MediaCacheSummary {
    std::size_t capacity_bytes       = 0;
    std::size_t live_capacity_bytes  = 0;
    std::size_t retained_bytes       = 0;
    std::size_t live_bytes           = 0;
    std::size_t entries              = 0;
    std::size_t inflight             = 0;
    std::size_t queued_tasks         = 0;
    std::size_t active_tasks         = 0;
    std::uint32_t preprocess_threads = 0;
    std::uint64_t hits               = 0;
    std::uint64_t misses             = 0;
    std::uint64_t singleflight_waits = 0;
    std::uint64_t evictions          = 0;
    std::uint64_t oversize_bypasses  = 0;
};

enum class FinishReason : std::uint8_t {
    None,
    OutputLimit,
    ContextCapacity,
    StopToken,
    StopString,
    Cancelled,
};

struct OutputDelta {
    OutputChannel channel = OutputChannel::Content;
    std::string text;
};

class OutputSink {
public:
    virtual ~OutputSink()                   = default;
    virtual void publish(OutputDelta delta) = 0;
};

class CancellationView {
public:
    CancellationView() = default;
    explicit CancellationView(std::function<bool()> requested);

    [[nodiscard]] bool requested() const;

private:
    std::function<bool()> requested_;
};

struct PreparationControl {
    std::chrono::steady_clock::time_point deadline;
    CancellationView cancellation;
};

struct GenerationTimings {
    double prepare_seconds     = 0.0;
    double first_token_seconds = 0.0;
    double vision_seconds      = 0.0;
    double prefill_seconds     = 0.0;
    double decode_seconds      = 0.0;
    double total_seconds       = 0.0;
};

struct SpeculativeStats {
    SpeculativeBackend backend    = SpeculativeBackend::None;
    bool enabled                  = false;
    std::uint32_t draft_window    = 0;
    std::uint64_t rounds          = 0;
    std::uint64_t drafted_tokens  = 0;
    std::uint64_t accepted_tokens = 0;
    std::uint64_t fallback_steps  = 0;
    std::vector<std::uint64_t> accepted_per_position;
    std::uint64_t proposed_tokens = 0;
};

enum class PrefixReusePath : std::uint8_t {
    FullReset,
    AppendAtFrontier,
    RestoreTurnCheckpoint,
    RestoreResponseCheckpoint,
    RestoreLaneCache,
    RestoreHostCheckpoint,
};

struct GenerationResult {
    PromptSummary prompt;
    std::vector<TokenId> generated_token_ids;
    std::string content;
    std::string reasoning;
    std::uint32_t reasoning_tokens     = 0;
    FinishReason finish_reason         = FinishReason::None;
    std::uint32_t reused_prompt_tokens = 0;
    PrefixReusePath prefix_reuse_path  = PrefixReusePath::FullReset;
    GenerationTimings timings;
    SpeculativeStats speculative;
};

struct ArenaMemorySummary {
    std::size_t capacity_bytes  = 0;
    std::size_t used_bytes      = 0;
    std::size_t peak_used_bytes = 0;
};

struct MemorySummary {
    int device                                = 0;
    std::uint32_t max_context                 = 0;
    KvCapacityMode kv_capacity_mode           = KvCapacityMode::Explicit;
    std::uint32_t kv_capacity                 = 0;
    std::uint32_t kv_capacity_page_groups     = 0;
    std::uint32_t kv_capacity_max_page_groups = 0;
    std::uint32_t kv_host_page_groups         = 0;
    std::size_t kv_host_bytes                 = 0;
    KvCacheStorage kv_cache                   = KvCacheStorage::BFloat16;
    KvCapacityMode kv_capacity_effective_mode = KvCapacityMode::Explicit;
    bool kv_capacity_mode_rewritten           = false;
    ArenaMemorySummary weights;
    ArenaMemorySummary sequence;
    ArenaMemorySummary workspace;
    ArenaMemorySummary request_transient;
    std::size_t minimum_runtime_reservation_bytes = 0;
    std::size_t kv_capacity_increment_bytes       = 0;
    std::size_t runtime_reservation_bytes         = 0;
    std::size_t available_after_weights_bytes     = 0;
    std::size_t available_after_startup_bytes     = 0;
    std::size_t kv_capacity_headroom_bytes        = 0;
    std::size_t planned_slack_bytes               = 0;
    std::size_t workspace_logical_peak_bytes      = 0;
    std::size_t cuda_graph_allowance_bytes        = 0;
    std::size_t cuda_graph_observed_bytes         = 0;
    std::size_t kv_payload_bytes                  = 0;
};

struct RuntimeStats {
    std::uint64_t computed_prefill_tokens = 0;
    std::uint64_t committed_decode_tokens = 0;
    std::uint64_t decode_rounds         = 0;
    std::uint64_t decode_row_rounds     = 0;
    std::uint32_t running_requests      = 0;
    std::uint32_t prefilling_requests   = 0;
    std::uint32_t decode_ready_requests = 0;
    std::uint32_t waiting_requests      = 0;
    std::uint64_t context_tokens = 0;
    std::uint64_t host_kv_occupied_bytes = 0;
    std::uint64_t host_kv_capacity_bytes = 0;
    std::uint32_t host_kv_entries        = 0;
    std::uint32_t host_kv_max_entries    = 0;
    std::uint64_t host_kv_parks            = 0;
    std::uint64_t host_kv_restores         = 0;
    std::uint64_t host_kv_evictions        = 0;
    std::uint64_t host_kv_restore_failures = 0;
};

struct LoadSummary {
    std::string target;
    std::string model_id;
    std::string weights_id;
    double load_seconds                = 0.0;
    double upload_seconds              = 0.0;
    std::uint64_t artifact_bytes_read  = 0;
    std::uint64_t host_to_device_bytes = 0;
    std::uint64_t peak_staging_bytes   = 0;
    std::uint64_t host_mapped_bytes    = 0;
    std::size_t tensor_count           = 0;
    std::size_t resource_count         = 0;
    std::string format_tally;
    std::vector<std::string> consumed_provenance;
};

}
