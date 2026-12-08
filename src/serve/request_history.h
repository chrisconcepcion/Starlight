#pragma once

#include "serve/api_keys.h"
#include "serve/generation_service.h"
#include "serve/request.h"
#include "serve/request_log.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <list>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace starlight::serve {

inline constexpr std::size_t kDefaultHistoryLimit = 512;
inline constexpr std::size_t kDefaultHistoryMaxBytes = 64 * 1024 * 1024;
inline constexpr std::size_t kDefaultPreviewMaxBytes = 4096;

std::string truncate_utf8(std::string_view text, std::size_t max_bytes);

std::string extract_prompt_preview(const GenerationRequest& request,
                                   std::size_t max_bytes = kDefaultPreviewMaxBytes);

struct RequestHistoryEntry {
    std::uint64_t id = 0;
    std::uint64_t cursor = 0;
    std::uint64_t timestamp_ms = 0;
    std::string key_name;
    std::string protocol;
    std::string model;
    std::string prompt_preview;
    std::string response_preview;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    double prefill_tok_s = 0.0;
    double decode_tok_s = 0.0;
    double ttft_seconds = 0.0;
    double total_seconds = 0.0;
    std::string finish_reason;
    std::string status = "running";
    std::string error_message;

    [[nodiscard]] std::size_t estimated_bytes() const noexcept;
};

struct ServerSummary {
    std::string model;
    std::string host;
    int port = 0;
    std::uint64_t uptime_seconds = 0;
    std::uint32_t kv_capacity = 0;
    bool master_key_registered = false;
    std::size_t history_count = 0;
    std::size_t history_max_entries = 0;
    std::size_t history_bytes = 0;
    std::size_t history_max_bytes = 0;
    std::size_t active_keys_count = 0;
};

class RequestHistory {
public:
    explicit RequestHistory(std::size_t max_entries = kDefaultHistoryLimit,
                            std::size_t max_bytes = kDefaultHistoryMaxBytes);

    void record_start(const RequestLogContext& context);
    void record_done(const RequestLogContext& context, const GenerationOutcome& outcome);
    void record_error(const RequestLogContext& context, const std::string& message);
    void record_rejected(const RequestRejectionLogContext& context);

    [[nodiscard]] std::vector<RequestHistoryEntry> get_entries(
        std::optional<std::uint64_t> cursor = std::nullopt,
        std::size_t limit = 100) const;

    [[nodiscard]] std::size_t count() const;
    [[nodiscard]] std::size_t total_bytes() const;
    [[nodiscard]] std::uint64_t latest_cursor() const;

    void clear();

private:
    void evict_if_needed();

    std::size_t max_entries_;
    std::size_t max_bytes_;
    std::size_t total_bytes_ = 0;
    std::uint64_t next_cursor_ = 0;

    mutable std::mutex mutex_;
    std::list<RequestHistoryEntry> entries_;
    std::unordered_map<std::uint64_t, std::list<RequestHistoryEntry>::iterator> id_to_iter_;
};

std::string format_dashboard_entries_json(const std::vector<RequestHistoryEntry>& entries,
                                          std::uint64_t cursor);
std::string format_dashboard_keys_json(const std::vector<ApiKeyManager::KeyUsage>& keys);
std::string format_dashboard_summary_json(const ServerSummary& summary);

}
