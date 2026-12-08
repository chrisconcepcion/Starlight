#include "serve/request_history.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <iterator>

namespace starlight::serve {

std::string truncate_utf8(std::string_view text, std::size_t max_bytes) {
    if (text.size() <= max_bytes) {
        return std::string(text);
    }
    std::size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(text[cut]) & 0xC0) == 0x80) {
        --cut;
    }
    if (cut < text.size()) {
        unsigned char lead = static_cast<unsigned char>(text[cut]);
        std::size_t cp_len = 1;
        if ((lead & 0x80) == 0) {
            cp_len = 1;
        } else if ((lead & 0xE0) == 0xC0) {
            cp_len = 2;
        } else if ((lead & 0xF0) == 0xE0) {
            cp_len = 3;
        } else if ((lead & 0xF8) == 0xF0) {
            cp_len = 4;
        }

        if (cut + cp_len <= max_bytes) {
            cut += cp_len;
        }
    }

    std::size_t remaining_chars = 0;
    for (std::size_t i = cut; i < text.size(); ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80) {
            ++remaining_chars;
        }
    }
    std::string result(text.substr(0, cut));
    result += "…(+" + std::to_string(remaining_chars) + " chars)";
    return result;
}

std::string extract_prompt_preview(const GenerationRequest& request, std::size_t max_bytes) {
    std::string text;
    for (const auto& turn : request.messages) {
        for (const auto& part : turn.content) {
            if (part.kind == ContentKind::Text) {
                if (!text.empty() && text.back() != '\n') {
                    text += "\n";
                }
                text += part.text;
            } else if (part.kind == ContentKind::Image) {
                if (!text.empty() && text.back() != '\n') {
                    text += "\n";
                }
                text += "[image]";
            } else if (part.kind == ContentKind::Video) {
                if (!text.empty() && text.back() != '\n') {
                    text += "\n";
                }
                text += "[video]";
            } else if (part.kind == ContentKind::InputAudio) {
                if (!text.empty() && text.back() != '\n') {
                    text += "\n";
                }
                text += "[audio]";
            }
        }
    }
    return truncate_utf8(text, max_bytes);
}

std::size_t RequestHistoryEntry::estimated_bytes() const noexcept {
    return sizeof(RequestHistoryEntry) +
           key_name.size() +
           protocol.size() +
           model.size() +
           prompt_preview.size() +
           response_preview.size() +
           finish_reason.size() +
           status.size() +
           error_message.size();
}

RequestHistory::RequestHistory(std::size_t max_entries, std::size_t max_bytes)
    : max_entries_(max_entries > 0 ? max_entries : kDefaultHistoryLimit),
      max_bytes_(max_bytes > 0 ? max_bytes : kDefaultHistoryMaxBytes) {}

void RequestHistory::record_start(const RequestLogContext& context) {
    std::lock_guard lock(mutex_);
    auto it = id_to_iter_.find(context.id);
    if (it != id_to_iter_.end()) {
        auto& entry = *it->second;
        total_bytes_ -= entry.estimated_bytes();
        entry.cursor = ++next_cursor_;
        entry.key_name = context.key_name;
        entry.protocol = context.protocol;
        entry.model = context.model;
        if (!context.prompt_preview.empty()) {
            entry.prompt_preview = context.prompt_preview;
        }
        entry.status = "running";
        total_bytes_ += entry.estimated_bytes();
        evict_if_needed();
        return;
    }

    RequestHistoryEntry entry;
    entry.id = context.id;
    entry.cursor = ++next_cursor_;
    entry.timestamp_ms = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    entry.key_name = context.key_name;
    entry.protocol = context.protocol;
    entry.model = context.model;
    entry.prompt_preview = context.prompt_preview;
    entry.status = "running";

    total_bytes_ += entry.estimated_bytes();
    entries_.push_back(std::move(entry));
    auto back_it = std::prev(entries_.end());
    id_to_iter_[context.id] = back_it;
    evict_if_needed();
}

void RequestHistory::record_done(const RequestLogContext& context,
                                 const GenerationOutcome& outcome) {
    std::lock_guard lock(mutex_);
    auto it = id_to_iter_.find(context.id);
    if (it == id_to_iter_.end()) {
        RequestHistoryEntry entry;
        entry.id = context.id;
        entry.cursor = ++next_cursor_;
        entry.timestamp_ms = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        entry.key_name = context.key_name;
        entry.protocol = context.protocol;
        entry.model = context.model;
        entry.prompt_preview = context.prompt_preview;
        entry.response_preview = truncate_utf8(outcome.text, kDefaultPreviewMaxBytes);
        entry.prompt_tokens = outcome.prompt_tokens;
        entry.completion_tokens = outcome.completion_tokens;
        entry.prefill_tok_s = (outcome.metrics.prefill_seconds > 0.0)
            ? (outcome.prompt_tokens / outcome.metrics.prefill_seconds) : 0.0;
        entry.decode_tok_s = (outcome.metrics.decode_seconds > 0.0)
            ? (outcome.completion_tokens / outcome.metrics.decode_seconds) : 0.0;
        entry.ttft_seconds = outcome.metrics.ttft_seconds;
        entry.total_seconds = outcome.metrics.total_seconds;
        entry.finish_reason = finish_reason_wire(outcome.finish_reason);
        entry.status = "ok";

        total_bytes_ += entry.estimated_bytes();
        entries_.push_back(std::move(entry));
        auto back_it = std::prev(entries_.end());
        id_to_iter_[context.id] = back_it;
        evict_if_needed();
        return;
    }

    auto& entry = *it->second;
    total_bytes_ -= entry.estimated_bytes();
    entry.cursor = ++next_cursor_;
    entry.key_name = context.key_name;
    entry.response_preview = truncate_utf8(outcome.text, kDefaultPreviewMaxBytes);
    entry.prompt_tokens = outcome.prompt_tokens;
    entry.completion_tokens = outcome.completion_tokens;
    entry.prefill_tok_s = (outcome.metrics.prefill_seconds > 0.0)
        ? (outcome.prompt_tokens / outcome.metrics.prefill_seconds) : 0.0;
    entry.decode_tok_s = (outcome.metrics.decode_seconds > 0.0)
        ? (outcome.completion_tokens / outcome.metrics.decode_seconds) : 0.0;
    entry.ttft_seconds = outcome.metrics.ttft_seconds;
    entry.total_seconds = outcome.metrics.total_seconds;
    entry.finish_reason = finish_reason_wire(outcome.finish_reason);
    entry.status = "ok";

    total_bytes_ += entry.estimated_bytes();
    evict_if_needed();
}

void RequestHistory::record_error(const RequestLogContext& context,
                                  const std::string& message) {
    std::lock_guard lock(mutex_);
    auto it = id_to_iter_.find(context.id);
    if (it == id_to_iter_.end()) {
        RequestHistoryEntry entry;
        entry.id = context.id;
        entry.cursor = ++next_cursor_;
        entry.timestamp_ms = static_cast<std::uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        entry.key_name = context.key_name;
        entry.protocol = context.protocol;
        entry.model = context.model;
        entry.prompt_preview = context.prompt_preview;
        entry.status = "error";
        entry.error_message = message;

        total_bytes_ += entry.estimated_bytes();
        entries_.push_back(std::move(entry));
        auto back_it = std::prev(entries_.end());
        id_to_iter_[context.id] = back_it;
        evict_if_needed();
        return;
    }

    auto& entry = *it->second;
    total_bytes_ -= entry.estimated_bytes();
    entry.cursor = ++next_cursor_;
    entry.status = "error";
    entry.error_message = message;
    total_bytes_ += entry.estimated_bytes();
    evict_if_needed();
}

void RequestHistory::record_rejected(const RequestRejectionLogContext& context) {
    std::lock_guard lock(mutex_);
    RequestHistoryEntry entry;
    entry.id = context.id;
    entry.cursor = ++next_cursor_;
    entry.timestamp_ms = static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    entry.key_name = context.key_name;
    entry.protocol = context.protocol;
    entry.model = context.model;
    entry.prompt_preview = context.prompt_preview;
    entry.status = "rejected";
    entry.error_message = context.error.message;

    total_bytes_ += entry.estimated_bytes();
    entries_.push_back(std::move(entry));
    auto back_it = std::prev(entries_.end());
    id_to_iter_[context.id] = back_it;
    evict_if_needed();
}

std::vector<RequestHistoryEntry> RequestHistory::get_entries(
    std::optional<std::uint64_t> cursor, std::size_t limit) const {
    std::lock_guard lock(mutex_);
    std::vector<RequestHistoryEntry> result;
    if (limit == 0) {
        return result;
    }

    if (cursor.has_value()) {
        for (const auto& entry : entries_) {
            if (entry.cursor > *cursor) {
                result.push_back(entry);
                if (result.size() >= limit) {
                    break;
                }
            }
        }
    } else {
        if (entries_.size() <= limit) {
            result.assign(entries_.begin(), entries_.end());
        } else {
            auto it = entries_.end();
            std::advance(it, -static_cast<std::ptrdiff_t>(limit));
            result.assign(it, entries_.end());
        }
    }
    return result;
}

std::size_t RequestHistory::count() const {
    std::lock_guard lock(mutex_);
    return entries_.size();
}

std::size_t RequestHistory::total_bytes() const {
    std::lock_guard lock(mutex_);
    return total_bytes_;
}

std::uint64_t RequestHistory::latest_cursor() const {
    std::lock_guard lock(mutex_);
    return next_cursor_;
}

void RequestHistory::clear() {
    std::lock_guard lock(mutex_);
    entries_.clear();
    id_to_iter_.clear();
    total_bytes_ = 0;
}

void RequestHistory::evict_if_needed() {
    while (!entries_.empty() && (entries_.size() > max_entries_ || total_bytes_ > max_bytes_)) {
        auto oldest_it = entries_.begin();
        total_bytes_ -= oldest_it->estimated_bytes();
        id_to_iter_.erase(oldest_it->id);
        entries_.pop_front();
    }
}

std::string format_dashboard_entries_json(const std::vector<RequestHistoryEntry>& entries,
                                          std::uint64_t cursor) {
    nlohmann::json entries_json = nlohmann::json::array();
    for (const auto& e : entries) {
        nlohmann::json item;
        item["id"] = e.id;
        item["cursor"] = e.cursor;
        item["timestamp_ms"] = e.timestamp_ms;
        item["key_name"] = e.key_name;
        item["protocol"] = e.protocol;
        item["model"] = e.model;
        item["prompt_preview"] = e.prompt_preview;
        item["response_preview"] = e.response_preview;
        item["prompt_tokens"] = e.prompt_tokens;
        item["completion_tokens"] = e.completion_tokens;
        item["prefill_tok_s"] = e.prefill_tok_s;
        item["decode_tok_s"] = e.decode_tok_s;
        item["ttft_seconds"] = e.ttft_seconds;
        item["total_seconds"] = e.total_seconds;
        item["finish_reason"] = e.finish_reason;
        item["status"] = e.status;
        item["error_message"] = e.error_message;
        entries_json.push_back(std::move(item));
    }
    nlohmann::json root;
    root["entries"] = std::move(entries_json);
    root["cursor"] = cursor;
    return root.dump();
}

std::string format_dashboard_keys_json(const std::vector<ApiKeyManager::KeyUsage>& keys) {
    nlohmann::json keys_json = nlohmann::json::array();
    for (const auto& k : keys) {
        nlohmann::json item;
        item["id"] = api_key_id(k.record.key);
        item["name"] = k.record.user;
        item["prefix"] = k.record.key.substr(0, 12);
        item["created_ms"] = static_cast<std::uint64_t>(k.record.created_at) * 1000ULL;
        item["last_used_ms"] = 0;
        item["request_count"] = 0;
        item["pool_tokens"] = k.record.pool_tokens;
        item["in_flight_tokens"] = k.in_flight_tokens;
        item["revoked"] = k.record.revoked;
        keys_json.push_back(std::move(item));
    }
    nlohmann::json root;
    root["keys"] = std::move(keys_json);
    return root.dump();
}

std::string format_dashboard_summary_json(const ServerSummary& summary) {
    nlohmann::json root;
    root["model"] = summary.model;
    root["host"] = summary.host;
    root["port"] = summary.port;
    root["uptime_seconds"] = summary.uptime_seconds;
    root["kv_capacity"] = summary.kv_capacity;
    root["master_key_registered"] = summary.master_key_registered;
    root["history_count"] = summary.history_count;
    root["history_max_entries"] = summary.history_max_entries;
    root["history_bytes"] = summary.history_bytes;
    root["history_max_bytes"] = summary.history_max_bytes;
    root["active_keys_count"] = summary.active_keys_count;
    return root.dump();
}

}
