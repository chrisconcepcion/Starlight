#include "serve/request_history.h"
#include "serve/api_keys.h"
#include "serve/request_log.h"
#include "serve/generation_service.h"

#include <nlohmann/json.hpp>

#include <cassert>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>

namespace {

using namespace starlight::serve;
using Json = nlohmann::json;

int check(bool condition, const std::string& message) {
    if (condition) {
        return 0;
    }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

int test_utf8_truncation() {
    int failures = 0;

    failures += check(truncate_utf8("hello", 10) == "hello", "short string should not be truncated");
    failures += check(truncate_utf8("hello", 5) == "hello", "exact fit string should not be truncated");

    std::string ascii_trunc = truncate_utf8("hello world", 5);
    failures += check(ascii_trunc == "hello…(+6 chars)", "ascii truncation output mismatch: " + ascii_trunc);

    std::string euro_text = "abc\xE2\x82\xAC" "def";
    std::string euro_trunc = truncate_utf8(euro_text, 4);
    failures += check(euro_trunc == "abc…(+4 chars)",
                      "multi-byte euro truncation cut inside codepoint: " + euro_trunc);

    std::string euro_trunc6 = truncate_utf8(euro_text, 6);
    failures += check(euro_trunc6 == "abc\xE2\x82\xAC" "…(+3 chars)",
                      "multi-byte euro truncation at boundary mismatch: " + euro_trunc6);

    std::string emoji_text = "hi\xF0\x9F\x98\x80" "bye";
    std::string emoji_trunc = truncate_utf8(emoji_text, 4);
    failures += check(emoji_trunc == "hi…(+4 chars)",
                      "4-byte emoji truncation cut inside codepoint: " + emoji_trunc);

    return failures;
}

int test_start_done_merge() {
    int failures = 0;
    RequestHistory history(10, 1024 * 1024);

    RequestLogContext ctx;
    ctx.id = 1001;
    ctx.protocol = "openai_chat";
    ctx.model = "qwen3.8-27b";
    ctx.key_name = "user-alice";
    ctx.prompt_preview = "Explain quantum computing";

    history.record_start(ctx);
    failures += check(history.count() == 1, "start should create 1 entry");

    auto entries_start = history.get_entries();
    failures += check(entries_start.size() == 1, "get_entries should return 1 entry");
    failures += check(entries_start[0].id == 1001, "entry id mismatch");
    failures += check(entries_start[0].status == "running", "status should be running");
    failures += check(entries_start[0].key_name == "user-alice", "key_name mismatch");
    failures += check(entries_start[0].prompt_preview == "Explain quantum computing", "prompt_preview mismatch");
    failures += check(entries_start[0].response_preview.empty(), "response_preview should be empty at start");

    GenerationOutcome outcome;
    outcome.text = "Quantum computing harnesses quantum mechanics...";
    outcome.prompt_tokens = 15;
    outcome.completion_tokens = 30;
    outcome.finish_reason = starlight::FinishReason::StopToken;
    outcome.metrics.prefill_seconds = 0.15;
    outcome.metrics.decode_seconds = 0.60;
    outcome.metrics.ttft_seconds = 0.16;
    outcome.metrics.total_seconds = 0.76;

    history.record_done(ctx, outcome);

    failures += check(history.count() == 1, "start and done must merge into exactly 1 entry");
    auto entries_done = history.get_entries();
    failures += check(entries_done.size() == 1, "get_entries after done should return 1 entry");
    failures += check(entries_done[0].id == 1001, "merged entry id mismatch");
    failures += check(entries_done[0].status == "ok", "status should be ok");
    failures += check(entries_done[0].prompt_tokens == 15, "prompt_tokens mismatch");
    failures += check(entries_done[0].completion_tokens == 30, "completion_tokens mismatch");
    failures += check(std::abs(entries_done[0].prefill_tok_s - 100.0) < 0.1, "prefill_tok_s mismatch");
    failures += check(std::abs(entries_done[0].decode_tok_s - 50.0) < 0.1, "decode_tok_s mismatch");
    failures += check(entries_done[0].finish_reason == "stop", "finish_reason mismatch");
    failures += check(entries_done[0].response_preview == outcome.text, "response_preview mismatch");

    return failures;
}

int test_record_error_and_rejected() {
    int failures = 0;
    RequestHistory history(10, 1024 * 1024);

    RequestLogContext ctx;
    ctx.id = 2001;
    ctx.protocol = "anthropic_messages";
    ctx.model = "qwen";
    ctx.key_name = "test-key";
    ctx.prompt_preview = "Faulty prompt";

    history.record_start(ctx);
    history.record_error(ctx, "Engine out of memory");
    failures += check(history.count() == 1, "start+error should merge into 1 entry");
    auto err_entries = history.get_entries();
    failures += check(err_entries[0].status == "error", "status should be error");
    failures += check(err_entries[0].error_message == "Engine out of memory", "error_message mismatch");

    RequestRejectionLogContext rej_ctx;
    rej_ctx.id = 2002;
    rej_ctx.protocol = "openai_chat";
    rej_ctx.model = "qwen";
    rej_ctx.key_name = "test-key";
    rej_ctx.prompt_preview = "Too long";
    rej_ctx.error.message = "Context capacity exceeded";

    history.record_rejected(rej_ctx);
    failures += check(history.count() == 2, "history count should be 2 after rejection");
    auto rej_entries = history.get_entries();
    failures += check(rej_entries[1].id == 2002, "rejection id mismatch");
    failures += check(rej_entries[1].status == "rejected", "rejection status mismatch");
    failures += check(rej_entries[1].error_message == "Context capacity exceeded", "rejection error message mismatch");

    return failures;
}

int test_eviction_by_count() {
    int failures = 0;
    RequestHistory history(3, 1024 * 1024);

    for (std::uint64_t i = 1; i <= 5; ++i) {
        RequestLogContext ctx;
        ctx.id = i;
        ctx.protocol = "chat";
        ctx.prompt_preview = "Prompt " + std::to_string(i);
        history.record_start(ctx);
    }

    failures += check(history.count() == 3, "history count should be capped at 3");
    auto entries = history.get_entries();
    failures += check(entries.size() == 3, "get_entries should return 3 entries");
    failures += check(entries[0].id == 3, "oldest remaining entry should be id 3");
    failures += check(entries[1].id == 4, "entry should be id 4");
    failures += check(entries[2].id == 5, "newest entry should be id 5");

    return failures;
}

int test_eviction_by_bytes() {
    int failures = 0;
    RequestHistory history(100, 1500);

    for (std::uint64_t i = 1; i <= 3; ++i) {
        RequestLogContext ctx;
        ctx.id = i;
        ctx.protocol = "chat";
        ctx.prompt_preview = "short";
        history.record_start(ctx);
    }
    failures += check(history.count() == 3, "should hold 3 small entries");
    failures += check(history.total_bytes() <= 1500, "total_bytes should be <= 1500");

    RequestLogContext big_ctx;
    big_ctx.id = 999;
    big_ctx.protocol = "chat";
    big_ctx.prompt_preview = std::string(700, 'X');
    history.record_start(big_ctx);

    failures += check(history.total_bytes() <= 1500, "total_bytes must remain <= max_bytes after big insert");
    auto entries = history.get_entries();
    bool big_found = false;
    for (const auto& e : entries) {
        if (e.id == 999) big_found = true;
    }
    failures += check(big_found, "big entry must be present in history");
    failures += check(entries.size() < 4, "older small entries should have been evicted to respect byte limit");

    return failures;
}

int test_cursor_semantics() {
    int failures = 0;
    RequestHistory history(50, 1024 * 1024);

    RequestLogContext ctx1; ctx1.id = 1; ctx1.protocol = "chat"; ctx1.prompt_preview = "Q1";
    RequestLogContext ctx2; ctx2.id = 2; ctx2.protocol = "chat"; ctx2.prompt_preview = "Q2";
    history.record_start(ctx1);
    history.record_start(ctx2);

    auto poll1 = history.get_entries(std::nullopt);
    failures += check(poll1.size() == 2, "poll1 should return 2 entries");
    std::uint64_t cursor1 = history.latest_cursor();
    failures += check(cursor1 > 0, "cursor1 should be non-zero");

    GenerationOutcome outcome1;
    outcome1.text = "Answer 1";
    outcome1.prompt_tokens = 10;
    outcome1.completion_tokens = 20;
    history.record_done(ctx1, outcome1);

    RequestLogContext ctx3; ctx3.id = 3; ctx3.protocol = "chat"; ctx3.prompt_preview = "Q3";
    history.record_start(ctx3);

    auto poll2 = history.get_entries(cursor1);
    failures += check(poll2.size() == 2, "poll2 should return exactly 2 updated/new entries");

    bool req1_found = false;
    bool req3_found = false;
    for (const auto& e : poll2) {
        if (e.id == 1) {
            req1_found = true;
            failures += check(e.status == "ok", "poll2 should observe completed status 'ok' for req 1");
            failures += check(e.response_preview == "Answer 1", "poll2 should observe response preview for req 1");
        }
        if (e.id == 3) {
            req3_found = true;
            failures += check(e.status == "running", "poll2 should observe running status for req 3");
        }
    }
    failures += check(req1_found, "req 1 completion must be observed by cursor poll");
    failures += check(req3_found, "req 3 new request must be observed by cursor poll");

    return failures;
}

int test_formatters_json_validity_and_redaction() {
    int failures = 0;

    RequestHistory history(10, 1024 * 1024);
    RequestLogContext ctx;
    ctx.id = 42;
    ctx.protocol = "openai_chat";
    ctx.model = "qwen-test";
    ctx.key_name = "test-agent-key";
    ctx.prompt_preview = "Tell me secret stuff";
    history.record_start(ctx);

    GenerationOutcome outcome;
    outcome.text = "Public response text";
    outcome.prompt_tokens = 8;
    outcome.completion_tokens = 12;
    outcome.metrics.prefill_seconds = 0.08;
    outcome.metrics.decode_seconds = 0.24;
    outcome.metrics.ttft_seconds = 0.09;
    outcome.metrics.total_seconds = 0.33;
    outcome.finish_reason = starlight::FinishReason::StopToken;
    history.record_done(ctx, outcome);

    std::string entries_json_str = format_dashboard_entries_json(history.get_entries(), history.latest_cursor());
    Json entries_root = Json::parse(entries_json_str, nullptr, false);
    failures += check(!entries_root.is_discarded(), "entries json must be valid JSON");
    failures += check(entries_root.contains("entries") && entries_root["entries"].is_array(), "entries array missing");
    failures += check(entries_root.contains("cursor") && entries_root["cursor"].is_number(), "cursor field missing");

    const auto& e0 = entries_root["entries"][0];
    failures += check(e0["id"] == 42, "entry id missing");
    failures += check(e0["key_name"] == "test-agent-key", "key_name missing or wrong");
    failures += check(e0["prompt_preview"] == "Tell me secret stuff", "prompt_preview missing");
    failures += check(e0["response_preview"] == "Public response text", "response_preview missing");
    failures += check(e0["status"] == "ok", "status mismatch");
    failures += check(e0["finish_reason"] == "stop", "finish_reason mismatch");

    std::vector<ApiKeyManager::KeyUsage> keys;
    ApiKeyManager::KeyUsage k1;
    k1.record.key         = "starlight_" + std::string(64, 'a');
    k1.record.user        = "frontend-ui";
    k1.record.pool_tokens = 4000;
    k1.record.max_context = 0;
    k1.record.created_at  = 1700000000;
    k1.record.revoked     = false;
    k1.in_flight_tokens   = 17;
    keys.push_back(k1);

    std::string keys_json_str = format_dashboard_keys_json(keys);
    Json keys_root = Json::parse(keys_json_str, nullptr, false);
    failures += check(!keys_root.is_discarded(), "keys json must be valid JSON");
    failures += check(keys_root.contains("keys") && keys_root["keys"].is_array(), "keys array missing");

    failures += check(keys_json_str.find(k1.record.key) == std::string::npos,
                      "SECURITY VIOLATION: full key leaked into dashboard keys JSON!");

    const auto& k0 = keys_root["keys"][0];
    failures += check(k0["id"] == api_key_id(k1.record.key), "derived key id missing");
    failures += check(k0["name"] == "frontend-ui", "key name missing");
    failures += check(k0["prefix"] == k1.record.key.substr(0, 12), "key prefix missing");
    failures += check(k0["pool_tokens"] == 4000, "pool_tokens missing");
    failures += check(k0["in_flight_tokens"] == 17, "in_flight_tokens missing");
    failures += check(k0["revoked"] == false, "revoked missing");

    ServerSummary summary;
    summary.model = "qwen3.8-27b";
    summary.host = "0.0.0.0";
    summary.port = 8000;
    summary.uptime_seconds = 120;
    summary.kv_capacity = 4096;
    summary.master_key_registered = true;
    summary.history_count = 1;
    summary.history_max_entries = 512;
    summary.history_bytes = 500;
    summary.history_max_bytes = 67108864;
    summary.active_keys_count = 1;

    std::string summary_json_str = format_dashboard_summary_json(summary);
    Json summary_root = Json::parse(summary_json_str, nullptr, false);
    failures += check(!summary_root.is_discarded(), "summary json must be valid JSON");
    failures += check(summary_root["model"] == "qwen3.8-27b", "summary model mismatch");
    failures += check(summary_root["port"] == 8000, "summary port mismatch");
    failures += check(summary_root["master_key_registered"] == true, "summary master_key mismatch");

    return failures;
}

}

int main() {
    int failures = 0;

    failures += test_utf8_truncation();
    failures += test_start_done_merge();
    failures += test_record_error_and_rejected();
    failures += test_eviction_by_count();
    failures += test_eviction_by_bytes();
    failures += test_cursor_semantics();
    failures += test_formatters_json_validity_and_redaction();

    if (failures == 0) {
        std::cout << "PASS: all request history tests passed cleanly.\n";
        return 0;
    }

    std::cerr << "FAIL: " << failures << " test failure(s) in test_request_history.\n";
    return 1;
}
