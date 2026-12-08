#include "serve/serve_options.h"
#include "product/speculative_options.h"
#include "starlight/ops/speculative_keep.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>

namespace starlight::serve {
namespace {

int parse_nonnegative_int(const char* text, const char* label) {
    char* end        = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (end == text || *end != '\0' || value < 0 ||
        value > static_cast<long>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<int>(value);
}

float parse_float_in(const char* text, const char* label, float lo, float hi) {
    char* end          = nullptr;
    const double value = std::strtod(text, &end);
    if (end == text || *end != '\0' || !(value >= lo) || !(value <= hi)) {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<float>(value);
}

std::uint64_t parse_u64(const char* text, const char* label) {
    if (text == nullptr || *text == '\0' || *text == '-') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " +
                                    (text == nullptr ? "" : text));
    }
    errno                          = 0;
    char* end                      = nullptr;
    const unsigned long long value = std::strtoull(text, &end, 10);
    if (errno == ERANGE || end == text || *end != '\0') {
        throw std::invalid_argument(std::string("invalid ") + label + ": " + text);
    }
    return static_cast<std::uint64_t>(value);
}

KvCacheStorage parse_kv_dtype(const char* text) {
    if (const auto storage = starlight::kv_cache_from_name(text ? std::string_view(text) : std::string_view{});
        storage.has_value()) {
        return *storage;
    }
    throw std::invalid_argument("invalid kv-dtype: " + std::string(text ? text : ""));
}

ReasoningEffort parse_reasoning_effort(const char* text) {
    const std::string_view name = text ? std::string_view(text) : std::string_view{};
    if (name == "low") { return ReasoningEffort::Low; }
    if (name == "medium") { return ReasoningEffort::Medium; }
    if (name == "xhigh") { return ReasoningEffort::XHigh; }
    throw std::invalid_argument("invalid reasoning-effort: " + std::string(name) +
                                " (expected low|medium|xhigh)");
}

KvCapacityPolicy parse_kv_capacity(const char* text) {
    if (std::string_view(text) == "auto") { return KvCapacityPolicy::automatic(); }
    const int value = parse_nonnegative_int(text, "kv-capacity");
    if (value == 0) { throw std::invalid_argument("--kv-capacity must be positive"); }
    return KvCapacityPolicy::explicit_capacity(static_cast<std::uint32_t>(value));
}

}

std::string serve_usage_text(const char* argv0) {
    return std::string("usage: ") + argv0 +
           " <model.starlight> [--host H] [--port N] [--api-key KEY] [--api-keys-file PATH] "
           "[--model-id ID] [--max-context N] [--kv-capacity N|auto] [--max-concurrency N] "
           "[--max-pending-requests N] [--pending-timeout-ms N] "
           "[--tool-loop-chars N (8192 default; a held tool call whose last N bytes repeat is a loop: it is streamed so clients can cut it; 0 = hold all)] "
           "[--prefill-chunk N (512 default; 1024 = +7-19% prefill on kvarn/nvfp4/int8/bf16,\n"
           "                                     costs +1 GiB work arena = KV capacity +\n"
           "                                     results/prefill_chunk_recovery_20260920.md §3;\n"
           "                                     MTP ACCEPTANCE CLIFF (§19-6, 2026-09-26): width\n"
           "                                     >512 measurably tanks MTP acceptance on q3gateup\n"
           "                                     (TP1 81.8->57.8, TP2 78.3->67.9 at 1024) — keep 512)] "
           "[--max-request-mib N] [--media-cache-mib N] [--media-live-mib N] "
           "[--media-preprocess-threads N] "
           "[--request-log-jsonl FILE] "
           "[--response-store-max-records N] [--response-store-max-mib N] "
           "[--kv-dtype bf16|int8|kvarn_k4v2|q4_0|kvarn_k5v4|kvarn_k4v4|kvarn_k3v3|nvfp4] [--spec mtp|dflash|dflash2 --draft-tokens N] "
           "[--dflash2-sidecar PATH] "
           "[--mtp-adaptive --mtp-draft-max N --mtp-draft-min-adaptive N] "
           "[--mtp-ngram-mod --ngram-mod-n-min N --ngram-mod-n-max N] "
           "[--ngram-mod-seed <file>] "
           "[--cache-type-k kvarnN] [--cache-type-v kvarnN] "
           "[--default-max-tokens N] "
           "[--vision] [--embed-host|--no-embed-host] [--kv-host-tier [--kv-host-tier-pages N] [--kv-host-tier-headroom-mb N]] "
           "[--no-cuda-graph] [--no-prefix-reuse] [--no-mb-prefix-cache] "
           "[--lm-head-draft] [--no-thinking] [--no-preserve-thinking] [--reasoning-effort low|medium|xhigh] [--cors] "
           "[--prefix-cache-capacity N] [--host-kv-mib N] [--host-state-slots N] [--host-kv-min-pages N] "
"[--prefix-checkpoint-stride N] [--prefix-checkpoint-host-mib N] "
           "[--expose] [--no-dashboard] [--history-limit N] [--history-max-bytes N] "
           "[--temperature F] [--top-p F] [--top-k N] [--min-p F] [--presence-penalty F] "
           "[--frequency-penalty F] [--seed N] [--greedy] [--spec-keep-p P]\n"
           "       serves OpenAI Responses/Chat Completions and Anthropic Messages endpoints\n"
           "       --default-max-tokens defaults to " +
           std::to_string(kDefaultMaxTokens) +
           " when omitted\n"
           "       --max-request-mib defaults to 384 and is enforced before JSON parsing\n"
           "       --media-cache-mib defaults to 1024; 0 disables retained media reuse\n"
           "       --media-live-mib defaults to 2048 and bounds all live BF16 patch payloads\n"
           "       --media-preprocess-threads defaults to 0 (auto, at most 16 workers)\n"
           "       --request-log-jsonl appends full-precision server/request records\n"
           "       --model-id overrides the artifact identity.model_id reported by the server\n"
           "       Responses state is process-local and bounded to 1024 records / 256 MiB by "
           "default\n"
           "       --log-stats-interval-ms defaults to 5000; 0 disables periodic throughput logs\n"
           "       --vision enables media; the Vision tower is HOST-MAPPED (zero VRAM weights,\n"
           "         zero-copy device alias; only the small encode workspace lands on GPU)\n"
           "       --spec dflash2 with --vision: DFlash2 reads pictures on one card and on two (the drafter is fed the picture columns)\n"
           "       --kv-capacity auto leaves " +
           std::to_string(kDefaultKvCapacityHeadroomBytes / (1024ULL * 1024ULL)) +
           " MiB of sizing headroom\n"
           "       --no-prefix-reuse disables compatible-prefix caching (enabled by default)\n       --mb-prefix-cache/--no-mb-prefix-cache toggles batched per-lane prefix reuse (enabled by default)\n"
           "       closed-turn assistant reasoning is retained in later prompts by default (keeps a tool loop's\n"
           "         history a pure prefix); --no-preserve-thinking drops it (the template's own default), a request's\n"
           "         preserve_thinking / chat_template_kwargs overrides either; --preserve-thinking is accepted as a no-op\n"
           "       --reasoning-effort sets the server-default template reasoning effort for requests that name none\n"
           "         (unset = the template default, xhigh for the fixed Qwen template; request fields win)\n"
           "       sampler defaults come from the loaded model and resolved thinking mode; "
           "server flags and request fields override individual values.\n"
           "       --expose binds 0.0.0.0, enables CORS, and auto-generates a master API key\n"
           "       --no-dashboard disables the /dashboard web UI and /v1/dashboard endpoints\n"
           "       --api-keys-file loads multi-key JSON store for secondary key management\n"
           "       --history-limit sets in-memory dashboard request ring entry limit (default 512)\n"
           "       --history-max-bytes sets in-memory dashboard request ring byte limit (default 64 MiB)\n"
           "       --greedy forces temperature 0 (exact argmax).\n"
           "       --spec-keep-p 0: exact drafting only. Confidence acceptance is retired; positive flags or environment settings are refused before loading.\n"
           "       --print-serves (as the only argument) prints, as JSON, the start shapes this program serves (cards, speed, cache type, pictures, chats at once, drafted words)\n"
           "         from the rules it enforces, touches no card and reads no file, and exits\n"
           "       --check-serves MODEL [options...] judges ONE command line by the same rules: prints {\"serves\":true} and exits 0, or {\"serves\":false,\"why\":\"...\"} and exits 3\n";
}

ServeOptions parse_serve_options(int argc, char** argv) {
    ServeOptions options;
    for (const char* name : {"STARLIGHT_SPEC_KEEP_P", "STARLIGHT_FN_SPEC_KEEP_P"}) {
        const char* value = std::getenv(name);
        float keep = 0.0f;
        if (value && value[0] && std::string(value) != "off" &&
            (!starlight::ops::parse_speculative_keep(value, &keep) || keep != 0.0f)) {
            throw std::invalid_argument(std::string("confidence mode is retired; exact drafting is mandatory: ") + name);
        }
    }
    options.startup_argv.reserve(static_cast<std::size_t>(argc));
    bool redact_next = false;
    for (int i = 0; i < argc; ++i) {
        if (redact_next) {
            options.startup_argv.emplace_back("<redacted>");
            redact_next = false;
            continue;
        }
        options.startup_argv.emplace_back(argv[i] == nullptr ? "" : argv[i]);
        redact_next = options.startup_argv.back() == "--api-key";
    }
    bool default_max_tokens_explicit = false;
    bool kv_capacity_explicit        = false;
    bool embed_host_flag_seen        = false;
    if (argc >= 2 && (std::string(argv[1]) == "--help" || std::string(argv[1]) == "-h")) {
        options.help_requested = true;
        return options;
    }
    if (argc < 2) { throw std::invalid_argument("artifact path is required"); }
    options.artifact_path = argv[1];
    for (int i = 2; i < argc; ++i) {
        const std::string arg    = argv[i];
        const auto require_value = [&](const char* flag) -> const char* {
            if (++i >= argc) { throw std::invalid_argument(std::string(flag) + " needs a value"); }
            return argv[i];
        };
        if (arg == "--host") {
            options.host = require_value("--host");
        } else if (arg == "--port") {
            options.port = parse_nonnegative_int(require_value("--port"), "port");
        } else if (arg == "--api-key") {
            options.api_key = require_value("--api-key");
        } else if (arg == "--api-keys-file") {
            options.api_keys_file = require_value("--api-keys-file");
            if (options.api_keys_file.empty()) {
                throw std::invalid_argument("--api-keys-file must not be empty");
            }
        } else if (arg == "--admin-key") {
            options.admin_key = require_value("--admin-key");
        } else if (arg == "--model-id") {
            options.model_id_override = require_value("--model-id");
            if (options.model_id_override->empty()) {
                throw std::invalid_argument("--model-id must not be empty");
            }
        } else if (arg == "--max-context") {
            options.max_context = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-context"), "max-context"));
            options.max_context_explicit = true;
        } else if (arg == "--kv-capacity") {
            options.kv_capacity  = parse_kv_capacity(require_value("--kv-capacity"));
            kv_capacity_explicit = true;
        } else if (arg == "--max-concurrency") {
            options.max_concurrency = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--max-concurrency"), "max-concurrency"));
        } else if (arg == "--dflash2-sidecar") {
            options.dflash2_sidecar = require_value("--dflash2-sidecar");
        } else if (arg == "--max-pending-requests") {
            options.max_pending_requests = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--max-pending-requests"), "max-pending-requests"));
        } else if (arg == "--pending-timeout-ms") {
            options.pending_timeout_ms = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--pending-timeout-ms"), "pending-timeout-ms"));
        } else if (arg == "--tool-loop-chars") {
            options.tool_loop_chars = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--tool-loop-chars"), "tool-loop-chars"));
        } else if (arg == "--prefill-chunk") {
            options.prefill_chunk = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefill-chunk"), "prefill-chunk"));
        } else if (arg == "--log-stats-interval-ms") {
            options.log_stats_interval_ms = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--log-stats-interval-ms"), "log-stats-interval-ms"));
        } else if (arg == "--max-request-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--max-request-mib"), "max-request-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--max-request-mib is out of range");
            }
            options.max_request_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-cache-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-cache-mib"), "media-cache-mib");
            if (mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-cache-mib is out of range");
            }
            options.media_cache_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-live-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--media-live-mib"), "media-live-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--media-live-mib is out of range");
            }
            options.media_live_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--media-preprocess-threads") {
            const int threads = parse_nonnegative_int(require_value("--media-preprocess-threads"),
                                                      "media-preprocess-threads");
            if (threads > 64) {
                throw std::invalid_argument("--media-preprocess-threads must be in [0,64]");
            }
            options.media_preprocess_threads = static_cast<std::uint32_t>(threads);
        } else if (arg == "--request-log-jsonl") {
            options.request_log_jsonl = require_value("--request-log-jsonl");
            if (options.request_log_jsonl.empty()) {
                throw std::invalid_argument("--request-log-jsonl must not be empty");
            }
        } else if (arg == "--response-store-max-records") {
            const int records = parse_nonnegative_int(require_value("--response-store-max-records"),
                                                      "response-store-max-records");
            if (records == 0) {
                throw std::invalid_argument("--response-store-max-records must be positive");
            }
            options.response_store_max_records = static_cast<std::size_t>(records);
        } else if (arg == "--response-store-max-mib") {
            const std::uint64_t mib =
                parse_u64(require_value("--response-store-max-mib"), "response-store-max-mib");
            if (mib == 0 || mib > std::numeric_limits<std::size_t>::max() / (1ULL << 20)) {
                throw std::invalid_argument("--response-store-max-mib is out of range");
            }
            options.response_store_max_bytes = static_cast<std::size_t>(mib << 20);
        } else if (arg == "--device") {
            options.device = parse_nonnegative_int(require_value("--device"), "device");
            options.devices = {options.device};
        } else if (arg == "--devices") {
            const std::string text = require_value("--devices");
            options.devices.clear();
            std::size_t start = 0;
            while (start < text.size()) {
                const auto comma = text.find(',', start);
                const std::string part = (comma == std::string::npos) ? text.substr(start) : text.substr(start, comma - start);
                options.devices.push_back(parse_nonnegative_int(part.c_str(), "devices"));
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            if (options.devices.empty()) {
                throw std::invalid_argument("--devices must not be empty");
            }
            options.device = options.devices.front();
        } else if (arg == "--kv-dtype") {
            options.kv_cache = parse_kv_dtype(require_value("--kv-dtype"));
        } else if (arg == "--cache-type-k" || arg == "--cache-type-v") {
            const std::string label = arg.substr(2);
            std::string value(require_value(arg.c_str()));
            for (char& ch : value) { ch = static_cast<char>(std::tolower(ch)); }
            int bits = 0;
            if (value.rfind("kvarn", 0) == 0) {
                bits = std::atoi(value.c_str() + 5);
            }
            if (bits < 2 || bits > 8) {
                throw std::invalid_argument("invalid " + label + " '" + value +
                                            "': expected kvarn2..kvarn8");
            }
            if (arg == "--cache-type-k") {
                options.cache_type_k_bits = bits;
            } else {
                options.cache_type_v_bits = bits;
            }
        } else if (arg == "--spec") {
            options.speculative.backend =
                product::parse_speculative_backend(require_value("--spec"));
        } else if (arg == "--draft-tokens") {
            options.speculative.draft_tokens = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--draft-tokens"), "draft-tokens"));
        } else if (arg == "--mtp-adaptive") {
            options.speculative.mtp_adaptive = true;
        } else if (arg == "--mtp-draft-max") {
            options.speculative.mtp_draft_max =
                parse_nonnegative_int(require_value("--mtp-draft-max"), "mtp-draft-max");
        } else if (arg == "--mtp-draft-min-adaptive") {
            options.speculative.mtp_draft_min_adaptive = parse_nonnegative_int(
                require_value("--mtp-draft-min-adaptive"), "mtp-draft-min-adaptive");
        } else if (arg == "--mtp-ngram-mod") {
            options.speculative.mtp_ngram_mod = true;
        } else if (arg == "--ngram-mod-n-min") {
            options.speculative.ngram_mod_n_min =
                parse_nonnegative_int(require_value("--ngram-mod-n-min"), "ngram-mod-n-min");
        } else if (arg == "--ngram-mod-n-max") {
            options.speculative.ngram_mod_n_max =
                parse_nonnegative_int(require_value("--ngram-mod-n-max"), "ngram-mod-n-max");
        } else if (arg == "--ngram-mod-seed") {
            options.speculative.ngram_mod_seed = require_value("--ngram-mod-seed");
        } else if (arg == "--default-max-tokens") {
            options.default_max_tokens =
                parse_nonnegative_int(require_value("--default-max-tokens"), "default-max-tokens");
            default_max_tokens_explicit = true;
        } else if (arg == "--vision") {
            options.enable_vision = true;
        } else if (arg == "--embed-host") {
            options.embedding_host_mapped = true;
            embed_host_flag_seen          = true;
        } else if (arg == "--no-embed-host") {
            options.embedding_host_mapped = false;
            embed_host_flag_seen          = true;
        } else if (arg == "--kv-host-tier") {
            options.kv_host_tier = true;
        } else if (arg == "--kv-host-tier-pages") {
            options.kv_host_tier_pages = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--kv-host-tier-pages"), "kv-host-tier-pages"));
            options.kv_host_tier = true;
        } else if (arg == "--kv-host-tier-headroom-mb") {
            options.kv_host_tier_headroom_bytes =
                static_cast<std::size_t>(parse_nonnegative_int(require_value("--kv-host-tier-headroom-mb"),
                                                               "kv-host-tier-headroom-mb")) << 20;
        } else if (arg == "--vision-max-tokens") {
            const int parsed = parse_nonnegative_int(require_value("--vision-max-tokens"),
                                                     "vision-max-tokens");
            if (parsed == 0 || parsed > 32768) {
                throw std::invalid_argument("--vision-max-tokens must be in [1, 32768]");
            }
            options.vision_max_tokens = static_cast<std::uint32_t>(parsed);
        } else if (arg == "--no-cuda-graph") {
            options.use_cuda_graph = false;
        } else if (arg == "--no-prefix-reuse") {
            options.allow_prefix_reuse = false;
        } else if (arg == "--lm-head-draft") {
            options.speculative.proposal_head = ProposalHead::Optimized;
        } else if (arg == "--no-thinking") {
            options.enable_thinking = false;
        } else if (arg == "--preserve-thinking") {
            options.preserve_thinking = true;
        } else if (arg == "--no-preserve-thinking") {
            options.preserve_thinking = false;
        } else if (arg == "--reasoning-effort") {
            options.reasoning_effort = parse_reasoning_effort(require_value("--reasoning-effort"));
        } else if (arg == "--cors") {
            options.enable_cors = true;
        } else if (arg == "--temperature") {
            options.sampling_overrides.temperature =
                parse_float_in(require_value("--temperature"), "temperature", 0.0f, 2.0f);
        } else if (arg == "--top-p") {
            options.sampling_overrides.top_p =
                parse_float_in(require_value("--top-p"), "top-p", 0.0f, 1.0f);
        } else if (arg == "--top-k") {
            options.sampling_overrides.top_k =
                parse_nonnegative_int(require_value("--top-k"), "top-k");
        } else if (arg == "--min-p") {
            options.sampling_overrides.min_p =
                parse_float_in(require_value("--min-p"), "min-p", 0.0f, 1.0f);
        } else if (arg == "--presence-penalty") {
            options.sampling_overrides.presence_penalty = parse_float_in(
                require_value("--presence-penalty"), "presence-penalty", -2.0f, 2.0f);
        } else if (arg == "--frequency-penalty") {
            options.sampling_overrides.frequency_penalty = parse_float_in(
                require_value("--frequency-penalty"), "frequency-penalty", -2.0f, 2.0f);
        } else if (arg == "--seed") {
            options.sampling_overrides.seed = parse_u64(require_value("--seed"), "seed");
        } else if (arg == "--spec-keep-p") {
            const char* text = require_value("--spec-keep-p");
            float keep       = 0.0f;
            if (text[0] == '\0' || !starlight::ops::parse_speculative_keep(text, &keep)) {
                throw std::invalid_argument(std::string("invalid spec-keep-p: ") + text);
            }
            if (keep != 0.0f) {
                throw std::invalid_argument("confidence mode is retired; --spec-keep-p must be 0 (exact drafting)");
            }
            options.spec_keep_p = keep;
        } else if (arg == "--greedy") {
            options.greedy = true;
        } else if (arg == "--lookup") {
            options.lookup = true;
        } else if (arg == "--prefix-cache") {
            options.prefix_cache = true;
        } else if (arg == "--host-kv-mib") {
            options.host_kv_mib = static_cast<std::uint64_t>(
                parse_nonnegative_int(require_value("--host-kv-mib"), "host-kv-mib"));
        } else if (arg == "--host-state-slots") {
            options.host_state_slots = static_cast<std::size_t>(
                parse_nonnegative_int(require_value("--host-state-slots"), "host-state-slots"));
        } else if (arg == "--host-kv-min-pages") {
            options.host_kv_min_pages = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--host-kv-min-pages"), "host-kv-min-pages"));
        } else if (arg == "--prefix-checkpoint-stride") {
            options.prefix_checkpoint_stride = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefix-checkpoint-stride"), "prefix-checkpoint-stride"));
        } else if (arg == "--prefix-checkpoint-host-mib") {
            options.prefix_checkpoint_host_mib = static_cast<std::uint32_t>(parse_nonnegative_int(
                require_value("--prefix-checkpoint-host-mib"), "prefix-checkpoint-host-mib"));
        } else if (arg == "--prefix-cache-capacity") {
            options.prefix_cache_capacity = static_cast<std::uint32_t>(
                parse_nonnegative_int(require_value("--prefix-cache-capacity"), "prefix-cache-capacity"));
        } else if (arg == "--no-prefix-cache" || arg == "--no-cache-reuse") {
            options.prefix_cache = false;
        } else if (arg == "--mb-prefix-cache") {
            options.mb_prefix_cache = true;
        } else if (arg == "--no-mb-prefix-cache") {
            options.mb_prefix_cache = false;
        } else if (arg == "--expose") {
            options.expose = true;
            options.host = "0.0.0.0";
            options.enable_cors = true;
        } else if (arg == "--no-dashboard") {
            options.no_dashboard = true;
        } else if (arg == "--history-limit") {
            const int limit = parse_nonnegative_int(require_value("--history-limit"), "history-limit");
            if (limit == 0) {
                throw std::invalid_argument("--history-limit must be positive");
            }
            options.history_limit = static_cast<std::size_t>(limit);
        } else if (arg == "--history-max-bytes") {
            const std::uint64_t bytes = parse_u64(require_value("--history-max-bytes"), "history-max-bytes");
            if (bytes == 0) {
                throw std::invalid_argument("--history-max-bytes must be positive");
            }
            options.history_max_bytes = static_cast<std::size_t>(bytes);
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (options.expose && !options.api_key.empty()) {
        throw std::invalid_argument("--expose cannot be combined with explicit --api-key (the generated master key is the master)");
    }
    if (options.port <= 0 || options.port > 65535) {
        throw std::invalid_argument("--port must be in [1,65535]");
    }
    if (options.max_context == 0) { throw std::invalid_argument("--max-context must be positive"); }
    if (options.reasoning_effort && !options.enable_thinking) {
        throw std::invalid_argument("--reasoning-effort cannot be combined with --no-thinking");
    }
    if (const auto tier = kvarn_tier_widths(options.kv_cache); tier.has_value()) {
        const int kb = options.cache_type_k_bits > 0 ? options.cache_type_k_bits : tier->k_bits;
        const int vb = options.cache_type_v_bits > 0 ? options.cache_type_v_bits : tier->v_bits;
        if (kb != tier->k_bits || vb != tier->v_bits) {
            throw std::invalid_argument(
                "KVarN width k" + std::to_string(kb) + "/v" + std::to_string(vb) +
                " does not match this tier, which is exactly k" +
                std::to_string(tier->k_bits) + "/v" + std::to_string(tier->v_bits) +
                ": the decode path is width-specific. Omit --cache-type-k/v or pass kvarn" +
                std::to_string(tier->k_bits) + " and kvarn" + std::to_string(tier->v_bits) +
                ".");
        }
    }
    if (options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens < options.max_context) {
        throw std::invalid_argument("--kv-capacity must be at least --max-context");
    }
    if (options.max_concurrency == 0 || options.max_concurrency > kMaximumConcurrency) {
        throw std::invalid_argument("--max-concurrency must be in [1,8]");
    }
    if (options.max_pending_requests == 0) {
        throw std::invalid_argument("--max-pending-requests must be positive");
    }
    if (options.pending_timeout_ms == 0) {
        throw std::invalid_argument("--pending-timeout-ms must be positive");
    }
    if (options.max_request_bytes == 0) {
        throw std::invalid_argument("--max-request-mib must be positive");
    }
    if (options.prefill_chunk == 0 || options.prefill_chunk % 128 != 0) {
        throw std::invalid_argument("--prefill-chunk must be a positive multiple of 128");
    }
    if (const char* stride_env = std::getenv("STARLIGHT_PREFIX_CKPT_STRIDE"); stride_env != nullptr && stride_env[0] != '\0') {
        options.prefix_checkpoint_stride = static_cast<std::uint32_t>(
            parse_nonnegative_int(stride_env, "STARLIGHT_PREFIX_CKPT_STRIDE"));
    }
    if (options.prefix_checkpoint_stride != 0 && options.prefix_checkpoint_stride < 256) {
        throw std::invalid_argument("--prefix-checkpoint-stride must be 0 (off) or at least 256 tokens");
    }
    product::validate_speculative_cli_options(options.speculative);
    if (options.kv_host_tier) {
        if (options.kv_cache != KvCacheStorage::Int4Group64) {
            throw std::invalid_argument("--kv-host-tier supports --kv-dtype q4_0 only");
        }
        if (options.kv_capacity.mode != KvCapacityMode::Explicit) {
            throw std::invalid_argument("--kv-host-tier needs an explicit --kv-capacity (a multiple of 4096 tokens)");
        }
        if (options.devices.size() > 1) {
            throw std::invalid_argument("--kv-host-tier is a single-device feature");
        }
    }
    if (const char* embed_env = std::getenv("STARLIGHT_EMBED_HOST_MAPPED");
        embed_env != nullptr && !embed_host_flag_seen) {
        if (embed_env[0] == '1') {
            options.embedding_host_mapped = true;
        } else if (embed_env[0] == '0') {
            options.embedding_host_mapped = false;
        }
    }
    if (options.speculative.backend == SpeculativeBackend::DFlash && options.enable_vision) {
        throw std::invalid_argument("--spec dflash cannot be combined with --vision");
    }
    if (options.speculative.backend == SpeculativeBackend::DFlash2 &&
        options.dflash2_sidecar.empty()) {
        throw std::invalid_argument(
            "--spec dflash2 requires --dflash2-sidecar <container.sidecar.json>");
    }
    if (default_max_tokens_explicit) {
        if (options.default_max_tokens <= 0) {
            throw std::invalid_argument("--default-max-tokens must be positive");
        }
    }
    if (kv_capacity_explicit && !options.max_context_explicit &&
        options.kv_capacity.mode == KvCapacityMode::Explicit &&
        options.kv_capacity.explicit_tokens > 0) {
        options.max_context = options.kv_capacity.explicit_tokens;
    }
    return options;
}

std::string resolve_public_model_id(const ServeOptions& options,
                                    std::string_view artifact_model_id) {
    if (options.model_id_override.has_value()) { return *options.model_id_override; }
    if (artifact_model_id.empty()) {
        throw std::logic_error("loaded artifact model_id must not be empty");
    }
    return std::string(artifact_model_id);
}

}
