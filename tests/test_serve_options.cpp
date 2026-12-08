#include "serve/serve_options.h"
#include "serve/translate.h"

#include <cstdlib>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace starlight::serve;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

ServeOptions parse(std::vector<std::string> arguments) {
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) { argv.push_back(argument.data()); }
    return parse_serve_options(static_cast<int>(argv.size()), argv.data());
}

}

int main() {
    int failures = 0;

    const ServeOptions defaults = parse({"starlight-serve", "model.starlight"});
    failures += check(defaults.allow_prefix_reuse, "prefix reuse is not enabled by default");
    failures += check(defaults.prefix_cache &&
                          defaults.prefix_cache_capacity == starlight::kPrefixCacheCapacityUnclamped,
                      "prefix cache default must be ON and unclamped (coverage = retained KV depth)");
    failures += check(starlight::EngineOptions{}.prefix_cache_capacity == starlight::kPrefixCacheCapacityUnclamped &&
                          starlight::kPrefixCacheCapacityUnclamped == 0x7fffffffu,
                      "EngineOptions default must match the unclamped backstop (INT_MAX, saturating-safe)");
    failures += check(parse({"starlight-serve", "model.starlight", "--prefix-cache-capacity", "4096"})
                              .prefix_cache_capacity == 4096,
                      "--prefix-cache-capacity N must still clamp when set");
    failures += check(parse({"starlight-serve", "model.starlight", "--prefix-cache-capacity", "0"})
                              .prefix_cache_capacity == 0,
                      "--prefix-cache-capacity 0 must remain the off-switch");
    failures += check(defaults.preserve_thinking,
                      "thinking history is not preserved by default");
    failures += check(parse({"starlight-serve", "model.starlight", "--preserve-thinking"}).preserve_thinking,
                      "--preserve-thinking (accepted as a no-op) turned the default off");
    failures += check(!parse({"starlight-serve", "model.starlight", "--no-preserve-thinking"}).preserve_thinking,
                      "--no-preserve-thinking did not turn the default off");
    failures += check(!defaults.enable_vision, "Vision is not disabled by default");
    failures += check(!defaults.embedding_host_mapped,
                      "--embed-host must be opt-in (default keeps the token embedding on the device)");
    failures += check(parse({"starlight-serve", "model.starlight", "--embed-host"}).embedding_host_mapped,
                      "--embed-host must set embedding_host_mapped");
    {
        setenv("STARLIGHT_EMBED_HOST_MAPPED", "1", 1);
        const bool on = parse({"starlight-serve", "model.starlight"}).embedding_host_mapped;
        setenv("STARLIGHT_EMBED_HOST_MAPPED", "0", 1);
        const bool zero = parse({"starlight-serve", "model.starlight"}).embedding_host_mapped;
        unsetenv("STARLIGHT_EMBED_HOST_MAPPED");
        failures += check(on, "STARLIGHT_EMBED_HOST_MAPPED=1 must enable the host-mapped token embedding");
        failures += check(!zero, "STARLIGHT_EMBED_HOST_MAPPED=0 must NOT enable it (only a truthy value does)");
    }
    failures += check(!defaults.kv_host_tier && defaults.kv_host_tier_pages == 0,
                      "--kv-host-tier must be opt-in (default keeps every KV page on the device)");
    {
        const ServeOptions tier = parse({"starlight-serve", "model.starlight", "--kv-dtype", "q4_0", "--kv-capacity", "131072",
                                         "--kv-host-tier"});
        failures += check(tier.kv_host_tier && tier.kv_host_tier_pages == 0 &&
                              tier.kv_host_tier_headroom_bytes == (std::size_t{128} << 20),
                          "--kv-host-tier must set kv_host_tier with the default 128 MiB headroom");
        const ServeOptions forced = parse({"starlight-serve", "model.starlight", "--kv-dtype", "q4_0", "--kv-capacity", "16384",
                                           "--kv-host-tier-pages", "192", "--kv-host-tier-headroom-mb", "64"});
        failures += check(forced.kv_host_tier && forced.kv_host_tier_pages == 192 &&
                              forced.kv_host_tier_headroom_bytes == (std::size_t{64} << 20),
                          "--kv-host-tier-pages/--kv-host-tier-headroom-mb were not parsed");
        const auto refuses = [](std::vector<std::string> arguments) {
            try { (void)parse(std::move(arguments)); } catch (const std::exception&) { return true; }
            return false;
        };
        failures += check(refuses({"starlight-serve", "model.starlight", "--kv-capacity", "131072", "--kv-host-tier"}),
                          "--kv-host-tier must refuse a non-q4_0 KV tier (bf16 here)");
        failures += check(refuses({"starlight-serve", "model.starlight", "--kv-dtype", "q4_0", "--kv-host-tier"}),
                          "--kv-host-tier must refuse an automatic --kv-capacity");
    }
    failures += check(defaults.request_log_jsonl.empty(),
                      "request JSONL logging is not disabled by default");
    failures += check(defaults.log_stats_interval_ms == 5000,
                      "periodic throughput interval default mismatch");
    failures += check(defaults.media_cache_bytes == starlight::kDefaultMediaCacheBytes &&
                          defaults.media_live_bytes == starlight::kDefaultMediaLiveBytes &&
                          defaults.media_preprocess_threads == 0,
                      "media preparation resource defaults mismatch");
    failures += check(defaults.kv_capacity.mode == starlight::KvCapacityMode::Automatic &&
                          !defaults.max_context_explicit,
                      "bare launch must default to automatic KV sizing");
    failures += check(defaults.speculative.backend == starlight::SpeculativeBackend::None,
                      "speculative decoding is not disabled by default");
    failures += check(defaults.response_store_max_records == kDefaultResponseStoreRecords &&
                          defaults.response_store_max_bytes == kDefaultResponseStoreBytes,
                      "Responses store defaults mismatch");
    failures += check(!defaults.model_id_override.has_value(),
                      "model id override is unexpectedly configured by default");
    failures += check(
        !defaults.sampling_overrides.temperature && !defaults.sampling_overrides.top_p &&
            !defaults.sampling_overrides.top_k && !defaults.sampling_overrides.presence_penalty &&
            !defaults.sampling_overrides.frequency_penalty,
        "server defaults unexpectedly override registered model sampling");
    failures += check(resolve_public_model_id(defaults, "artifact-model") == "artifact-model",
                      "artifact model id was not selected by default");

    const ServeOptions model_alias =
        parse({"starlight-serve", "model.starlight", "--model-id", "deployment-alias"});
    failures +=
        check(model_alias.model_id_override == "deployment-alias" &&
                  resolve_public_model_id(model_alias, "artifact-model") == "deployment-alias",
              "explicit model id did not override the artifact identity");

    bool empty_model_id_rejected = false;
    try {
        (void)parse({"starlight-serve", "model.starlight", "--model-id", ""});
    } catch (const std::invalid_argument&) { empty_model_id_rejected = true; }
    failures += check(empty_model_id_rejected, "empty --model-id was accepted");

    const ServeOptions dflash = parse({"starlight-serve", "model.starlight", "--spec", "dflash",
                                       "--draft-tokens", "15", "--lm-head-draft"});
    failures += check(dflash.speculative.backend == starlight::SpeculativeBackend::DFlash,
                      "--spec dflash did not select DFlash");
    failures += check(dflash.speculative.draft_tokens == 15,
                      "--draft-tokens did not preserve the DFlash window");
    failures += check(dflash.speculative.proposal_head == starlight::ProposalHead::Optimized,
                      "--lm-head-draft did not select the optimized proposal head");

    bool dflash_vision_rejected = false;
    try {
        (void)parse({"starlight-serve", "model.starlight", "--spec", "dflash", "--draft-tokens", "15",
                     "--vision"});
    } catch (const std::invalid_argument&) { dflash_vision_rejected = true; }
    failures += check(dflash_vision_rejected, "DFlash and Vision were accepted together");

    bool dflash2_no_sidecar_rejected = false;
    try {
        (void)parse({"starlight-serve", "model.starlight", "--spec", "dflash2", "--draft-tokens", "7"});
    } catch (const std::invalid_argument&) { dflash2_no_sidecar_rejected = true; }
    failures += check(dflash2_no_sidecar_rejected,
                      "--spec dflash2 without --dflash2-sidecar was accepted (silent unbound drafter)");
    const ServeOptions dflash2 = parse({"starlight-serve", "model.starlight", "--spec", "dflash2",
                                        "--draft-tokens", "7", "--max-concurrency", "2",
                                        "--dflash2-sidecar", "dflash2.sidecar.json"});
    failures += check(dflash2.speculative.backend == starlight::SpeculativeBackend::DFlash2 &&
                          dflash2.dflash2_sidecar == "dflash2.sidecar.json",
                      "--dflash2-sidecar did not parse/preserve");
    const ServeOptions dflash2_vision = parse({"starlight-serve", "model.starlight", "--spec", "dflash2", "--draft-tokens", "7",
                                               "--max-concurrency", "2", "--dflash2-sidecar", "x.json", "--vision"});
    failures += check(dflash2_vision.enable_vision &&
                          dflash2_vision.speculative.backend == starlight::SpeculativeBackend::DFlash2,
                      "DFlash2 together with --vision was refused at start-up (it is allowed)");

    const ServeOptions adaptive = parse({"starlight-serve", "model.starlight", "--spec", "mtp",
                                         "--mtp-adaptive", "--mtp-draft-max", "12",
                                         "--mtp-draft-min-adaptive", "3", "--draft-tokens", "3"});
    failures += check(adaptive.speculative.backend == starlight::SpeculativeBackend::Mtp,
                      "--spec mtp did not select MTP");
    failures += check(adaptive.speculative.mtp_adaptive,
                      "--mtp-adaptive did not enable adaptive draft depth");
    failures += check(adaptive.speculative.mtp_draft_max == 12,
                      "--mtp-draft-max did not reach serving options");
    failures += check(adaptive.speculative.mtp_draft_min_adaptive == 3,
                      "--mtp-draft-min-adaptive did not reach serving options");
    failures += check(adaptive.speculative.draft_tokens == 3,
                      "--draft-tokens did not reach serving options");

    bool adaptive_floor_above_ceiling_rejected = false;
    try {
        (void)parse({"starlight-serve", "model.starlight", "--spec", "mtp", "--mtp-adaptive",
                     "--mtp-draft-max", "4", "--mtp-draft-min-adaptive", "8"});
    } catch (const std::invalid_argument&) { adaptive_floor_above_ceiling_rejected = true; }
    failures += check(adaptive_floor_above_ceiling_rejected,
                      "--mtp-draft-min-adaptive above --mtp-draft-max was accepted");

    bool adaptive_draft_exceeds_max_rejected = false;
    try {
        (void)parse({"starlight-serve", "model.starlight", "--spec", "mtp", "--mtp-adaptive",
                     "--mtp-draft-max", "12", "--draft-tokens", "20"});
    } catch (const std::invalid_argument&) { adaptive_draft_exceeds_max_rejected = true; }
    failures += check(adaptive_draft_exceeds_max_rejected,
                      "--draft-tokens above --mtp-draft-max was accepted in adaptive mode");

    const ServeOptions ngram = parse({"starlight-serve", "model.starlight", "--spec", "mtp",
                                     "--mtp-ngram-mod", "--ngram-mod-n-min", "48",
                                     "--ngram-mod-n-max", "64", "--draft-tokens", "3"});
    failures += check(ngram.speculative.mtp_ngram_mod,
                      "--mtp-ngram-mod did not enable the n-gram pool");
    failures += check(ngram.speculative.ngram_mod_n_min == 48,
                      "--ngram-mod-n-min did not reach serving options");
    failures += check(ngram.speculative.ngram_mod_n_max == 64,
                      "--ngram-mod-n-max did not reach serving options");

    bool ngram_min_above_max_rejected = false;
    try {
        (void)parse({"starlight-serve", "model.starlight", "--spec", "mtp", "--mtp-ngram-mod",
                     "--ngram-mod-n-min", "64", "--ngram-mod-n-max", "48"});
    } catch (const std::invalid_argument&) { ngram_min_above_max_rejected = true; }
    failures += check(ngram_min_above_max_rejected,
                      "--ngram-mod-n-min above --ngram-mod-n-max was accepted");

    bool ngram_max_too_small_rejected = false;
    try {
        (void)parse({"starlight-serve", "model.starlight", "--spec", "mtp", "--mtp-ngram-mod",
                     "--ngram-mod-n-min", "1", "--ngram-mod-n-max", "1"});
    } catch (const std::invalid_argument&) { ngram_max_too_small_rejected = true; }
    failures += check(ngram_max_too_small_rejected,
                      "--ngram-mod-n-max < 2 was accepted");

    const ServeOptions seeded = parse({"starlight-serve", "model.starlight", "--spec", "mtp",
                                     "--mtp-ngram-mod", "--ngram-mod-seed", "/tmp/pool_seed.bin",
                                     "--draft-tokens", "3"});
    failures += check(seeded.speculative.ngram_mod_seed == "/tmp/pool_seed.bin",
                      "--ngram-mod-seed did not reach serving options");
    const ServeOptions no_seed = parse({"starlight-serve", "model.starlight", "--spec", "mtp",
                                       "--mtp-ngram-mod", "--draft-tokens", "3"});
    failures += check(no_seed.speculative.ngram_mod_seed.empty(),
                      "ngram_mod_seed was not empty by default");
    bool seed_without_ngram_rejected = false;
    try {
        (void)parse({"starlight-serve", "model.starlight", "--spec", "mtp",
                     "--ngram-mod-seed", "/tmp/pool_seed.bin"});
    } catch (const std::invalid_argument&) { seed_without_ngram_rejected = true; }
    failures += check(seed_without_ngram_rejected,
                      "--ngram-mod-seed without --mtp-ngram-mod was accepted");

    bool implicit_backend_rejected = false;
    try {
        (void)parse({"starlight-serve", "model.starlight", "--draft-tokens", "3"});
    } catch (const std::invalid_argument&) { implicit_backend_rejected = true; }
    failures += check(implicit_backend_rejected, "--draft-tokens selected a backend implicitly");

    const ServeOptions configured = parse({"starlight-serve",
                                           "model.starlight",
                                           "--no-prefix-reuse",
                                           "--vision",
                                           "--max-concurrency",
                                           "4",
                                           "--max-pending-requests",
                                           "12",
                                           "--pending-timeout-ms",
                                           "2500",
                                           "--tool-loop-chars",
                                           "4096",
                                           "--max-context",
                                           "4096",
                                           "--kv-capacity",
                                           "8192",
                                           "--log-stats-interval-ms",
                                           "0",
                                           "--no-preserve-thinking",
                                           "--media-cache-mib",
                                           "256",
                                           "--media-live-mib",
                                           "512",
                                           "--media-preprocess-threads",
                                           "6"});
    failures += check(!configured.allow_prefix_reuse,
                      "--no-prefix-reuse did not disable server prefix reuse");
    failures += check(configured.enable_vision, "--vision did not enable Vision");
    failures += check(!configured.preserve_thinking,
                      "--no-preserve-thinking did not reach serving options");
    failures +=
        check(configured.max_concurrency == 4, "--max-concurrency did not reach serving options");
    failures += check(configured.max_context == 4096 &&
                          configured.kv_capacity.mode == starlight::KvCapacityMode::Explicit &&
                          configured.kv_capacity.explicit_tokens == 8192,
                      "context and KV capacity options were not kept distinct");
    failures += check(configured.max_pending_requests == 12,
                      "--max-pending-requests did not reach serving options");
    failures += check(configured.pending_timeout_ms == 2500,
                      "--pending-timeout-ms did not reach serving options");
    failures += check(configured.tool_loop_chars == 4096,
                      "--tool-loop-chars did not reach serving options");
    failures += check(ServeOptions{}.tool_loop_chars == 8192,
                      "the tool-loop guard is not on by default (the default is 8192)");
    failures += check(configured.log_stats_interval_ms == 0,
                      "--log-stats-interval-ms did not disable periodic reporting");
    failures += check(configured.media_cache_bytes == (256ULL << 20) &&
                          configured.media_live_bytes == (512ULL << 20) &&
                          configured.media_preprocess_threads == 6,
                      "media preparation limits did not reach serving options");

    const ServeOptions response_store =
        parse({"starlight-serve", "model.starlight", "--response-store-max-records", "42",
               "--response-store-max-mib", "8"});
    failures += check(response_store.response_store_max_records == 42 &&
                          response_store.response_store_max_bytes == (8ULL << 20),
                      "Responses store limits did not reach serving options");

    const ServeOptions sampling =
        parse({"starlight-serve", "model.starlight", "--temperature", "0", "--top-p", "0.9", "--top-k",
               "40", "--min-p", "0.1", "--presence-penalty", "1.25", "--frequency-penalty", "-0.5",
               "--seed", "0"});
    failures += check(sampling.sampling_overrides.temperature == 0.0F &&
                          sampling.sampling_overrides.top_p == 0.9F &&
                          sampling.sampling_overrides.top_k == 40 &&
                          sampling.sampling_overrides.min_p == 0.1F &&
                          sampling.sampling_overrides.presence_penalty == 1.25F &&
                          sampling.sampling_overrides.frequency_penalty == -0.5F &&
                          sampling.sampling_overrides.seed == 0,
                      "server sampling flags did not preserve explicit values and zeros");

    {
        const ServeOptions keep_absent = parse({"starlight-serve", "model.starlight"});
        failures += check(!keep_absent.spec_keep_p.has_value(),
                          "--spec-keep-p must be absent by default (relaxed acceptance OFF, the exact rule)");
        const ServeOptions keep_zero = parse({"starlight-serve", "model.starlight", "--spec-keep-p", "0"});
        failures += check(keep_zero.spec_keep_p.has_value() && *keep_zero.spec_keep_p == 0.0F,
                          "--spec-keep-p 0 must be kept as an explicit OFF (it wins over an inherited setting)");
        const auto keep_refuses = [](const char* text) {
            try { (void)parse({"starlight-serve", "model.starlight", "--spec-keep-p", text}); }
            catch (const std::invalid_argument&) { return true; }
            return false;
        };
        for (const char* bad : {"0.001", "0.15", "0.5", "0.999", "1", "1.5", "-0.1", "abc", "0.15x", "", "nan"}) {
            const std::string message = std::string("--spec-keep-p accepted the text '") + bad + "'";
            failures += check(keep_refuses(bad), message.c_str());
        }
        for (const char* name : {"STARLIGHT_SPEC_KEEP_P", "STARLIGHT_FN_SPEC_KEEP_P"}) {
            ::setenv(name, "0.15", 1);
            bool refused = false;
            try { (void)parse({"starlight-serve", "model.starlight"}); }
            catch (const std::invalid_argument&) { refused = true; }
            ::unsetenv(name);
            failures += check(refused, "a retired confidence environment must be refused before model loading");
        }
    }

    GenerationRequest request;
    request.max_tokens = 1;
    starlight::PromptCapabilities prompt_capabilities;
    prompt_capabilities.enable_thinking = true;
    failures += check(to_request_options(request, defaults).execution.allow_prefix_reuse,
                      "default server policy did not reach Engine options");
    failures += check(!to_request_options(request, configured).execution.allow_prefix_reuse,
                      "disabled server policy did not reach Engine options");
    const starlight::RequestOptions inherited_sampling = to_request_options(request, sampling);
    failures += check(inherited_sampling.execution.sampling.temperature == 0.0F &&
                          inherited_sampling.execution.sampling.top_p == 0.9F &&
                          inherited_sampling.execution.sampling.seed == 0,
                      "server sampling overrides did not reach Engine options");
    request.sampling.temperature = 1.1;
    failures += check(to_request_options(request, sampling).execution.sampling.temperature == 1.1F,
                      "request sampling override did not win over the server override");
    failures +=
        check(resolve_prompt_semantics(request, defaults, prompt_capabilities).preserve_thinking,
              "server preserve-thinking default (ON) was not resolved");
    failures +=
        check(!resolve_prompt_semantics(request, configured, prompt_capabilities).preserve_thinking,
              "server --no-preserve-thinking was not resolved");
    request.preserve_thinking = true;
    failures +=
        check(resolve_prompt_semantics(request, configured, prompt_capabilities).preserve_thinking,
              "request preserve-thinking=true did not win over --no-preserve-thinking");
    request.preserve_thinking = false;
    failures +=
        check(!resolve_prompt_semantics(request, defaults, prompt_capabilities).preserve_thinking,
              "request preserve-thinking=false did not win over the ON default");
    failures +=
        check(!resolve_prompt_semantics(request, configured, prompt_capabilities).preserve_thinking,
              "request preserve-thinking override did not win");

    {
        starlight::PromptCapabilities effort_caps;
        effort_caps.enable_thinking                   = true;
        effort_caps.reasoning_effort.low              = true;
        effort_caps.reasoning_effort.medium           = true;
        effort_caps.reasoning_effort.xhigh            = true;
        effort_caps.reasoning_effort.default_effort   = starlight::ReasoningEffort::XHigh;
        const ServeOptions medium_default =
            parse({"starlight-serve", "model.starlight", "--reasoning-effort", "medium"});
        failures += check(medium_default.reasoning_effort == starlight::ReasoningEffort::Medium,
                          "--reasoning-effort medium did not reach serving options");
        failures += check(!defaults.reasoning_effort.has_value(),
                          "server must leave the effort to the template when --reasoning-effort is absent");
        GenerationRequest plain;
        plain.max_tokens = 1;
        failures += check(!resolve_prompt_semantics(plain, defaults, effort_caps).reasoning_effort.has_value(),
                          "no server default and no request effort must leave the template default untouched");
        failures += check(resolve_prompt_semantics(plain, medium_default, effort_caps).reasoning_effort ==
                              starlight::ReasoningEffort::Medium,
                          "server --reasoning-effort default was not applied to a request that names none");
        GenerationRequest low = plain;
        low.reasoning_effort  = RequestedReasoningEffort::Low;
        failures += check(resolve_prompt_semantics(low, medium_default, effort_caps).reasoning_effort ==
                              starlight::ReasoningEffort::Low,
                          "a request's own reasoning_effort did not win over the server default");
        GenerationRequest no_think = plain;
        no_think.enable_thinking   = false;
        failures += check(!resolve_prompt_semantics(no_think, medium_default, effort_caps).reasoning_effort.has_value(),
                          "server effort default must not apply to a request that disables thinking");
        starlight::PromptCapabilities no_effort_caps;
        no_effort_caps.enable_thinking = true;
        failures += check(!resolve_prompt_semantics(plain, medium_default, no_effort_caps).reasoning_effort.has_value(),
                          "a template without effort control must ignore (not fail on) the server default");
        bool bad_value_rejected = false;
        try {
            (void)parse({"starlight-serve", "model.starlight", "--reasoning-effort", "extreme"});
        } catch (const std::invalid_argument&) { bad_value_rejected = true; }
        failures += check(bad_value_rejected, "--reasoning-effort accepted an unknown level");
        bool conflict_rejected = false;
        try {
            (void)parse({"starlight-serve", "model.starlight", "--reasoning-effort", "low", "--no-thinking"});
        } catch (const std::invalid_argument&) { conflict_rejected = true; }
        failures += check(conflict_rejected, "--reasoning-effort combined with --no-thinking was accepted");
        failures += check(serve_usage_text("starlight-serve").find("--reasoning-effort") != std::string::npos,
                          "serve help omits --reasoning-effort");
    }

    failures +=
        check(serve_usage_text("starlight-serve").find("--no-prefix-reuse") != std::string::npos,
              "serve help omits --no-prefix-reuse");
    failures +=
        check(serve_usage_text("starlight-serve").find("--no-preserve-thinking") != std::string::npos,
              "serve help omits --no-preserve-thinking");
    failures += check(serve_usage_text("starlight-serve").find("--vision") != std::string::npos,
                      "serve help omits --vision");
    failures +=
        check(serve_usage_text("starlight-serve").find("--log-stats-interval-ms") != std::string::npos,
              "serve help omits --log-stats-interval-ms");
    failures += check(serve_usage_text("starlight-serve").find("--media-preprocess-threads") !=
                          std::string::npos,
                      "serve help omits media preparation controls");
    failures += check(serve_usage_text("starlight-serve").find("--kv-capacity") != std::string::npos,
                      "serve help omits --kv-capacity");
    failures += check(serve_usage_text("starlight-serve").find("--response-store-max-mib") !=
                          std::string::npos,
                      "serve help omits Responses store limits");
    failures +=
        check(serve_usage_text("starlight-serve").find("identity.model_id") != std::string::npos,
              "serve help omits the artifact-derived model id default");

    const ServeOptions inherited =
        parse({"starlight-serve", "model.starlight", "--max-context", "16384"});
    failures += check(inherited.kv_capacity.mode == starlight::KvCapacityMode::Automatic &&
                          inherited.max_context_explicit && inherited.max_context == 16384,
                      "omitted --kv-capacity must stay automatic (engine resolves at startup)");

    const ServeOptions automatic = parse({"starlight-serve", "model.starlight", "--kv-capacity", "auto"});
    failures += check(automatic.kv_capacity.mode == starlight::KvCapacityMode::Automatic &&
                          automatic.kv_capacity.explicit_tokens == 0 &&
                          automatic.kv_capacity.automatic_headroom_bytes ==
                              starlight::kDefaultKvCapacityHeadroomBytes,
                      "--kv-capacity auto did not select automatic sizing");

    const ServeOptions logged = parse({"starlight-serve", "model.starlight", "--request-log-jsonl",
                                       "requests.jsonl", "--api-key", "do-not-log"});
    failures += check(logged.request_log_jsonl == "requests.jsonl",
                      "--request-log-jsonl did not preserve its path");
    failures +=
        check(serve_usage_text("starlight-serve").find("--request-log-jsonl") != std::string::npos,
              "serve help omits --request-log-jsonl");
    bool secret_present    = false;
    bool redaction_present = false;
    for (const std::string& argument : logged.startup_argv) {
        secret_present    = secret_present || argument == "do-not-log";
        redaction_present = redaction_present || argument == "<redacted>";
    }
    failures += check(!secret_present, "startup argv retained the API key");
    failures += check(redaction_present, "startup argv omitted the API-key redaction marker");

    const ServeOptions kvarn_default =
        parse({"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k4v2"});
    failures += check(kvarn_default.kv_cache == starlight::KvCacheStorage::KvarnK4V2 &&
                          (kvarn_default.cache_type_k_bits == 0 || kvarn_default.cache_type_k_bits == 4) &&
                          (kvarn_default.cache_type_v_bits == 0 || kvarn_default.cache_type_v_bits == 2),
                      "default KVarN tier (k4v2) must be accepted");

    bool wide_k_rejected = false;
    try {
        parse({"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k4v2",
               "--cache-type-k", "kvarn5"});
    } catch (const std::invalid_argument&) { wide_k_rejected = true; }
    failures += check(wide_k_rejected, "KVarN K=5 must be rejected (decode path is 4/2-bit specific)");

    bool wide_v_rejected = false;
    try {
        parse({"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k4v2",
               "--cache-type-v", "kvarn4"});
    } catch (const std::invalid_argument&) { wide_v_rejected = true; }
    failures += check(wide_v_rejected, "KVarN V=4 must be rejected (decode path is 4/2-bit specific)");

    bool kvarn_bf16_wide_ok = false;
    try {
        parse({"starlight-serve", "model.starlight", "--kv-dtype", "bf16",
               "--cache-type-k", "kvarn5"});
        kvarn_bf16_wide_ok = true;
    } catch (const std::invalid_argument&) { kvarn_bf16_wide_ok = false; }
    failures += check(kvarn_bf16_wide_ok,
                      "wide rail width on a non-KVarN backend must not be rejected");

    failures += check(serve_usage_text("starlight-serve").find("--cache-type-k") != std::string::npos,
                      "serve help omits --cache-type-k");

    const auto parses_ok = [&](const std::vector<std::string>& args) {
        try { parse(args); return true; } catch (const std::invalid_argument&) { return false; }
    };

    const std::vector<std::string> k5v4_args =
        {"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k5v4"};
    const std::vector<std::string> k4v4_args =
        {"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k4v4"};
    const std::vector<std::string> q4_args =
        {"starlight-serve", "model.starlight", "--kv-dtype", "q4_0"};

    ::unsetenv("STARLIGHT_ALLOW_UNVALIDATED_KV_DTYPE");
    failures += check(parses_ok(k5v4_args),
                      "kvarn_k5v4 serves by default (§5 evidence complete, KLD waived)");
    failures += check(parses_ok(k4v4_args),
                      "kvarn_k4v4 serves by default (§5 evidence complete, KLD waived)");
    failures += check(parses_ok(q4_args),
                      "q4_0 serves by default (I4 prefill fill+attention wired on)");

    const std::vector<std::string> k3v3_args =
        {"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k3v3"};
    failures += check(parses_ok(k3v3_args),
                      "kvarn_k3v3 serves by default (Phase D wired: prologue+dispatch+verify)");
    failures += check(parses_ok({"starlight-serve", "model.starlight", "--kv-dtype", "k3v3"}),
                      "k3v3 alias serves by default (same arm as kvarn_k3v3)");
    failures += check(parses_ok({"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k3v3",
                                 "--cache-type-k", "kvarn3", "--cache-type-v", "kvarn3"}),
                      "matching k3v3 overrides pass silently (guard silent on good input)");
    failures += check(!parses_ok({"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k3v3",
                                  "--cache-type-k", "kvarn4"}),
                      "k3v3 width guard: --cache-type-k kvarn4 refuses (tier serves k3)");

    failures += check(!parses_ok({"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k5v4",
                                  "--cache-type-k", "kvarn4"}),
                      "k5v4 width guard: --cache-type-k kvarn4 refuses (tier serves k5)");
    failures += check(!parses_ok({"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k4v4",
                                  "--cache-type-k", "kvarn5"}),
                      "k4v4 width guard: --cache-type-k kvarn5 refuses (tier serves k4)");
    failures += check(parses_ok({"starlight-serve", "model.starlight", "--kv-dtype", "kvarn_k4v4",
                                 "--cache-type-k", "kvarn4", "--cache-type-v", "kvarn4"}),
                      "matching k4v4 overrides pass silently (guard silent on good input)");

    ::setenv("STARLIGHT_ALLOW_UNVALIDATED_KV_DTYPE", "1", 1);
    failures += check(parses_ok(q4_args),
                      "q4_0 parses with a stale hatch env set (no refusal left to bypass)");
    failures += check(parses_ok(k3v3_args),
                      "k3v3 serves even with a stale hatch env set (no refusal left to bypass)");
    ::unsetenv("STARLIGHT_ALLOW_UNVALIDATED_KV_DTYPE");

    failures += check(!defaults.expose, "expose is unexpectedly true by default");
    failures += check(!defaults.no_dashboard, "no_dashboard is unexpectedly true by default");
    failures += check(defaults.history_limit == 512, "history_limit default is not 512");
    failures += check(defaults.history_max_bytes == (64ULL << 20), "history_max_bytes default is not 64 MiB");

    const ServeOptions exposed = parse({"starlight-serve", "model.starlight", "--expose"});
    failures += check(exposed.expose, "--expose was not recognized");
    failures += check(exposed.host == "0.0.0.0", "--expose did not set host to 0.0.0.0");
    failures += check(exposed.enable_cors, "--expose did not enable CORS");

    const ServeOptions nodash = parse({"starlight-serve", "model.starlight", "--no-dashboard"});
    failures += check(nodash.no_dashboard, "--no-dashboard was not recognized");

    const ServeOptions custom_hist = parse({"starlight-serve", "model.starlight",
                                            "--history-limit", "256",
                                            "--history-max-bytes", "1048576"});
    failures += check(custom_hist.history_limit == 256, "--history-limit was not parsed");
    failures += check(custom_hist.history_max_bytes == 1048576, "--history-max-bytes was not parsed");

    failures += check(!parses_ok({"starlight-serve", "model.starlight", "--history-limit", "0"}),
                      "--history-limit 0 must be rejected");

    failures += check(!parses_ok({"starlight-serve", "model.starlight", "--history-max-bytes", "0"}),
                      "--history-max-bytes 0 must be rejected");

    failures += check(!parses_ok({"starlight-serve", "model.starlight", "--expose", "--api-key", "explicit-key"}),
                      "--expose combined with --api-key must be rejected");

    const std::string usage = serve_usage_text("starlight-serve");
    failures += check(usage.find("--expose") != std::string::npos, "usage text missing --expose");
    failures += check(usage.find("--no-dashboard") != std::string::npos, "usage text missing --no-dashboard");
    failures += check(usage.find("--history-limit") != std::string::npos, "usage text missing --history-limit");
    failures += check(usage.find("--history-max-bytes") != std::string::npos, "usage text missing --history-max-bytes");
    failures += check(usage.find("--api-keys-file") != std::string::npos, "usage text missing --api-keys-file");

    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
