#pragma once

#include "starlight/types.h"

#include <cstdlib>
#include <optional>
#include <string>

namespace starlight::product {

inline constexpr int kDFlash2MaxLanes       = 3;
inline constexpr int kDFlash2MaxWindow      = 7;
inline constexpr int kDFlash2MaxWindowKvarn = 5;
inline constexpr int kTp2MtpMaxDraftTokens  = 3;

[[nodiscard]] inline bool dflash2_allow_k7_seam() noexcept {
    const char* value = std::getenv("STARLIGHT_DFLASH2_ALLOW_K7");
    return value != nullptr && value[0] == '1';
}

[[nodiscard]] inline constexpr int dflash2_served_window_max(KvCacheStorage kv) noexcept {
    return kv == KvCacheStorage::Int4Group64 ? kDFlash2MaxWindow : kDFlash2MaxWindowKvarn;
}

[[nodiscard]] inline constexpr bool dflash2_two_card_kv_served(KvCacheStorage kv) noexcept {
    return kv == KvCacheStorage::KvarnK4V2 || kv == KvCacheStorage::KvarnK3V3 || kv == KvCacheStorage::Int4Group64 || kv == KvCacheStorage::Int8Group64 || kv == KvCacheStorage::BFloat16 ||
           kv == KvCacheStorage::KvarnK5V4 || kv == KvCacheStorage::KvarnK4V4 || kv == KvCacheStorage::Nvfp4Group16;
}

inline constexpr const char* kDFlash2KvRefusal =
    "DFlash2 batched admission: KV tier not served (served: q4_0, int8, bf16, nvfp4, kvarn_k3v3, kvarn_k4v2, kvarn_k4v4, kvarn_k5v4 -- with one chat or several)";

[[nodiscard]] inline std::optional<std::string> two_card_refusal(const EngineOptions& options) {
    const SpeculativeOptions& speculative = options.speculative;
    switch (speculative.backend) {
    case SpeculativeBackend::DFlash2: {
        if (options.max_concurrency < 1 || options.max_concurrency > static_cast<std::uint32_t>(kDFlash2MaxLanes)) {
            return "DFlash2 batched admission: max_concurrency=" + std::to_string(options.max_concurrency) + " outside [1," +
                   std::to_string(kDFlash2MaxLanes) + "] domain (kDFlash2MaxLanes) (need lanes in [1," + std::to_string(kDFlash2MaxLanes) +
                   "], have=" + std::to_string(options.max_concurrency) + ")";
        }
        if (speculative.draft_tokens > static_cast<std::uint32_t>(kDFlash2MaxWindow)) {
            return "TP2 DFlash2 draft_tokens=" + std::to_string(speculative.draft_tokens) +
                   " is not supported (the DFlash2 drafting window must be in [1,7])";
        }
        if (options.dflash2_sidecar.empty()) {
            return "TP2 --spec dflash2: --dflash2-sidecar PATH is required (the capacity proposal must MEASURE the drafter's backing; "
                   "§22.17 / §22.8, ACT-255)";
        }
        if (!dflash2_two_card_kv_served(options.kv_cache)) { return std::string(kDFlash2KvRefusal); }
        const int window = speculative.draft_tokens == 0 ? kDFlash2MaxWindow : static_cast<int>(speculative.draft_tokens);
        if (window > dflash2_served_window_max(options.kv_cache) && !dflash2_allow_k7_seam()) {
            return "DFlash2 drafting window " + std::to_string(window) + " is above what this cache type serves (DFlash2 single-seq: drafting window must be in [1," +
                   std::to_string(dflash2_served_window_max(options.kv_cache)) + "]; STARLIGHT_DFLASH2_ALLOW_K7=1 opens the diagnostic seam)";
        }
        return std::nullopt;
    }
    case SpeculativeBackend::Mtp:
        if (speculative.mtp_adaptive || speculative.mtp_ngram_mod || !speculative.ngram_mod_seed.empty()) {
            return "TP2 --spec mtp: --mtp-adaptive, --mtp-ngram-mod and --ngram-mod-seed are not served by the two-card engine (its one runner verifies a block of draft_tokens + 1 words for every chat; "
                   "the adaptive depth and the n-gram-mod chain belonged to the one-chat runner, which is gone); start without them";
        }
        if (!speculative.mtp_adaptive && speculative.draft_tokens > static_cast<std::uint32_t>(kTp2MtpMaxDraftTokens)) {
            return "TP2 MTP draft_tokens=" + std::to_string(speculative.draft_tokens) +
                   " is not supported (draft_tokens must be in [0, 3]; k=4 is memory-bandwidth saturated and regresses performance)";
        }
        return std::nullopt;
    case SpeculativeBackend::DFlash:
        return std::string("--spec dflash is not served by TP2 (in-tree DFlash is 35B-only; DFlash2 lands)");
    case SpeculativeBackend::None:
        return std::nullopt;
    }
    return std::nullopt;
}

[[nodiscard]] inline std::optional<std::string> one_card_refusal(const EngineOptions& options) {
    const SpeculativeOptions& speculative = options.speculative;
    switch (speculative.backend) {
    case SpeculativeBackend::DFlash2:
        if (speculative.draft_tokens == 0 || speculative.draft_tokens > static_cast<std::uint32_t>(kDFlash2MaxWindow)) {
            return std::string("DFlash2 draft window must be in [1,7]");
        }
        if (options.max_concurrency != 1) { return std::string("DFlash2 requires --max-concurrency 1 on the single-GPU runtime"); }
        return std::nullopt;
    case SpeculativeBackend::DFlash:
        return std::string("DFlash is not supported by this target");
    case SpeculativeBackend::Mtp:
    case SpeculativeBackend::None:
        return std::nullopt;
    }
    return std::nullopt;
}

[[nodiscard]] inline std::optional<std::string> engine_refusal(const EngineOptions& options) {
    return options.devices.size() >= 2 ? two_card_refusal(options) : one_card_refusal(options);
}

}
