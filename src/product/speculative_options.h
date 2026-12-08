#pragma once

#include "starlight/types.h"

#include <stdexcept>
#include <string>
#include <string_view>

namespace starlight::product {

[[nodiscard]] inline SpeculativeBackend parse_speculative_backend(std::string_view value) {
    if (value == "mtp") { return SpeculativeBackend::Mtp; }
    if (value == "dflash") { return SpeculativeBackend::DFlash; }
    if (value == "dflash2") { return SpeculativeBackend::DFlash2; }
    throw std::invalid_argument("invalid speculative backend: " + std::string(value));
}

[[nodiscard]] inline const char* speculative_backend_name(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::None:
        return "none";
    case SpeculativeBackend::Mtp:
        return "mtp";
    case SpeculativeBackend::DFlash:
        return "dflash";
    case SpeculativeBackend::DFlash2:
        return "dflash2";
    }
    return "unknown";
}

inline void validate_speculative_cli_options(const SpeculativeOptions& options) {
    switch (options.backend) {
    case SpeculativeBackend::None:
        if (options.draft_tokens != 0 || options.proposal_head != ProposalHead::Full) {
            throw std::invalid_argument(
                "--draft-tokens and --lm-head-draft require --spec mtp|dflash|dflash2");
        }
        return;
    case SpeculativeBackend::Mtp:
        if (options.mtp_adaptive) {
            if (options.mtp_draft_max < 2) {
                throw std::invalid_argument("--mtp-draft-max must be >= 2 for --mtp-adaptive");
            }
            if (options.mtp_draft_min_adaptive < 1 ||
                options.mtp_draft_min_adaptive > options.mtp_draft_max) {
                throw std::invalid_argument(
                    "--mtp-draft-min-adaptive must be in [1, --mtp-draft-max]");
            }
            if (options.draft_tokens > options.mtp_draft_max) {
                throw std::invalid_argument(
                    "--spec mtp --draft-tokens must be in [1, " +
                    std::to_string(options.mtp_draft_max) + "] with --mtp-adaptive");
            }
        } else {
            if (options.draft_tokens == 0 || options.draft_tokens > 5) {
                throw std::invalid_argument("--spec mtp requires --draft-tokens in [1,5]");
            }
        }
        if (options.mtp_ngram_mod) {
            if (options.ngram_mod_n_max < 2) {
                throw std::invalid_argument("--ngram-mod-n-max must be >= 2");
            }
            if (options.ngram_mod_n_min < 1 || options.ngram_mod_n_min > options.ngram_mod_n_max) {
                throw std::invalid_argument(
                    "--ngram-mod-n-min must be in [1, --ngram-mod-n-max]");
            }
        }
        if (!options.mtp_ngram_mod && !options.ngram_mod_seed.empty()) {
            throw std::invalid_argument("--ngram-mod-seed requires --mtp-ngram-mod");
        }
        return;
    case SpeculativeBackend::DFlash:
        if (options.draft_tokens == 0 || options.draft_tokens > 15) {
            throw std::invalid_argument("--spec dflash requires --draft-tokens in [1,15]");
        }
        return;
    case SpeculativeBackend::DFlash2:
        if (options.draft_tokens == 0 || options.draft_tokens > 7) {
            throw std::invalid_argument("--spec dflash2 requires --draft-tokens in [1,7]");
        }
        if (options.mtp_adaptive || options.mtp_ngram_mod || !options.ngram_mod_seed.empty()) {
            throw std::invalid_argument(
                "--spec dflash2 does not support --mtp-adaptive/--mtp-ngram-mod/--ngram-mod-seed");
        }
        return;
    }
    throw std::invalid_argument("invalid speculative backend");
}

}
