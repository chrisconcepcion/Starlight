#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "runtime/tp2/dflash2_walk.cuh"

namespace starlight::runtime::tp2 {

class DFlash2HostLookup {
public:
    struct Config {
        bool enabled = false;
        bool trace   = false;
        walk::LookupParams params{};
    };

    static Config config_from_env(std::uint32_t k, std::uint32_t window) {
        const auto env_u32 = [](const char* name, std::uint32_t fallback) {
            const char* v = std::getenv(name);
            return v != nullptr ? static_cast<std::uint32_t>(std::max(0, std::atoi(v))) : fallback;
        };
        Config c;
        const char* on = std::getenv("RADIANCE_LOOKUP_DRAFT");
        c.enabled      = on == nullptr || on[0] != '0';
        const char* tr = std::getenv("RADIANCE_LOOKUP_TRACE");
        c.trace        = tr != nullptr && tr[0] != '\0' && tr[0] != '0';
        c.params.min_dist    = env_u32("RADIANCE_LOOKUP_MIN_DIST", window);
        c.params.enter_match = env_u32("RADIANCE_LOOKUP_ENTER", 8);
        c.params.stay_match  = env_u32("RADIANCE_LOOKUP_STAY", 3);
        c.params.hot_min     = env_u32("RADIANCE_LOOKUP_HOT", 3);
        c.params.max_match   = env_u32("RADIANCE_LOOKUP_MAXL", 24);
        c.params.k           = k;
        return c;
    }

    void begin(const Config& config, std::span<const int> prompt, int anchor) {
        config_ = config;
        ledger_.assign(prompt.begin(), prompt.end());
        ledger_.push_back(anchor);
        tracker_       = walk::LookupTracker{0, 0};
        last_accepted_ = 0;
        rounds_        = 0;
        hits_          = 0;
        overridden_    = 0;
        last_n_        = 0;
        trace_.clear();
    }

    int apply(std::span<int> drafts) {
        if (!config_.enabled || drafts.size() < config_.params.k || ledger_.empty()) { return 0; }
        ++rounds_;
        const int n = walk::lookup_walk(ledger_.data(), static_cast<std::uint32_t>(ledger_.size()), config_.params,
                                        tracker_, last_accepted_, drafts.data());
        if (n > 0) {
            ++hits_;
            overridden_ += static_cast<std::uint64_t>(n);
        }
        last_n_      = n;
        last_ledger_ = ledger_.size();
        if (config_.trace) { last_drafts_.assign(drafts.begin(), drafts.begin() + std::max(0, n)); }
        return n;
    }

    void commit(std::span<const int> licensed, int accepted) {
        if (!config_.enabled) { return; }
        ledger_.insert(ledger_.end(), licensed.begin(), licensed.end());
        last_accepted_ = static_cast<std::uint32_t>(std::max(0, accepted));
        if (config_.trace) {
            TraceEntry e;
            e.n        = last_n_;
            e.accepted = accepted;
            e.ledger   = last_ledger_;
            if (accepted >= 0 && accepted < last_n_ && static_cast<std::size_t>(accepted) < licensed.size()) {
                e.draft_at_a  = last_drafts_[static_cast<std::size_t>(accepted)];
                e.target_at_a = licensed[static_cast<std::size_t>(accepted)];
            }
            trace_.push_back(e);
        }
    }

    [[nodiscard]] std::string trace_text() const {
        if (!config_.trace) { return {}; }
        std::string out = " trace=";
        for (std::size_t i = 0; i < trace_.size(); ++i) {
            if (i != 0) { out += ','; }
            const TraceEntry& e = trace_[i];
            out += std::to_string(e.n) + '/' + std::to_string(e.accepted);
            if (e.draft_at_a >= 0) { out += ':' + std::to_string(e.draft_at_a) + '>' + std::to_string(e.target_at_a) + '@' + std::to_string(e.ledger); }
        }
        return out;
    }

    [[nodiscard]] bool enabled() const { return config_.enabled; }
    [[nodiscard]] std::size_t ledger_size() const { return ledger_.size(); }
    [[nodiscard]] std::uint64_t rounds() const { return rounds_; }
    [[nodiscard]] std::uint64_t hits() const { return hits_; }
    [[nodiscard]] std::uint64_t overridden() const { return overridden_; }

private:
    Config config_{};
    std::vector<std::int32_t> ledger_;
    walk::LookupTracker tracker_{0, 0};
    std::uint32_t last_accepted_ = 0;
    std::uint64_t rounds_        = 0;
    std::uint64_t hits_          = 0;
    std::uint64_t overridden_    = 0;
    int last_n_                  = 0;
    std::size_t last_ledger_     = 0;
    std::vector<std::int32_t> last_drafts_;
    struct TraceEntry {
        int n = 0;
        int accepted = 0;
        int draft_at_a = -1;
        int target_at_a = -1;
        std::size_t ledger = 0;
    };
    std::vector<TraceEntry> trace_;
};

}
