#pragma once

#include "runtime/tp2/join_policy.h"
#include "runtime/tp2/lane_cache_entry.h"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <vector>

namespace starlight::runtime::tp2 {

class TpLaneMirror {
public:
    explicit TpLaneMirror(std::size_t lanes) : copies_(lanes) {}

    TpLaneMirror(const TpLaneMirror&)            = delete;
    TpLaneMirror& operator=(const TpLaneMirror&) = delete;

    [[nodiscard]] std::size_t lanes() const noexcept { return copies_.size(); }

    void refresh(std::size_t lane, const LaneCacheEntry& entry) {
        std::lock_guard lock(mutex_);
        LaneCacheEntry& m      = copies_.at(lane);
        m.cache_valid          = entry.cache_valid;
        m.cached_tokens        = entry.cached_tokens;
        m.gdn_ckpt_valid       = entry.gdn_ckpt_valid;
        m.gdn_ckpt_token_count = entry.gdn_ckpt_token_count;
    }

    void clear(std::size_t lane) {
        std::lock_guard lock(mutex_);
        copies_.at(lane) = LaneCacheEntry{};
    }

    [[nodiscard]] std::uint32_t claim(std::size_t lane, const std::vector<int>& prompt) const {
        std::lock_guard lock(mutex_);
        if (lane >= copies_.size()) { return 0; }
        return static_cast<std::uint32_t>(join_lane_claim(prompt, copies_, static_cast<int>(lane)));
    }

    [[nodiscard]] std::uint32_t retained_tokens(std::size_t lane) const {
        std::lock_guard lock(mutex_);
        if (lane >= copies_.size()) { return 0; }
        const LaneCacheEntry& m = copies_[lane];
        return m.cache_valid ? static_cast<std::uint32_t>(m.cached_tokens.size()) : 0U;
    }

private:
    mutable std::mutex mutex_;
    std::vector<LaneCacheEntry> copies_;
};

}
