#pragma once

#include "runtime/engine/lane_choice.h"
#include "runtime/tp2/join_policy.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace starlight::runtime::tp2 {

[[nodiscard]] inline int route_lane_choice(const std::vector<int>& prompt, const std::vector<LaneCacheEntry>& entries, std::uint32_t free_mask, int lanes) {
    int pick = -1;
    LaneCandidate best{};
    for (int l = 0; l < lanes && l < 32; ++l) {
        if (((free_mask >> l) & 1u) == 0) { continue; }
        const bool holds = static_cast<std::size_t>(l) < entries.size() && entries[static_cast<std::size_t>(l)].cache_valid;
        const LaneCandidate c{.lane            = static_cast<std::uint32_t>(l),
                              .reuse           = static_cast<std::uint32_t>(join_lane_claim(prompt, entries, l)),
                              .retained_tokens = holds ? static_cast<std::uint32_t>(entries[static_cast<std::size_t>(l)].cached_tokens.size()) : 0u,
                              .last_admit      = holds ? entries[static_cast<std::size_t>(l)].last_used : 0u};
        if (pick < 0 || lane_choice_prefers(c, best)) { pick = l; best = c; }
    }
    return pick;
}

}
