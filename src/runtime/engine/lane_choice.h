#pragma once

#include <cstdint>

namespace starlight::runtime {

struct LaneCandidate {
    std::uint32_t lane            = 0;
    std::uint32_t reuse           = 0;
    std::uint32_t retained_tokens = 0;
    std::uint64_t last_admit      = 0;
};

[[nodiscard]] constexpr bool lane_choice_prefers(const LaneCandidate& challenger,
                                                 const LaneCandidate& incumbent) noexcept {
    if (challenger.reuse != incumbent.reuse) { return challenger.reuse > incumbent.reuse; }
    if (challenger.retained_tokens != incumbent.retained_tokens) {
        return challenger.retained_tokens < incumbent.retained_tokens;
    }
    return challenger.last_admit < incumbent.last_admit;
}

}
