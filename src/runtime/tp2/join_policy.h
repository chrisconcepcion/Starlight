#pragma once

#include "runtime/tp2/mb_prefix_cache.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace starlight::runtime::tp2 {

namespace join_detail {
[[nodiscard]] inline std::size_t claim(const std::vector<int>& prompt, const std::vector<LaneCacheEntry>& entries, int lane) {
    if (lane < 0 || static_cast<std::size_t>(lane) >= entries.size()) { return 0; }
    const LaneCacheEntry& e = entries[static_cast<std::size_t>(lane)];
    const LanePrefixResolution r = resolve_lane_prefix(e, prompt, static_cast<int>(prompt.size()), std::numeric_limits<int>::max(), true);
    return r.prefix_len > 0 ? r.lcp : 0;
}
}

[[nodiscard]] inline std::size_t join_lane_claim(const std::vector<int>& prompt, const std::vector<LaneCacheEntry>& entries, int lane) { return join_detail::claim(prompt, entries, lane); }

enum class JoinSpeed { Plain, Mtp, DFlash2 };

enum class JoinWhyNot { None, SwitchOff };

struct JoinPlan {
    bool join_runner   = false;
    bool pieces        = false;
    JoinWhyNot why_not = JoinWhyNot::None;
};

[[nodiscard]] inline JoinPlan join_runner_plan(JoinSpeed speed, bool join_on) {
    JoinPlan p;
    if (!join_on) {
        p.why_not = JoinWhyNot::SwitchOff;
        return p;
    }
    p.join_runner = true;
    p.pieces      = true;
    return p;
}

[[nodiscard]] inline std::uint32_t route_lanes(const JoinPlan& plan, int max_concurrency) {
    return plan.join_runner ? static_cast<std::uint32_t>(max_concurrency < 1 ? 1 : max_concurrency) : 1U;
}

[[nodiscard]] constexpr bool d2_extension_round_allowed(bool sampled_lane_live, int server_lanes) {
    return !(sampled_lane_live && server_lanes > 1);
}

[[nodiscard]] inline const char* join_why_not_text(JoinWhyNot w) {
    switch (w) {
        case JoinWhyNot::None: return "";
        case JoinWhyNot::SwitchOff: return "switch off";
    }
    return "?";
}

}
