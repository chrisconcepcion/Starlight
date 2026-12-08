#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>

namespace starlight::runtime::tp2 {

inline constexpr std::uint32_t kSessionUnreported = std::numeric_limits<std::uint32_t>::max();

[[nodiscard]] inline std::uint32_t session_step_tokens(std::uint32_t& reported, std::uint32_t read_now, std::uint32_t prompt, std::uint32_t restored) noexcept {
    const std::uint32_t now  = std::min(read_now, prompt);
    const std::uint32_t base = reported != kSessionUnreported ? reported : std::min(restored, prompt);
    reported                 = std::max(now, base);
    return now > base ? now - base : 0U;
}

}
