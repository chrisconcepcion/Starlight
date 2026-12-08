#pragma once

#include <cstdint>
#include <limits>

namespace starlight::runtime::tp2 {

inline constexpr std::uint32_t kReadPollDefaultTokens = 16384;

[[nodiscard]] inline std::uint32_t read_poll_threshold(const char* text) noexcept {
    if (text == nullptr || *text == '\0') { return kReadPollDefaultTokens; }
    std::uint64_t value = 0;
    for (const char* p = text; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') { return kReadPollDefaultTokens; }
        value = value * 10U + static_cast<std::uint64_t>(*p - '0');
        if (value > std::numeric_limits<std::uint32_t>::max()) { return kReadPollDefaultTokens; }
    }
    return static_cast<std::uint32_t>(value);
}

[[nodiscard]] constexpr bool read_is_polled(bool has_flag, std::uint32_t tokens_to_read, std::uint32_t chunk, std::uint32_t threshold) noexcept {
    return has_flag && threshold != 0U && chunk != 0U && tokens_to_read >= threshold && tokens_to_read > chunk;
}

}
