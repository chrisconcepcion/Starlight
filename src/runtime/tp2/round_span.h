#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace starlight::runtime::tp2 {

inline constexpr std::size_t kRoundSpanMaxLanes = 8;

struct RoundStretch {
    std::int64_t rounds = 0;
    std::int64_t tokens = 0;
    std::chrono::steady_clock::time_point first_start{};
    std::chrono::steady_clock::time_point last_end{};

    [[nodiscard]] double span_ms() const noexcept {
        return rounds == 0 ? 0.0 : std::chrono::duration<double, std::milli>(last_end - first_start).count();
    }
    [[nodiscard]] double tokens_per_second() const noexcept {
        const double ms = span_ms();
        return ms > 0.0 ? static_cast<double>(tokens) * 1000.0 / ms : 0.0;
    }
};

class RoundSpans {
public:
    void note(std::size_t lanes, std::chrono::steady_clock::time_point start, std::chrono::steady_clock::time_point end, std::int64_t tokens) noexcept {
        if (lanes == 0 || lanes > kRoundSpanMaxLanes) { return; }
        for (std::size_t k = 1; k <= kRoundSpanMaxLanes; ++k) {
            if (k != lanes) { open_[k] = false; }
        }
        RoundStretch& cur = current_[lanes];
        if (!open_[lanes]) { cur = RoundStretch{}; cur.first_start = start; open_[lanes] = true; }
        cur.rounds += 1;
        cur.tokens += tokens;
        cur.last_end = end;
        if (cur.tokens > best_[lanes].tokens) { best_[lanes] = cur; }
    }

    [[nodiscard]] const RoundStretch& best(std::size_t lanes) const noexcept { return best_[lanes <= kRoundSpanMaxLanes ? lanes : 0]; }

    [[nodiscard]] std::string lines() const {
        std::string out;
        for (std::size_t k = 2; k <= kRoundSpanMaxLanes; ++k) {
            const RoundStretch& b = best_[k];
            if (b.rounds == 0) { continue; }
            char buf[200];
            std::snprintf(buf, sizeof buf, "[MB-SPAN] lanes=%zu rounds=%lld tokens=%lld span_ms=%.1f tok_per_s=%.1f\n", k, static_cast<long long>(b.rounds), static_cast<long long>(b.tokens), b.span_ms(),
                          b.tokens_per_second());
            out += buf;
        }
        return out;
    }

private:
    std::array<RoundStretch, kRoundSpanMaxLanes + 1> current_{};
    std::array<RoundStretch, kRoundSpanMaxLanes + 1> best_{};
    std::array<bool, kRoundSpanMaxLanes + 1> open_{};
};

}
