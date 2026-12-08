#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace starlight::flash_next::serve {

inline std::size_t tail_period(std::string_view text, std::size_t span) {
    if (span == 0 || text.size() < span) return 0;
    const std::string_view tail = text.substr(text.size() - span);
    std::vector<std::uint32_t> border(span, 0U);
    for (std::size_t i = 1; i < span; ++i) {
        std::uint32_t k = border[i - 1];
        while (k > 0 && tail[i] != tail[k]) k = border[k - 1];
        if (tail[i] == tail[k]) ++k;
        border[i] = k;
    }
    return span - border[span - 1];
}

inline bool tail_is_periodic(std::string_view text, std::size_t span, std::size_t max_period) {
    if (max_period == 0) return false;
    const std::size_t p = tail_period(text, span);
    return p != 0 && p <= max_period && p * 4 <= span;
}

class ToolLoopGuard {
public:
    explicit ToolLoopGuard(std::size_t span, std::size_t max_period = 512, std::size_t stride = 1024) : span_(span), max_period_(max_period), stride_(stride == 0 ? 1 : stride) {}

    bool released() const { return released_; }
    bool on() const { return span_ != 0 && !off_; }
    std::size_t period() const { return period_; }
    std::size_t held_bytes() const { return raw_.size() - published_; }

    std::string feed(const std::string& clean, const std::string& visible) {
        if (!on() || released_) return {};
        raw_ += clean;
        published_ += visible.size();
        if (published_ > raw_.size()) {
            off_ = true;
            raw_.clear();
            return {};
        }
        const std::size_t held = raw_.size() - published_;
        if (held == 0 || published_ >= 65536) {
            raw_.erase(0, published_);
            published_ = 0;
        }
        if (held < span_) return {};
        if (held < checked_at_) checked_at_ = 0;
        if (checked_at_ != 0 && held - checked_at_ < stride_) return {};
        checked_at_ = held;
        const std::size_t p = tail_period(raw_, span_);
        if (p == 0 || p > max_period_ || p * 4 > span_) return {};
        released_ = true;
        period_ = p;
        std::string out = raw_.substr(published_);
        raw_.clear();
        raw_.shrink_to_fit();
        published_ = 0;
        return out;
    }

private:
    std::size_t span_, max_period_, stride_;
    std::string raw_;
    std::size_t published_ = 0, checked_at_ = 0, period_ = 0;
    bool released_ = false, off_ = false;
};

}
