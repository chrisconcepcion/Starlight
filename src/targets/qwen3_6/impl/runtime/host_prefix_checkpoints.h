#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace starlight::targets::qwen3_6::detail {

template <class A, class B>
[[nodiscard]] std::size_t common_prefix_length(const A& a, const B& b) {
    const std::size_t n = std::min<std::size_t>(a.size(), b.size());
    std::size_t k       = 0;
    while (k < n && a[k] == b[k]) { ++k; }
    return k;
}

[[nodiscard]] constexpr std::uint32_t clamp_chunk_to_stride(std::uint32_t cursor,
                                                            std::uint32_t nominal,
                                                            std::uint32_t stride) noexcept {
    if (stride == 0 || nominal == 0) { return nominal; }
    const std::uint64_t next = (static_cast<std::uint64_t>(cursor) / stride + 1ULL) * stride;
    const std::uint64_t end  = static_cast<std::uint64_t>(cursor) + nominal;
    return end > next ? static_cast<std::uint32_t>(next - cursor) : nominal;
}

[[nodiscard]] inline std::uint32_t grid_checkpoint_frontier(
    std::uint32_t frontier, std::uint32_t grid, std::span<const std::uint8_t> token_types) noexcept {
    if (grid <= 1 || frontier == 0 || frontier > token_types.size()) { return frontier; }
    const std::uint32_t rounded = frontier - frontier % grid;
    if (rounded == frontier) { return frontier; }
    for (std::uint32_t i = rounded; i < frontier; ++i) {
        if (token_types[i] != 0) { return frontier; }
    }
    return rounded;
}

[[nodiscard]] constexpr bool mtp_bridge_entry_retained(
    std::uint32_t base, std::uint32_t prompt_tokens, std::uint32_t mtp_kv_valid,
    std::size_t resident_tokens, bool resident_agrees_through_base_token, bool has_media) noexcept {
    return base != 0 && base < prompt_tokens && !has_media && mtp_kv_valid >= base &&
           resident_tokens > base && resident_agrees_through_base_token;
}

[[nodiscard]] constexpr std::uint64_t count_prefill_chunks(std::uint32_t base,
                                                           std::uint32_t prompt_tokens,
                                                           std::uint32_t chunk,
                                                           std::uint32_t stride) noexcept {
    std::uint64_t steps  = 0;
    std::uint32_t cursor = base;
    while (cursor < prompt_tokens) {
        const std::uint32_t nominal = std::min(chunk, prompt_tokens - cursor);
        const std::uint32_t cut     = clamp_chunk_to_stride(cursor, nominal, stride);
        if (cut == 0) { break; }
        cursor += cut;
        ++steps;
    }
    return steps;
}

[[nodiscard]] constexpr bool is_capture_site(std::uint32_t cursor, std::uint32_t prompt_tokens,
                                             std::uint32_t stride) noexcept {
    return stride != 0 && cursor != 0 && cursor < prompt_tokens && cursor % stride == 0;
}

[[nodiscard]] constexpr std::uint32_t restore_limit(std::uint32_t prompt_tokens,
                                                    std::uint32_t drafter_window) noexcept {
    if (prompt_tokens <= 1) { return 0; }
    const std::uint32_t cap = prompt_tokens - 1;
    if (drafter_window == 0) { return cap; }
    return prompt_tokens > drafter_window ? std::min(cap, prompt_tokens - drafter_window) : 0U;
}

template <class Accept>
[[nodiscard]] std::optional<std::uint32_t>
pick_restore_frontier(std::span<const std::uint32_t> frontiers, std::uint32_t current_base,
                      std::uint32_t limit, Accept&& accept) {
    for (std::size_t i = frontiers.size(); i-- > 0;) {
        const std::uint32_t f = frontiers[i];
        if (f <= current_base) { break; }
        if (f > limit) { continue; }
        if (accept(f)) { return f; }
    }
    return std::nullopt;
}

[[nodiscard]] inline std::size_t pick_eviction_victim(std::span<const std::uint32_t> frontiers,
                                                      std::size_t protect_tail) {
    if (frontiers.size() <= protect_tail) { return frontiers.size(); }
    const std::size_t evictable = frontiers.size() - protect_tail;
    std::size_t best            = frontiers.size();
    std::uint64_t best_gap      = std::numeric_limits<std::uint64_t>::max();
    for (std::size_t i = 0; i < evictable; ++i) {
        const std::uint64_t prev = i == 0 ? 0ULL : frontiers[i - 1];
        const std::uint64_t gap =
            i + 1 < frontiers.size() ? static_cast<std::uint64_t>(frontiers[i + 1]) - prev
                                     : std::numeric_limits<std::uint64_t>::max() - 1ULL;
        if (gap < best_gap) {
            best_gap = gap;
            best     = i;
        }
    }
    return best;
}

template <class Buffer>
class CheckpointRing {
public:
    struct Entry {
        std::uint32_t frontier = 0;
        Buffer buffer{};
    };

    explicit CheckpointRing(std::size_t capacity = 0, std::size_t protect_tail = 2)
        : protect_tail_(protect_tail) {
        set_capacity(capacity);
    }

    void set_capacity(std::size_t capacity) {
        capacity_ = capacity;
        entries_.reserve(capacity + 1);
        free_.reserve(capacity + 1);
    }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t size() const noexcept { return entries_.size(); }
    [[nodiscard]] bool empty() const noexcept { return entries_.empty(); }
    [[nodiscard]] const std::vector<Entry>& entries() const noexcept { return entries_; }
    [[nodiscard]] std::vector<std::uint32_t> frontiers() const {
        std::vector<std::uint32_t> out;
        out.reserve(entries_.size());
        for (const Entry& e : entries_) { out.push_back(e.frontier); }
        return out;
    }
    [[nodiscard]] const Entry* find(std::uint32_t frontier) const noexcept {
        for (const Entry& e : entries_) {
            if (e.frontier == frontier) { return &e; }
        }
        return nullptr;
    }

    Entry* acquire(std::uint32_t frontier) {
        if (capacity_ == 0) { return nullptr; }
        if (!entries_.empty() && frontier < entries_.back().frontier) {
            throw std::logic_error("checkpoint ring: captures must arrive in ascending frontier");
        }
        if (!entries_.empty() && frontier == entries_.back().frontier) { return &entries_.back(); }
        Buffer recycled{};
        if (entries_.size() >= capacity_) {
            const std::vector<std::uint32_t> fr = frontiers();
            const std::size_t victim =
                pick_eviction_victim(fr, std::min(protect_tail_, capacity_ - 1));
            if (victim >= entries_.size()) { return nullptr; }
            recycled = std::move(entries_[victim].buffer);
            entries_.erase(entries_.begin() + static_cast<std::ptrdiff_t>(victim));
        }
        if (!recycled_empty(recycled)) {
            entries_.push_back(Entry{frontier, std::move(recycled)});
        } else if (!free_.empty()) {
            entries_.push_back(Entry{frontier, std::move(free_.back())});
            free_.pop_back();
        } else {
            entries_.push_back(Entry{frontier, Buffer{}});
        }
        return &entries_.back();
    }

    void drop_above(std::uint32_t frontier) noexcept {
        while (!entries_.empty() && entries_.back().frontier > frontier) {
            free_.push_back(std::move(entries_.back().buffer));
            entries_.pop_back();
        }
    }

    void clear() noexcept { drop_above(0); }

    [[nodiscard]] std::size_t spare_buffers() const noexcept { return free_.size(); }

private:
    template <class B>
    static bool recycled_empty(const B& b) {
        if constexpr (requires { b.has_value(); }) {
            return !b.has_value();
        } else {
            return b == B{};
        }
    }

    std::size_t capacity_ = 0;
    std::size_t protect_tail_;
    std::vector<Entry> entries_;
    std::vector<Buffer> free_;
};

}
