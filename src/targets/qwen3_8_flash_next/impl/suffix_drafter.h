#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace starlight::flash_next {

class SuffixDrafter {
public:
    static constexpr int WAYS = 4;

    explicit SuffixDrafter(int min_match = 3, int max_match = 32, std::size_t capacity_tokens = 1u << 19)
        : min_match_(std::max(3, min_match)), max_match_(std::max(min_match, max_match)) {
        std::size_t cap = 1;
        while (cap < capacity_tokens * 2) cap <<= 1;
        table_.assign(cap, Slot{});
        mask_ = cap - 1;
        hist_.reserve(capacity_tokens);
    }

    void reset() {
        hist_.clear();
        std::fill(table_.begin(), table_.end(), Slot{});
        last_match_ = 0;
    }

    void append(const std::int32_t* tokens, std::size_t n) {
        for (std::size_t i = 0; i < n; ++i) {
            hist_.push_back(tokens[i]);
            const std::size_t end = hist_.size() - 1;
            if (end < 2) continue;
            Slot* s = find_slot(key_at(end), true);
            if (!s) continue;
            for (int w = WAYS - 1; w > 0; --w) s->pos[w] = s->pos[w - 1];
            s->pos[0] = static_cast<std::uint32_t>(end);
            if (s->n < WAYS) ++s->n;
        }
    }

    void append(std::int32_t token) { append(&token, 1); }

    int propose(int max_k, std::int32_t* out) {
        last_match_ = 0;
        const std::size_t n = hist_.size();
        if (n < 4 || max_k <= 0) return 0;
        const std::size_t cur = n - 1;
        const Slot* s = find_slot(key_at(cur), false);
        if (!s) return 0;
        std::size_t best_end = 0;
        int best_len = 0;
        for (int w = 0; w < s->n; ++w) {
            const std::size_t p = s->pos[w];
            if (p >= cur) continue;
            int len = 0;
            while (len < max_match_ && len <= static_cast<int>(p) && hist_[p - len] == hist_[cur - len]) ++len;
            if (len > best_len) { best_len = len; best_end = p; }
        }
        if (best_len < min_match_) return 0;
        last_match_ = best_len;
        int k = 0;
        for (std::size_t q = best_end + 1; q < n && k < max_k; ++q) out[k++] = hist_[q];
        return k;
    }

    int last_match() const { return last_match_; }
    std::size_t size() const { return hist_.size(); }

private:
    struct Slot {
        std::uint64_t key = 0;
        std::uint32_t pos[WAYS] = {};
        std::uint8_t n = 0;
    };

    static std::uint64_t mix(std::uint64_t x) {
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        x *= 0xc4ceb9fe1a85ec53ull;
        return x ^ (x >> 33);
    }

    std::uint64_t key_at(std::size_t end) const {
        const std::uint64_t a = static_cast<std::uint32_t>(hist_[end - 2]);
        const std::uint64_t b = static_cast<std::uint32_t>(hist_[end - 1]);
        const std::uint64_t c = static_cast<std::uint32_t>(hist_[end]);
        return mix(a * 0x9E3779B97F4A7C15ull ^ mix(b + 0x632BE59BD9B4E019ull) ^ (c << 1)) | 1ull;
    }

    Slot* find_slot(std::uint64_t key, bool insert) {
        for (std::size_t i = key & mask_, probes = 0; probes <= mask_; i = (i + 1) & mask_, ++probes) {
            Slot& s = table_[i];
            if (s.key == key) return &s;
            if (s.key == 0) {
                if (!insert) return nullptr;
                s.key = key;
                return &s;
            }
        }
        return nullptr;
    }

    int min_match_;
    int max_match_;
    std::vector<std::int32_t> hist_;
    std::vector<Slot> table_;
    std::size_t mask_ = 0;
    int last_match_ = 0;
};

}
