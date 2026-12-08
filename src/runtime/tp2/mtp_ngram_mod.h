#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace starlight::runtime::tp2 {

struct MtpNgramMod {
    using entry_t = int32_t;
    static constexpr entry_t EMPTY = -1;

    MtpNgramMod(uint16_t n, std::size_t size) : n(n), used(0) {
        entries.resize(size);
        reset();
    }

    std::size_t idx(const entry_t* tokens) const {
        std::size_t res = 0;
        for (std::size_t i = 0; i < n; ++i) {
            res = res * 6364136223846793005ULL + static_cast<std::uint64_t>(tokens[i]);
        }
        return res % entries.size();
    }

    void add(const entry_t* tokens) {
        const std::size_t i = idx(tokens);
        if (entries[i] == EMPTY) { ++used; }
        entries[i] = tokens[n];
    }

    entry_t get(const entry_t* tokens) const { return entries[idx(tokens)]; }

    void reset() {
        std::fill(entries.begin(), entries.end(), EMPTY);
        used = 0;
    }

    std::size_t get_n() const { return n; }
    std::size_t get_used() const { return used; }
    std::size_t size() const { return entries.size(); }
    std::size_t size_bytes() const { return entries.size() * sizeof(entries[0]); }

    int roll(const std::vector<entry_t>& history, std::size_t start, int n_min, int n_max,
             std::vector<entry_t>& out) const {
        if (n_max <= 0 || static_cast<std::size_t>(n) > start + 1) { return 0; }
        std::vector<entry_t> key(n, 0);
        int produced = 0;
        entry_t prev = EMPTY;
        for (int step = 0; step < n_max; ++step) {
            const int huse   = std::max(0, static_cast<int>(n) - step);
            const int pcount = n - huse;
            int w = 0;
            for (int j = 0; j < huse; ++j) {
                key[w++] = history[start - huse + 1 + j];
            }
            for (int j = 0; j < pcount; ++j) {
                key[w++] = out[j];
            }
            const entry_t next = get(key.data());
            if (next == EMPTY) { break; }
            if (next == prev) { break; }
            out.push_back(next);
            ++produced;
            prev = next;
        }
        return produced;
    }

private:
    std::size_t n;
    std::size_t used;
    std::vector<entry_t> entries;
};

}
