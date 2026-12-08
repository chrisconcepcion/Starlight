#pragma once
#include <cstdio>

namespace starlight::runtime::tp2 {

struct PosAcceptHistogram {
    static constexpr int kMaxK    = 8;
    static constexpr int kOverflow = kMaxK + 1;
    long h[kOverflow + 1] = {0};
    long rounds = 0;

    void add(int a) noexcept {
        ++rounds;
        ++h[a >= 0 && a <= kMaxK ? a : kOverflow];
    }
    void merge(const PosAcceptHistogram& o) noexcept {
        for (int i = 0; i <= kOverflow; ++i) h[i] += o.h[i];
        rounds += o.rounds;
    }
    bool any() const noexcept { return rounds > 0; }
    void print(const char* tag, int k_proposed) const noexcept {
        std::printf("[T2-POSHIST] %s k=%d rounds=%ld hist=", tag, k_proposed, rounds);
        for (int i = 0; i <= kOverflow; ++i) std::printf(" %ld", h[i]);
        std::printf("\n");
        std::fflush(stdout);
    }
};

}
