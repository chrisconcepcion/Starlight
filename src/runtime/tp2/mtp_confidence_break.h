#pragma once

#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>

namespace starlight::runtime::tp2 {

struct MtpConfidenceBreak {
    static constexpr double kDefaultTau = 0.35;
    double tau = kDefaultTau;

    std::atomic<double> prod_conf{1.0};
    std::atomic<int> steps_run{0};

    void reset() {
        prod_conf.store(1.0, std::memory_order_relaxed);
        steps_run.store(0, std::memory_order_relaxed);
    }

    void observe(double conf) {
        if (conf < 0.0) conf = 0.0;
        if (conf > 1.0) conf = 1.0;
        double cur = prod_conf.load(std::memory_order_relaxed);
        while (!prod_conf.compare_exchange_weak(cur, cur * conf,
                                                std::memory_order_relaxed)) {}
        steps_run.fetch_add(1, std::memory_order_relaxed);
    }

    void observe_d0(double conf) {
        if (conf < 0.0) conf = 0.0;
        if (conf > 1.0) conf = 1.0;
        double cur = prod_conf.load(std::memory_order_relaxed);
        while (!prod_conf.compare_exchange_weak(cur, cur * conf,
                                                std::memory_order_relaxed)) {}
    }

    bool should_break() const { return prod_conf.load(std::memory_order_relaxed) < tau; }

    int drafts_produced() const { return 1 + steps_run.load(std::memory_order_relaxed); }

    int saved_steps(int rk) const {
        const int full_steps = rk - 1;
        return steps_run < full_steps ? full_steps - steps_run : 0;
    }
};

inline int clamp_accepted(int n_acc_raw, int n_draft) {
    assert(n_draft >= 0);
    if (n_acc_raw > n_draft) return n_draft;
    return n_acc_raw < 0 ? 0 : n_acc_raw;
}

struct FirstMissHistogram {
    static constexpr int kMaxDepth = 7;

    std::array<std::array<long, kMaxDepth + 1>, kMaxDepth + 1> counts{{}};
    long mtp_rounds = 0;

    void reset() {
        counts = {};
        mtp_rounds = 0;
    }

    void add(int rk, int a) {
        assert(rk >= 1 && rk <= kMaxDepth);
        assert(a >= 0 && a <= rk);
        ++counts[rk][a];
        ++mtp_rounds;
    }

    long rounds_at(int rk) const {
        long t = 0;
        for (long v : counts[rk]) t += v;
        return t;
    }

    double p_full(int rk) const {
        const long t = rounds_at(rk);
        return t ? static_cast<double>(counts[rk][rk]) / t : 0.0;
    }

    double mean_a(int rk) const {
        const long t = rounds_at(rk);
        if (!t) return 0.0;
        double s = 0.0;
        for (int a = 0; a <= rk; ++a) s += static_cast<double>(a) * counts[rk][a];
        return s / t;
    }

    double e_saved(int rk) const {
        const long t = rounds_at(rk);
        if (!t) return 0.0;
        double e = 0.0;
        for (int a = 0; a < rk; ++a) e += static_cast<double>(rk - 1 - a) * counts[rk][a];
        return e / t;
    }
};

}
