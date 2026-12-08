#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace starlight::flash_next {

class SpecGate {
public:
    static constexpr int kRows = 8;
    static constexpr int kBins = 10;

    SpecGate(int kmax, bool enabled) : kmax_(std::max(1, std::min(kmax, kRows - 1))), enabled_(enabled) { reset(); }

    bool enabled() const { return enabled_; }
    void set_enabled(bool on) { enabled_ = on; }
    void set_kmax(int k) { kmax_ = std::max(1, std::min(k, kRows - 1)); }
    int kmax() const { return kmax_; }
    void set_force(bool on) { force_ = on; }

    static int bin(double q) {
        static const double edge[kBins] = {0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.995, 2.0};
        for (int i = 0; i < kBins; ++i)
            if (q < edge[i]) return i;
        return kBins - 1;
    }

    static double nucleus_top1(const float* logit, int n, float temperature, float top_p) {
        if (n <= 0) return 0.0;
        const double T = temperature > 0.f ? double(temperature) : 1.0;
        double w[64], tot = 0.0;
        n = std::min(n, 64);
        for (int j = 0; j < n; ++j) {
            w[j] = std::exp((double(logit[j]) - double(logit[0])) / T);
            tot += w[j];
        }
        double cum = 0.0, kept = 0.0;
        for (int j = 0; j < n; ++j) {
            cum += w[j] / tot;
            kept += w[j];
            if (cum >= double(top_p)) break;
        }
        return w[0] / kept;
    }

    bool extend(int m, const double* q) const {
        if (!enabled_ || m < 1 || m >= kmax_) return false;
        if (force_) return true;
        double prod = 1.0;
        for (int i = 0; i < m; ++i) prod *= a_known(i, q[i]);
        const double gain = prod * a_next(m, q[m - 1]);
        const double price = lambda() * marginal_cost(m);
#if defined(FLASH_GATE_FALSIFIER_INVERT)
        return !(gain > price);
#else
        return gain > price;
#endif
    }

    void observe(int drafted, const double* q, int accepted) {
#if defined(FLASH_GATE_FALSIFIER_FROZEN)
        (void)drafted; (void)q; (void)accepted;
        return;
#endif
        const int reached = std::min(drafted, accepted + 1);
        for (int d = 0; d < reached && d < kRows - 1; ++d) {
            const double hit = d < accepted ? 1.0 : 0.0;
            bump(kn_t_[d][bin(q[d])], kn_h_[d][bin(q[d])], hit);
            if (d >= 1) bump(nx_t_[d][bin(q[d - 1])], nx_h_[d][bin(q[d - 1])], hit);
        }
    }

    void cycle(int drafted, double ms, int tokens) {
#if defined(FLASH_GATE_FALSIFIER_FROZEN)
        (void)drafted; (void)ms; (void)tokens;
        return;
#endif
        if (drafted < 0 || drafted >= kRows || ms <= 0.0) return;
        const double expect = prior_cost(drafted) * scale_;
        const double msc = std::min(std::max(ms, 0.6 * expect), 1.6 * expect);
#if defined(STARLIGHT_FN_CUDA_GATE) || defined(STARLIGHT_FN_GFX1100)
        static const bool rm_on = [] { const char* e = std::getenv("STARLIGHT_FN_SPEC_GATE_RM"); return !(e && e[0] == '0'); }();
        const double a = (rm_on && cn_[drafted] < 8) ? 1.0 / double(cn_[drafted] + 1) : 0.08;
#else
        const double a = cn_[drafted] == 0 ? 0.3 : 0.08;
#endif
        c_[drafted] += a * (msc - c_[drafted]);
        ++cn_[drafted];
        for (int m = 0; m < kRows; ++m)
            if (m != drafted && cn_[m] > 0) c_[m] += 0.004 * (prior_cost(m) * scale_ - c_[m]);
        scale_ += 0.03 * (msc / prior_cost(drafted) - scale_);
        ems_ += 0.03 * (ms - ems_);
        etok_ += 0.03 * (double(tokens) - etok_);
    }

    double lambda() const { return etok_ / ems_; }
    double cost(int m) const {
        if (m < 0) m = 0;
        if (m >= kRows) m = kRows - 1;
        return cn_[m] >= 4 ? c_[m] : prior_cost(m) * scale_;
    }
    double marginal_cost(int m) const {
        return std::max(cost(m + 1) - cost(m), 0.5 * (prior_cost(m + 1) - prior_cost(m)) * scale_);
    }
    double a_known(int d, double q) const { return (kn_h_[idx(d)][bin(q)] + kPseudo * kPriorKnown[prow(d)][bin(q)]) / (kn_t_[idx(d)][bin(q)] + kPseudo); }
    double a_next(int d, double q_prev) const {
        if (d < 1) return 0.5;
        return (nx_h_[idx(d)][bin(q_prev)] + kPseudo * kPriorNext[prow(d)][bin(q_prev)]) / (nx_t_[idx(d)][bin(q_prev)] + kPseudo);
    }

private:
    static constexpr double kPseudo = 24.0;
    static int idx(int d) { return std::max(0, std::min(d, kRows - 2)); }
    static int prow(int d) { return std::min(std::max(d, 0), 2); }
#if defined(STARLIGHT_FN_CUDA_GATE)
    static double prior_cost(int m) { static const double c[kRows] = {11.8, 15.7, 19.8, 23.9, 28.0, 32.1, 36.2, 40.3}; return c[std::max(0, std::min(m, kRows - 1))]; }
#elif defined(STARLIGHT_FN_GFX1100)
    static double prior_cost(int m) { static const double c[kRows] = {14.2, 17.6, 21.2, 24.8, 28.4, 32.0, 35.6, 39.2}; return c[std::max(0, std::min(m, kRows - 1))]; }
#else
    static double prior_cost(int m) { static const double c[kRows] = {17.0, 22.9, 29.5, 37.5, 45.0, 52.5, 60.0, 67.5}; return c[std::max(0, std::min(m, kRows - 1))]; }
#endif
    static void bump(double& t, double& h, double hit) {
        t += 1.0;
        h += hit;
        if (t > 3000.0) { t *= 0.5; h *= 0.5; }
    }
    void reset() {
        for (int d = 0; d < kRows; ++d)
            for (int b = 0; b < kBins; ++b) kn_t_[d][b] = kn_h_[d][b] = nx_t_[d][b] = nx_h_[d][b] = 0.0;
        for (int m = 0; m < kRows; ++m) { c_[m] = prior_cost(m); cn_[m] = 0; }
        scale_ = 1.0;
        ems_ = 25.0;
        etok_ = 1.9;
    }

    static constexpr double kPriorKnown[3][kBins] = {
        {0.337, 0.439, 0.481, 0.577, 0.666, 0.761, 0.823, 0.863, 0.863, 0.967},
        {0.352, 0.358, 0.428, 0.505, 0.585, 0.633, 0.792, 0.821, 0.952, 0.968},
        {0.200, 0.331, 0.403, 0.454, 0.514, 0.658, 0.686, 0.718, 0.933, 0.949},
    };
    static constexpr double kPriorNext[3][kBins] = {
        {0.500, 0.500, 0.500, 0.500, 0.500, 0.500, 0.500, 0.500, 0.500, 0.500},
        {0.375, 0.496, 0.496, 0.572, 0.572, 0.572, 0.672, 0.672, 0.750, 0.760},
        {0.265, 0.461, 0.495, 0.553, 0.553, 0.614, 0.622, 0.622, 0.622, 0.748},
    };

    int kmax_;
    bool enabled_;
    bool force_ = false;
    double kn_t_[kRows][kBins], kn_h_[kRows][kBins], nx_t_[kRows][kBins], nx_h_[kRows][kBins];
    double c_[kRows];
    int cn_[kRows];
    double scale_, ems_, etok_;
};

}
