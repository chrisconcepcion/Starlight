#pragma once

#include <algorithm>
#include <vector>


namespace starlight::flash_next {

class SpecDepth {
public:
#if defined(STARLIGHT_FN_GFX1100)
    static constexpr double kDefaultRhoPrior = 0.24;
#else
    static constexpr double kDefaultRhoPrior = 0.45;
#endif
    explicit SpecDepth(int kmax, bool adaptive = true, int period = 24, double rho_prior = kDefaultRhoPrior)
        : kmax_(kmax), adaptive_(adaptive), period_(period), rho_prior_(rho_prior), n_(kmax + 1, 0.0), s_(kmax + 1, 0.0), sn_(kmax + 1, 0.0), ss_(kmax + 1, 0.0), cn_(kmax + 1, 0.0), cms_(kmax + 1, 0.0),
          pulls_(kmax + 1, 0), last_(kmax + 1, -1), op_(std::min(kWarmDepth, kmax)) {}

    int choose(int cap) {
        cap = std::min(cap, kmax_);
        if (cap <= 0) return 0;
        static const bool spec_fixed = [] {
            const char* e = std::getenv("STARLIGHT_FN_SPEC_FIXED");
            return e && e[0] == '1';
        }();
        if (!adaptive_ || spec_fixed) return cap;
        ++cycle_;
        if (cycle_ <= kWarmCycles) return mark(std::min(cap, kWarmDepth));
        const double r = rho();
        const int op = std::min(op_, cap);
        int top = 0;
        double tg = gain(0, r);
        for (int k = 1; k <= cap; ++k) {
            const double g = gain(k, r);
            if (g > tg) {
                tg = g;
                top = k;
            }
        }
        if (top != op && tg > kStick * gain(op, r)) op_ = top;
        const int best = std::min(op_, cap);
        if (cycle_ % period_ == 0) {
            const int lo = best - 1, hi = best + 1;
            int probe = -1;
            if (lo >= 0 && hi <= cap) probe = probe_smart_ ? (gain(lo, r) >= gain(hi, r) ? lo : hi) : (last_[lo] <= last_[hi] ? lo : hi);
            else if (lo >= 0) probe = lo;
            else if (hi <= cap) probe = hi;
            if (probe >= 0) return mark(probe);
        }
        return mark(best);
    }

    void record(int k, double ms, int accepted) {
        if (k < 0 || k > kmax_ || accepted < 0 || accepted > k) return;
        for (int d = 0; d <= kmax_; ++d) {
            n_[d] *= kFast;
            s_[d] *= kFast;
            sn_[d] *= kSlow;
            ss_[d] *= kSlow;
        }
        for (int d = 1; d <= k && d <= accepted + 1; ++d) {
            n_[d] += 1.0;
            sn_[d] += 1.0;
            if (d <= accepted) {
                s_[d] += 1.0;
                ss_[d] += 1.0;
            }
        }
        ++recorded_;
        if (recorded_ > cost_warm_) {
            for (int d = 0; d <= kmax_; ++d) {
                cn_[d] *= kCost;
                cms_[d] *= kCost;
            }
            const double pred = predicted_ms(k);
            const double x = (pred > 0 && ms > kClip * pred) ? kClip * pred : ms;
            cn_[k] += 1.0;
            cms_[k] += x;
        }
        ++pulls_[k];
    }

    double slow_accept(int d) const {
        const double m = d <= 1 ? 0.5 : slow_accept(d - 1);
        return (ss_[d] + prior_w_ * m) / (sn_[d] + prior_w_);
    }
    double accept(int d) const {
        const double m = d <= 1 ? slow_accept(1) : accept(d - 1);
        return (s_[d] + prior_w_ * m) / (n_[d] + prior_w_);
    }
    double rho() const {
        double w = 0.0, kw = 0.0, yw = 0.0;
        for (int k = 0; k <= kmax_; ++k)
            if (cn_[k] > 0.0) {
                w += cn_[k];
                kw += cn_[k] * k;
                yw += cms_[k];
            }
        if (w < 2.0) return rho_prior_;
        const double kbar = kw / w, ybar = yw / w;
        const double anchor = ybar / (1.0 + rho_prior_ * kbar);
        double sw = 0.0, sk = 0.0, sy = 0.0;
        auto add = [&](double k, double y, double wt) {
            sw += wt;
            sk += wt * k;
            sy += wt * y;
        };
        for (int k = 0; k <= kmax_; ++k)
            if (cn_[k] > 0.0) add(k, cms_[k] / cn_[k], cn_[k]);
        add(0.0, anchor, kPriorW);
        add(kmax_, anchor * (1.0 + rho_prior_ * kmax_), kPriorW);
        const double kb = sk / sw, yb = sy / sw;
        double sxx = 0.0, sxy = 0.0;
        auto acc = [&](double k, double y, double wt) {
            sxx += wt * (k - kb) * (k - kb);
            sxy += wt * (k - kb) * (y - yb);
        };
        for (int k = 0; k <= kmax_; ++k)
            if (cn_[k] > 0.0) acc(k, cms_[k] / cn_[k], cn_[k]);
        acc(0.0, anchor, kPriorW);
        acc(kmax_, anchor * (1.0 + rho_prior_ * kmax_), kPriorW);
        if (sxx <= 0.0) return rho_prior_;
        const double slope = sxy / sxx, c0 = yb - slope * kb;
        if (c0 <= 0.0) return rho_prior_;
        return std::min(1.0, std::max(0.15, slope / c0));
    }
    double gain(int k, double rho_now) const {
        double e = 1.0, pr = 1.0;
        for (int d = 1; d <= k; ++d) {
            pr *= accept(d);
            e += pr;
        }
        return e / (1.0 + rho_now * k);
    }
    int best() const {
        const double r = rho();
        int top = 0;
        double tg = gain(0, r);
        for (int k = 1; k <= kmax_; ++k) {
            const double g = gain(k, r);
            if (g > tg) {
                tg = g;
                top = k;
            }
        }
        return top;
    }
    long pulls(int k) const { return pulls_[k]; }
    double cycle_ms(int k) const { return cn_[k] > 0 ? cms_[k] / cn_[k] : -1.0; }
    int kmax() const { return kmax_; }

private:
    static constexpr int kWarmCycles = 3;
#if defined(STARLIGHT_FN_GFX1100)
    static constexpr int kWarmDepth = 3;
#else
    static constexpr int kWarmDepth = 2;
#endif
    static constexpr double kFast = 0.98;
    static constexpr double kSlow = 0.998;
    static constexpr double kCost = 0.995;
    static constexpr double kClip = 2.5;
    static constexpr double kPriorW = 6.0;
    static constexpr double kStick = 1.03;
    static constexpr double kPriorW1 = 4.0;
    static constexpr int kCostWarm1 = 12;
    static constexpr int kPeriod1 = 48;
    double predicted_ms(int k) const {
        double w = 0.0, kw = 0.0, yw = 0.0;
        for (int i = 0; i <= kmax_; ++i) {
            w += cn_[i];
            kw += cn_[i] * i;
            yw += cms_[i];
        }
        if (w < 6.0) return -1.0;
        const double r = rho();
        const double c0 = (yw / w) / (1.0 + r * kw / w);
        return c0 * (1.0 + r * k);
    }
    int mark(int k) {
        last_[k] = cycle_;
        return k;
    }
    int kmax_;
    bool adaptive_;
    int period_;
    double rho_prior_;
    long cycle_ = 0, recorded_ = 0;
    int rule_ = 0, cost_warm_ = kWarmCycles;
    double prior_w_ = 2.0;
    bool probe_smart_ = false;
    std::vector<double> n_, s_, sn_, ss_, cn_, cms_;
    std::vector<long> pulls_, last_;
    int op_;
};

}
