#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

#include "spec_gate.h"

using starlight::flash_next::SpecGate;

namespace {

int failures = 0;
void check(const std::string& name, bool ok) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++failures;
}
bool near(double a, double b, double tol) { return std::fabs(a - b) <= tol; }

struct World {
    bool predictive;
    double base = 17.0, slope = 5.9, curve = 0.2;
    double cost(int m) const { return base + slope * m + curve * m * m; }
};

struct Run { double tokens = 0, ms = 0; long windows = 0; long rows[9] = {}; };

template <class Policy>
Run simulate(const World& w, std::mt19937_64& rng, long windows, int kmax, Policy&& policy, SpecGate* learn) {
    std::uniform_real_distribution<double> U(0.0, 1.0);
    Run r;
    const double uncertain_q[3] = {0.3, 0.5, 0.7};
    for (long i = 0; i < windows; ++i) {
        double q[8] = {};
        bool match[8] = {};
        int m = 0;
        bool prev_cert = false;
        while (m < kmax) {
            if (m >= 1 && !policy(m, q)) break;
            const bool cert = U(rng) < (m == 0 ? 0.3 : (prev_cert ? 0.75 : 0.12));
            q[m] = cert ? 0.999 : uncertain_q[int(U(rng) * 3.0) % 3];
            const double a = w.predictive ? (cert ? 0.96 : 0.3 + 0.5 * q[m]) : 0.6;
            match[m] = U(rng) < a;
            prev_cert = cert;
            ++m;
        }
        int acc = 0;
        while (acc < m && match[acc]) ++acc;
        const double ms = w.cost(m);
        ++r.rows[m];
        r.tokens += 1 + acc;
        r.ms += ms;
        ++r.windows;
        if (learn) {
            learn->observe(m, q, acc);
            learn->cycle(m, ms, 1 + acc);
        }
    }
    return r;
}

double best_fixed(const World& w, int kmax, long windows) {
    double best = 0;
    for (int k = 1; k <= kmax; ++k) {
        std::mt19937_64 rng(1234 + k);
        const Run r = simulate(w, rng, windows, k, [&](int, const double*) { return true; }, nullptr);
        best = std::max(best, r.tokens / r.ms);
    }
    return best;
}

double gated_rate(const World& w, int kmax, long warm, long measure) {
    SpecGate g(kmax, true);
    std::mt19937_64 rng(777);
    simulate(w, rng, warm, kmax, [&](int m, const double* q) { return g.extend(m, q); }, &g);
    const Run r = simulate(w, rng, measure, kmax, [&](int m, const double* q) { return g.extend(m, q); }, &g);
    return r.tokens / r.ms;
}

}

int main() {
    {
        const float one[1] = {3.0f};
        check("nucleus_top1: a single candidate is certain", near(SpecGate::nucleus_top1(one, 1, 1.0f, 0.95f), 1.0, 1e-12));
        const float two[2] = {1.0f, 1.0f};
        check("nucleus_top1: two tied candidates (top_p 1) split evenly", near(SpecGate::nucleus_top1(two, 2, 1.0f, 1.0f), 0.5, 1e-12));
        const float tri[3] = {2.0f, 1.0f, 0.0f};
        const double e0 = 1.0, e1 = std::exp(-1.0), e2 = std::exp(-2.0);
        check("nucleus_top1: softmax top-1 of {2,1,0}", near(SpecGate::nucleus_top1(tri, 3, 1.0f, 1.0f), e0 / (e0 + e1 + e2), 1e-12));
        check("nucleus_top1: the nucleus truncation renormalises (top_p 0.9 keeps two of three)", near(SpecGate::nucleus_top1(tri, 3, 1.0f, 0.9f), e0 / (e0 + e1), 1e-12));
        check("nucleus_top1: a lower temperature sharpens", SpecGate::nucleus_top1(tri, 3, 0.5f, 1.0f) > SpecGate::nucleus_top1(tri, 3, 1.0f, 1.0f));
        check("nucleus_top1: no candidates -> 0", SpecGate::nucleus_top1(tri, 0, 1.0f, 0.95f) == 0.0);
    }
    {
        bool mono = true;
        int prev = 0;
        for (double q = 0.0; q <= 1.0001; q += 0.001) {
            const int b = SpecGate::bin(q);
            if (b < prev) mono = false;
            prev = b;
        }
        check("bin: monotone in the confidence, 0 at 0, last bin at >= 0.995 and at 1.0", mono && SpecGate::bin(0.0) == 0 && SpecGate::bin(0.994) == 8 && SpecGate::bin(0.995) == 9 && SpecGate::bin(1.0) == 9);
    }
    {
        SpecGate g(6, true);
        const double certain[1] = {0.999}, doubtful[1] = {0.3};
        check("decision: after a certain first row the second row is drafted", g.extend(1, certain));
        check("decision: after a doubtful first row it is not", !g.extend(1, doubtful));
        bool mono = true, prev = false;
        for (double q = 0.0; q <= 1.0; q += 0.01) {
            const double qq[1] = {q};
            const bool e = g.extend(1, qq);
            if (prev && !e) mono = false;
            prev = e;
        }
        check("decision: monotone -- a more confident row never turns the answer from yes to no", mono);
        const double run[6] = {0.999, 0.999, 0.999, 0.999, 0.999, 0.999};
        check("decision: never beyond kmax rows, never for m = 0, never when disabled",
              !g.extend(6, run) && !g.extend(0, run) && !SpecGate(6, false).extend(1, certain));
        SpecGate shallow(2, true);
        check("decision: a gate capped at 2 rows stops there", shallow.extend(1, certain) && !shallow.extend(2, run));
    }
    {
        SpecGate g(4, true);
        const double certain[1] = {0.999}, doubtful[1] = {0.3};
        const double two_certain[2] = {0.999, 0.999}, two_doubtful[2] = {0.3, 0.3};
        for (int i = 0; i < 400; ++i) g.observe(2, two_certain, 1);
        check("learning: a row that keeps failing after confident rows is no longer drafted", !g.extend(1, certain));
        SpecGate h(4, true);
        for (int i = 0; i < 400; ++i) h.observe(2, two_doubtful, 2);
        check("learning: a row that keeps matching after doubtful rows is drafted", h.extend(1, doubtful));
    }
    {
        const double edge[1] = {0.9};
        SpecGate rich(4, true), poor(4, true);
        for (int i = 0; i < 300; ++i) { rich.cycle(1, 20.0, 5); poor.cycle(1, 40.0, 1); }
        check("price: at a high achieved rate (0.25 tokens/ms) a borderline row is not worth drafting", !rich.extend(1, edge));
        check("price: at a low achieved rate (0.025 tokens/ms) the same row is drafted", poor.extend(1, edge));
        check("price: lambda tracks tokens per ms", rich.lambda() > 0.2 && poor.lambda() < 0.05);
    }
    {
        SpecGate g(4, true);
        const double base = g.marginal_cost(1);
        for (int i = 0; i < 50; ++i) { g.cycle(1, 30.0, 2); g.cycle(2, 30.2, 2); }
        check("price: a row is never free (the marginal cost is floored at half the prior)", g.marginal_cost(1) >= 0.5 * base * 0.99 && g.marginal_cost(1) > 1.0);
    }
    {
        const World pred{true}, flat{false};
        const int kmax = 6;
        const double bf_p = best_fixed(pred, kmax, 40000), gt_p = gated_rate(pred, kmax, 20000, 40000);
        std::printf("      predictive world: best fixed %.4f tokens/ms, gated %.4f (%+.1f %%)\n", bf_p, gt_p, 100 * (gt_p / bf_p - 1));
        check("world: where confidence predicts acceptance the gate beats the best fixed depth by >= 2 %", gt_p >= 1.02 * bf_p);
        const double bf_f = best_fixed(flat, kmax, 40000), gt_f = gated_rate(flat, kmax, 20000, 40000);
        std::printf("      flat world: best fixed %.4f tokens/ms, gated %.4f (%+.1f %%)\n", bf_f, gt_f, 100 * (gt_f / bf_f - 1));
        check("world: where confidence says nothing the gate stays within 1.5 % of the best fixed depth", gt_f >= 0.985 * bf_f);
    }
    {
        SpecGate g(4, true);
        for (int i = 0; i < 60; ++i) g.cycle(1, 22.9, 2);
        for (int i = 0; i < 8; ++i) g.cycle(2, 150.0, 2);
        check("cost: eight absurd windows cannot push a depth's estimate beyond 1.6x the prior's shape", g.cost(2) <= 1.6 * 29.5 * 1.02);
    }
    {
        SpecGate g(4, true);
        for (int i = 0; i < 8; ++i) g.cycle(2, 45.0, 2);
        const double high = g.cost(2);
        for (int i = 0; i < 1500; ++i) g.cycle(1, 22.9, 2);
        check("cost: a depth that is not visited relaxes toward the prior's shape", high > 36.0 && g.cost(2) < high - 5.0 && g.cost(2) < 1.15 * 29.5);
    }
    {
        const World cheap{true, 18.0, 3.8, 0.0};
        SpecGate g(4, true);
        for (int i = 0; i < 6; ++i) g.cycle(2, 120.0, 2);
        for (int i = 0; i < 6; ++i) g.cycle(3, 150.0, 2);
        std::mt19937_64 rng(4242);
        auto policy = [&](int m, const double* q) { return g.extend(m, q); };
        simulate(cheap, rng, 20000, 4, policy, &g);
        const Run r = simulate(cheap, rng, 40000, 4, policy, &g);
        const double bf = best_fixed(cheap, 4, 40000), rate = r.tokens / r.ms;
        long deep = 0;
        for (int m = 2; m <= 4; ++m) deep += r.rows[m];
        std::printf("      poisoned cheap-row world: best fixed %.4f tokens/ms, gated %.4f (%+.1f %%), windows with >= 2 rows %.1f %%\n", bf, rate, 100 * (rate / bf - 1), 100.0 * deep / r.windows);
        check("cost: poisoned depth estimates heal -- the gate still drafts deeper rows and stays within 3 % of the best fixed depth", rate >= 0.97 * bf && deep * 100 >= 3 * r.windows);
    }
    std::printf(failures ? "spec_gate cells: %d FAILED\n" : "spec_gate cells: all passed\n", failures);
    return failures ? 1 : 0;
}
