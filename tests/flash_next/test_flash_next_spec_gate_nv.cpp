#include <cmath>
#include <cstdio>
#include <random>
#include <string>

#include "spec_gate.h"

using starlight::flash_next::SpecGate;

namespace {

int failures = 0;
void check(const std::string& name, bool ok) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++failures;
}

double truth(int m) { return 11.8 + 3.95 * m; }

}

int main() {
    for (int depth = 2; depth <= 5; ++depth) {
        SpecGate g(6, true);
        for (int i = 0; i < 40; ++i) g.cycle(1, truth(1), 2);
        for (int i = 0; i < 5; ++i) g.cycle(depth, truth(depth), depth + 1);
        const double got = g.cost(depth), want = truth(depth);
        std::printf("      depth %d: cost after 5 samples %.2f ms, truth %.2f ms\n", depth, got, want);
        check("estimate: depth " + std::to_string(depth) + " reads the truth within 1.5 ms after five samples", std::fabs(got - want) <= 1.5);
    }
    {
        std::mt19937_64 rng(7);
        std::normal_distribution<double> N(0.0, 1.2);
        double worst = 0.0;
        for (int trial = 0; trial < 50; ++trial) {
            SpecGate g(4, true);
            for (int i = 0; i < 40; ++i) g.cycle(1, truth(1) + N(rng), 2);
            for (int i = 0; i < 8; ++i) g.cycle(3, truth(3) + N(rng), 4);
            worst = std::max(worst, std::fabs(g.cost(3) - truth(3)));
        }
        std::printf("      noisy: worst |error| of cost(3) over 50 trials %.2f ms\n", worst);
        check("estimate: with 1.2 ms of noise eight samples of a depth are within 2.2 ms of the truth in 50 of 50 trials", worst <= 2.2);
    }
    {
        std::mt19937_64 rng(11);
        std::normal_distribution<double> N(0.0, 1.0);
        std::uniform_real_distribution<double> U(0.0, 1.0);
        SpecGate g(4, true);
        long rows_sum = 0, n = 0;
        const int kmax = 4;
        for (int w = 0; w < 600; ++w) {
            double q[8];
            int m = 1;
            q[0] = 0.999;
            while (m < kmax && g.extend(m, q)) { q[m] = 0.999; ++m; }
            int accepted = 0;
            for (int i = 0; i < m; ++i) {
                if (U(rng) < 0.97) ++accepted;
                else break;
            }
            g.observe(m, q, accepted);
            g.cycle(m, truth(m) + N(rng), accepted + 1);
            if (w >= 150) { rows_sum += m; ++n; }
        }
        const double mean_rows = double(rows_sum) / double(n);
        std::printf("      all-match stream: mean rows drafted over windows 150..600 = %.2f (truth: rows are worth their price up to the cap)\n", mean_rows);
        check("gate: on an all-match, all-confident stream the gate drafts >= 2.5 rows on average", mean_rows >= 2.5);
    }
    {
        SpecGate g(4, true);
        const double inc1 = g.cost(2) - g.cost(1), inc3 = g.cost(4) - g.cost(3);
        std::printf("      prior increments: row 2 %.2f ms, row 4 %.2f ms\n", inc1, inc3);
        check("prior: the marginal price of a row at the start is within 5 % of 4 ms at every depth", std::fabs(inc1 - 4.0) <= 0.2 && std::fabs(inc3 - 4.0) <= 0.2);
    }
    {
        SpecGate g(4, true);
        for (int i = 0; i < 60; ++i) g.cycle(1, truth(1), 2);
        for (int i = 0; i < 8; ++i) g.cycle(2, 150.0, 2);
        const double poisoned = g.cost(2);
        for (int i = 0; i < 900; ++i) g.cycle(1, truth(1), 2);
        const double healed = g.cost(2);
        std::printf("      burst: cost(2) %.1f ms right after, %.1f ms after 900 cycles at one row (truth %.1f)\n", poisoned, healed, truth(2));
        check("protection: eight absurd windows are clamped (<= 2.0x the truth) ...", poisoned <= 2.0 * truth(2));
        check("protection: ... and the estimate of a depth that is never visited again heals to within 20 % of the truth", std::fabs(healed - truth(2)) <= 0.2 * truth(2));
    }
    std::printf("spec_gate NVIDIA cells: %s\n", failures ? "FAILED" : "all PASS");
    return failures ? 1 : 0;
}
