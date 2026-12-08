#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "spec_gate.h"

using starlight::flash_next::SpecGate;

struct Row { double q1; bool reached, match; };
struct Win { long seed; std::vector<Row> rows; };

static int run_len(const Win& w, int m) {
    int n = 0;
    for (int i = 0; i < m && i < int(w.rows.size()); ++i) {
        if (w.rows[i].reached && w.rows[i].match) ++n;
        else break;
    }
    return n;
}

int main(int argc, char** argv) {
    int kmax = 6;
    std::vector<double> cost = {17.0, 22.9, 29.5, 37.5, 45.0, 52.5, 60.0};
    double noise = 0.0;
    int warm = -1;
    std::string path;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--kmax" && i + 1 < argc) kmax = std::atoi(argv[++i]);
        else if (a == "--noise" && i + 1 < argc) noise = std::atof(argv[++i]);
        else if (a == "--warm" && i + 1 < argc) warm = std::atoi(argv[++i]);
        else if (a == "--cost" && i + 1 < argc) {
            cost.clear();
            std::stringstream ss(argv[++i]);
            std::string t;
            while (std::getline(ss, t, ',')) cost.push_back(std::atof(t.c_str()));
        } else path = a;
    }
    std::vector<Win> W;
    {
        std::ifstream f(path);
        std::string line;
        while (std::getline(f, line)) {
            std::stringstream ss(line);
            Win w;
            int n = 0;
            ss >> w.seed >> n;
            for (int i = 0; i < n; ++i) {
                Row r;
                int re = 0, ma = 0;
                ss >> r.q1 >> re >> ma;
                r.reached = re != 0;
                r.match = ma != 0;
                w.rows.push_back(r);
            }
            if (int(w.rows.size()) >= kmax) W.push_back(w);
        }
    }
    if (W.empty() || int(cost.size()) <= kmax) { std::fprintf(stderr, "no windows / cost table too short\n"); return 2; }

    std::printf("windows %zu, kmax %d, cost", W.size(), kmax);
    for (int m = 0; m <= kmax; ++m) std::printf(" %.1f", cost[m]);
    std::printf(", noise %.1f ms%s\n", noise, warm >= 0 ? ", warm-started on the other seed parity" : "");

    double best_fixed = 0;
    for (int m = 0; m <= kmax; ++m) {
        double tok = 0;
        for (const Win& w : W) tok += 1 + run_len(w, m);
        const double rate = tok / (cost[m] * double(W.size()));
        if (rate > best_fixed) best_fixed = rate;
        std::printf("fixed m=%d: %.3f tokens/cycle, %.1f ms, %.4f tokens/ms\n", m, tok / double(W.size()), cost[m], rate);
    }

    {
        SpecGate g(kmax, true);
        std::mt19937_64 rng(99);
        std::normal_distribution<double> N(0.0, noise > 0 ? noise : 1.0);
        if (warm >= 0)
            for (const Win& w : W) {
                if (w.seed % 2 == warm) continue;
                double q[8] = {};
                for (int i = 0; i < kmax; ++i) q[i] = w.rows[i].q1;
                g.observe(kmax, q, run_len(w, kmax));
            }
        double tok = 0, ms = 0;
        long hist[9] = {};
        for (const Win& w : W) {
            if (warm >= 0 && w.seed % 2 != warm) continue;
            double q[8] = {};
            q[0] = w.rows[0].q1;
            int m = 1;
            while (m < kmax) {
                if (!g.extend(m, q)) break;
                q[m] = w.rows[m].q1;
                ++m;
            }
            const int acc = run_len(w, m);
            const double c = cost[m] + (noise > 0 ? N(rng) : 0.0);
            tok += 1 + acc;
            ms += c;
            ++hist[m];
            g.observe(m, q, acc);
            g.cycle(m, c, 1 + acc);
        }
        double fixed_same = 0;
        for (int m = 0; m <= kmax; ++m) {
            double t = 0, n = 0;
            for (const Win& w : W) {
                if (warm >= 0 && w.seed % 2 != warm) continue;
                t += 1 + run_len(w, m);
                ++n;
            }
            fixed_same = std::max(fixed_same, t / (cost[m] * n));
        }
        std::printf("GATE%s: %.4f tokens/ms (%+.1f %% vs best fixed %.4f on the same windows); cycles by rows:", warm >= 0 ? " (warm)" : "", tok / ms, 100.0 * (tok / ms / fixed_same - 1), fixed_same);
        for (int m = 1; m <= kmax; ++m) std::printf(" %d:%ld", m, hist[m]);
        std::printf("; final lambda %.4f, learned costs", g.lambda());
        for (int m = 1; m <= kmax; ++m) std::printf(" %.1f", g.cost(m));
        std::printf("\n");
    }
    return 0;
}
