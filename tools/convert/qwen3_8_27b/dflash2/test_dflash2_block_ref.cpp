#include "ops/dflash2/dflash2_block_ref.h"

#ifndef STARLIGHT_SOURCE_DIR
#define STARLIGHT_SOURCE_DIR "."
#endif
#ifndef STARLIGHT_PYTHON_EXECUTABLE
#define STARLIGHT_PYTHON_EXECUTABLE "python3"
#endif

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using dflash2_ref::conv;
using dflash2_ref::rms_norm;
using dflash2_ref::build_selector_lattice;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("  %s: %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) { ++failures; }
}

int main() {
    const int C = 4, GS = 2, G = 2, K = 2, SIDES = 2, P = 3, NB = 1;
    const int T = P * NB;
    std::vector<double> base(static_cast<size_t>(C) * K * SIDES);
    for (int c = 0; c < C; ++c)
        for (int k = 0; k < K; ++k)
            for (int s = 0; s < SIDES; ++s)
                base[(static_cast<size_t>(c) * K + k) * SIDES + s] =
                    double((c * K + k) * SIDES + s + 1);
    const int projrows = G * K * SIDES;
    std::vector<double> proj(static_cast<size_t>(T) * projrows);
    for (int s = 0; s < SIDES; ++s)
        for (int k = 0; k < K; ++k)
            for (int g = 0; g < G; ++g) {
                const int r = s * (K * G) + k * G + g;
                for (int tok = 0; tok < T; ++tok)
                    proj[static_cast<size_t>(tok) * projrows + r] =
                        double((s + 1) * 10 + (k + 1) * 3 + g + tok);
            }
    std::vector<double> x(static_cast<size_t>(C) * T);
    for (int c = 0; c < C; ++c)
        for (int tok = 0; tok < T; ++tok)
            x[static_cast<size_t>(tok) * C + c] = double(c * T + tok + 1);

    std::printf("[Test 1] conv: hand-computed element + independent recomputation\n");
    auto out0 = conv(x, base, proj, C, T, G, K, GS, 0, P);
    {
        const double w00 = base[0 * K * 2 + 0 * 2 + 0] + proj[0 * projrows + 0];
        const double expect = w00 * x[0];
        check(std::fabs(out0[0] - expect) < 1e-12, "conv[0][0] matches hand value");
        bool ok = true;
        for (int tok = 0; tok < T && ok; ++tok) {
            const int b = tok / P, p = tok % P;
            for (int c = 0; c < C && ok; ++c) {
                const int g = c / GS;
                double acc = 0.0;
                for (int k = 0; k < K; ++k) {
                    if (p - k < 0) { continue; }
                    acc += (base[static_cast<size_t>(c) * K * 2 + k * 2 + 0] +
                            proj[static_cast<size_t>(tok) * projrows + (0 * (K * G) + k * G + g)]) *
                           x[static_cast<size_t>(b * P + (p - k)) * C + c];
                }
                if (std::fabs(out0[static_cast<size_t>(tok) * C + c] - acc) > 1e-12) { ok = false; }
            }
        }
        check(ok, "conv side-0 matches independent explicit loops");
    }

    std::printf("[Test 2] conv: block-boundary causality reset\n");
    {
        const int T2 = P * 2;
        std::vector<double> x2(static_cast<size_t>(C) * T2);
        for (int c = 0; c < C; ++c)
            for (int t = 0; t < T2; ++t) x2[static_cast<size_t>(t) * C + c] = double(c * T2 + t + 1);
        std::vector<double> proj2(static_cast<size_t>(T2) * projrows);
        for (int r = 0; r < projrows; ++r)
            for (int t = 0; t < T2; ++t) proj2[static_cast<size_t>(t) * projrows + r] = double(r) + 0.25 * t;
        auto out2 = conv(x2, base, proj2, C, T2, G, K, GS, 0, P);
        const double w = base[0 * K * 2 + 0 * 2 + 0] + proj2[static_cast<size_t>(P) * projrows + 0];
        check(std::fabs(out2[static_cast<size_t>(P) * C + 0] - w * x2[static_cast<size_t>(P) * C + 0]) < 1e-12,
              "block 1 pos 0 sees no cross-block taps");
    }

    std::printf("[Test 3] rms_norm (x / sqrt(mean sq))\n");
    {
        auto n = rms_norm({3.0, 4.0}, {1.0, 1.0}, 0.0);
        check(std::fabs(n[0] - 0.848528137423857) < 1e-12 &&
              std::fabs(n[1] - 1.131370849898476) < 1e-12, "rms_norm values");
    }

    const int V = 6, R = 2, TK = 2, P4 = 4;
    const int n_embd = TK + TK * TK;
    std::vector<double> logits(static_cast<size_t>(V) * P4);
    for (int v = 0; v < V; ++v)
        for (int tok = 0; tok < P4; ++tok)
            logits[static_cast<size_t>(v) * P4 + tok] = double((v * 7 + tok) % V) - 2.0;
    const std::vector<double> t_embd = {0.3, -0.1, 0.5, 0.2, 0.1, 0.7, -0.2, 0.4};
    const std::vector<double> sel_hidden = {0.5, -0.25, 1.0, 0.5};
    std::vector<double> prev(static_cast<size_t>(V) * R), nxt(static_cast<size_t>(V) * R);
    for (int v = 0; v < V; ++v) {
        prev[static_cast<size_t>(v) * R + 0] = double(v) + 0.1;
        prev[static_cast<size_t>(v) * R + 1] = double(v) - 0.1;
        nxt[static_cast<size_t>(v) * R + 0] = double(v) - 0.2;
        nxt[static_cast<size_t>(v) * R + 1] = -double(v) + 0.3;
    }
    const std::vector<int> anchors = {4};

    std::printf("[Test 4] lattice: layout + edge math\n");
    auto lat = build_selector_lattice(logits, t_embd, sel_hidden, prev, nxt,
                                      V, 2, R, P4, TK, P4, anchors, n_embd);
    const double* row1 = &lat.rows[static_cast<size_t>(1) * n_embd];
    {
        std::vector<std::pair<double, int>> col;
        for (int v = 0; v < V; ++v) { col.emplace_back(logits[static_cast<size_t>(v) * P4 + 1], v); }
        std::stable_sort(col.begin(), col.end(), [](auto& a, auto& b) {
            if (a.first != b.first) { return a.first > b.first; }
            return a.second < b.second;
        });
        const int c0 = col[0].second, c1 = col[1].second;
        check(int(row1[0]) == c0 && int(row1[1]) == c1, "pos-1 candidate ids are top-2 logits");
        double gate[2];
        for (int r = 0; r < R; ++r) {
            gate[r] = sel_hidden[0 * R + r] * t_embd[0 * P4 + 1] + sel_hidden[1 * R + r] * t_embd[1 * P4 + 1];
        }
        double e0 = 0.0;
        for (int r = 0; r < R; ++r) {
            e0 += nxt[static_cast<size_t>(c0) * R + r] * prev[static_cast<size_t>(anchors[0]) * R + r] * gate[r];
        }
        e0 += logits[static_cast<size_t>(c0) * P4 + 1];
        check(std::fabs(row1[TK] - e0) < 1e-12, "pos-1 score = transition + unary");
        check(std::fabs(row1[TK + TK] - row1[TK]) < 1e-12 &&
              std::fabs(row1[TK + 1 * TK + 1] - row1[TK + 1]) < 1e-12,
              "n_pred=1: anchor block repeated across pred slots");
    }

    std::printf("[Test 5] walk: greedy chain == independent recomputation\n");
    {
        auto toks = lat.walk(0, 0, 0.0);
        auto argmax = [&](const double* s) {
            int best = 0;
            for (int k = 1; k < TK; ++k) { if (s[k] > s[best]) { best = k; } }
            return best;
        };
        const double* r1 = &lat.rows[1 * n_embd];
        const int b1 = argmax(r1 + TK);
        const int t1 = int(r1[b1]);
        const double* r2 = &lat.rows[2 * n_embd];
        const int b2 = argmax(r2 + TK + b1 * TK);
        const int t2 = int(r2[b2]);
        const double* r3 = &lat.rows[3 * n_embd];
        const int b3 = argmax(r3 + TK + b2 * TK);
        const int t3 = int(r3[b3]);
        check(toks == std::vector<int>({t1, t2, t3}), "walk chain matches independent greedy");
        check(lat.walk(0, 4, 0.0).empty(), "n_min discard");
        check(lat.walk(0, 0, 1e9).empty(), "p_min=inf stops at position 1");
    }

    std::printf("[Test 6] top-k tie order: lowest index wins (ggml topk_tile pinned rule)\n");
    {
        std::vector<double> tie(static_cast<size_t>(V) * 2, 0.0);
        tie[static_cast<size_t>(2) * 2 + 1] = 5.0;
        tie[static_cast<size_t>(5) * 2 + 1] = 5.0;
        tie[static_cast<size_t>(0) * 2 + 1] = 1.0;
        auto lat_tie = build_selector_lattice(tie, t_embd, sel_hidden, prev, nxt,
                                              V, 2, R, 2, TK, 2, {0}, n_embd);
        const double* row = &lat_tie.rows[1 * n_embd];
        check(int(row[0]) == 2 && int(row[1]) == 5,
              "equal values order by ascending index (stable)");
    }

    std::printf("[Test 7] cross-check vs Python block_ref.py (bit-identical, FP64)\n");
    {
        const std::string cmd = std::string(STARLIGHT_PYTHON_EXECUTABLE) + " " +
            STARLIGHT_SOURCE_DIR + "/tools/convert/qwen3_8_27b/dflash2/_cpp_cross_dump.py";
        FILE* pp = popen(cmd.c_str(), "r");
        if (!pp) {
            std::printf("  SKIP: popen failed\n");
        } else {
            std::vector<char> buf(C * T * sizeof(double));
            const size_t got = fread(buf.data(), 1, buf.size(), pp);
            const int rc = pclose(pp);
            if (rc != 0 || got != buf.size()) {
#ifdef STARLIGHT_SOURCE_DIR
                std::printf("  FAIL: cross-check mandatory under ctest "
                            "(%zu/%zu bytes, rc %d)\n", got, buf.size(), rc);
                ++failures;
#else
                std::printf("  SKIP: python side failed (%zu/%zu bytes, rc %d)\n",
                            got, buf.size(), rc);
#endif
            } else {
                bool identical = true;
                for (int i = 0; i < C * T; ++i) {
                    double py;
                    std::memcpy(&py, buf.data() + i * sizeof(double), sizeof(double));
                    const int c = i / T, tok = i % T;
                    if (std::memcmp(&py, &out0[static_cast<size_t>(tok) * C + c], sizeof(double)) != 0) { identical = false; }
                }
                check(identical, "C++ conv output bit-identical to Python reference");
            }
        }
    }
    std::printf("%s\n", failures == 0 ? "ALL PASS" : "FAILURES PRESENT");
    return failures == 0 ? 0 : 1;
}


