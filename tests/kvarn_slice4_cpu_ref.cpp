#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "kvarn_slice4_cpu_ref.h"
#include "phase_gate_pinned_input.h"

using namespace slice4ref;

static int g_fail = 0;
#define CHECK(cond, msg)                                                    \
    do {                                                                    \
        if (!(cond)) { std::printf("  FAIL: %s\n", msg); ++g_fail; }        \
    } while (0)

static void test_bf16_ties() {
    std::printf("[1] bf16 RNE ties\n");
    auto bits = [](float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; };
    float t1 = std::ldexp(1.0f, 0) + std::ldexp(1.0f, -8);
    CHECK(pg_bf16_rne(t1) == 0x3F80, "tie 1+2^-8 -> 0x3F80 (even)");
    float t2 = 1.0f + 3.0f * std::ldexp(1.0f, -8);
    CHECK(pg_bf16_rne(t2) == 0x3F82, "tie 1+3*2^-8 -> 0x3F82 (even)");
    CHECK(pg_bf16_rne(-t1) == static_cast<std::uint16_t>(0x8000u | 0x3F80u), "neg tie even");
    CHECK(bits(pg_bf16_to_f(pg_bf16_rne(0.25f))) == bits(0.25f), "exact value roundtrip");
}

static void test_hadamard() {
    std::printf("[2] hadamard256 vs FP64 Sylvester + duality\n");
    std::mt19937 rng(1234u);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    double worst_lin = 0.0, worst_dual = 0.0;
    for (int trial = 0; trial < 20; ++trial) {
        float x[kD], y[kD];
        std::vector<double> xd(kD);
        for (int d = 0; d < kD; ++d) { x[d] = uni(rng); xd[d] = x[d]; }
        std::memcpy(y, x, sizeof y);
        hadamard256(y);
        double err2 = 0.0, ref2 = 0.0;
        for (int d = 0; d < kD; ++d) {
            double s = 0.0;
            for (int h = 0; h < kD; ++h) {
                const double p = __builtin_popcount(static_cast<unsigned>(d & h)) & 1 ? -1.0 : 1.0;
                s += p * xd[h];
            }
            const double e = y[d] - s;
            err2 += e * e;
            ref2 += s * s;
        }
        worst_lin = std::max(worst_lin, std::sqrt(err2 / ref2));
        float z[kD];
        std::memcpy(z, y, sizeof z);
        hadamard256(z);
        double e2 = 0.0, r2 = 0.0;
        for (int d = 0; d < kD; ++d) {
            const double e = z[d] - 256.0 * xd[d];
            e2 += e * e;
            r2 += (256.0 * xd[d]) * (256.0 * xd[d]);
        }
        worst_dual = std::max(worst_dual, std::sqrt(e2 / r2));
    }
    std::printf("    worst rel vs FP64 Sylvester = %.3e ; duality = %.3e\n", worst_lin, worst_dual);
    CHECK(worst_lin < 1e-5, "fp32 butterflies track FP64 Sylvester (vector RMS)");
    CHECK(worst_dual < 1e-5, "H(H(x)) = 256x (vector RMS)");
}

static void test_split_ranges() {
    std::printf("[3] split ranges\n");
    for (int window : {138, 1027, 4096, 8198, 16390, 40000}) {
        for (int sc : {1, 4, 17, 54}) {
            RefConfig c; c.split_count = sc;
            const int active = active_splits(c, window);
            CHECK(active >= 1 && active <= sc, "active in [1, capacity]");
            int covered = 0;
            bool seen_empty = false;
            for (int s = 0; s < active; ++s) {
                const auto r = split_range(c, window, s);
                if (r.end == 0 && r.start == 0) {
                    if (!seen_empty) {
                        CHECK(covered == window, "empties begin only after full coverage");
                        seen_empty = true;
                    }
                    continue;
                }
                CHECK(!seen_empty, "non-empty before empty");
                CHECK(r.start == covered, "contiguous");
                CHECK(r.end > r.start, "nonempty");
                covered = r.end;
            }
            CHECK(covered == window, "covers window");
            CHECK(split_range(c, window, active).end == 0, "beyond-active empty");
        }
    }
    RefConfig p;
    const auto r = split_range(p, 138, 0);
    CHECK(r.start == 0 && r.end == 138, "pinned single split = full window");
}

int main() {
    auto pin = phasegate::PinnedInputCpu::make(0x5eedu, 16, 16);
    std::printf("[0] pinned input sha = %s\n", pin.sha_hex.substr(0, 16).c_str());
    CHECK(pin.sha_hex.rfind("7cf4b3a6", 0) == 0, "pinned sha matches phase_baseline.json");

    test_bf16_ties();
    test_hadamard();
    test_split_ranges();

    std::printf("[4] synthetic pipeline (2 pages + 10-key tail, tokens=4)\n");
    RefConfig cfg;
    const int n_pages = 2, tail_count = 10;
    const int tokens = cfg.token_tile;
    const int window = n_pages * kPageKeys + tail_count;
    const int key_base = n_pages * kPageKeys;
    const int rows = tokens * cfg.group_size();
    const float scale = 1.0f / std::sqrt(static_cast<float>(kD));

    std::mt19937 rng(0xBEEFu);
    std::uniform_real_distribution<float> scl(0.01f, 0.05f), zpu(-0.05f, 0.05f);
    std::vector<std::vector<std::uint8_t>> kc(n_pages, std::vector<std::uint8_t>(kD * 32));
    std::vector<std::vector<std::uint8_t>> vc(n_pages, std::vector<std::uint8_t>(kPageKeys * (kD / 4)));
    std::vector<std::vector<float>> T(n_pages, std::vector<float>(1152));
    for (int pg = 0; pg < n_pages; ++pg) {
        for (auto& x : kc[pg]) x = static_cast<std::uint8_t>(rng() & 0xFF);
        for (auto& x : vc[pg]) x = static_cast<std::uint8_t>(rng() & 0xFC);
        for (int d = 0; d < kD; ++d) { T[pg][d] = scl(rng); T[pg][256 + d] = zpu(rng); T[pg][576 + d] = scl(rng); }
        for (int j = 0; j < kPageKeys; ++j) { T[pg][512 + j] = scl(rng); T[pg][832 + j] = zpu(rng); T[pg][1088 + j] = scl(rng); }
    }
    std::vector<float> tail_k(tail_count * kD), tail_v(tail_count * kD);
    for (int i = 0; i < tail_count * kD; ++i) {
        tail_k[i] = pg_bf16_to_f(pg_bf16_rne(pin.k_f[i % pin.k_f.size()]));
        tail_v[i] = pg_bf16_to_f(pg_bf16_rne(pin.v_f[i % pin.v_f.size()]));
    }
    std::vector<int> pos(tokens);
    for (int t = 0; t < tokens; ++t) pos[t] = window - tokens + t;
    std::vector<int> row_pos(rows);
    for (int r = 0; r < rows; ++r) { int qh, tk; row_to_qt(cfg, r, 0, qh, tk); row_pos[r] = pos[tk]; }

    std::vector<std::uint16_t> q_s(rows * kD);
    for (int r = 0; r < rows; ++r) {
        int qh, tk; row_to_qt(cfg, r, 0, qh, tk);
        std::vector<float> q(kD);
        for (int d = 0; d < kD; ++d) q[d] = pin.q_f[(d + tk * 7) % kD];
        rot_q_bf16(q.data(), q_s.data() + r * kD);
    }

    const int n_tiles = pg_div_up(window, kBc);
    std::vector<std::uint16_t> K_all(window * kD), V_all(window * kD);
    for (int tile = 0; tile < n_tiles; ++tile) {
        const int k0 = tile * kBc;
        std::uint16_t ks[kBc * kD], vs[kBc * kD];
        if (k0 >= key_base) {
            tail_rows_bf16(tail_k.data(), tail_v.data(), tail_count, k0, key_base, ks, vs);
        } else {
            const int pg = k0 >> 6, poff = k0 & 63;
            dequant_k_tile(kc[pg].data(), T[pg].data(), poff, ks);
            dequant_v_tile(vc[pg].data(), T[pg].data(), poff, vs);
        }
        const int cnt = std::min(kBc, window - k0);
        std::memcpy(K_all.data() + static_cast<std::size_t>(k0) * kD, ks,
                    static_cast<std::size_t>(cnt) * kD * sizeof(std::uint16_t));
        std::memcpy(V_all.data() + static_cast<std::size_t>(k0) * kD, vs,
                    static_cast<std::size_t>(cnt) * kD * sizeof(std::uint16_t));
    }

    auto run_pipeline = [&](D4View& d4, D5View& d5, D6View& d6, D7View& d7) {
        const auto sr = split_range(cfg, window, 0);
        d4 = d4_scores(q_s.data(), K_all.data(), rows, window, row_pos.data(), sr.start, sr.end, scale);
        d5 = d5_softmax(d4);
        d6 = d6_pv(d4, d5, V_all.data());
        d7 = d7_reduce_single_split(d6, d5);
    };

    D4View d4; D5View d5; D6View d6; D7View d7;
    run_pipeline(d4, d5, d6, d7);

    int masked = 0, finite = 0;
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < window; ++j) {
            const bool inf_ = std::isinf(d4.score[r * window + j]) && d4.score[r * window + j] < 0;
            CHECK(inf_ == (j > row_pos[r]), "mask predicate");
            if (inf_) ++masked; else ++finite;
        }
    for (int r = 0; r < rows; ++r) {
        double s = 0.0;
        for (int j = 0; j < window; ++j) { CHECK(!std::isnan(d5.prob[r * window + j]), "no NaN probs"); s += d5.prob[r * window + j]; }
        CHECK(std::fabs(s - 1.0) < 1e-5, "probs sum to 1");
    }
    double worst_pv = 0.0;
    {
        int qh, tk; row_to_qt(cfg, 3, 0, qh, tk);
        const int r = 3;
        std::vector<double> direct(kD, 0.0);
        for (int j = 0; j <= row_pos[r]; ++j) {
            const double p_un = std::exp(static_cast<double>(d4.score[r * window + j]) - static_cast<double>(d5.m[r]));
            const float pf = pg_bf16_to_f(pg_bf16_rne(static_cast<float>(p_un)));
            std::vector<float> vrow(kD);
            for (int d = 0; d < kD; ++d) vrow[d] = pg_bf16_to_f(V_all[static_cast<std::size_t>(j) * kD + d]);
            hadamard256(vrow.data());
            for (int d = 0; d < kD; ++d) direct[d] += pf * vrow[d];
        }
        for (int d = 0; d < kD; ++d) {
            const double e = std::fabs(d6.acc[r * kD + d] - direct[d]) / (std::fabs(direct[d]) + 1e-9);
            worst_pv = std::max(worst_pv, e);
        }
    }
    std::printf("    rows=%d keys=%d finite-scores=%d masked=%d worst PV linearity rel=%.3e\n",
                rows, window, finite, masked, worst_pv);
    CHECK(worst_pv < 1e-4, "D6 == Σ p·V_true (FWHT linearity, fp32 band)");

    D4View d4b; D5View d5b; D6View d6b; D7View d7b;
    run_pipeline(d4b, d5b, d6b, d7b);
    CHECK(std::memcmp(d4.score.data(), d4b.score.data(), d4.score.size() * 4) == 0, "D4 deterministic");
    CHECK(std::memcmp(d5.prob.data(), d5b.prob.data(), d5.prob.size() * 4) == 0, "D5 deterministic");
    CHECK(std::memcmp(d6.acc.data(), d6b.acc.data(), d6.acc.size() * 4) == 0, "D6 deterministic");
    CHECK(std::memcmp(d7.out.data(), d7b.out.data(), d7.out.size() * 2) == 0, "D7 deterministic");
    {
        const int r = 3;
        double worst = 0.0;
        for (int d = 0; d < kD; ++d) {
            const float expect = pg_bf16_to_f(d7.out[r * kD + d]);
            const float got = pg_bf16_to_f(pg_bf16_rne(pg_bf16_to_f(pg_bf16_rne(d6.acc[r * kD + d])) / d5.l[r]));
            worst = std::max(worst, static_cast<double>(std::fabs(expect - got)));
        }
        CHECK(worst == 0.0, "D7 = bf16(bf16(acc)/l) exact chain");
    }

    std::printf("\n%s (%d failures)\n", g_fail ? "SLICE4-REF SELF-CHECK FAIL" : "SLICE4-REF SELF-CHECK PASS", g_fail);
    return g_fail ? 1 : 0;
}
