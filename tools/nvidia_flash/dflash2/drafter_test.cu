#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

#include "drafter.h"

using namespace starlight::flash_next::dfdraft;

static int g_fail = 0;
static void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}
#define CK(x)                                                                                              \
    do {                                                                                                   \
        const cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));      \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

struct Cfg {
    unsigned long long seed;
    float T, top_p;
    int top_k;
    int chain[7];
};
struct Rec {
    int P, win, mode, anchor_id;
    std::vector<float> anchor_row, hid, un;
    std::vector<int> cand;
    int greedy[7];
    std::vector<Cfg> cfgs;
};

template <class T>
static void rd(std::ifstream& f, T* p, std::size_t n) {
    f.read(reinterpret_cast<char*>(p), static_cast<std::streamsize>(n * sizeof(T)));
    if (!f) {
        std::fprintf(stderr, "short read\n");
        std::exit(2);
    }
}

static unsigned long long key_of(float v, int id) {
    unsigned bits;
    std::memcpy(&bits, &v, 4);
    const unsigned uu = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return (static_cast<unsigned long long>(uu) << 32) | (0xFFFFFFFFull - static_cast<unsigned>(id));
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s SIDECAR.df2 VECTORS.dfref\n", argv[0]);
        return 2;
    }
    std::ifstream f(argv[2], std::ios::binary);
    char magic[8];
    rd(f, magic, 8);
    if (std::memcmp(magic, "DFREF002", 8) != 0) {
        std::fprintf(stderr, "not a DFREF002 file\n");
        return 2;
    }
    int n_anchor, row0, n_rows, vrows;
    unsigned long long vhash;
    rd(f, &n_anchor, 1); rd(f, &row0, 1); rd(f, &n_rows, 1); rd(f, &vhash, 1); rd(f, &vrows, 1);
    std::vector<float> feats(std::size_t(n_rows) * kFeat);
    rd(f, feats.data(), feats.size());
    std::vector<Rec> recs(static_cast<std::size_t>(n_anchor));
    for (Rec& r : recs) {
        int h[4];
        rd(f, h, 4);
        r.P = h[0]; r.win = h[1]; r.mode = h[2]; r.anchor_id = h[3];
        r.anchor_row.resize(kD); r.hid.resize(std::size_t(kBlock) * kD); r.un.resize(7 * kTopk); r.cand.resize(7 * kTopk);
        rd(f, r.anchor_row.data(), r.anchor_row.size());
        rd(f, r.hid.data(), r.hid.size());
        rd(f, r.cand.data(), r.cand.size());
        rd(f, r.un.data(), r.un.size());
        rd(f, r.greedy, 7);
        int nc;
        rd(f, &nc, 1);
        r.cfgs.resize(static_cast<std::size_t>(nc));
        for (Cfg& c : r.cfgs) {
            struct { unsigned long long seed; float T, top_p; int top_k; unsigned pad; } h2;
            rd(f, &h2, 1);
            c.seed = h2.seed; c.T = h2.T; c.top_p = h2.top_p; c.top_k = h2.top_k;
            rd(f, c.chain, 7);
        }
    }
    const std::string sidecar = argv[1];

    {
        bool bad_hash = false, bad_rows = false;
        try { Drafter d(sidecar, vhash ^ 1ull, vrows, nullptr); } catch (const std::exception& e) { bad_hash = true; std::printf("     (refusal: %.160s...)\n", e.what()); }
        try { Drafter d(sidecar, vhash, vrows + 1, nullptr); } catch (const std::exception&) { bad_rows = true; }
        check(bad_hash, "sidecar baked for another vocabulary hash is refused");
        check(bad_rows, "sidecar baked for another vocabulary row count is refused");
    }

    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    Drafter D(sidecar, vhash, vrows, st);
    std::printf("drafter on the device: %.1f MiB\n", double(D.device_bytes()) / 1048576.0);
    float* dx = nullptr;
    CK(cudaMalloc(&dx, std::size_t(1024) * kD * sizeof(float)));
    std::vector<float> stage(std::size_t(1024) * kD);

    auto tap_range = [&](int from, int to, int shift) {
        for (int p0 = from; p0 < to; p0 += 1024) {
            const int n = std::min(1024, to - p0);
            for (int slot = 0; slot < kNTap; ++slot) {
                for (int r = 0; r < n; ++r) std::memcpy(&stage[std::size_t(r) * kD], &feats[std::size_t(p0 + r + shift - row0) * kFeat + std::size_t(slot) * kD], kD * sizeof(float));
                CK(cudaMemcpyAsync(dx, stage.data(), std::size_t(n) * kD * sizeof(float), cudaMemcpyHostToDevice, st));
                CK(cudaStreamSynchronize(st));
                D.tap_rows(slot, dx, n, p0, 1, nullptr, nullptr, nullptr);
            }
        }
    };
    float* d_anchor = nullptr;
    unsigned long long* d_keys = nullptr;
    int* d_out = nullptr;
    CK(cudaMalloc(&d_anchor, kD * sizeof(float)));
    CK(cudaMalloc(&d_keys, 7 * 64 * sizeof(unsigned long long)));
    CK(cudaMalloc(&d_out, 7 * sizeof(int)));

    int total_chain = 0, bad_chain = 0;
    int prev_P = row0 + 2048;
    for (std::size_t ai = 0; ai < recs.size(); ++ai) {
        const Rec& r = recs[ai];
        std::printf("-- anchor P=%d window=%d mode=%s\n", r.P, r.win, r.mode == 0 ? "fresh" : r.mode == 1 ? "rewrite" : r.mode == 2 ? "forget" : "rewind");
        if (r.mode == 0) {
            const auto t0 = std::chrono::steady_clock::now();
            tap_range(row0, r.P, 0);
            CK(cudaStreamSynchronize(st));
            std::printf("     taps of %d rows: %.1f ms\n", r.P - row0, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            tap_range(r.P, r.P + 5, -500);
        } else if (r.mode == 1) {
            tap_range(prev_P, r.P, 0);
            tap_range(r.P, r.P + 5, -500);
        } else if (r.mode == 3) {
            tap_range(r.P - 40, r.P, -500);
        } else {
            D.forget();
            tap_range(r.P - r.win, r.P, 0);
        }
        prev_P = r.P;
        const auto t1 = std::chrono::steady_clock::now();
        const int lo = D.prepare(r.P);
        CK(cudaStreamSynchronize(st));
        const double prep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        char what[160];
        std::snprintf(what, sizeof(what), "prepare(%d) -> window [%d, %d)  (%.1f ms)", r.P, lo, r.P, prep_ms);
        check(lo == r.P - r.win, what);
        CK(cudaMemcpy(d_anchor, r.anchor_row.data(), kD * sizeof(float), cudaMemcpyHostToDevice));
        D.block(d_anchor, r.P, lo);
        CK(cudaStreamSynchronize(st));
        std::vector<float> got(std::size_t(kBlock) * kD);
        CK(cudaMemcpy(got.data(), D.slots() - kD, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        double worst = 0, mean = 0;
        for (int row = 0; row < kBlock; ++row) {
            double num = 0, den = 0;
            for (int c = 0; c < kD; ++c) {
                const double d = double(got[std::size_t(row) * kD + c]) - double(r.hid[std::size_t(row) * kD + c]);
                num += d * d;
                den += double(r.hid[std::size_t(row) * kD + c]) * double(r.hid[std::size_t(row) * kD + c]);
            }
            const double rel = std::sqrt(num / den);
            worst = std::max(worst, rel);
            mean += rel / kBlock;
        }
        std::snprintf(what, sizeof(what), "block pass: relative L2 error vs numpy, worst row %.2e, mean %.2e (limit 2e-2)", worst, mean);
        check(worst < 2e-2, what);

        std::vector<unsigned long long> keys(7 * 64, 0ull);
        for (int l = 0; l < 7; ++l)
            for (int c = 0; c < kTopk; ++c) keys[std::size_t(l) * 64 + c] = key_of(r.un[std::size_t(l) * kTopk + c], r.cand[std::size_t(l) * kTopk + c]);
        CK(cudaMemcpy(d_keys, keys.data(), keys.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice));
        auto run_select = [&](const Select& sel, const int* want, const char* name) {
            D.select(d_keys, 64, r.anchor_id, sel, d_out);
            int out[7];
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(out, d_out, sizeof(out), cudaMemcpyDeviceToHost));
            int bad = 0;
            for (int l = 0; l < 7; ++l) bad += out[l] != want[l];
            total_chain += 7;
            bad_chain += bad;
            if (bad) std::printf("     %s: got %d %d %d %d %d %d %d, want %d %d %d %d %d %d %d\n", name, out[0], out[1], out[2], out[3], out[4], out[5], out[6], want[0], want[1], want[2], want[3], want[4], want[5], want[6]);
            return bad;
        };
        Select g;
        const int bad_g = run_select(g, r.greedy, "greedy");
        std::snprintf(what, sizeof(what), "greedy walk reproduces the reference chain (%d/7 slots differ)", bad_g);
        check(bad_g == 0, what);
        int bad_c = 0;
        for (const Cfg& c : r.cfgs) {
            Select s;
            s.coupled = true; s.temperature = c.T; s.top_p = c.top_p; s.top_k = c.top_k; s.gumbel = true; s.seed = c.seed; s.index0 = static_cast<unsigned long long>(r.P) + 1;
            bad_c += run_select(s, c.chain, "coupled");
        }
        std::snprintf(what, sizeof(what), "coupled draw reproduces the reference chains (%d of %zu x 7 slots differ; float-tie tolerance below)", bad_c, r.cfgs.size());
        check(bad_c <= 1, what);
    }
    std::printf("selector chains overall: %d / %d slots differ\n", bad_chain, total_chain);

    {
        const Rec& r = recs[2];
        const int reps = 30;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        tap_range(r.P - 2048, r.P, 0);
        CK(cudaStreamSynchronize(st));
        (void)D.prepare(r.P);
        CK(cudaStreamSynchronize(st));
        float t_prep = 0, t_block = 0, t_sel = 0, t_cycle = 0;
        for (int i = 0; i < reps; ++i) {
            const int P = r.P + (i % 4);
            tap_range(P - 3, P, 0);
            CK(cudaStreamSynchronize(st));
            CK(cudaEventRecord(e0, st));
            const int lo = D.prepare(P);
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t_prep += ms;
            CK(cudaEventRecord(e0, st));
            D.block(d_anchor, P, lo);
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t_block += ms;
            CK(cudaEventRecord(e0, st));
            Select s;
            s.coupled = true; s.temperature = 0.8f; s.top_p = 0.95f; s.seed = 5; s.index0 = static_cast<unsigned long long>(P) + 1;
            D.select(d_keys, 64, r.anchor_id, s, d_out);
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t_sel += ms;
            tap_range(P - 3, P, 0);
            CK(cudaStreamSynchronize(st));
            CK(cudaEventRecord(e0, st));
            const int lo2 = D.prepare(P);
            D.block(d_anchor, P, lo2);
            D.select(d_keys, 64, r.anchor_id, s, d_out);
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t_cycle += ms;
        }
        std::printf("cycle cost (GPU time, no head matvec / top-k): prepare of 3 new rows %.3f ms, block pass %.3f ms, walk %.3f ms; the three back to back %.3f ms\n", t_prep / reps, t_block / reps, t_sel / reps, t_cycle / reps);
    }
    std::printf("%s (%d failed)\n", g_fail ? "FAIL" : "ALL PASS", g_fail);
    return g_fail;
}
