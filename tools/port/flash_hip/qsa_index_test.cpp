#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "qsa_index.h"

using namespace starlight::flash_next::qidx;

#define CK(x)                                                                                  \
    do {                                                                                       \
        cudaError_t e_ = (x);                                                                  \
        if (e_ != cudaSuccess) {                                                               \
            std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__);       \
            std::exit(2);                                                                      \
        }                                                                                      \
    } while (0)

static float bf16r(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return f;
    u += 0x7fffu + ((u >> 16) & 1u);
    u &= 0xffff0000u;
    float r;
    std::memcpy(&r, &u, 4);
    return r;
}
static float bf2f(std::uint16_t h) {
    std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static const float kEps = 1e-6f, kTheta = 1e7f;

static void norm_rope(const float* x, const float* w, long p, double* out) {
    double ss = 0;
    for (int d = 0; d < kDim; ++d) ss += double(x[d]) * x[d];
    const double inv = 1.0 / std::sqrt(ss / kDim + kEps);
    double nz[kDim];
    for (int d = 0; d < kDim; ++d) nz[d] = x[d] * inv * w[d];
    for (int d = 0; d < kDim; ++d) out[d] = nz[d];
    for (int d = 0; d < kRot; ++d) {
        const int half = kRot / 2, ci = d < half ? d : d - half, pt = d < half ? d + half : d - half;
        const float iv = 1.0f / std::pow(kTheta, float(2 * ci) / float(kRot));
        const float ang = float(p) * iv;
        const double c = std::cos(double(ang)), s = std::sin(double(ang));
        out[d] = d < half ? nz[d] * c - nz[pt] * s : nz[pt] * s + nz[d] * c;
    }
}

struct Ctx {
    int max_ctx;
    Scratch s;
    void* mem = nullptr;
    std::uint16_t *bk = nullptr, *ring = nullptr;
    float *qn = nullptr, *kn = nullptr;
    std::vector<float> hqn, hkn;
    std::vector<float> raw;
    std::vector<char> raw_set;
    std::mt19937 rng{12345};
    std::normal_distribution<float> nd{0.f, 1.f};
    long fails = 0;
};

static void feed(Ctx& c, int pos0, int T, float* qk_host_out = nullptr, const float* qk_in = nullptr, bool keys_only = false) {
    std::vector<float> qk(std::size_t(T) * kQkW);
    if (qk_in) std::memcpy(qk.data(), qk_in, qk.size() * 4);
    else
        for (int t = 0; t < T; ++t)
            for (int d = 0; d < kQkW; ++d) {
                float v = c.nd(c.rng);
                if (d % 31 == 0) v *= 4.f;
                qk[std::size_t(t) * kQkW + d] = v;
            }
    for (int t = 0; t < T; ++t)
        for (int d = 0; d < kDim; ++d) c.raw[std::size_t(pos0 + t) * kDim + d] = bf16r(qk[std::size_t(t) * kQkW + kHeads * kDim + d]);
    CK(cudaMemcpy(c.s.qk, qk.data(), qk.size() * 4, cudaMemcpyHostToDevice));
    prep(c.qn, T, pos0, kEps, kTheta, c.s, nullptr, keys_only);
    if (!update(c.bk, c.ring, c.kn, T, pos0, kEps, kTheta, c.s, nullptr)) {
        std::printf("update() refused T=%d\n", T);
        std::exit(2);
    }
    CK(cudaDeviceSynchronize());
    if (qk_host_out) std::memcpy(qk_host_out, qk.data(), qk.size() * 4);
}

static void check_block_keys(Ctx& c, int upto, const char* what) {
    const int nb = upto / kRatio;
    std::vector<std::uint16_t> got(std::size_t(nb) * kDim);
    CK(cudaMemcpy(got.data(), c.bk, got.size() * 2, cudaMemcpyDeviceToHost));
    double worst = 0;
    int bad = 0;
    for (int b = 0; b < nb; ++b) {
        float mean[kDim];
        for (int d = 0; d < kDim; ++d) {
            float acc = 0.f;
            for (int j = 0; j < kRatio; ++j) acc += c.raw[std::size_t(b * kRatio + j) * kDim + d];
            mean[d] = bf16r(acc / float(kRatio));
        }
        double ref[kDim];
        norm_rope(mean, c.hkn.data(), long(b) * kRatio, ref);
        double num = 0, den = 0;
        for (int d = 0; d < kDim; ++d) {
            const double e = double(bf2f(got[std::size_t(b) * kDim + d])) - ref[d];
            num += e * e;
            den += ref[d] * ref[d];
        }
        const double rel = std::sqrt(num / std::max(den, 1e-30));
        worst = std::max(worst, rel);
        if (rel > 8e-3) ++bad;
    }
    if (bad) {
        std::printf("  RED  block keys (%s): %d of %d blocks off, worst rel-L2 %.3e\n", what, bad, nb, worst);
        ++c.fails;
    }
}

static void check_query(Ctx& c, int pos0, int T, const float* qk, const char* what) {
    std::vector<std::uint16_t> qi(std::size_t(T) * kHeads * kDim);
    CK(cudaMemcpy(qi.data(), c.s.qi, qi.size() * 2, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < kHeads; ++h) {
            float x[kDim];
            for (int d = 0; d < kDim; ++d) x[d] = bf16r(qk[std::size_t(t) * kQkW + h * kDim + d]);
            double ref[kDim];
            norm_rope(x, c.hqn.data(), long(pos0 + t), ref);
            double num = 0, den = 0;
            for (int d = 0; d < kDim; ++d) {
                const double e = double(bf2f(qi[(std::size_t(t) * kHeads + h) * kDim + d])) - ref[d];
                num += e * e;
                den += ref[d] * ref[d];
            }
            worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
        }
    if (worst > 8e-3) {
        std::printf("  RED  query heads (%s): worst rel-L2 %.3e\n", what, worst);
        ++c.fails;
    }
}

static long g_sets_checked = 0, g_tie_swaps = 0;
static void check_select(Ctx& c, int pos0, int T, int row0, int n, const char* what) {
    const int blocks = (pos0 + T) / kRatio + 2;
    if (!select(c.bk, row0, n, blocks, c.s, nullptr)) {
        std::printf("select() refused\n");
        std::exit(2);
    }
    CK(cudaDeviceSynchronize());
    std::vector<std::int32_t> sel(std::size_t(n) * kSelW), nsel(n), su(n), ncv(1);
    std::vector<std::uint16_t> qi(std::size_t(n) * kHeads * kDim), bk(std::size_t(blocks) * kDim);
    CK(cudaMemcpy(sel.data(), c.s.sel, sel.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(nsel.data(), c.s.nsel, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(su.data(), c.s.seqused, n * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(qi.data(), c.s.qi + std::size_t(row0) * kHeads * kDim, qi.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(bk.data(), c.bk, bk.size() * 2, cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int r = 0; r < n; ++r) {
        const int pos = pos0 + row0 + r;
        const int nq = std::min((pos0 + T) / kRatio, (pos + 1) / kRatio);
        const bool tail = (pos + 1) % kRatio != 0;
        const int want_n = std::min(kTopk, nq) + (tail ? 1 : 0);
        const int want_su = tail ? (want_n - 1) * kRatio + pos % kRatio + 1 : want_n * kRatio;
        bool ok = nsel[r] == want_n && su[r] == want_su;
        std::vector<double> sc(nq);
        for (int b = 0; b < nq; ++b) {
            double s = 0;
            for (int h = 0; h < kHeads; ++h) {
                double dot = 0;
                for (int d = 0; d < kDim; ++d) dot += double(bf2f(qi[(std::size_t(r) * kHeads + h) * kDim + d])) * double(bf2f(bk[std::size_t(b) * kDim + d]));
                s += dot > 0 ? dot : 0;
            }
            sc[b] = s / std::sqrt(double(kDim));
        }
        const int k = std::min(kTopk, nq);
        std::vector<char> in(nq, 0);
        double min_sel = 1e300;
        for (int i = 0; i < k && ok; ++i) {
            const int b = sel[std::size_t(r) * kSelW + i];
            if (b < 0 || b >= nq || in[b]) { ok = false; break; }
            in[b] = 1;
            min_sel = std::min(min_sel, sc[b]);
        }
        if (ok && tail && sel[std::size_t(r) * kSelW + k] != (pos + 1) / kRatio) ok = false;
        if (ok && k < nq) {
            double max_out = -1e300, mx = 0;
            for (int b = 0; b < nq; ++b) {
                mx = std::max(mx, sc[b]);
                if (!in[b]) max_out = std::max(max_out, sc[b]);
            }
            if (max_out > min_sel) {
                if (max_out - min_sel <= 2e-3 * std::max(mx, 1e-6)) ++g_tie_swaps;
                else ok = false;
            }
        }
        if (!ok) ++bad;
        ++g_sets_checked;
    }
    if (bad) {
        std::printf("  RED  selection (%s): %d of %d rows wrong\n", what, bad, n);
        ++c.fails;
    }
}

static void check_project(Ctx& c) {
    const int n_in = 2560;
    std::vector<std::uint16_t> hw(std::size_t(kQkW) * n_in);
    for (auto& v : hw) {
        float f = 0.02f * c.nd(c.rng);
        std::uint32_t u;
        std::memcpy(&u, &f, 4);
        u += 0x7fffu + ((u >> 16) & 1u);
        v = static_cast<std::uint16_t>(u >> 16);
    }
    std::vector<float> hx(std::size_t(8) * n_in);
    for (auto& v : hx) v = c.nd(c.rng);
    std::uint16_t* dw;
    float* dx;
    CK(cudaMalloc(&dw, hw.size() * 2));
    CK(cudaMalloc(&dx, hx.size() * 4));
    CK(cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice));
    std::vector<float> y8(std::size_t(8) * kQkW), y1(kQkW);
    project(dw, dx, 8, n_in, c.s, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(y8.data(), c.s.qk, y8.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    for (int t = 0; t < 8; ++t)
        for (int o = 0; o < kQkW; o += 7) {
            double ref = 0, mag = 0;
            for (int i = 0; i < n_in; ++i) {
                const double term = double(bf2f(hw[std::size_t(o) * n_in + i])) * double(bf16r(hx[std::size_t(t) * n_in + i]));
                ref += term;
                mag += std::fabs(term);
            }
            worst = std::max(worst, std::fabs(double(y8[std::size_t(t) * kQkW + o]) - ref) / std::max(mag, 1e-30));
        }
    long diff = 0;
    for (int t = 0; t < 8; ++t) {
        for (int T : {1, 3, 8}) {
            std::vector<float> xx(std::size_t(T) * n_in);
            for (int r = 0; r < T; ++r) std::memcpy(&xx[std::size_t(r) * n_in], &hx[std::size_t((t + r) % 8) * n_in], n_in * 4);
            CK(cudaMemcpy(dx, xx.data(), xx.size() * 4, cudaMemcpyHostToDevice));
            project(dw, dx, T, n_in, c.s, nullptr);
            CK(cudaDeviceSynchronize());
            CK(cudaMemcpy(y1.data(), c.s.qk, kQkW * 4, cudaMemcpyDeviceToHost));
            if (std::memcmp(y1.data(), &y8[std::size_t(t) * kQkW], kQkW * 4) != 0) ++diff;
        }
    }
    std::printf("  project: worst |err| / sum|terms| %.2e (f64 oracle); row alone vs row in a T=1/3/8 call: %ld of 24 differ\n", worst, diff);
    if (worst > 1e-5 || diff) {
        std::printf("  RED  decode projection\n");
        ++c.fails;
    }
    CK(cudaFree(dw));
    CK(cudaFree(dx));
}

static void check_t_independence(Ctx& c, int P) {
    const int W = 8;
    std::vector<float> qk(std::size_t(W) * kQkW);
    for (auto& v : qk) v = c.nd(c.rng);
    for (int t = 0; t < W; ++t)
        for (int d = 0; d < kDim; ++d) c.raw[std::size_t(P + t) * kDim + d] = bf16r(qk[std::size_t(t) * kQkW + kHeads * kDim + d]);
    auto grab = [&](int n, std::vector<std::int32_t>& sel, std::vector<std::int32_t>& nsel, std::vector<std::int32_t>& su, std::vector<std::uint16_t>& qi) {
        sel.resize(std::size_t(n) * kSelW);
        nsel.resize(n);
        su.resize(n);
        qi.resize(std::size_t(n) * kHeads * kDim);
        CK(cudaMemcpy(sel.data(), c.s.sel, sel.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(nsel.data(), c.s.nsel, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(su.data(), c.s.seqused, n * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(qi.data(), c.s.qi, qi.size() * 2, cudaMemcpyDeviceToHost));
    };
    feed(c, P, W, nullptr, qk.data());
    if (!select(c.bk, 0, W, (P + W) / kRatio + 2, c.s, nullptr)) std::exit(2);
    CK(cudaDeviceSynchronize());
    std::vector<std::int32_t> sel8, ns8, su8;
    std::vector<std::uint16_t> qi8;
    grab(W, sel8, ns8, su8, qi8);
    long diff = 0;
    for (int t = 0; t < W; ++t) {
        feed(c, P + t, 1, nullptr, &qk[std::size_t(t) * kQkW]);
        if (!select(c.bk, 0, 1, (P + t + 1) / kRatio + 2, c.s, nullptr)) std::exit(2);
        CK(cudaDeviceSynchronize());
        std::vector<std::int32_t> sel1, ns1, su1;
        std::vector<std::uint16_t> qi1;
        grab(1, sel1, ns1, su1, qi1);
        bool same = ns1[0] == ns8[t] && su1[0] == su8[t] && std::memcmp(qi1.data(), &qi8[std::size_t(t) * kHeads * kDim], kHeads * kDim * 2) == 0;
        for (int i = 0; same && i < ns1[0]; ++i) same = sel1[i] == sel8[std::size_t(t) * kSelW + i];
        if (!same) ++diff;
    }
    {
        const int b0 = std::max(0, P / kRatio - 1), nb = (P + W) / kRatio + 1 - b0;
        std::vector<std::uint16_t> bk_full(std::size_t(nb) * kDim), bk_ko(std::size_t(nb) * kDim), r_full(std::size_t(kRing) * kDim), r_ko(std::size_t(kRing) * kDim), k_full(std::size_t(W) * kDim), k_ko(std::size_t(W) * kDim);
        feed(c, P, W, nullptr, qk.data());
        CK(cudaMemcpy(bk_full.data(), c.bk + std::size_t(b0) * kDim, bk_full.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r_full.data(), c.ring, r_full.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(k_full.data(), c.s.kraw, k_full.size() * 2, cudaMemcpyDeviceToHost));
        feed(c, P, W, nullptr, qk.data(), true);
        CK(cudaMemcpy(bk_ko.data(), c.bk + std::size_t(b0) * kDim, bk_ko.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(r_ko.data(), c.ring, r_ko.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(k_ko.data(), c.s.kraw, k_ko.size() * 2, cudaMemcpyDeviceToHost));
        const bool same = bk_full == bk_ko && r_full == r_ko && k_full == k_ko;
        std::printf("  keys-only prep at position %d: block keys / ring / raw keys %s the full prep's\n", P, same ? "are bit-identical to" : "DIFFER from");
        if (!same) {
            std::printf("  RED  keys-only prep\n");
            ++c.fails;
        }
    }
    std::printf("  T-independence at position %d: %d of %d window rows differ from the same row alone (query bits, selected set, counts)\n", P, int(diff), W);
    if (diff) {
        std::printf("  RED  per-row exactness\n");
        ++c.fails;
    }
}

static float time_ms(void (*fn)(void*), void* arg, int iters) {
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    fn(arg);
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) fn(arg);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    return ms / iters;
}

int main(int argc, char** argv) {
    int max_ctx = 40000, fill = 30000;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--max-ctx") && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
        if (!std::strcmp(argv[i], "--fill") && i + 1 < argc) fill = std::atoi(argv[++i]);
    }
    const int rows = 1024, srows = 128;
    Ctx c;
    c.max_ctx = max_ctx;
    c.raw.assign(std::size_t(max_ctx) * kDim, 0.f);
    const std::size_t bytes = scratch_bytes(rows, srows, max_ctx);
    CK(cudaMalloc(&c.mem, bytes));
    scratch_init(c.s, c.mem, rows, srows, max_ctx, nullptr);
    CK(cudaMalloc(&c.bk, std::size_t(c.s.blocks_cap) * kDim * 2));
    CK(cudaMalloc(&c.ring, std::size_t(kRing) * kDim * 2));
    CK(cudaMemset(c.bk, 0, std::size_t(c.s.blocks_cap) * kDim * 2));
    CK(cudaMemset(c.ring, 0, std::size_t(kRing) * kDim * 2));
    c.hqn.resize(kDim);
    c.hkn.resize(kDim);
    for (int d = 0; d < kDim; ++d) {
        c.hqn[d] = 0.96f + 0.07f * c.nd(c.rng);
        c.hkn[d] = 0.96f + 0.07f * c.nd(c.rng);
    }
    CK(cudaMalloc(&c.qn, kDim * 4));
    CK(cudaMalloc(&c.kn, kDim * 4));
    CK(cudaMemcpy(c.qn, c.hqn.data(), kDim * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c.kn, c.hkn.data(), kDim * 4, cudaMemcpyHostToDevice));
    std::printf("qsa_index_test: max_ctx %d, scratch %.1f MiB, select scratch %.2f MiB\n", max_ctx, bytes / 1048576.0, c.s.sel_scratch_bytes / 1048576.0);

    std::vector<float> qk(std::size_t(rows) * kQkW);
    int pos = 0;
    for (int T : {1024, 1024, 950, 1000, 1024}) {
        feed(c, pos, T, qk.data());
        check_query(c, pos, std::min(T, 64), qk.data(), "prefill chunk");
        check_block_keys(c, pos + T, "prefill chunk");
        pos += T;
    }
    std::printf("  prefill to %d tokens: block keys of %d blocks checked after every chunk\n", pos, pos / kRatio);
    {
        const int T = 1024, p0 = pos;
        feed(c, p0, T, qk.data());
        pos += T;
        for (int r0 : {0, 128, 896}) check_select(c, p0, T, r0, 128, "prefill slice");
        check_select(c, p0, T, 5, 7, "prefill odd slice");
    }
    int committed = pos;
    for (int it = 0; it < 400; ++it) {
        const int T = it % 5 == 0 ? 1 : 1 + int(c.rng() % 8);
        const int p0 = committed;
        feed(c, p0, T, qk.data());
        if (it % 16 == 0) check_select(c, p0, T, 0, T, "window");
        if (it % 32 == 0) check_query(c, p0, T, qk.data(), "window");
        committed += T >= 2 ? int(c.rng() % T) + 1 : 1;
        if (it % 8 == 0) check_block_keys(c, committed, "decode / windows");
    }
    check_block_keys(c, committed, "final");
    std::printf("  decode / windows: committed %d positions, %ld selection rows checked so far (%ld resolved inside a tie band of the f32 kernel)\n", committed, g_sets_checked, g_tie_swaps);
    while (committed + 1024 + 8 < fill) {
        feed(c, committed, 1024, qk.data());
        committed += 1024;
    }
    if (committed > pos + 400) {
        feed(c, committed, 1, qk.data());
        check_select(c, committed, 1, 0, 1, "deep decode");
        check_block_keys(c, committed, "deep");
        std::printf("  deep: committed %d positions (%d blocks), selection and block keys re-checked\n", committed, committed / kRatio);
        committed += 1;
    }

    check_project(c);
    check_t_independence(c, committed - committed % 4 + 2);
    check_t_independence(c, committed - committed % 4 + 2 + 64);
    committed += 80;

    struct TArg { Ctx* c; int pos0, T, row0, n; };
    static TArg ta;
    ta = {&c, committed, 1, 0, 1};
    {
        const int blocks = (committed + 1) / kRatio + 2;
        auto run_sel = [](void* p) {
            TArg* a = static_cast<TArg*>(p);
            select(a->c->bk, a->row0, a->n, (a->pos0 + a->T) / kRatio + 2, a->c->s, nullptr);
        };
        for (int n : {1, 8, 128}) {
            ta = {&c, committed, std::max(n, 1), 0, n};
            feed(c, committed, std::min(n, 1024), qk.data());
            const float ms = time_ms(run_sel, &ta, 50);
            std::printf("  select (score + select) n=%3d rows, %d blocks: %.1f us\n", n, blocks, ms * 1000.f);
        }
        auto run_up = [](void* p) {
            TArg* a = static_cast<TArg*>(p);
            prep(a->c->qn, a->T, a->pos0, kEps, kTheta, a->c->s, nullptr);
            update(a->c->bk, a->c->ring, a->c->kn, a->T, a->pos0, kEps, kTheta, a->c->s, nullptr);
        };
        for (int T : {1, 8, 1024}) {
            ta = {&c, committed, T, 0, T};
            const float ms = time_ms(run_up, &ta, 50);
            std::printf("  prep + update T=%4d: %.1f us\n", T, ms * 1000.f);
        }
    }
    std::printf(c.fails ? "RED: %ld failing checks\n" : "GREEN\n", c.fails);
    return c.fails ? 1 : 0;
}
