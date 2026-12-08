#include "kernels.h"
#include "qsa_index.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace k = starlight::flash_next::k;
namespace qidx = starlight::flash_next::qidx;
namespace nf = starlight::flash_next;

#if !defined(FLASH_QSA_SEL_NO_WMMA)
namespace starlight::flash_next {
void qsa_flash_sel_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, const int* ublk, const int* nU, const unsigned* rmask, int mw,
                      int pos_first, float* o, int T, int H, int KV, int hd, int max_ctx, void* stream);
void qsa_flash_sel_set_version(int v);
void qsa_flash_row_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, const int* sel, const int* seqused, int selw, float* o, int T, int H, int KV,
                      int hd, int max_ctx, void* stream);
}
#endif

constexpr int H = 24, KV = 2, HD = 256, G = 12, SELW = 513;

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::printf("FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(3);                                                                        \
        }                                                                                        \
    } while (0)

static float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }

struct Cache {
    int max_ctx;
    void *dkq, *dvq, *dks, *dvs;
    std::vector<float> kdeq, vdeq;
};

static void make_cache(Cache& c, int max_ctx, std::mt19937& rng) {
    c.max_ctx = max_ctx;
    const std::size_t rows = std::size_t(KV) * max_ctx;
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hk(rows * HD), hv(rows * HD);
    for (auto& v : hk) v = nd(rng) * (1.f + (rng() % 97 == 0 ? 3.f : 0.f));
    for (auto& v : hv) v = nd(rng);
    float *dk, *dv;
    CK(cudaMalloc(&dk, hk.size() * 4));
    CK(cudaMalloc(&dv, hv.size() * 4));
    CK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&c.dkq, rows * 128));
    CK(cudaMalloc(&c.dvq, rows * 128));
    CK(cudaMalloc(&c.dks, rows * 8 * 2));
    CK(cudaMalloc(&c.dvs, rows * 8 * 2));
    k::kv_quantize_rows(dk, c.dkq, c.dks, int(rows), k::kKvQ4, nullptr);
    k::kv_quantize_rows(dv, c.dvq, c.dvs, int(rows), k::kKvQ4, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> kq(rows * 128), vq(rows * 128);
    std::vector<uint16_t> ks(rows * 8), vs(rows * 8);
    CK(cudaMemcpy(kq.data(), c.dkq, kq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vq.data(), c.dvq, vq.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ks.data(), c.dks, ks.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vs.data(), c.dvs, vs.size() * 2, cudaMemcpyDeviceToHost));
    c.kdeq.resize(rows * HD);
    c.vdeq.resize(rows * HD);
    auto half = [](uint16_t h) { return __half2float(*reinterpret_cast<const __half*>(&h)); };
    for (std::size_t r = 0; r < rows; ++r)
        for (int i = 0; i < HD; ++i) {
            const int byte = i >> 1;
            const int nib = (i & 1) ? (kq[r * 128 + byte] >> 4) : (kq[r * 128 + byte] & 0xF);
            const int nibv = (i & 1) ? (vq[r * 128 + byte] >> 4) : (vq[r * 128 + byte] & 0xF);
            c.kdeq[r * HD + i] = float(nib - 8) * half(ks[r * 8 + (i >> 5)]);
            c.vdeq[r * HD + i] = float(nibv - 8) * half(vs[r * 8 + (i >> 5)]);
        }
    CK(cudaFree(dk));
    CK(cudaFree(dv));
}

struct Batch {
    int T;
    std::vector<float> q, qg;
    std::vector<int> sel, nkeys;
};

static Batch make_batch(int T, std::mt19937& rng) {
    Batch b;
    b.T = T;
    std::normal_distribution<float> nd(0.f, 1.f);
    b.q.resize(std::size_t(T) * H * HD);
    b.qg.resize(std::size_t(T) * H * 2 * HD);
    for (auto& v : b.q) v = 0.25f * nd(rng);
    for (auto& v : b.qg) v = nd(rng);
    b.sel.assign(std::size_t(T) * SELW, 0);
    b.nkeys.assign(T, 0);
    return b;
}

struct Dev {
    float *q, *qg, *o, *ws;
    int *sel, *nkeys;
    std::size_t wsb;
};
static Dev make_dev(int max_ctx) {
    Dev d;
    CK(cudaMalloc(&d.q, std::size_t(64) * H * HD * 4));
    CK(cudaMalloc(&d.qg, std::size_t(64) * H * 2 * HD * 4));
    CK(cudaMalloc(&d.o, std::size_t(64) * H * HD * 4));
    d.wsb = k::qsa_split_ws_bytes(H, HD, max_ctx);
    CK(cudaMalloc(&d.ws, d.wsb));
    CK(cudaMalloc(&d.sel, std::size_t(64) * SELW * 4));
    CK(cudaMalloc(&d.nkeys, 64 * 4));
    return d;
}
static void upload(Dev& d, const Batch& b) {
    CK(cudaMemcpy(d.q, b.q.data(), b.q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.qg, b.qg.data(), b.qg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.sel, b.sel.data(), b.sel.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d.nkeys, b.nkeys.data(), b.nkeys.size() * 4, cudaMemcpyHostToDevice));
}
static void run_sel(const Cache& c, Dev& d, int T, int chunk) {
    k::qsa_attn_split_sel(d.q, d.qg, c.dkq, c.dvq, c.dks, c.dvs, k::kKvQ4, d.sel, d.nkeys, SELW, d.o, d.ws, T, chunk, H, KV, HD, c.max_ctx, nullptr);
}
static std::vector<float> read_o(Dev& d, int T) {
    CK(cudaDeviceSynchronize());
    std::vector<float> o(std::size_t(T) * H * HD);
    CK(cudaMemcpy(o.data(), d.o, o.size() * 4, cudaMemcpyDeviceToHost));
    return o;
}

static void ref_row(const Cache& c, const Batch& b, int t, int h, double* out) {
    const int kvh = h / G, n = b.nkeys[t];
    std::vector<double> sc(n);
    double mx = -1e300;
    for (int j = 0; j < n; ++j) {
        const std::size_t tok = std::size_t(b.sel[std::size_t(t) * SELW + j / 4]) * 4 + (j & 3);
        const float* kr = &c.kdeq[(std::size_t(kvh) * c.max_ctx + tok) * HD];
        double dot = 0;
        for (int i = 0; i < HD; ++i) dot += double(b.q[(std::size_t(t) * H + h) * HD + i]) * double(kr[i]);
        sc[j] = dot / 16.0;
        mx = std::max(mx, sc[j]);
    }
    double sum = 0;
    std::vector<double> acc(HD, 0.0);
    for (int j = 0; j < n; ++j) {
        const double e = std::exp(sc[j] - mx);
        sum += e;
        const std::size_t tok = std::size_t(b.sel[std::size_t(t) * SELW + j / 4]) * 4 + (j & 3);
        const float* vr = &c.vdeq[(std::size_t(kvh) * c.max_ctx + tok) * HD];
        for (int i = 0; i < HD; ++i) acc[i] += e * double(vr[i]);
    }
    for (int i = 0; i < HD; ++i) out[i] = acc[i] / sum * sigmoidf(b.qg[(std::size_t(t) * H + h) * 2 * HD + HD + i]);
}

static long g_fail = 0;

static void check_random(const Cache& c, Dev& d, std::mt19937& rng, int T, int chunk, const char* what) {
    Batch b = make_batch(T, rng);
    const int nblocks_pool = c.max_ctx / 4;
    for (int t = 0; t < T; ++t) {
        b.nkeys[t] = t == 0 ? 2052 : (t == 1 ? 2049 : 33 + int(rng() % 2019));
        const int nb = (b.nkeys[t] + 3) / 4;
        std::vector<int> pool(nblocks_pool);
        for (int i = 0; i < nblocks_pool; ++i) pool[i] = i;
        for (int i = 0; i < nb; ++i) std::swap(pool[i], pool[i + int(rng() % (nblocks_pool - i))]);
        for (int i = 0; i < nb; ++i) b.sel[std::size_t(t) * SELW + i] = pool[i];
    }
    upload(d, b);
    run_sel(c, d, T, chunk);
    const std::vector<float> o = read_o(d, T);
    double worst = 0;
    for (int t = 0; t < T; t += (T > 8 ? 7 : 1))
        for (int h = 0; h < H; h += 5) {
            double ref[HD];
            ref_row(c, b, t, h, ref);
            double num = 0, den = 0;
            for (int i = 0; i < HD; ++i) {
                const double e = double(o[(std::size_t(t) * H + h) * HD + i]) - ref[i];
                num += e * e;
                den += ref[i] * ref[i];
            }
            worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
        }
    std::printf("  random selection, T=%2d chunk=%3d (%s): worst rel-L2 vs f64 %.2e\n", T, chunk, what, worst);
    if (worst > 5e-5) {
        std::printf("  RED  gathered attention (%s)\n", what);
        ++g_fail;
    }
    long diff = 0;
    int rows[4] = {0, std::min(1, T - 1), T / 2, T - 1}, nrows = 0;
    for (int ti = 0; ti < 4; ++ti) {
        if (ti > 0 && rows[ti] == rows[ti - 1]) continue;
        const int t = rows[ti];
        ++nrows;
        Batch one = make_batch(1, rng);
        std::memcpy(one.q.data(), &b.q[std::size_t(t) * H * HD], std::size_t(H) * HD * 4);
        std::memcpy(one.qg.data(), &b.qg[std::size_t(t) * H * 2 * HD], std::size_t(H) * 2 * HD * 4);
        std::memcpy(one.sel.data(), &b.sel[std::size_t(t) * SELW], SELW * 4);
        one.nkeys[0] = b.nkeys[t];
        upload(d, one);
        run_sel(c, d, 1, chunk);
        const std::vector<float> o1 = read_o(d, 1);
        if (std::memcmp(o1.data(), &o[std::size_t(t) * H * HD], std::size_t(H) * HD * 4) != 0) ++diff;
    }
    std::printf("  T-independence (T=%d vs alone, chunk %d): %ld of %d rows differ\n", T, chunk, diff, nrows);
    if (diff) {
        std::printf("  RED  row exactness\n");
        ++g_fail;
    }
}

static void check_identity(const Cache& c, Dev& d, std::mt19937& rng) {
    for (int pos0 : {0, 31, 1000, 2040}) {
        const int T = 8;
        Batch b = make_batch(T, rng);
        for (int t = 0; t < T; ++t) {
            b.nkeys[t] = pos0 + t + 1;
            for (int i = 0; i < (b.nkeys[t] + 3) / 4; ++i) b.sel[std::size_t(t) * SELW + i] = i;
        }
        upload(d, b);
        k::qsa_attn_split(d.q, d.qg, c.dkq, c.dvq, c.dks, c.dvs, k::kKvQ4, d.o, d.ws, T, pos0, H, KV, HD, c.max_ctx, 0, nullptr);
        const std::vector<float> dense = read_o(d, T);
        run_sel(c, d, T, 32);
        const std::vector<float> gath = read_o(d, T);
        const bool same = std::memcmp(dense.data(), gath.data(), dense.size() * 4) == 0;
        std::printf("  identity selection at pos0 %4d (rows see %d..%d keys): gathered == dense split, %s\n", pos0, pos0 + 1, pos0 + T, same ? "bit-identical" : "DIFFERENT");
        if (!same) {
            std::printf("  RED  identity\n");
            ++g_fail;
        }
    }
}

static float time_us(void (*fn)(void*), void* arg, int iters) {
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
    return 1000.f * ms / iters;
}

#if !defined(FLASH_QSA_SEL_NO_WMMA)
static Batch make_real_batch(const Cache& c, int T, int pos_first, std::mt19937& rng) {
    Batch b = make_batch(T, rng);
    const int nc0 = (pos_first + 1) / 4;
    std::vector<int> base;
    {
        std::vector<int> pool(nc0);
        for (int i = 0; i < nc0; ++i) pool[i] = i;
        for (int i = 0; i < 440; ++i) std::swap(pool[i], pool[i + int(rng() % (nc0 - i))]);
        base.assign(pool.begin(), pool.begin() + 440);
    }
    for (int t = 0; t < T; ++t) {
        const int p = pos_first + t, nc = (p + 1) / 4;
        std::vector<char> in(nc, 0);
        std::vector<int> set;
        for (int v : base)
            if (v < nc && !in[v]) { in[v] = 1; set.push_back(v); }
        while (int(set.size()) < std::min(512, nc)) {
            const int v = int(rng() % nc);
            if (!in[v]) { in[v] = 1; set.push_back(v); }
        }
        std::shuffle(set.begin(), set.end(), rng);
        const bool tail = (p + 1) % 4 != 0;
        int n = 0;
        for (int v : set) b.sel[std::size_t(t) * SELW + n++] = v;
        if (tail) b.sel[std::size_t(t) * SELW + n++] = nc;
        b.nkeys[t] = 4 * int(set.size()) + (p + 1) % 4;
    }
    (void)c;
    return b;
}

static void check_wmma(const Cache& c, std::mt19937& rng) {
    const int T = 200, pos_first = 20001;
    Batch b = make_real_batch(c, T, pos_first, rng);
    const int rows = 1024, srows = 128;
    const std::size_t need = qidx::scratch_bytes(rows, srows, c.max_ctx);
    void* base = nullptr;
    CK(cudaMalloc(&base, need));
    qidx::Scratch qs;
    qidx::scratch_init(qs, base, rows, srows, c.max_ctx, nullptr);
    std::vector<int> nsel(T);
    for (int t = 0; t < T; ++t) {
        const int p = pos_first + t;
        nsel[t] = (b.nkeys[t] - (p + 1) % 4) / 4 + ((p + 1) % 4 != 0 ? 1 : 0);
    }
    CK(cudaMemcpy(qs.sel, b.sel.data(), b.sel.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(qs.nsel, nsel.data(), T * 4, cudaMemcpyHostToDevice));
    Dev d = make_dev(c.max_ctx);
    float *dq, *dqg, *dout;
    CK(cudaMalloc(&dq, std::size_t(rows) * H * HD * 4));
    CK(cudaMalloc(&dqg, std::size_t(rows) * H * 2 * HD * 4));
    CK(cudaMalloc(&dout, std::size_t(rows) * H * HD * 4));
    CK(cudaMemcpy(dq, b.q.data(), b.q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dqg, b.qg.data(), b.qg.size() * 4, cudaMemcpyHostToDevice));
    const int blocks = (pos_first + T) / 4 + 2;
    if (!qidx::union_tiles(qs, T, blocks, nullptr)) { std::printf("  RED  union_tiles refused\n"); ++g_fail; return; }
    std::vector<float> o(std::size_t(T) * H * HD), o1(o.size());
    nf::qsa_flash_sel_set_version(1);
    nf::qsa_flash_sel_q4(dq, dqg, c.dkq, c.dvq, c.dks, c.dvs, qs.ublk, qs.nU, qs.rmask, qs.mw, pos_first, dout, T, H, KV, HD, c.max_ctx, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(o1.data(), dout, o1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemset(dout, 0xFF, o.size() * 4));
    nf::qsa_flash_sel_set_version(2);
    nf::qsa_flash_sel_q4(dq, dqg, c.dkq, c.dvq, c.dks, c.dvs, qs.ublk, qs.nU, qs.rmask, qs.mw, pos_first, dout, T, H, KV, HD, c.max_ctx, nullptr);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
    {
        std::size_t diff = 0;
        double maxd = 0;
        for (std::size_t i = 0; i < o.size(); ++i)
            if (std::memcmp(&o[i], &o1[i], 4) != 0) {
                ++diff;
                maxd = std::max(maxd, std::fabs(double(o[i]) - double(o1[i])));
            }
        std::printf("  v2 (pipelined) vs v1 (original), %d rows: %zu of %zu floats differ (max abs diff %.3e)\n", T, diff, o.size(), maxd);
        if (diff) {
            std::printf("  RED  gathered attention v2 is not bit-identical to v1\n");
            ++g_fail;
        }
    }
    std::vector<int> nu((T + 15) / 16);
    CK(cudaMemcpy(nu.data(), qs.nU, nu.size() * 4, cudaMemcpyDeviceToHost));
    double usum = 0, ksum = 0;
    for (int u : nu) usum += u;
    for (int t = 0; t < T; ++t) ksum += (b.nkeys[t] + 3) / 4;
    double worst = 0;
    for (int t = 0; t < T; t += 3)
        for (int h = 0; h < H; h += 5) {
            double ref[HD];
            ref_row(c, b, t, h, ref);
            double num = 0, den = 0;
            for (int i = 0; i < HD; ++i) {
                const double e = double(o[(std::size_t(t) * H + h) * HD + i]) - ref[i];
                num += e * e;
                den += ref[i] * ref[i];
            }
            worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
        }
    std::printf("  WMMA gathered attention, T=%d rows from position %d: worst rel-L2 vs f64 %.2e; union %.0f blocks per tile for %.0f blocks per row (useful fraction %.2f)\n", T, pos_first, worst,
                usum / nu.size(), ksum / T, (ksum / T) / (usum / nu.size()));
    if (worst > 4e-3) {
        std::printf("  RED  WMMA gathered attention\n");
        ++g_fail;
    }
    {
        CK(cudaMemcpy(qs.seqused, b.nkeys.data(), T * 4, cudaMemcpyHostToDevice));
        std::vector<float> orow(o.size());
        CK(cudaMemset(dout, 0xFF, o.size() * 4));
        nf::qsa_flash_row_q4(dq, dqg, c.dkq, c.dvq, c.dks, c.dvs, qs.sel, qs.seqused, qidx::kSelW, dout, T, H, KV, HD, c.max_ctx, nullptr);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(orow.data(), dout, orow.size() * 4, cudaMemcpyDeviceToHost));
        std::size_t nonfinite = 0;
        for (float v : orow) nonfinite += !std::isfinite(v);
        double worst_r = 0, worst_vs = 0;
        for (int t = 0; t < T; t += 3)
            for (int h = 0; h < H; h += 5) {
                double ref[HD];
                ref_row(c, b, t, h, ref);
                double num = 0, den = 0, numv = 0;
                for (int i = 0; i < HD; ++i) {
                    const std::size_t at = (std::size_t(t) * H + h) * HD + i;
                    const double e = double(orow[at]) - ref[i], ev = double(orow[at]) - double(o[at]);
                    num += e * e;
                    numv += ev * ev;
                    den += ref[i] * ref[i];
                }
                worst_r = std::max(worst_r, std::sqrt(num / std::max(den, 1e-30)));
                worst_vs = std::max(worst_vs, std::sqrt(numv / std::max(den, 1e-30)));
            }
        std::printf("  per-row WMMA attention, T=%d rows from position %d: worst rel-L2 vs f64 %.2e (tile kernel %.2e), vs the tile kernel %.2e, %zu non-finite\n", T, pos_first, worst_r, worst, worst_vs, nonfinite);
        if (!(worst_r <= 4e-3) || nonfinite) {
            std::printf("  RED  per-row WMMA attention\n");
            ++g_fail;
        }
    }
    for (const int pf : {30001, 100001}) {
        const int TT = 1008;
        if (pf + TT + 8 > c.max_ctx) continue;
        Batch bt = make_real_batch(c, TT, pf, rng);
        std::vector<int> ns(TT);
        for (int t = 0; t < TT; ++t) ns[t] = (bt.nkeys[t] - (pf + t + 1) % 4) / 4 + (((pf + t + 1) % 4) != 0 ? 1 : 0);
        CK(cudaMemcpy(qs.sel, bt.sel.data(), bt.sel.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(qs.nsel, ns.data(), TT * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dq, bt.q.data(), bt.q.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dqg, bt.qg.data(), bt.qg.size() * 4, cudaMemcpyHostToDevice));
        const int bl = (pf + TT) / 4 + 2;
        cudaEvent_t e0, e1, e2;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        CK(cudaEventCreate(&e2));
        for (int it = 0; it < 3; ++it) {
            qidx::union_tiles(qs, TT, bl, nullptr);
            nf::qsa_flash_sel_q4(dq, dqg, c.dkq, c.dvq, c.dks, c.dvs, qs.ublk, qs.nU, qs.rmask, qs.mw, pf, dout, TT, H, KV, HD, c.max_ctx, nullptr);
        }
        CK(cudaDeviceSynchronize());
        const int iters = 10;
        CK(cudaEventRecord(e0));
        for (int it = 0; it < iters; ++it) qidx::union_tiles(qs, TT, bl, nullptr);
        CK(cudaEventRecord(e1));
        float tu = 0, ta = 0;
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&tu, e0, e1));
        std::vector<int> nu2((TT + 15) / 16);
        CK(cudaMemcpy(nu2.data(), qs.nU, nu2.size() * 4, cudaMemcpyDeviceToHost));
        double us = 0;
        for (int u : nu2) us += u;
        for (const int ver : {1, 2}) {
            nf::qsa_flash_sel_set_version(ver);
            for (int it = 0; it < 3; ++it) nf::qsa_flash_sel_q4(dq, dqg, c.dkq, c.dvq, c.dks, c.dvs, qs.ublk, qs.nU, qs.rmask, qs.mw, pf, dout, TT, H, KV, HD, c.max_ctx, nullptr);
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e1));
            for (int it = 0; it < iters; ++it) nf::qsa_flash_sel_q4(dq, dqg, c.dkq, c.dvq, c.dks, c.dvs, qs.ublk, qs.nU, qs.rmask, qs.mw, pf, dout, TT, H, KV, HD, c.max_ctx, nullptr);
            CK(cudaEventRecord(e2));
            CK(cudaEventSynchronize(e2));
            CK(cudaEventElapsedTime(&ta, e1, e2));
            std::printf("  WMMA gathered v%d, %d rows (position %d, union %.0f blocks per tile): union %.1f us + attention %.1f us = %.2f us per row-layer\n", ver, TT, pf, us / nu2.size(), 1000.f * tu / iters,
                        1000.f * ta / iters, 1000.f * (tu + ta) / iters / TT);
        }
        nf::qsa_flash_sel_set_version(2);
        {
            CK(cudaMemcpy(qs.seqused, bt.nkeys.data(), TT * 4, cudaMemcpyHostToDevice));
            for (int it = 0; it < 3; ++it) nf::qsa_flash_row_q4(dq, dqg, c.dkq, c.dvq, c.dks, c.dvs, qs.sel, qs.seqused, qidx::kSelW, dout, TT, H, KV, HD, c.max_ctx, nullptr);
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(e1));
            for (int it = 0; it < iters; ++it) nf::qsa_flash_row_q4(dq, dqg, c.dkq, c.dvq, c.dks, c.dvs, qs.sel, qs.seqused, qidx::kSelW, dout, TT, H, KV, HD, c.max_ctx, nullptr);
            CK(cudaEventRecord(e2));
            CK(cudaEventSynchronize(e2));
            CK(cudaEventElapsedTime(&ta, e1, e2));
            std::printf("  per-row WMMA, %d rows (position %d): attention %.1f us = %.2f us per row-layer (no union step)\n", TT, pf, 1000.f * ta / iters, 1000.f * ta / iters / TT);
        }
        const int SR = 60;
        std::vector<int> nk(SR);
        CK(cudaMemcpy(d.q, bt.q.data(), std::size_t(SR) * H * HD * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.qg, bt.qg.data(), std::size_t(SR) * H * 2 * HD * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.sel, bt.sel.data(), std::size_t(SR) * SELW * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d.nkeys, bt.nkeys.data(), SR * 4, cudaMemcpyHostToDevice));
        CK(cudaEventRecord(e0));
        for (int it = 0; it < iters; ++it) k::qsa_attn_split_sel(d.q, d.qg, c.dkq, c.dvq, c.dks, c.dvs, k::kKvQ4, d.sel, d.nkeys, SELW, d.o, d.ws, SR, 128, H, KV, HD, c.max_ctx, nullptr);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        CK(cudaEventElapsedTime(&tu, e0, e1));
        std::printf("  f32 gathered kernel (60 rows, chunk 128): %.2f us per row-layer\n", 1000.f * tu / iters / SR);
    }
    CK(cudaFree(dq));
    CK(cudaFree(dqg));
    CK(cudaFree(dout));
    CK(cudaFree(base));
}

static void check_row_cells(const Cache& c, std::mt19937& rng) {
    std::printf("per-row WMMA kernel cells (edges, poisoned masked keys):\n");
    const int counts[] = {1, 2, 3, 4, 5, 15, 16, 17, 31, 32, 33, 2049, 2050, 2051, 2052};
    const int T = int(sizeof(counts) / sizeof(counts[0]));
    Batch b = make_batch(T, rng);
    const int pool_n = c.max_ctx / 4;
    for (int t = 0; t < T; ++t) {
        b.nkeys[t] = counts[t];
        const int nb = (counts[t] + 3) / 4;
        std::vector<int> pool(pool_n);
        for (int i = 0; i < pool_n; ++i) pool[i] = i;
        for (int i = 0; i < nb; ++i) std::swap(pool[i], pool[i + int(rng() % (pool_n - i))]);
        for (int i = 0; i < nb; ++i) b.sel[std::size_t(t) * SELW + i] = pool[i];
    }
    float *dq, *dqg, *dout;
    int *dsel, *dn;
    CK(cudaMalloc(&dq, b.q.size() * 4));
    CK(cudaMalloc(&dqg, b.qg.size() * 4));
    CK(cudaMalloc(&dout, std::size_t(T) * H * HD * 4));
    CK(cudaMalloc(&dsel, b.sel.size() * 4));
    CK(cudaMalloc(&dn, T * 4));
    CK(cudaMemcpy(dq, b.q.data(), b.q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dqg, b.qg.data(), b.qg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dsel, b.sel.data(), b.sel.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dn, b.nkeys.data(), T * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dout, 0xFF, std::size_t(T) * H * HD * 4));
    nf::qsa_flash_row_q4(dq, dqg, c.dkq, c.dvq, c.dks, c.dvs, dsel, dn, SELW, dout, T, H, KV, HD, c.max_ctx, nullptr);
    CK(cudaDeviceSynchronize());
    std::vector<float> o(std::size_t(T) * H * HD);
    CK(cudaMemcpy(o.data(), dout, o.size() * 4, cudaMemcpyDeviceToHost));
    double worst = 0;
    std::size_t nonfinite = 0;
    for (float v : o) nonfinite += !std::isfinite(v);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < H; h += 5) {
            double ref[HD];
            ref_row(c, b, t, h, ref);
            double num = 0, den = 0;
            for (int i = 0; i < HD; ++i) {
                const double e = double(o[(std::size_t(t) * H + h) * HD + i]) - ref[i];
                num += e * e;
                den += ref[i] * ref[i];
            }
            worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
        }
    std::printf("  edges (%d visible-key counts 1..2052): worst rel-L2 vs f64 %.2e, %zu non-finite\n", T, worst, nonfinite);
    if (!(worst <= 4e-3) || nonfinite) {
        std::printf("  RED  per-row WMMA edges\n");
        ++g_fail;
    }
    const std::size_t rows = std::size_t(KV) * c.max_ctx;
    std::vector<unsigned short> ks(rows * 8), vs(rows * 8);
    CK(cudaMemcpy(ks.data(), c.dks, ks.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(vs.data(), c.dvs, vs.size() * 2, cudaMemcpyDeviceToHost));
    void *pks, *pvs;
    CK(cudaMalloc(&pks, ks.size() * 2));
    CK(cudaMalloc(&pvs, vs.size() * 2));
    long leaks = 0, checked = 0;
    for (int t = 0; t < T; ++t) {
        const int n = b.nkeys[t];
        std::vector<unsigned short> pk(ks.size(), 0x7E00), pv(vs.size(), 0x7E00);
        for (int kvh = 0; kvh < KV; ++kvh)
            for (int j = 0; j < n; ++j) {
                const std::size_t r = std::size_t(kvh) * c.max_ctx + std::size_t(b.sel[std::size_t(t) * SELW + j / 4]) * 4 + (j & 3);
                for (int i = 0; i < 8; ++i) { pk[r * 8 + i] = ks[r * 8 + i]; pv[r * 8 + i] = vs[r * 8 + i]; }
            }
        CK(cudaMemcpy(pks, pk.data(), pk.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(pvs, pv.data(), pv.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemset(dout, 0xFF, std::size_t(H) * HD * 4));
        nf::qsa_flash_row_q4(dq + std::size_t(t) * H * HD, dqg + std::size_t(t) * H * 2 * HD, c.dkq, c.dvq, pks, pvs, dsel + std::size_t(t) * SELW, dn + t, SELW, dout, 1, H, KV, HD, c.max_ctx, nullptr);
        CK(cudaDeviceSynchronize());
        std::vector<float> o1(std::size_t(H) * HD);
        CK(cudaMemcpy(o1.data(), dout, o1.size() * 4, cudaMemcpyDeviceToHost));
        ++checked;
        if (std::memcmp(o1.data(), &o[std::size_t(t) * H * HD], o1.size() * 4) != 0) ++leaks;
    }
    std::printf("  poison (NaN scales on every cache row that is not a visible key): %ld of %ld rows differ from the clean cache\n", leaks, checked);
    if (leaks) {
        std::printf("  RED  per-row WMMA kernel reads masked keys' data\n");
        ++g_fail;
    }
    CK(cudaFree(pks));
    CK(cudaFree(pvs));
    CK(cudaFree(dq));
    CK(cudaFree(dqg));
    CK(cudaFree(dout));
    CK(cudaFree(dsel));
    CK(cudaFree(dn));
}

static void check_union_deep(std::mt19937& rng) {
    std::printf("union capacity (union_tiles at the last block of a ctx-token window, vs the CPU union):\n");
    const int rows = 1024, srows = 128, T = 48;
    for (const int ctx : {131072, 133200, 163840, 200000, 262144}) {
        const int blocks = ctx / 4 + 2;
        const std::size_t need = qidx::scratch_bytes(rows, srows, ctx);
        void* base = nullptr;
        CK(cudaMalloc(&base, need));
        qidx::Scratch qs;
        qidx::scratch_init(qs, base, rows, srows, ctx, nullptr);
        std::vector<int> sel(std::size_t(T) * SELW, 0), nsel(T);
        for (int t = 0; t < T; ++t) {
            const int n = 300 + int(rng() % 200);
            std::vector<char> in(blocks, 0);
            int m = 0;
            sel[std::size_t(t) * SELW + m++] = blocks - 1 - (t % 3); in[blocks - 1 - (t % 3)] = 1;
            while (m < n) {
                const int v = (rng() % 3) ? blocks - 1 - int(rng() % (blocks / 8)) : int(rng() % blocks);
                if (!in[v]) { in[v] = 1; sel[std::size_t(t) * SELW + m++] = v; }
            }
            nsel[t] = m;
        }
        CK(cudaMemcpy(qs.sel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(qs.nsel, nsel.data(), T * 4, cudaMemcpyHostToDevice));
        if (!qidx::union_tiles(qs, T, blocks, nullptr)) {
            std::printf("  RED  ctx %6d: union_tiles refused blocks = %d (the table is sized for max_ctx %d)\n", ctx, blocks, ctx);
            ++g_fail;
            CK(cudaFree(base));
            continue;
        }
        CK(cudaDeviceSynchronize());
        const int tiles = (T + qidx::kUnionTile - 1) / qidx::kUnionTile;
        std::vector<int> nU(std::size_t(2) * tiles), ublk(std::size_t(tiles) * qidx::kUnionCap);
        std::vector<std::uint32_t> rmask(std::size_t(tiles) * qs.mw);
        CK(cudaMemcpy(nU.data(), qs.nU, nU.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ublk.data(), qs.ublk, ublk.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(rmask.data(), qs.rmask, rmask.size() * 4, cudaMemcpyDeviceToHost));
        long bad = 0, entries = 0;
        std::vector<int> ref_n(tiles);
        for (int tile = 0; tile < tiles; ++tile) {
            std::vector<std::uint32_t> rm(qs.mw, 0);
            std::vector<int> u;
            for (int c = 0; c < qidx::kUnionTile && tile * qidx::kUnionTile + c < T; ++c) {
                const int r = tile * qidx::kUnionTile + c;
                for (int i = 0; i < nsel[r]; ++i) {
                    const int b = sel[std::size_t(r) * SELW + i];
                    u.push_back(b);
                    rm[b >> 1] |= (1u << c) << (16 * (b & 1));
                }
            }
            std::sort(u.begin(), u.end());
            u.erase(std::unique(u.begin(), u.end()), u.end());
            ref_n[tile] = int(u.size());
            entries += long(u.size());
            if (nU[tile] != int(u.size())) { ++bad; continue; }
            for (std::size_t i = 0; i < u.size(); ++i) bad += ublk[std::size_t(tile) * qidx::kUnionCap + i] != u[i];
            for (int i = 0; i < qs.mw; ++i) bad += rmask[std::size_t(tile) * qs.mw + i] != rm[i];
        }
        std::vector<int> ord(tiles);
        for (int i = 0; i < tiles; ++i) ord[i] = i;
        std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return ref_n[a] > ref_n[b]; });
        for (int r = 0; r < tiles; ++r) bad += nU[tiles + r] != ord[r];
        std::printf("  %s ctx %6d: blocks %6d, %d tiles, %ld union entries, %ld mismatches vs the CPU union / masks / order\n", bad ? "RED " : "ok  ", ctx, blocks, tiles, entries, bad);
        if (bad) ++g_fail;
        CK(cudaFree(base));
    }
}

#endif

struct TA {
    const Cache* c;
    Dev* d;
    int T, chunk, pos0;
};

int main(int argc, char** argv) {
    int max_ctx = 40000;
    for (int i = 1; i < argc; ++i)
        if (!std::strcmp(argv[i], "--max-ctx") && i + 1 < argc) max_ctx = std::atoi(argv[++i]);
    std::mt19937 rng(777);
#if !defined(FLASH_QSA_SEL_NO_WMMA)
    check_union_deep(rng);
#endif
    Cache c;
    make_cache(c, max_ctx, rng);
    Dev d = make_dev(max_ctx);
    std::printf("qsa_sel_test: q4 cache max_ctx %d, workspace %.1f MiB\n", max_ctx, d.wsb / 1048576.0);
    check_identity(c, d, rng);
    check_random(c, d, rng, 8, 32, "decode window");
    check_random(c, d, rng, 1, 32, "decode");
    check_random(c, d, rng, 60, 128, "prefill slice");
#if !defined(FLASH_QSA_SEL_NO_WMMA)
    check_wmma(c, rng);
#endif
#if !defined(FLASH_QSA_SEL_NO_WMMA)
    check_row_cells(c, rng);
#endif
    {
        static TA ta;
        Batch b = make_batch(60, rng);
        for (int t = 0; t < 60; ++t) {
            b.nkeys[t] = 2051;
            const int nb = (2051 + 3) / 4, pool_n = c.max_ctx / 4;
            for (int i = 0; i < nb; ++i) b.sel[std::size_t(t) * SELW + i] = int((std::size_t(i) * 7919 + std::size_t(t) * 131) % pool_n);
        }
        upload(d, b);
        ta = {&c, &d, 1, 32, 2050};
        auto run_g = [](void* p) {
            TA* a = static_cast<TA*>(p);
            run_sel(*a->c, *a->d, a->T, a->chunk);
        };
        auto run_d = [](void* p) {
            TA* a = static_cast<TA*>(p);
            k::qsa_attn_split(a->d->q, a->d->qg, a->c->dkq, a->c->dvq, a->c->dks, a->c->dvs, k::kKvQ4, a->d->o, a->d->ws, a->T, a->pos0, H, KV, HD, a->c->max_ctx, 0, nullptr);
        };
        for (auto [T, chunk] : {std::pair<int, int>{1, 32}, {8, 32}, {1, 128}, {60, 128}}) {
            ta = {&c, &d, T, chunk, 2050};
            if (T * ((k::kSelKeysMax + chunk - 1) / chunk) > k::kSelSlots) continue;
            std::printf("  gathered T=%2d chunk=%3d, 2,051 keys: %.1f us\n", T, chunk, time_us(run_g, &ta, 30));
        }
        for (int T : {1, 8}) {
            ta = {&c, &d, T, 32, 2050 - (T - 1)};
            std::printf("  dense split T=%d at ~2,051 keys (reference): %.1f us\n", T, time_us(run_d, &ta, 30));
        }
    }
    std::printf(g_fail ? "RED: %ld failing checks\n" : "GREEN\n", g_fail);
    return g_fail ? 1 : 0;
}
