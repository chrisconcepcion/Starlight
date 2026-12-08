#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "slgguf/kernels/native_mmvq.hpp"
#include "bench_flush.h"
#include "k8_head.h"

namespace bk = slgguf::kernels;
namespace nf = starlight::flash_next;

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        hipError_t e_ = (x);                                                                                     \
        if (e_ != hipSuccess) {                                                                                  \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));               \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

static constexpr int kIn = 2560;
static constexpr std::size_t kRowBytes = 10 * 210;

static std::mt19937_64 g_rng(0x1234abcd9876ULL);
static hipStream_t g_st = nullptr;
static long g_cells = 0, g_bad = 0;

static std::uint32_t bits(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float half2f(std::uint16_t h) {
    const std::uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp(float(m), -24) : e == 31 ? INFINITY : std::ldexp(float(m | 1024), int(e) - 25);
    return s ? -v : v;
}
static std::uint16_t rand_half_small() {
    const std::uint32_t r = static_cast<std::uint32_t>(g_rng());
    return static_cast<std::uint16_t>(((6u + (r >> 1) % 5u) << 10) | ((r >> 8) & 0x3ffu));
}

static std::vector<std::uint8_t> make_q6k(int n_out) {
    std::vector<std::uint8_t> w(kRowBytes * std::size_t(n_out));
    for (auto& b : w) b = static_cast<std::uint8_t>(g_rng());
    for (std::size_t b = 0; b < w.size() / 210; ++b) {
        const std::uint16_t h = rand_half_small();
        std::memcpy(&w[b * 210 + 208], &h, 2);
        for (int i = 0; i < 16; ++i) w[b * 210 + 192 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(int(g_rng() % 41) - 20));
    }
    return w;
}

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(hipMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}

static std::vector<std::uint8_t> quant_q8(const std::vector<float>& f) {
    float* df = dalloc<float>(f.size());
    CK(hipMemcpy(df, f.data(), f.size() * 4, hipMemcpyHostToDevice));
    void* dq = nullptr;
    CK(hipMalloc(&dq, bk::native_q8_1_bytes(kIn, 1) + 4096));
    CK(hipDeviceSynchronize());
    bk::native_quantize_q8_1(df, dq, kIn, 1, g_st);
    CK(hipDeviceSynchronize());
    std::vector<std::uint8_t> x(std::size_t(kIn / 32) * 36);
    CK(hipMemcpy(x.data(), dq, x.size(), hipMemcpyDeviceToHost));
    CK(hipFree(df));
    CK(hipFree(dq));
    return x;
}
static std::vector<float> rand_vec(float scale) {
    std::vector<float> f(kIn);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : f) v = nd(g_rng) * scale * ((g_rng() % 97 == 0) ? 12.f : 1.f);
    return f;
}

struct Dev {
    int n_out = 0;
    std::uint8_t* w = nullptr;
    std::uint8_t* wf = nullptr;
    std::uint8_t* x = nullptr;
    std::uint8_t* xf = nullptr;
    void* shadow = nullptr;
    float* logits = nullptr;
    float* donor = nullptr;
    unsigned long long* gmax = nullptr;
};
static Dev make_dev(const std::vector<std::uint8_t>& w, int n_out, int fault) {
    Dev d;
    d.n_out = n_out;
    d.w = dalloc<std::uint8_t>(w.size());
    CK(hipMemcpy(d.w, w.data(), w.size(), hipMemcpyHostToDevice));
    d.wf = d.w;
    if (fault == 1) {
        d.wf = dalloc<std::uint8_t>(w.size());
        CK(hipMemcpy(d.wf, w.data(), w.size(), hipMemcpyHostToDevice));
        for (int k = 0; k < 64; ++k) {
            const std::size_t off = std::size_t(k) * (w.size() / 64) + 5;
            const std::uint8_t b = w[off] ^ 0x0f;
            CK(hipMemcpy(d.wf + off, &b, 1, hipMemcpyHostToDevice));
        }
    }
    d.x = dalloc<std::uint8_t>(std::size_t(kIn / 32) * 36);
    d.xf = d.x;
    d.shadow = dalloc<std::uint8_t>(nf::k::k8_shadow_bytes(kIn, n_out));
    d.logits = dalloc<float>(n_out);
    d.donor = dalloc<float>(n_out);
    d.gmax = dalloc<unsigned long long>(1);
    CK(hipMemset(d.gmax, 0, 8));
    CK(hipDeviceSynchronize());
    nf::k::k8_build_shadow(d.w, d.shadow, kIn, n_out, g_st);
    CK(hipDeviceSynchronize());
    return d;
}
static void free_dev(Dev& d) {
    if (d.wf != d.w) CK(hipFree(d.wf));
    if (d.xf != d.x) CK(hipFree(d.xf));
    CK(hipFree(d.w));
    CK(hipFree(d.x));
    CK(hipFree(d.shadow));
    CK(hipFree(d.logits));
    CK(hipFree(d.donor));
    CK(hipFree(d.gmax));
}
static void set_x(Dev& d, const std::vector<std::uint8_t>& x, int fault) {
    CK(hipMemcpy(d.x, x.data(), x.size(), hipMemcpyHostToDevice));
    if (fault == 2) {
        std::vector<std::uint8_t> y = x;
        for (int i = 0; i < 36; ++i) std::swap(y[i], y[36 + i]);
        if (d.xf == d.x) d.xf = dalloc<std::uint8_t>(y.size());
        CK(hipMemcpy(d.xf, y.data(), y.size(), hipMemcpyHostToDevice));
    }
    CK(hipDeviceSynchronize());
}
static std::vector<float> donor_logits(Dev& d) {
    CK(hipMemset(d.donor, 0xff, std::size_t(d.n_out) * 4));
    CK(hipDeviceSynchronize());
    bk::native_mmvq(14, d.w, d.x, d.donor, kIn, d.n_out, 1, g_st);
    CK(hipDeviceSynchronize());
    std::vector<float> y(d.n_out);
    CK(hipMemcpy(y.data(), d.donor, std::size_t(d.n_out) * 4, hipMemcpyDeviceToHost));
    return y;
}
static std::vector<float> run_scan(Dev& d, unsigned epoch, const unsigned char* valid, const nf::k::K8Excl& ex) {
    CK(hipMemset(d.logits, 0, std::size_t(d.n_out) * 4));
    CK(hipDeviceSynchronize());
    nf::k::k8_scan(d.shadow, d.x, d.logits, d.gmax, epoch, kIn, d.n_out, valid, ex, g_st);
    CK(hipDeviceSynchronize());
    std::vector<float> s(d.n_out);
    CK(hipMemcpy(s.data(), d.logits, std::size_t(d.n_out) * 4, hipMemcpyDeviceToHost));
    return s;
}
static std::vector<float> run_rescore(Dev& d, unsigned epoch, float delta) {
    nf::k::k8_rescore(d.wf, d.xf, d.logits, d.gmax, epoch, delta, kIn, d.n_out, g_st);
    CK(hipDeviceSynchronize());
    std::vector<float> s(d.n_out);
    CK(hipMemcpy(s.data(), d.logits, std::size_t(d.n_out) * 4, hipMemcpyDeviceToHost));
    return s;
}

static void report(const char* cell, const char* tag, std::size_t bad, std::size_t n, int fault) {
    ++g_cells;
    if (bad) {
        if (fault == 0) {
            std::printf("  FAIL %s %s: %zu / %zu rows wrong\n", cell, tag, bad, n);
            ++g_bad;
        }
    }
}

static std::vector<double> cpu_shadow_scores(const std::vector<std::uint8_t>& packed, const std::vector<std::uint8_t>& x, int n_out, std::vector<double>* absterms) {
    const std::size_t tiles = (std::size_t(n_out) + 31) / 32;
    const std::uint8_t* codes = packed.data();
    const std::uint8_t* scl = packed.data() + tiles * 40 * 32 * 16;
    std::vector<double> out(n_out, 0.0);
    if (absterms) absterms->assign(n_out, 0.0);
    std::vector<double> d(80), s(80);
    std::vector<int> q(kIn);
    for (int g = 0; g < 80; ++g) {
        std::uint16_t hd, hs;
        std::memcpy(&hd, &x[std::size_t(g) * 36], 2);
        std::memcpy(&hs, &x[std::size_t(g) * 36 + 2], 2);
        d[g] = half2f(hd);
        s[g] = half2f(hs);
        for (int i = 0; i < 32; ++i) q[g * 32 + i] = static_cast<std::int8_t>(x[std::size_t(g) * 36 + 4 + i]);
    }
    for (int r = 0; r < n_out; ++r) {
        const std::size_t tile = r / 32, lane = r % 32;
        double acc = 0, ab = 0;
        for (int g = 0; g < 80; ++g) {
            const int j = g / 2, hf = g % 2;
            const std::size_t cell = (tile * 40 + j) * 32 + lane;
            std::uint16_t hsc;
            std::memcpy(&hsc, scl + cell * 4 + hf * 2, 2);
            const double sc = half2f(hsc);
            long idot = 0;
            for (int mm = 0; mm < 2; ++mm) {
                std::uint32_t dw;
                std::memcpy(&dw, codes + cell * 16 + (2 * hf + mm) * 4, 4);
                for (int b = 0; b < 4; ++b)
                    for (int qq = 0; qq < 4; ++qq) {
                        const int code = (dw >> (8 * b + 2 * qq)) & 3;
                        const int widx = g * 32 + 16 * mm + 4 * qq + b;
                        idot += long(code) * q[widx];
                    }
            }
            const double term = sc * (d[g] * double(idot) - 1.5 * s[g]);
            acc += term;
            ab += std::fabs(sc) * (d[g] * std::fabs(double(idot)) + 1.5 * std::fabs(s[g]));
        }
        out[r] = acc;
        if (absterms) (*absterms)[r] = ab;
    }
    return out;
}

template <class F> static double time_cold(int reps, F&& fn) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::vector<double> v;
    for (int i = 0; i < reps + 2; ++i) {
        bench_flush(g_st);
        CK(hipEventRecord(e0, g_st));
        fn();
        CK(hipEventRecord(e1, g_st));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        if (i >= 2) v.push_back(ms * 1000.0);
    }
    std::sort(v.begin(), v.end());
    CK(hipEventDestroy(e0));
    CK(hipEventDestroy(e1));
    return v[v.size() / 2];
}

static float finite_max(const std::vector<float>& s, const std::vector<unsigned char>* valid, const std::vector<int>& excl) {
    float m = -INFINITY;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (valid && !(*valid)[i]) continue;
        if (std::find(excl.begin(), excl.end(), int(i)) != excl.end()) continue;
        m = std::max(m, s[i]);
    }
    return m;
}

int main(int argc, char** argv) {
    int fault = 0, reps = 15;
    bool notime = false;
    const char *q6k_path = nullptr, *h_path = nullptr;
    int max_vec = 400;
    float delta_real = 6.f;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--fault") && i + 1 < argc) fault = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--notime")) notime = true;
        else if (!std::strcmp(argv[i], "--q6k") && i + 1 < argc) q6k_path = argv[++i];
        else if (!std::strcmp(argv[i], "--h") && i + 1 < argc) h_path = argv[++i];
        else if (!std::strcmp(argv[i], "--n") && i + 1 < argc) max_vec = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--delta") && i + 1 < argc) delta_real = static_cast<float>(std::atof(argv[++i]));
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    bench_flush_init();
    CK(hipStreamCreateWithFlags(&g_st, hipStreamNonBlocking));
    std::printf("k8_head_test: shadow %zu bytes for the lm_head shape (%.1f MB; Q6_K %.1f MB)\n", nf::k::k8_shadow_bytes(kIn, 141312), nf::k::k8_shadow_bytes(kIn, 141312) / 1e6,
                141312 * kRowBytes / 1e6);
    const nf::k::K8Excl none{};

    const float INF = INFINITY;
    const std::vector<int> rows_list = fault ? std::vector<int>{4113} : std::vector<int>{141312, 4113, 256, 33, 1};
    for (int n_out : rows_list) {
        const auto w = make_q6k(n_out);
        Dev d = make_dev(w, n_out, fault);
        const auto xa = quant_q8(rand_vec(1.f));
        set_x(d, xa, fault);
        const auto ref = donor_logits(d);

        unsigned epoch = 1;
        run_scan(d, epoch, nullptr, none);
        const unsigned ep_resc = (fault == 3) ? epoch + 1 : epoch;
        auto got = run_rescore(d, ep_resc, INF);
        std::size_t bad = 0;
        for (int r = 0; r < n_out; ++r) bad += std::memcmp(&got[r], &ref[r], 4) != 0;
        report("identity", std::to_string(n_out).c_str(), bad, n_out, fault);

        auto scan = run_scan(d, ++epoch, nullptr, none);
        if (n_out <= 4113) {
            std::vector<std::uint8_t> packed(nf::k::k8_shadow_bytes(kIn, n_out));
            CK(hipMemcpy(packed.data(), d.shadow, packed.size(), hipMemcpyDeviceToHost));
            std::vector<double> ab;
            const auto cpu = cpu_shadow_scores(packed, xa, n_out, &ab);
            std::size_t nbad = 0;
            double worst = 0;
            for (int r = 0; r < n_out; ++r) {
                const double err = std::fabs(double(scan[r]) - cpu[r]);
                worst = std::max(worst, err / (ab[r] + 1e-30));
                if (err > 2e-5 * ab[r] + 1e-6) ++nbad;
            }
            report("shadow", std::to_string(n_out).c_str(), nbad, n_out, fault);
            if (n_out == 4113) std::printf("  shadow: worst |gpu - cpu| / sum|terms| over %d rows = %.2e\n", n_out, worst);
        }

        for (float delta : {0.f, 3.f, 6.f}) {
            ++epoch;
            const auto s2 = run_scan(d, epoch, nullptr, none);
            const float gm = finite_max(s2, nullptr, {});
            const float thr = gm - delta;
            got = run_rescore(d, (fault == 3) ? epoch + 1 : epoch, delta);
            std::size_t wbad = 0, ncand = 0;
            for (int r = 0; r < n_out; ++r) {
                const bool cand = s2[r] >= thr;
                ncand += cand;
                if (cand ? std::memcmp(&got[r], &ref[r], 4) != 0 : !(std::isinf(got[r]) && got[r] < 0)) ++wbad;
            }
            report("window", (std::to_string(n_out) + " delta " + std::to_string(int(delta))).c_str(), wbad, n_out, fault);
            if (n_out == 141312 && delta == 6.f) std::printf("  window: delta 6 on random weights keeps %zu of %d rows\n", ncand, n_out);
        }

        if (n_out >= 256) {
            std::vector<unsigned char> valid(n_out);
            for (auto& v : valid) v = (g_rng() & 1) ? 1 : 0;
            unsigned char* dv = dalloc<unsigned char>(n_out);
            CK(hipMemcpy(dv, valid.data(), n_out, hipMemcpyHostToDevice));
            CK(hipDeviceSynchronize());
            const auto s0 = run_scan(d, ++epoch, nullptr, none);
            int best = 0;
            for (int r = 1; r < n_out; ++r) if (s0[r] > s0[best]) best = r;
            nf::k::K8Excl ex{};
            ex.n = 2;
            ex.id[0] = best;
            ex.id[1] = (best + 7) % n_out;
            ++epoch;
            const auto s1 = run_scan(d, epoch, dv, ex);
            const float gm = finite_max(s1, &valid, {ex.id[0], ex.id[1]});
            const float thr = gm - 4.f;
            got = run_rescore(d, (fault == 3) ? epoch + 1 : epoch, 4.f);
            std::size_t mbad = 0;
            for (int r = 0; r < n_out; ++r) {
                const bool cand = s1[r] >= thr;
                if (cand ? std::memcmp(&got[r], &ref[r], 4) != 0 : !(std::isinf(got[r]) && got[r] < 0)) ++mbad;
            }
            report("mask", std::to_string(n_out).c_str(), mbad, n_out, fault);
            CK(hipMemset(dv, 0, n_out));
            CK(hipDeviceSynchronize());
            ++epoch;
            run_scan(d, epoch, dv, none);
            got = run_rescore(d, epoch, 6.f);
            std::size_t allbad = 0;
            for (int r = 0; r < n_out; ++r) {
                const bool wrong = !(std::isinf(got[r]) && got[r] < 0);
                allbad += wrong;
                if (wrong && allbad <= 4) std::printf("  mask-all: row %d = %g (bits %08x)\n", r, got[r], bits(got[r]));
            }
            report("mask-all", std::to_string(n_out).c_str(), allbad, n_out, fault);
            CK(hipFree(dv));
        }

        {
            const auto xl = quant_q8(rand_vec(100.f));
            const auto xn = quant_q8(rand_vec(1.f));
            set_x(d, xl, 0);
            ++epoch;
            run_scan(d, epoch, nullptr, none);
            set_x(d, xn, fault);
            const auto refn = donor_logits(d);
            ++epoch;
            const auto s3 = run_scan(d, epoch, nullptr, none);
            const float gm = finite_max(s3, nullptr, {});
            got = run_rescore(d, (fault == 3) ? epoch + 1 : epoch, 5.f);
            std::size_t ebad = 0;
            for (int r = 0; r < n_out; ++r) {
                const bool cand = s3[r] >= gm - 5.f;
                if (cand ? std::memcmp(&got[r], &refn[r], 4) != 0 : !(std::isinf(got[r]) && got[r] < 0)) ++ebad;
            }
            report("epoch", std::to_string(n_out).c_str(), ebad, n_out, fault);
        }
        free_dev(d);
    }

    if (q6k_path && h_path) {
        std::ifstream fw(q6k_path, std::ios::binary | std::ios::ate);
        const std::size_t wbytes = static_cast<std::size_t>(fw.tellg());
        const int n_out = static_cast<int>(wbytes / kRowBytes);
        std::vector<std::uint8_t> w(wbytes);
        fw.seekg(0);
        fw.read(reinterpret_cast<char*>(w.data()), wbytes);
        std::ifstream fh(h_path, std::ios::binary | std::ios::ate);
        const std::size_t nv_all = static_cast<std::size_t>(fh.tellg()) / (kIn * 4);
        std::vector<float> hv(nv_all * kIn);
        fh.seekg(0);
        fh.read(reinterpret_cast<char*>(hv.data()), hv.size() * 4);
        const std::size_t nv = std::min<std::size_t>(nv_all, max_vec);
        std::printf("real: lm_head %d rows (%.1f MB), %zu of %zu recorded draft vectors, delta %.1f\n", n_out, wbytes / 1e6, nv, nv_all, delta_real);
        Dev d = make_dev(w, n_out, 0);
        hipEvent_t t0, t1;
        CK(hipEventCreate(&t0));
        CK(hipEventCreate(&t1));
        std::size_t hit = 0, cand_bad = 0;
        std::vector<int> pool;
        unsigned epoch = 100;
        for (std::size_t v = 0; v < nv; v += std::max<std::size_t>(1, nv_all / nv)) {
            std::vector<float> f(hv.begin() + v * kIn, hv.begin() + (v + 1) * kIn);
            const auto xq = quant_q8(f);
            set_x(d, xq, 0);
            const auto ref = donor_logits(d);
            run_scan(d, ++epoch, nullptr, none);
            const auto got = run_rescore(d, epoch, delta_real);
            int ra = 0, ga = 0, np = 0;
            for (int r = 0; r < n_out; ++r) {
                if (ref[r] > ref[ra]) ra = r;
                if (got[r] > got[ga]) ga = r;
                if (std::isfinite(got[r])) {
                    ++np;
                    cand_bad += std::memcmp(&got[r], &ref[r], 4) != 0;
                }
            }
            hit += ra == ga;
            pool.push_back(np);
        }
        std::sort(pool.begin(), pool.end());
        std::printf("real: exact argmax inside the window in %zu / %zu steps (%.2f %%); window rows p50 %d p99 %d max %d; candidate logits not bit-identical to the donor: %zu\n", hit, pool.size(),
                    100.0 * hit / pool.size(), pool[pool.size() / 2], pool[std::size_t(pool.size() * 0.99)], pool.back(), cand_bad);
        ++g_cells;
        if (cand_bad) { ++g_bad; std::printf("  FAIL real: candidate logits differ from the donor\n"); }
        if (!notime) {
            std::vector<float> f(hv.begin(), hv.begin() + kIn);
            set_x(d, quant_q8(f), 0);
            const double td = time_cold(reps, [&] { bk::native_mmvq(14, d.w, d.x, d.donor, kIn, n_out, 1, g_st); });
            unsigned ep = 5000;
            const double t1s = time_cold(reps, [&] { nf::k::k8_scan(d.shadow, d.x, d.logits, d.gmax, ++ep, kIn, n_out, nullptr, none, g_st); });
            nf::k::k8_scan(d.shadow, d.x, d.logits, d.gmax, ++ep, kIn, n_out, nullptr, none, g_st);
            const double t2s = time_cold(reps, [&] { nf::k::k8_rescore(d.w, d.x, d.logits, d.gmax, ep, delta_real, kIn, n_out, g_st); });
            const double tp = time_cold(reps, [&] {
                nf::k::k8_scan(d.shadow, d.x, d.logits, d.gmax, ++ep, kIn, n_out, nullptr, none, g_st);
                nf::k::k8_rescore(d.w, d.x, d.logits, d.gmax, ep, delta_real, kIn, n_out, g_st);
            });
            std::printf("real timings (median of %d calls, cold weights, us): donor native_mmvq %.1f | scan %.1f (%.0f GB/s of shadow) | rescore alone %.1f | scan + rescore %.1f (%.2fx)\n", reps, td, t1s,
                        nf::k::k8_shadow_bytes(kIn, n_out) / t1s / 1e3, t2s, tp, td / tp);
        }
        CK(hipEventDestroy(t0));
        CK(hipEventDestroy(t1));
        free_dev(d);
    }

    if (fault) {
        std::printf("fault %d: %ld cells run (RED capture: the wrong inputs must make identity / window / epoch differ)\n", fault, g_cells);
        const auto w = make_q6k(4113);
        Dev d = make_dev(w, 4113, fault);
        const auto xa = quant_q8(rand_vec(1.f));
        set_x(d, xa, fault);
        const auto ref = donor_logits(d);
        run_scan(d, 1, nullptr, none);
        const auto got = run_rescore(d, fault == 3 ? 2 : 1, INF);
        std::size_t nd = 0;
        for (int r = 0; r < 4113; ++r) nd += std::memcmp(&got[r], &ref[r], 4) != 0;
        std::printf("fault %d: %zu / 4113 rows differ -> %s\n", fault, nd, nd ? "RED as designed" : "NOT RED (the cell is blind!)");
        return nd ? 0 : 1;
    }
    std::printf("\nk8_head_test: %ld cells, %ld failing -> %s\n", g_cells, g_bad, g_bad ? "FAIL" : "PASS");
    return g_bad ? 1 : 0;
}
