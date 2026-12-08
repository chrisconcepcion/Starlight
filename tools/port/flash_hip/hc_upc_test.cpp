#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "bench_flush.h"
#include "hc_upc.h"
#include "kernels.h"

namespace starlight::flash_next {
void* rb_create(void* stream);
void rb_gemm(void* handle, const std::uint16_t* W, const std::uint16_t* X, float* Y, int n_in, int n_out, int T, float alpha);
}
namespace nf = starlight::flash_next;

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        hipError_t e_ = (x);                                                                                     \
        if (e_ != hipSuccess) {                                                                                  \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));               \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

constexpr int R = 320, D = 2560, HC = 4, S = HC * D;

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(hipMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}
template <class T> static T* upload(const std::vector<T>& v) {
    T* d = dalloc<T>(v.size());
    CK(hipMemcpy(d, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return d;
}
template <class T> static std::vector<T> fetch(const T* d, std::size_t n) {
    std::vector<T> h(n);
    CK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost));
    return h;
}
static std::uint16_t f2bf(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}

static int g_fails = 0;
static bool g_fault = false;
static void verdict(const char* name, bool ok, const std::string& extra = "") {
    std::printf("  %s  %s%s%s\n", ok ? "GREEN" : "RED  ", name, extra.empty() ? "" : "  ", extra.c_str());
    if (!ok) ++g_fails;
}

struct Diff {
    std::size_t n = 0, bad = 0, first = 0;
    std::int64_t max_ulp = 0;
};
static Diff compare(const std::vector<float>& a, const std::vector<float>& b) {
    Diff d;
    d.n = a.size();
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (std::memcmp(&a[i], &b[i], 4) == 0) continue;
        if (d.bad++ == 0) d.first = i;
        std::int32_t ia, ib;
        std::memcpy(&ia, &a[i], 4);
        std::memcpy(&ib, &b[i], 4);
        d.max_ulp = std::max<std::int64_t>(d.max_ulp, std::llabs(std::int64_t(ia) - std::int64_t(ib)));
    }
    return d;
}

struct Data {
    std::vector<std::uint16_t> x2, w;
    std::vector<float> x, scale, inv;
};
static Data make_data(int T, int seed, float wscale, float xscale) {
    std::mt19937 rng(0xC0FFEEu + 977u * seed + T);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.05f, 2.f);
    Data d;
    d.x2.resize(std::size_t(T) * R);
    for (auto& v : d.x2) {
        const float a = nd(rng) * 2.f;
        v = f2bf(a / (1.f + std::exp(-a)));
    }
    d.w.resize(std::size_t(S) * R);
    for (auto& v : d.w) v = f2bf(nd(rng) * wscale);
    d.x.resize(std::size_t(T) * S);
    for (auto& v : d.x) v = nd(rng) * xscale;
    d.scale.resize(S);
    for (auto& v : d.scale) v = 1.f + 0.2f * nd(rng);
    d.inv.resize(std::size_t(T) * HC);
    for (auto& v : d.inv) v = ud(rng);
    return d;
}

static void cells(hipStream_t st, void* rb, const std::vector<int>& Ts) {
    int total_g = 0, bad_g = 0, total_m = 0, bad_m = 0;
    std::int64_t max_ulp_g = 0, max_ulp_m = 0;
    std::size_t first_g = 0, first_m = 0;
    int first_g_T = -1, first_m_T = -1;
    for (int T : Ts)
        for (int seed = 0; seed < 3; ++seed) {
            const float wscale = seed == 0 ? 0.05f : seed == 1 ? 0.5f : 0.01f, xscale = seed == 1 ? 8.f : 3.f;
            const Data d = make_data(T, seed, wscale, xscale);
            std::uint16_t *dx2 = upload(d.x2), *dw = upload(d.w);
            float *dx = upload(d.x), *dscale = upload(d.scale), *dinv = upload(d.inv);
            float *dy = dalloc<float>(std::size_t(T) * S), *dmix_ref = dalloc<float>(std::size_t(T) * D), *dmix = dalloc<float>(std::size_t(T) * D), *dg = dalloc<float>(std::size_t(T) * S);
            std::uint16_t* dwf = dw;
            if (g_fault) {
                dwf = dalloc<std::uint16_t>(d.w.size());
                CK(hipMemcpy(dwf, dw, d.w.size() * 2, hipMemcpyDeviceToDevice));
                for (int k = 0; k < 64; ++k) {
                    const std::size_t off = std::size_t(k) * (d.w.size() / 64) + 3;
                    const std::uint16_t v = d.w[off] ^ 0x0040;
                    CK(hipMemcpy(dwf + off, &v, 2, hipMemcpyHostToDevice));
                }
            }
            nf::rb_gemm(rb, dw, dx2, dy, R, S, T, 1.f);
            nf::k::hc_sig_combine(dy, dx, dscale, dinv, dmix_ref, T, D, st);
            nf::k::hc_upc(dx2, dwf, dx, dscale, dinv, dmix, dg, T, st);
            CK(hipStreamSynchronize(st));
            const Diff dg_ = compare(fetch(dy, std::size_t(T) * S), fetch(dg, std::size_t(T) * S));
            const Diff dm_ = compare(fetch(dmix_ref, std::size_t(T) * D), fetch(dmix, std::size_t(T) * D));
            ++total_g;
            ++total_m;
            if (dg_.bad) { ++bad_g; max_ulp_g = std::max(max_ulp_g, dg_.max_ulp); if (first_g_T < 0) { first_g_T = T; first_g = dg_.first; } }
            if (dm_.bad) { ++bad_m; max_ulp_m = std::max(max_ulp_m, dm_.max_ulp); if (first_m_T < 0) { first_m_T = T; first_m = dm_.first; } }
            if (dg_.bad || dm_.bad)
                std::printf("    T=%d seed=%d: g %zu / %zu bits differ (max %lld ulp), mixed %zu / %zu differ (max %lld ulp)\n", T, seed, dg_.bad, dg_.n, static_cast<long long>(dg_.max_ulp), dm_.bad, dm_.n,
                            static_cast<long long>(dm_.max_ulp));
            CK(hipFree(dx2)); CK(hipFree(dw)); CK(hipFree(dx)); CK(hipFree(dscale)); CK(hipFree(dinv)); CK(hipFree(dy)); CK(hipFree(dmix_ref)); CK(hipFree(dmix)); CK(hipFree(dg));
            if (dwf != dw) CK(hipFree(dwf));
        }
    char buf[200];
    std::snprintf(buf, sizeof buf, "%d / %d (T x data) projections bit-identical to hipBLASLt%s", total_g - bad_g, total_g, bad_g ? " (max ulp shown above)" : "");
    verdict("g: hc_upc projection == rb_gemm up GEMM", bad_g == 0, buf);
    std::snprintf(buf, sizeof buf, "%d / %d (T x data) outputs bit-identical to rb_gemm + hc_sig_combine", total_m - bad_m, total_m);
    verdict("mixed: hc_upc == up GEMM + hc_sig_combine", bad_m == 0, buf);
    if (bad_g) std::printf("        first differing projection element: T=%d index %zu\n", first_g_T, first_g);
    if (bad_m) std::printf("        first differing mixed element: T=%d index %zu\n", first_m_T, first_m);
}

int main(int argc, char** argv) {
    int reps = 30;
    std::vector<int> Ts = {1, 7, 37, 64, 100, 257, 1024};
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--fault")) g_fault = true;
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--T") && i + 1 < argc) {
            Ts.clear();
            for (char* p = std::strtok(argv[++i], ","); p; p = std::strtok(nullptr, ",")) Ts.push_back(std::atoi(p));
        }
    }
    hipStream_t st;
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    void* rb = nf::rb_create(st);
    std::printf("hc_upc_test: R %d D %d HC %d, T list of %zu%s\n", R, D, HC, Ts.size(), g_fault ? "  [--fault: the fused kernel reads corrupted weights]" : "");
    if (!nf::k::hc_upc_supported(R, D, HC)) { std::printf("hc_upc refuses this shape\n"); return 1; }
    cells(st, rb, Ts);
    if (g_fault) {
        std::printf("%s\n", g_fails ? "FAILED AS REQUIRED (the corrupted weights were seen)" : "NOT RED: the cells are blind to corrupted weights");
        return g_fails ? 1 : 2;
    }

    {
        const int T = 1024;
        const Data d = make_data(T, 0, 0.05f, 3.f);
        std::uint16_t *dx2 = upload(d.x2), *dw = upload(d.w);
        float *dx = upload(d.x), *dscale = upload(d.scale), *dinv = upload(d.inv);
        float *dy = dalloc<float>(std::size_t(T) * S), *dmix = dalloc<float>(std::size_t(T) * D);
        bench_flush_init();
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0));
        CK(hipEventCreate(&e1));
        auto median_us = [&](auto&& fn) {
            std::vector<double> v;
            for (int i = 0; i < 5; ++i) { bench_flush(st); fn(); }
            CK(hipStreamSynchronize(st));
            for (int i = 0; i < reps; ++i) {
                bench_flush(st);
                CK(hipEventRecord(e0, st));
                fn();
                CK(hipEventRecord(e1, st));
                CK(hipEventSynchronize(e1));
                float ms = 0.f;
                CK(hipEventElapsedTime(&ms, e0, e1));
                v.push_back(1000.0 * ms);
            }
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };
        const double t_gemm = median_us([&] { nf::rb_gemm(rb, dw, dx2, dy, R, S, T, 1.f); });
        const double t_comb = median_us([&] { nf::k::hc_sig_combine(dy, dx, dscale, dinv, dmix, T, D, st); });
        const double t_chain = median_us([&] { nf::rb_gemm(rb, dw, dx2, dy, R, S, T, 1.f); nf::k::hc_sig_combine(dy, dx, dscale, dinv, dmix, T, D, st); });
        const double t_fused = median_us([&] { nf::k::hc_upc(dx2, dw, dx, dscale, dinv, dmix, nullptr, T, st); });
        std::printf("timings (T = %d, cold, median of %d, us): rb_gemm up %.1f + hc_sig_combine %.1f (chain %.1f) | hc_upc %.1f (%.2fx the chain)\n", T, reps, t_gemm, t_comb, t_chain, t_fused, t_chain / t_fused);
    }
    std::printf("\nhc_upc_test: %s\n", g_fails ? "FAIL" : "PASS");
    return g_fails ? 1 : 0;
}
