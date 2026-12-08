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
#include "dense_decode.h"
#include "kernels.h"

namespace nf = starlight::flash_next;

#define CK(x)                                                                                                    \
    do {                                                                                                         \
        hipError_t e_ = (x);                                                                                     \
        if (e_ != hipSuccess) {                                                                                  \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));               \
            std::exit(1);                                                                                        \
        }                                                                                                        \
    } while (0)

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
static bool same_bits(const std::vector<float>& a, const std::vector<float>& b, std::size_t* first = nullptr) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i)
        if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0) {
            if (first) *first = i;
            return false;
        }
    return true;
}

static bool g_fault = false;
static int g_fails = 0;
static void verdict(const char* name, bool ok, const char* extra = "") {
    std::printf("  %s  %s%s%s\n", ok ? "GREEN" : "RED  ", name, extra[0] ? "  " : "", extra);
    if (!ok) ++g_fails;
}

static void cell_comb(hipStream_t st, int reps) {
    constexpr int D = 2560, K = 10, kMaxT = 8;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    int bad = 0, total = 0;
    std::size_t first = 0;
    for (int seed = 0; seed < 3; ++seed)
        for (int T = 1; T <= kMaxT; ++T) {
            std::vector<float> rows(std::size_t(T) * K * D), w(std::size_t(T) * K), sgl(T), shared(std::size_t(T) * D), x(std::size_t(T) * 4 * D), inj(std::size_t(T) * 4), r(D);
            for (auto& v : rows) v = nd(rng) * (seed == 2 ? 30.f : 1.f);
            for (int t = 0; t < T; ++t) {
                float s = 0.f;
                for (int k = 0; k < K; ++k) { w[std::size_t(t) * K + k] = ud(rng) + 0.01f; s += w[std::size_t(t) * K + k]; }
                for (int k = 0; k < K; ++k) w[std::size_t(t) * K + k] /= s;
                sgl[t] = 2.f * nd(rng);
            }
            for (auto& v : shared) v = nd(rng);
            for (auto& v : x) v = nd(rng) * 5.f;
            for (auto& v : inj) v = 2.f * ud(rng);
            double n2 = 0;
            for (auto& v : r) { v = nd(rng); n2 += double(v) * v; }
            for (auto& v : r) v = float(v / std::sqrt(n2));
            float *drows = upload(rows), *dw = upload(w), *dsgl = upload(sgl), *dshared = upload(shared), *dx0 = upload(x), *dx1 = upload(x), *dinj = upload(inj), *dr = upload(r);
            float* dy = dalloc<float>(std::size_t(T) * D);
            nf::k::moe_combine(drows, dw, dsgl, dshared, dy, T, K, D, st);
            nf::k::hc_inject_abl(dx0, dy, dinj, dr, T, D, st);
            const bool launched = nf::k::moe_combine_inject_abl(drows, dw, dsgl, dshared, dx1, dinj, dr, T, g_fault ? K - 1 : K, D, st);
            CK(hipStreamSynchronize(st));
            if (!launched) { std::printf("  fused kernel refused T=%d\n", T); ++bad; }
            std::size_t f = 0;
            const bool same = same_bits(fetch(dx0, x.size()), fetch(dx1, x.size()), &f);
            ++total;
            if (!same) { ++bad; first = f; }
            CK(hipFree(drows)); CK(hipFree(dw)); CK(hipFree(dsgl)); CK(hipFree(dshared)); CK(hipFree(dx0)); CK(hipFree(dx1)); CK(hipFree(dinj)); CK(hipFree(dr)); CK(hipFree(dy));
        }
    char buf[160];
    std::snprintf(buf, sizeof buf, "%d / %d (T x seed) streams byte-identical to moe_combine + hc_inject_abl%s", total - bad, total, bad ? " (first diff at float index shown below)" : "");
    verdict("comb: moe_combine_inject_abl == moe_combine + hc_inject_abl", bad == 0, buf);
    if (bad) std::printf("        first differing float index %zu\n", first);

    {
        const int T = 4;
        std::vector<float> rows(std::size_t(T) * K * D, 0.5f), w(std::size_t(T) * K, 0.1f), sgl(T, 0.f), shared(std::size_t(T) * D, 0.25f), x(std::size_t(T) * 4 * D, 1.f), inj(std::size_t(T) * 4, 0.5f), r(D, 1.f / std::sqrt(float(D)));
        float *drows = upload(rows), *dw = upload(w), *dsgl = upload(sgl), *dshared = upload(shared), *dx = upload(x), *dinj = upload(inj), *dr = upload(r), *dy = dalloc<float>(std::size_t(T) * D);
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        auto timeit = [&](auto&& fn) {
            for (int i = 0; i < 20; ++i) fn();
            CK(hipStreamSynchronize(st));
            CK(hipEventRecord(e0, st));
            for (int i = 0; i < reps; ++i) fn();
            CK(hipEventRecord(e1, st));
            CK(hipEventSynchronize(e1));
            float ms = 0.f;
            CK(hipEventElapsedTime(&ms, e0, e1));
            return 1000.0 * ms / reps;
        };
        const double t2 = timeit([&] { nf::k::moe_combine(drows, dw, dsgl, dshared, dy, T, K, D, st); nf::k::hc_inject_abl(dx, dy, dinj, dr, T, D, st); });
        const double t1 = timeit([&] { nf::k::moe_combine_inject_abl(drows, dw, dsgl, dshared, dx, dinj, dr, T, K, D, st); });
        std::printf("        timing (warm, back-to-back launches, T = 4): two donor launches %.2f us, fused %.2f us\n", t2, t1);
    }
}

static void cell_injnorm(hipStream_t st, int reps) {
    constexpr int D = 2560;
    const float eps = 1e-6f;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.f, 1.f);
    const int Ts[] = {1, 2, 3, 5, 8, 31, 64, 129, 512};
    for (int abl = 1; abl >= 0; --abl) {
        int bad = 0, total = 0;
        std::size_t first_x = 0;
        const char* what = "";
        for (int seed = 0; seed < 3; ++seed)
            for (const int T : Ts) {
                std::vector<float> x(std::size_t(T) * 4 * D), y(std::size_t(T) * D), inj(std::size_t(T) * 4), r(D), scale(std::size_t(4) * D);
                for (auto& v : x) v = nd(rng) * (seed == 2 ? 40.f : 3.f);
                for (auto& v : y) v = nd(rng) * (seed == 1 ? 0.01f : 2.f);
                for (auto& v : inj) v = 2.f * ud(rng);
                for (auto& v : scale) v = 0.25f + 2.f * ud(rng);
                double n2 = 0;
                for (auto& v : r) { v = nd(rng); n2 += double(v) * v; }
                for (auto& v : r) v = float(v / std::sqrt(n2));
                float *dx0 = upload(x), *dx1 = upload(x), *dy = upload(y), *dinj = upload(inj), *dr = upload(r), *dscale = upload(scale);
                uint16_t* dxb0 = dalloc<uint16_t>(x.size());
                uint16_t* dxb1 = dalloc<uint16_t>(x.size());
                float* dinv0 = dalloc<float>(std::size_t(T) * 4);
                float* dinv1 = dalloc<float>(std::size_t(T) * 4);
                if (abl) nf::k::hc_inject_abl(dx0, dy, dinj, dr, T, D, st);
                else nf::k::hc_inject(dx0, dy, dinj, T, D, st);
                nf::k::hc_norm_bf16(dx0, dscale, dxb0, dinv0, T, 4, D, eps, st);
                if (!nf::k::hc_inject_norm_bf16_supported(D, abl ? dr : nullptr, dscale)) { std::printf("  fused kernel refuses D=%d\n", D); ++bad; }
                nf::k::hc_inject_norm_bf16(dx1, dy, dinj, abl ? dr : nullptr, dscale, dxb1, dinv1, T, D, g_fault ? eps + 1e-3f : eps, st);
                CK(hipStreamSynchronize(st));
                std::size_t f = 0;
                const bool sx = same_bits(fetch(dx0, x.size()), fetch(dx1, x.size()), &f);
                const bool si = same_bits(fetch(dinv0, std::size_t(T) * 4), fetch(dinv1, std::size_t(T) * 4));
                const auto b0 = fetch(dxb0, x.size()), b1 = fetch(dxb1, x.size());
                const bool sb = std::memcmp(b0.data(), b1.data(), b0.size() * sizeof(uint16_t)) == 0;
                ++total;
                if (!(sx && si && sb)) { ++bad; first_x = f; what = !sx ? "x" : (!si ? "inv" : "xb"); }
                CK(hipFree(dx0)); CK(hipFree(dx1)); CK(hipFree(dy)); CK(hipFree(dinj)); CK(hipFree(dr)); CK(hipFree(dscale));
                CK(hipFree(dxb0)); CK(hipFree(dxb1)); CK(hipFree(dinv0)); CK(hipFree(dinv1));
            }
        char buf[200];
        std::snprintf(buf, sizeof buf, "%d / %d (T x seed) x, bf16 operand and 1/rms byte-identical%s%s", total - bad, total, bad ? ", first mismatch in " : "", bad ? what : "");
        verdict(abl ? "injnorm: hc_inject_norm_bf16 == hc_inject_abl + hc_norm_bf16" : "injnorm: hc_inject_norm_bf16 (no r) == hc_inject + hc_norm_bf16", bad == 0, buf);
        if (bad) std::printf("        first differing x index %zu\n", first_x);
    }

    {
        const int T = 512;
        std::vector<float> x(std::size_t(T) * 4 * D, 1.f), y(std::size_t(T) * D, 0.5f), inj(std::size_t(T) * 4, 0.5f), r(D, 1.f / std::sqrt(float(D))), scale(std::size_t(4) * D, 1.f);
        float *dx = upload(x), *dy = upload(y), *dinj = upload(inj), *dr = upload(r), *dscale = upload(scale);
        uint16_t* dxb = dalloc<uint16_t>(x.size());
        float* dinv = dalloc<float>(std::size_t(T) * 4);
        bench_flush_init();
        hipEvent_t e0, e1;
        CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        auto timeit = [&](auto&& fn, bool cold) {
            for (int i = 0; i < 5; ++i) fn();
            CK(hipStreamSynchronize(st));
            double tot = 0;
            for (int i = 0; i < reps / 10 + 1; ++i) {
                if (cold) bench_flush(st);
                CK(hipEventRecord(e0, st));
                fn();
                CK(hipEventRecord(e1, st));
                CK(hipEventSynchronize(e1));
                float ms = 0.f;
                CK(hipEventElapsedTime(&ms, e0, e1));
                tot += ms;
            }
            return 1000.0 * tot / (reps / 10 + 1);
        };
        for (const bool cold : {true, false}) {
            const double t2 = timeit([&] { nf::k::hc_inject_abl(dx, dy, dinj, dr, T, D, st); nf::k::hc_norm_bf16(dx, dscale, dxb, dinv, T, 4, D, eps, st); }, cold);
            const double t1 = timeit([&] { nf::k::hc_inject_norm_bf16(dx, dy, dinj, dr, dscale, dxb, dinv, T, D, eps, st); }, cold);
            std::printf("        timing T = 512, %s: two kernels %.1f us, fused %.1f us (%.1f %%)\n", cold ? "caches flushed" : "warm", t2, t1, 100.0 * (t1 - t2) / t2);
        }
    }
}

int main(int argc, char** argv) {
    int reps = 400;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--fault") g_fault = true;
        else if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
    }
    hipStream_t st;
    CK(hipStreamCreateWithFlags(&st, hipStreamNonBlocking));
    std::printf("fuse_test%s\n", g_fault ? " --fault (every candidate sabotaged: the cells must FAIL)" : "");
    cell_comb(st, reps);
    cell_injnorm(st, reps);
    if (g_fault) {
        std::printf("%s\n", g_fails ? "FUSE_TEST FAILED AS REQUIRED (sabotage detected)" : "FUSE_TEST --fault: NOT DETECTED - the cell has no teeth");
        return g_fails ? 1 : 2;
    }
    std::printf("%s\n", g_fails ? "FUSE_TEST FAIL" : "FUSE_TEST PASS");
    return g_fails ? 1 : 0;
}
