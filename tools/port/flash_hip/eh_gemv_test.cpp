#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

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

__global__ void flush_k(const float4* p, std::size_t n, float* sink) {
    float s = 0.f;
    for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x) {
        const float4 v = p[i];
        s += v.x + v.y + v.z + v.w;
    }
    if (s == 123456.f) *sink = s;
}

static float* g_flush = nullptr;
static float* g_sink = nullptr;
static constexpr std::size_t kFlushBytes = 256u << 20;

template <class F> static double time_cold(hipStream_t st, int reps, F&& fn) {
    hipEvent_t a, b;
    CK(hipEventCreate(&a));
    CK(hipEventCreate(&b));
    std::vector<double> v;
    for (int i = 0; i < reps + 2; ++i) {
        flush_k<<<2048, 256, 0, st>>>(reinterpret_cast<const float4*>(g_flush), kFlushBytes / 16, g_sink);
        CK(hipEventRecord(a, st));
        fn();
        CK(hipEventRecord(b, st));
        CK(hipEventSynchronize(b));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, a, b));
        if (i >= 2) v.push_back(double(ms) * 1e3);
    }
    CK(hipEventDestroy(a));
    CK(hipEventDestroy(b));
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static std::uint16_t to_bf16(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<std::uint16_t>(u >> 16);
}

int main(int argc, char** argv) {
    int reps = 30;
    bool fault = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--fault")) fault = true;
    }
    hipStream_t st;
    CK(hipStreamCreate(&st));
    g_flush = dalloc<float>(kFlushBytes / 4);
    g_sink = dalloc<float>(1);
    CK(hipMemset(g_flush, 0, kFlushBytes));
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.f, 1.f);
    constexpr int D = 2560;
    int fails = 0;

    std::vector<float> xh(std::size_t(8) * D);
    for (auto& v : xh) v = nd(rng);
    auto* d_x = dalloc<float>(xh.size());
    CK(hipMemcpy(d_x, xh.data(), xh.size() * 4, hipMemcpyHostToDevice));

    auto make_w = [&](int rows) {
        std::vector<std::uint16_t> w(std::size_t(rows) * D);
        for (auto& v : w) v = to_bf16(nd(rng) * 0.02f);
        auto* d = dalloc<std::uint16_t>(w.size());
        CK(hipMemcpy(d, w.data(), w.size() * 2, hipMemcpyHostToDevice));
        return d;
    };

    for (const int NO : {2560, 10240, 512}) {
        std::printf("== gemv_bf16 n_in %d, n_out %d (%s): hoisted-load kernels vs the donor loop%s\n", D, NO, NO == 2560 ? "the MTP head's eh_proj halves / the PLE value" : (NO == 10240 ? "the PLE key" : "the router"),
                    fault ? "  [--fault: the candidates drop their last row]" : "");
        auto* d_w = make_w(NO);
        auto* d_y0 = dalloc<float>(std::size_t(8) * NO);
        auto* d_y1 = dalloc<float>(std::size_t(8) * NO);
        auto* d_y2 = dalloc<float>(std::size_t(8) * NO);
        const double mb = double(NO) * D * 2 / 1e6;
        for (int T = 1; T <= 8; ++T) {
            CK(hipMemsetAsync(d_y0, 0xff, std::size_t(8) * NO * 4, st));
            CK(hipMemsetAsync(d_y1, 0xff, std::size_t(8) * NO * 4, st));
            CK(hipMemsetAsync(d_y2, 0xff, std::size_t(8) * NO * 4, st));
            nf::k::gemv_bf16(d_w, d_x, d_y0, D, NO, T, 1.f, nf::k::Act::None, st);
            const int n_cand = fault ? NO - 1 : NO;
            const bool ok = nf::k::dense_gemv_bf16_2560(d_w, d_x, d_y1, n_cand, T, st);
            const bool ok_mc = nf::k::dense_gemv_bf16_2560_mc(d_w, d_x, d_y2, n_cand, T, st);
            CK(hipStreamSynchronize(st));
            std::vector<float> a0(std::size_t(T) * NO), a1(std::size_t(T) * NO), a2(std::size_t(T) * NO);
            CK(hipMemcpy(a0.data(), d_y0, a0.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(a1.data(), d_y1, a1.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(a2.data(), d_y2, a2.size() * 4, hipMemcpyDeviceToHost));
            std::size_t bad = 0, bad_mc = 0;
            for (std::size_t i = 0; i < a0.size(); ++i) {
                bad += std::memcmp(&a0[i], &a1[i], 4) != 0;
                bad_mc += std::memcmp(&a0[i], &a2[i], 4) != 0;
            }
            const double t_old = time_cold(st, reps, [&] { nf::k::gemv_bf16(d_w, d_x, d_y0, D, NO, T, 1.f, nf::k::Act::None, st); });
            const double t_new = time_cold(st, reps, [&] { nf::k::dense_gemv_bf16_2560(d_w, d_x, d_y1, NO, T, st); });
            const double t_mc = time_cold(st, reps, [&] { nf::k::dense_gemv_bf16_2560_mc(d_w, d_x, d_y2, NO, T, st); });
            std::printf("  T=%d launch %s/%s  bit-different y-grid %zu, multi-column %zu (of %zu) | donor %6.1f us -> y-grid %6.1f us (x%.2f) | multi-column %6.1f us (x%.2f)  [%.1f MB: %.0f -> %.0f GB/s]\n", T,
                        ok ? "ok" : "REFUSED", ok_mc ? "ok" : "REFUSED", bad, bad_mc, a0.size(), t_old, t_new, t_old / t_new, t_mc, t_old / t_mc, mb, mb * 1e6 / (t_old * 1e3), mb * 1e6 / (t_mc * 1e3));
            if (bad != 0 || bad_mc != 0 || !ok || !ok_mc) ++fails;
        }
        hipFree(d_w);
        hipFree(d_y0);
        hipFree(d_y1);
        hipFree(d_y2);
    }

    {
        const int NE = 512, NG = 1;
        std::printf("== gemv_bf16_x2 (router %d rows + shared gate %d row) vs two donor launches\n", NE, NG);
        auto* d_r = make_w(NE);
        auto* d_g = make_w(NG);
        auto* d_y0 = dalloc<float>(std::size_t(8) * NE);
        auto* d_y1 = dalloc<float>(std::size_t(8) * NE);
        auto* d_s0 = dalloc<float>(8);
        auto* d_s1 = dalloc<float>(8);
        for (int T = 1; T <= 8; ++T) {
            CK(hipMemsetAsync(d_y1, 0xff, std::size_t(8) * NE * 4, st));
            CK(hipMemsetAsync(d_s1, 0xff, 8 * 4, st));
            nf::k::gemv_bf16(d_r, d_x, d_y0, D, NE, T, 1.f, nf::k::Act::None, st);
            nf::k::gemv_bf16(d_g, d_x, d_s0, D, NG, T, 1.f, nf::k::Act::None, st);
            const bool ok = nf::k::dense_gemv_bf16_x2_2560(d_r, d_g, d_x, d_y1, d_s1, NE - (fault ? 1 : 0), NG, T, st);
            CK(hipStreamSynchronize(st));
            std::vector<float> a0(std::size_t(T) * NE), a1(a0.size()), g0(T), g1(T);
            CK(hipMemcpy(a0.data(), d_y0, a0.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(a1.data(), d_y1, a1.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(g0.data(), d_s0, g0.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(g1.data(), d_s1, g1.size() * 4, hipMemcpyDeviceToHost));
            std::size_t bad = 0;
            for (std::size_t i = 0; i < a0.size(); ++i) bad += std::memcmp(&a0[i], &a1[i], 4) != 0;
            for (std::size_t i = 0; i < g0.size(); ++i) bad += std::memcmp(&g0[i], &g1[i], 4) != 0;
            const double t_old = time_cold(st, reps, [&] {
                nf::k::gemv_bf16(d_r, d_x, d_y0, D, NE, T, 1.f, nf::k::Act::None, st);
                nf::k::gemv_bf16(d_g, d_x, d_s0, D, NG, T, 1.f, nf::k::Act::None, st);
            });
            const double t_new = time_cold(st, reps, [&] { nf::k::dense_gemv_bf16_x2_2560(d_r, d_g, d_x, d_y1, d_s1, NE, NG, T, st); });
            std::printf("  T=%d launch %s  bit-different %zu/%zu | two donor launches %6.1f us -> one hoisted x2 launch %6.1f us (x%.2f)\n", T, ok ? "ok" : "REFUSED", bad, a0.size() + g0.size(), t_old, t_new, t_old / t_new);
            if (bad != 0 || !ok) ++fails;
        }
        hipFree(d_r);
        hipFree(d_g);
        hipFree(d_y0);
        hipFree(d_y1);
        hipFree(d_s0);
        hipFree(d_s1);
    }

    std::printf("%s: %d failing cell%s%s\n", fails ? "FAIL" : "PASS", fails, fails == 1 ? "" : "s", fault ? " (--fault: FAIL is the expected answer, the RED capture)" : "");
    return fails ? 1 : 0;
}
