#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "bench_flush.h"
#include "dense_decode.h"
#include "kernels.h"

namespace nf = starlight::flash_next;
namespace starlight::flash_next {
bool router_topk_exact(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, void* stream, std::int32_t* ids_host, std::int32_t ids_tag, int fence);
}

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

template <class F> static double time_cold(hipStream_t st, int reps, F&& fn) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::vector<double> v;
    for (int i = 0; i < reps + 2; ++i) {
        bench_flush(st);
        CK(hipEventRecord(e0, st));
        fn();
        CK(hipEventRecord(e1, st));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        if (i >= 2) v.push_back(double(ms) * 1000.0);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <class P, class F> static double time_cold2(hipStream_t st, int reps, P&& prep, F&& fn) {
    hipEvent_t e0, e1;
    CK(hipEventCreate(&e0));
    CK(hipEventCreate(&e1));
    std::vector<double> v;
    for (int i = 0; i < reps + 2; ++i) {
        bench_flush(st);
        prep();
        CK(hipEventRecord(e0, st));
        fn();
        CK(hipEventRecord(e1, st));
        CK(hipEventSynchronize(e1));
        float ms = 0;
        CK(hipEventElapsedTime(&ms, e0, e1));
        if (i >= 2) v.push_back(double(ms) * 1000.0);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char** argv) {
    int reps = 20;
    bool fault = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--fault")) fault = true;
    }
    hipStream_t st;
    CK(hipStreamCreate(&st));
    bench_flush_init();
    const int NE = 512, K = 10;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 1.f);
    int cells = 0, bad_cells = 0;
    long long bad_ids = 0, bad_w = 0;
    for (int T : {1, 7, 8, 9, 100, 1024, 4099}) {
        for (int shape = 0; shape < 6; ++shape) {
            std::vector<float> lg(std::size_t(T) * NE);
            for (int t = 0; t < T; ++t) {
                float* r = &lg[std::size_t(t) * NE];
                for (int e = 0; e < NE; ++e) {
                    float v = nd(rng);
                    switch (shape) {
                        case 0: v *= 0.5f; break;
                        case 1: v *= 2.f; break;
                        case 2: v *= 4.f; break;
                        case 3: v = std::round(v * 4.f) * 0.25f; break;
                        case 4: v = (e % 97 == 5) ? 12.f + 0.001f * (e % 5) : v; break;
                        default: v = 0.125f; break;
                    }
                    r[e] = v;
                }
            }
            auto* d_l = dalloc<float>(lg.size());
            CK(hipMemcpy(d_l, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
            auto *d_i0 = dalloc<std::int32_t>(std::size_t(T) * K), *d_i1 = dalloc<std::int32_t>(std::size_t(T) * K);
            auto *d_w0 = dalloc<float>(std::size_t(T) * K), *d_w1 = dalloc<float>(std::size_t(T) * K);
            auto *d_h0 = dalloc<std::int32_t>(std::size_t(T) * K), *d_h1 = dalloc<std::int32_t>(std::size_t(T) * K);
            CK(hipMemset(d_h0, 0, std::size_t(T) * K * 4));
            CK(hipMemset(d_h1, 0, std::size_t(T) * K * 4));
            const std::int32_t tag = 0x5A5A5 << 12;
            nf::k::router_topk(d_l, d_i0, d_w0, T, NE, K, st, d_h0, tag);
            bool ran = true;
            if (fault) nf::k::router_topk_wave(d_l, d_i1, d_w1, T, NE, K, st, d_h1, tag);
            else ran = nf::router_topk_exact(d_l, d_i1, d_w1, T, NE, K, st, d_h1, tag, 1);
            CK(hipStreamSynchronize(st));
            std::vector<std::int32_t> i0(std::size_t(T) * K), i1(i0.size()), h0(i0.size()), h1(i0.size());
            std::vector<float> w0(i0.size()), w1(i0.size());
            CK(hipMemcpy(i0.data(), d_i0, i0.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(i1.data(), d_i1, i0.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(w0.data(), d_w0, i0.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(w1.data(), d_w1, i0.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(h0.data(), d_h0, i0.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(h1.data(), d_h1, i0.size() * 4, hipMemcpyDeviceToHost));
            long long ci = 0, cw = 0, ch = 0;
            for (std::size_t i = 0; i < i0.size(); ++i) {
                ci += i0[i] != i1[i];
                cw += std::memcmp(&w0[i], &w1[i], 4) != 0;
                ch += h0[i] != h1[i];
            }
            ++cells;
            if (!ran || ci || cw || ch) ++bad_cells;
            bad_ids += ci;
            bad_w += cw;
            std::printf("  T=%-5d shape %d: ids differ %lld, weight bits differ %lld, host-mirror words differ %lld%s\n", T, shape, ci, cw, ch, ran ? "" : "  (kernel refused)");
            hipFree(d_l); hipFree(d_i0); hipFree(d_i1); hipFree(d_w0); hipFree(d_w1); hipFree(d_h0); hipFree(d_h1);
        }
    }
    {
        const int T = 1024;
        std::vector<float> lg(std::size_t(T) * NE);
        for (auto& v : lg) v = nd(rng) * 2.f;
        auto* d_l = dalloc<float>(lg.size());
        CK(hipMemcpy(d_l, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
        auto *d_i = dalloc<std::int32_t>(std::size_t(T) * K), *d_i0 = dalloc<std::int32_t>(std::size_t(T) * K);
        auto *d_w = dalloc<float>(std::size_t(T) * K), *d_w0 = dalloc<float>(std::size_t(T) * K);
        void* dirty = nullptr;
        CK(hipMalloc(&dirty, std::size_t(8) << 20));
        std::int32_t* hp = nullptr;
        std::int32_t* hd = nullptr;
        CK(hipHostMalloc(reinterpret_cast<void**>(&hp), std::size_t(T) * K * 4, hipHostMallocMapped));
        CK(hipHostGetDevicePointer(reinterpret_cast<void**>(&hd), hp, 0));
        auto prep = [&] { CK(hipMemsetAsync(dirty, 0x11, std::size_t(4) << 20, st)); };
        const std::int32_t tag = 0x7B000;
        const double t_nomirror = time_cold2(st, reps, prep, [&] { nf::k::router_topk(d_l, d_i0, d_w0, T, NE, K, st); });
        const double t_blk = time_cold2(st, reps, prep, [&] { nf::k::router_topk(d_l, d_i0, d_w0, T, NE, K, st, hd, tag); });
        nf::k::router_topk(d_l, d_i0, d_w0, T, NE, K, st);
        CK(hipStreamSynchronize(st));
        std::vector<std::int32_t> ref(std::size_t(T) * K);
        CK(hipMemcpy(ref.data(), d_i0, ref.size() * 4, hipMemcpyDeviceToHost));
        std::printf("  timing, 1,024 rows, cold caches, 4 MB of dirty L2 in front (pinned host mirror unless noted):\n    block kernel, no mirror %.1f us;  block kernel + mirror %.1f us\n", t_nomirror, t_blk);
        for (int fm : {1, 2, 0}) {
            std::memset(hp, 0, std::size_t(T) * K * 4);
            const double t_new = time_cold2(st, reps, prep, [&] { nf::router_topk_exact(d_l, d_i, d_w, T, NE, K, st, hd, tag, fm); });
            CK(hipStreamSynchronize(st));
            long long bad = 0;
            for (std::size_t i = 0; i < ref.size(); ++i) bad += hp[i] != (ref[i] | tag);
            std::printf("    wave kernel + mirror, fence mode %d (%s): %.1f us  (%.1fx vs block + mirror), mirror words wrong %lld\n", fm, fm == 1 ? "per row" : fm == 2 ? "per block" : "none", t_new, t_blk / t_new, bad);
            if (bad) ++bad_cells;
        }
        const double t_nm = time_cold2(st, reps, prep, [&] { nf::router_topk_exact(d_l, d_i, d_w, T, NE, K, st, nullptr, 0, 1); });
        std::printf("    wave kernel, no mirror: %.1f us\n", t_nm);
        hipFree(d_l); hipFree(d_i); hipFree(d_w); hipFree(d_i0); hipFree(d_w0); hipFree(dirty); hipHostFree(hp);
    }
    const bool ok = bad_cells == 0;
    std::printf("%s: %d / %d cells bit-identical (ids differ %lld, weight bits differ %lld)%s\n", ok ? "GREEN" : "RED", cells - bad_cells, cells, bad_ids, bad_w,
                fault ? "   [--fault: the decode wave kernel is expected to be RED here]" : "");
    return ok ? 0 : 1;
}
