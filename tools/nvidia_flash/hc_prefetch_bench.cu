#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "hc_fp8.h"
#include "kernels.h"

namespace k = starlight::flash_next::k;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);  \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

static const int D = 2560, S = 4 * D, R = 320, kT = 8;
static const float kEps = 1e-6f;

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    CK(cudaMemset(p, 0, n * sizeof(T)));
    return static_cast<T*>(p);
}
template <class T> static T* upload(const std::vector<T>& h) {
    T* d = dalloc<T>(h.size());
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

__global__ void stamp_k(unsigned long long* p, int i) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    p[i] = t;
}

struct Ranges {
    const void* p[8];
    unsigned long long n[8];
    int count;
};
template <bool kEvictLast>
__global__ void l2_prefetch_k(Ranges r) {
    if (threadIdx.x != 0 || int(blockIdx.x) >= r.count) return;
    const unsigned char* base = static_cast<const unsigned char*>(r.p[blockIdx.x]);
    unsigned long long left = r.n[blockIdx.x];
    for (unsigned long long off = 0; off < left; off += (256u << 10)) {
        const unsigned bytes = static_cast<unsigned>(min(left - off, (unsigned long long)(256u << 10))) & ~15u;
        if (!bytes) break;
        const void* a = base + off;
        if constexpr (kEvictLast) {
            unsigned long long pol;
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
            asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(a), "r"(bytes), "l"(pol) : "memory");
        } else {
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"(bytes) : "memory");
        }
    }
}

int main(int argc, char** argv) {
    int reps = 60, lead_us = 40, only_t = 0;
    bool evict_last = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--lead-us" && i + 1 < argc) lead_us = std::atoi(argv[++i]);
        else if (a == "--evict-last") evict_last = true;
        else if (a == "--only-t" && i + 1 < argc) only_t = std::atoi(argv[++i]);
        else { std::fprintf(stderr, "usage: hc_prefetch_bench [--reps N] [--lead-us U] [--evict-last]\n"); return 2; }
    }
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    const std::size_t flush_bytes = std::size_t(160) << 20;
    void* flush = nullptr;
    CK(cudaMalloc(&flush, flush_bytes));
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto codes = [&](std::size_t n) {
        std::vector<std::uint8_t> v(n);
        for (auto& c : v) { c = std::uint8_t(rng() & 0xff); if ((c & 0x7f) == 0x7f) c &= 0xbf; }
        return v;
    };
    auto scales = [&](std::size_t n) { std::vector<std::uint8_t> v(n); for (auto& c : v) c = std::uint8_t(111 + rng() % 4); return v; };
    const auto qd = codes(std::size_t(R) * S), sd = scales(std::size_t(R) * S / 32), qu = codes(std::size_t(S) * R), su = scales(std::size_t(S) * R / 32);
    std::vector<std::uint16_t> wi(std::size_t(4) * S);
    for (auto& w : wi) w = std::uint16_t(0x3c00 + (rng() % 0x300));
    std::vector<float> nm(S), x(std::size_t(kT) * S);
    for (auto& v : nm) v = 0.5f + std::fabs(nd(rng));
    for (auto& v : x) v = nd(rng);
    std::uint8_t *dqd = upload(qd), *dsd = upload(sd), *dqu = upload(qu), *dsu = upload(su);
    std::uint16_t* dwi = upload(wi);
    float *dnm = upload(nm), *dx = upload(x);
    float *m8 = dalloc<float>(std::size_t(kT) * D), *i8 = dalloc<float>(std::size_t(kT) * 4), *a8 = dalloc<float>(std::size_t(kT) * R), *v8 = dalloc<float>(std::size_t(kT) * 4);
    void* q88 = dalloc<std::uint8_t>(std::size_t(kT) * (D / 32) * 36);
    unsigned long long* stamps = dalloc<unsigned long long>(4);

    Ranges rg{};
    rg.p[0] = dqd; rg.n[0] = qd.size();
    rg.p[1] = dsd; rg.n[1] = sd.size();
    rg.p[2] = dqu; rg.n[2] = qu.size();
    rg.p[3] = dsu; rg.n[3] = su.size();
    rg.p[4] = dwi; rg.n[4] = wi.size() * 2;
    rg.count = 5;
    std::size_t total = 0;
    for (int i = 0; i < rg.count; ++i) total += rg.n[i];
    std::printf("hc_prefetch_bench: one pre-mix pair = %.2f MB of weights; lead %d us; prefetch%s\n", total / 1e6, lead_us, evict_last ? " (evict_last)" : "");

    auto pair = [&](int T) { k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, dx, m8, i8, a8, v8, T, D, R, kEps, 0.25f, 0.25f, st, q88, 3); };
    auto launch_pf = [&] { if (evict_last) l2_prefetch_k<true><<<rg.count, 32, 0, st>>>(rg); else l2_prefetch_k<false><<<rg.count, 32, 0, st>>>(rg); };
    auto run = [&](int mode, int T) {
        std::vector<double> v;
        for (int i = 0; i < reps + 2; ++i) {
            CK(cudaMemsetAsync(flush, i & 0xff, flush_bytes, st));
            if (mode == 1) launch_pf();
            if (mode == 2) pair(T);
            if (mode != 0) k::spin_ns(static_cast<unsigned long long>(lead_us) * 1000ull, st);
            stamp_k<<<1, 1, 0, st>>>(stamps, 0);
            pair(T);
            stamp_k<<<1, 1, 0, st>>>(stamps, 1);
            CK(cudaStreamSynchronize(st));
            unsigned long long h[2];
            CK(cudaMemcpy(h, stamps, sizeof(h), cudaMemcpyDeviceToHost));
            if (i >= 2) v.push_back(double(h[1] - h[0]) / 1000.0);
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    if (only_t > 0) { run(2, only_t); return 0; }
    std::printf("  median of %d calls, us (globaltimer stamps around the down+up pair, the engine's call with inj + Q8_1)\n  T    cold   prefetched   warm\n", reps);
    for (int T : {1, 2, 3, 4, 8}) {
        const double c = run(0, T), p = run(1, T), w = run(2, T);
        std::printf("  %d   %5.1f   %8.1f   %6.1f\n", T, c, p, w);
    }
    return 0;
}
