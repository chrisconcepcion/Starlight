#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "hc_fp8.h"
#include "host_dequant.h"
#include "kernels.h"

namespace k = starlight::flash_next::k;
namespace hq = starlight::flash_next::hostq;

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
template <class T> static std::vector<T> download(const T* d, std::size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

static void* g_flush = nullptr;
static const std::size_t kFlushBytes = std::size_t(160) << 20;
template <class F> static double time_cold(cudaStream_t st, int reps, F&& fn) {
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<double> v;
    for (int i = 0; i < reps + 2; ++i) {
        CK(cudaMemsetAsync(g_flush, i & 0xff, kFlushBytes, st));
        CK(cudaEventRecord(e0, st));
        fn();
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        if (i >= 2) v.push_back(double(ms) * 1000.0);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <class T> static std::size_t count_ne(const std::vector<T>& a, const std::vector<T>& b, std::size_t off = 0, std::size_t n = 0) {
    if (n == 0) n = a.size() - off;
    std::size_t bad = 0;
    for (std::size_t i = off; i < off + n; ++i) bad += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
    return bad;
}
static double rel_l2(const std::vector<float>& a, const std::vector<float>& ref) {
    double num = 0, den = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d = double(a[i]) - double(ref[i]);
        num += d * d;
        den += double(ref[i]) * double(ref[i]);
    }
    return den > 0 ? std::sqrt(num / den) : std::sqrt(num);
}

__global__ void pdl_producer_k(float* __restrict__ dst, const float* __restrict__ src, std::size_t n, long long spin) {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    const long long t0 = clock64();
    while (clock64() - t0 < spin) {}
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += std::size_t(gridDim.x) * blockDim.x) dst[i] = src[i];
}

int main(int argc, char** argv) {
    int reps = 40;
    unsigned seed = 11;
    bool falsify = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--reps" && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<unsigned>(std::atoi(argv[++i]));
        else if (a == "--falsify") falsify = true;
        else {
            std::fprintf(stderr, "usage: hc_fp8_test [--reps N] [--seed S] [--falsify]\n");
            return 2;
        }
    }
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    CK(cudaMalloc(&g_flush, kFlushBytes));
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto codes = [&](std::size_t n) {
        std::vector<std::uint8_t> v(n);
        for (auto& c : v) {
            c = std::uint8_t(rng() & 0xff);
            if ((c & 0x7f) == 0x7f) c &= 0xbf;
        }
        return v;
    };
    auto scales = [&](std::size_t n) {
        std::vector<std::uint8_t> v(n);
        for (auto& c : v) c = std::uint8_t(111 + rng() % 4);
        return v;
    };
    const auto qd = codes(std::size_t(R) * S), sd = scales(std::size_t(R) * S / 32);
    const auto qu = codes(std::size_t(S) * R), su = scales(std::size_t(S) * R / 32);
    std::vector<std::uint16_t> wd(std::size_t(R) * S), wu(std::size_t(S) * R);
    hq::mxfp8_to_bf16(qd.data(), sd.data(), S, R, wd.data());
    hq::mxfp8_to_bf16(qu.data(), su.data(), R, S, wu.data());
    std::vector<std::uint16_t> wi(std::size_t(4) * S);
    for (auto& w : wi) w = std::uint16_t((std::uint32_t(0x3c00 + (rng() % 0x300)) | ((rng() & 1) << 15)));
    std::vector<float> nm(S);
    for (auto& v : nm) v = 0.5f + std::fabs(nd(rng));
    std::vector<float> x(std::size_t(kT) * S);
    for (auto& v : x) v = nd(rng);

    auto sd_f = sd;
    if (falsify) sd_f[std::size_t(7) * (S / 32) + 13] += 1;
    std::uint8_t *dqd = upload(qd), *dsd = upload(sd_f), *dqu = upload(qu), *dsu = upload(su);
    std::uint16_t *dwd = upload(wd), *dwu = upload(wu), *dwi = upload(wi);
    float *dnm = upload(nm), *dx = upload(x);
    float *m8 = dalloc<float>(std::size_t(kT) * D), *i8 = dalloc<float>(std::size_t(kT) * 4), *a8 = dalloc<float>(std::size_t(kT) * R), *v8 = dalloc<float>(std::size_t(kT) * 4);
    float *mb = dalloc<float>(std::size_t(kT) * D), *ib = dalloc<float>(std::size_t(kT) * 4), *ab = dalloc<float>(std::size_t(kT) * R), *vb = dalloc<float>(std::size_t(kT) * 4);
    float *m1 = dalloc<float>(std::size_t(D)), *i1 = dalloc<float>(4), *a1 = dalloc<float>(R), *v1 = dalloc<float>(4);
    const std::size_t q8_bytes = std::size_t(kT) * (D / 32) * 36, q8_row = std::size_t(D / 32) * 36;
    void* q88 = dalloc<std::uint8_t>(q8_bytes);
    void* q8s = dalloc<std::uint8_t>(q8_bytes);
    void* q81 = dalloc<std::uint8_t>(q8_row);
    const float alpha_d = 0.25f, alpha_i = 0.25f;

    bool ok = true;
    auto fail = [&](const char* what) { ok = false; std::printf("  ** %s\n", what); };
    std::printf("hc_fp8_test: D=%d R=%d (synthetic MXFP8 weights, seed %u%s)\n", D, R, seed, falsify ? ", FALSIFIER: one block scale of the fp8 down matrix is off by one octave" : "");
    std::printf("  T   a vs fp64 (max err / max|a|)   fp8        bf16 fused   mixed rel-L2 fp8 vs bf16   rows==T=1   q8==quantize   part1+2==3   down2==down1   pdl race   uptm==tm8\n");
    for (int T = 1; T <= kT; ++T) {
        CK(cudaMemset(m8, 0xff, std::size_t(T) * D * 4));
        CK(cudaMemset(q88, 0, q8_bytes));
        const bool r8 = k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, dx, m8, i8, a8, v8, T, D, R, kEps, alpha_d, alpha_i, st, q88, 3);
        const bool rb = k::hc_pre_fused(dwd, dwu, dwi, dnm, dx, mb, ib, ab, vb, T, D, R, kEps, alpha_d, alpha_i, st);
        if (!r8 || !rb) {
            std::printf("  %d   a launch refused the shape (fp8 %d, bf16 %d)\n", T, int(r8), int(rb));
            ok = false;
            continue;
        }
        k::quantize_q8_1(m8, q8s, T * D, st);
        CK(cudaStreamSynchronize(st));
        const auto h_m8 = download(m8, std::size_t(T) * D), h_mb = download(mb, std::size_t(T) * D);
        const auto h_a8 = download(a8, std::size_t(T) * R), h_ab = download(ab, std::size_t(T) * R);
        const auto h_i8 = download(i8, std::size_t(T) * 4), h_v8 = download(v8, std::size_t(T) * 4);
        const std::size_t qbytes = std::size_t(T) * q8_row;
        const auto h_q88 = download(static_cast<const std::uint8_t*>(q88), qbytes), h_q8s = download(static_cast<const std::uint8_t*>(q8s), qbytes);

        {
            std::uint64_t gh = 1469598103934665603ull;
            auto fold = [&gh](const void* p, std::size_t n) { for (std::size_t i = 0; i < n; ++i) { gh ^= static_cast<const unsigned char*>(p)[i]; gh *= 1099511628211ull; } };
            fold(h_m8.data(), h_m8.size() * 4); fold(h_a8.data(), h_a8.size() * 4); fold(h_i8.data(), h_i8.size() * 4); fold(h_v8.data(), h_v8.size() * 4); fold(h_q88.data(), h_q88.size());
            std::printf("  digest T=%d %016llx\n", T, static_cast<unsigned long long>(gh));
        }
        double e8 = 0, eb = 0, amax = 0, inv_err = 0;
        for (int t = 0; t < T; ++t) {
            double ss[4] = {0, 0, 0, 0};
            for (int s = 0; s < S; ++s) ss[s / D] += double(x[std::size_t(t) * S + s]) * double(x[std::size_t(t) * S + s]);
            double inv[4];
            for (int g = 0; g < 4; ++g) {
                inv[g] = 1.0 / std::sqrt(ss[g] / D + double(kEps));
                inv_err = std::max(inv_err, std::fabs(inv[g] - double(h_v8[std::size_t(t) * 4 + g])) / inv[g]);
            }
            std::vector<double> n(S);
            for (int s = 0; s < S; ++s) n[s] = double(x[std::size_t(t) * S + s]) * inv[s / D] * double(nm[s]);
            for (int r = 0; r < R; ++r) {
                double acc = 0;
                for (int s = 0; s < S; ++s) {
                    std::uint32_t u = std::uint32_t(wd[std::size_t(r) * S + s]) << 16;
                    float w;
                    std::memcpy(&w, &u, 4);
                    acc += double(w) * n[s];
                }
                const double v = double(alpha_d) * acc;
                const double ref = v / (1.0 + std::exp(-v));
                amax = std::max(amax, std::fabs(ref));
                e8 = std::max(e8, std::fabs(double(h_a8[std::size_t(t) * R + r]) - ref));
                eb = std::max(eb, std::fabs(double(h_ab[std::size_t(t) * R + r]) - ref));
            }
        }
        e8 /= amax;
        eb /= amax;
        const double l2 = rel_l2(h_m8, h_mb);
        std::size_t row_bad = 0;
        for (int t = 0; t < T; ++t) {
            k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, dx + std::size_t(t) * S, m1, i1, a1, v1, 1, D, R, kEps, alpha_d, alpha_i, st, q81, 3);
            CK(cudaStreamSynchronize(st));
            const auto g_m = download(m1, D), g_a = download(a1, R), g_i = download(i1, 4);
            const auto g_q = download(static_cast<const std::uint8_t*>(q81), q8_row);
            row_bad += std::memcmp(&h_m8[std::size_t(t) * D], g_m.data(), std::size_t(D) * 4) != 0;
            row_bad += std::memcmp(&h_a8[std::size_t(t) * R], g_a.data(), std::size_t(R) * 4) != 0;
            row_bad += std::memcmp(&h_i8[std::size_t(t) * 4], g_i.data(), 16) != 0;
            row_bad += std::memcmp(&h_q88[std::size_t(t) * q8_row], g_q.data(), q8_row) != 0;
        }
        std::size_t d2_bad = 0;
        {
            float *m_r = dalloc<float>(std::size_t(T) * D), *i_r = dalloc<float>(std::size_t(T) * 4), *a_r = dalloc<float>(std::size_t(T) * R), *v_r = dalloc<float>(std::size_t(T) * 4);
            void* q_r = dalloc<std::uint8_t>(qbytes);
            CK(cudaMemset(m_r, 0xff, std::size_t(T) * D * 4));
            k::hc_fp8_set_down2(0);
            k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, dx, m_r, i_r, a_r, v_r, T, D, R, kEps, alpha_d, alpha_i, st, q_r, 3);
            k::hc_fp8_set_down2(-1);
            CK(cudaStreamSynchronize(st));
            d2_bad += count_ne(download(m_r, std::size_t(T) * D), h_m8) + count_ne(download(a_r, std::size_t(T) * R), h_a8) + count_ne(download(i_r, std::size_t(T) * 4), h_i8) +
                      count_ne(download(v_r, std::size_t(T) * 4), h_v8) + count_ne(download(static_cast<const std::uint8_t*>(q_r), qbytes), h_q88);
            cudaFree(m_r); cudaFree(i_r); cudaFree(a_r); cudaFree(v_r); cudaFree(q_r);
        }
        if (d2_bad) fail("the register-lean down kernel is not bit-identical to the AMD kernel");
        std::size_t pdl_bad = 0;
        {
            float *x_p = dalloc<float>(std::size_t(T) * S), *m_p = dalloc<float>(std::size_t(T) * D), *i_p = dalloc<float>(std::size_t(T) * 4), *a_p = dalloc<float>(std::size_t(T) * R),
                  *v_p = dalloc<float>(std::size_t(T) * 4);
            void* q_p = dalloc<std::uint8_t>(qbytes);
            CK(cudaMemset(x_p, 0x7f, std::size_t(T) * S * 4));
            CK(cudaMemset(m_p, 0x7f, std::size_t(T) * D * 4));
            CK(cudaMemset(i_p, 0x7f, std::size_t(T) * 4 * 4));
            CK(cudaMemset(a_p, 0x7f, std::size_t(T) * R * 4));
            CK(cudaMemset(v_p, 0x7f, std::size_t(T) * 4 * 4));
            CK(cudaMemset(q_p, 0x7f, qbytes));
            CK(cudaDeviceSynchronize());
            pdl_producer_k<<<64, 256, 0, st>>>(x_p, dx, std::size_t(T) * S, 500000ll);
            CK(cudaGetLastError());
            k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, x_p, m_p, i_p, a_p, v_p, T, D, R, kEps, alpha_d, alpha_i, st, q_p, 3);
            CK(cudaStreamSynchronize(st));
            pdl_bad += count_ne(download(m_p, std::size_t(T) * D), h_m8) + count_ne(download(a_p, std::size_t(T) * R), h_a8) + count_ne(download(i_p, std::size_t(T) * 4), h_i8) +
                       count_ne(download(v_p, std::size_t(T) * 4), h_v8) + count_ne(download(static_cast<const std::uint8_t*>(q_p), qbytes), h_q88);
            cudaFree(x_p); cudaFree(m_p); cudaFree(i_p); cudaFree(a_p); cudaFree(v_p); cudaFree(q_p);
        }
        if (pdl_bad) fail("a pre-mix kernel launched behind a still-running producer did not wait for it (programmatic dependent launch race)");
        std::size_t tm_bad = 0;
        {
            float *m_t = dalloc<float>(std::size_t(T) * D), *i_t = dalloc<float>(std::size_t(T) * 4), *a_t = dalloc<float>(std::size_t(T) * R), *v_t = dalloc<float>(std::size_t(T) * 4);
            void* q_t = dalloc<std::uint8_t>(qbytes);
            CK(cudaMemset(m_t, 0xff, std::size_t(T) * D * 4));
            CK(cudaMemset(q_t, 0xff, qbytes));
            k::hc_fp8_set_uptm(0);
            k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, dx, m_t, i_t, a_t, v_t, T, D, R, kEps, alpha_d, alpha_i, st, q_t, 3);
            k::hc_fp8_set_uptm(-1);
            CK(cudaStreamSynchronize(st));
            tm_bad += count_ne(download(m_t, std::size_t(T) * D), h_m8) + count_ne(download(static_cast<const std::uint8_t*>(q_t), qbytes), h_q88);
            cudaFree(m_t); cudaFree(i_t); cudaFree(a_t); cudaFree(v_t); cudaFree(q_t);
        }
        if (tm_bad) fail("the up kernel instantiated for the window's width is not bit-identical to the 8-token instantiation");
        const std::size_t q_bad = count_ne(h_q88, h_q8s);
        CK(cudaMemset(m8, 0xff, std::size_t(T) * D * 4));
        k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, dx, m8, i8, a8, v8, T, D, R, kEps, alpha_d, alpha_i, st, nullptr, 1);
        k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, dx, m8, i8, a8, v8, T, D, R, kEps, alpha_d, alpha_i, st, nullptr, 2);
        CK(cudaStreamSynchronize(st));
        const std::size_t p_bad = count_ne(download(m8, std::size_t(T) * D), h_m8);
        std::printf("  %d   %.2e                          %.2e   %.2e     %.2e                  %-10s  %-12s  %-10s  %-12s  %-8s  %s   (inv err %.1e)\n", T, e8, e8, eb, l2, row_bad ? "NO" : "yes", q_bad ? "NO" : "yes",
                    p_bad ? "NO" : "yes", d2_bad ? "NO" : "yes", pdl_bad ? "NO" : "ok", tm_bad ? "NO" : "ok", inv_err);
        if (e8 > 4e-6 + 2.0 * eb) fail("the fp8 down projection is further from fp64 than the BF16 kernel");
        if (l2 > 2e-5) fail("mixed differs from the BF16 kernel by more than the reordering noise");
        if (row_bad) fail("a window row differs from the one-row call");
        if (q_bad) fail("the fused Q8_1 blocks differ from quantize_q8_1(mixed)");
        if (p_bad) fail("the two launch halves differ from the whole");
        if (inv_err > 1e-6) fail("the rms inverse is off");
    }
    {
        std::uint16_t* out = dalloc<std::uint16_t>(std::size_t(R) * S);
        k::dequant_fp8blk_to_bf16(dqu, dsu, out, S, R, st);
        CK(cudaStreamSynchronize(st));
        const auto got = download(out, std::size_t(S) * R);
        std::size_t bad = 0;
        for (std::size_t i = 0; i < got.size(); ++i) bad += got[i] != wu[i];
        std::printf("  dequant_fp8blk_to_bf16 (up %dx%d) vs host expansion: %zu / %zu words differ\n", S, R, bad, got.size());
        if (bad) fail("the prefill dequantiser (up) differs from the host expansion");
        k::dequant_fp8blk_to_bf16(dqd, dsd, out, R, S, st);
        CK(cudaStreamSynchronize(st));
        const auto got2 = download(out, std::size_t(R) * S);
        std::size_t bad2 = 0;
        for (std::size_t i = 0; i < got2.size(); ++i) bad2 += got2[i] != wd[i];
        std::printf("  dequant_fp8blk_to_bf16 (down %dx%d) vs host expansion: %zu / %zu words differ\n", R, S, bad2, got2.size());
        if (bad2) fail("the prefill dequantiser (down) differs from the host expansion");
    }
    if (reps > 0 && !falsify) {
        std::printf("  L2-cold median of %d calls (us), the engine's call (inj + Q8_1 for fp8):\n  T    bf16 fused (down+up)   fp8 fused (down+up)\n", reps);
        for (int T : {1, 2, 4, 8}) {
            const double tb = time_cold(st, reps, [&] { k::hc_pre_fused(dwd, dwu, dwi, dnm, dx, mb, ib, ab, vb, T, D, R, kEps, alpha_d, alpha_i, st); });
            const double t8 = time_cold(st, reps, [&] { k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, dx, m8, i8, a8, v8, T, D, R, kEps, alpha_d, alpha_i, st, q88, 3); });
            std::printf("  %d    %8.1f               %8.1f\n", T, tb, t8);
        }
        std::printf("  the fp8 halves apart (L2-cold median, us)\n  T    down (+inj)   up (+mix +Q8_1)\n");
        for (int T : {1, 2, 3, 4, 8}) {
            const double td = time_cold(st, reps, [&] { k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, dx, m8, i8, a8, v8, T, D, R, kEps, alpha_d, alpha_i, st, q88, 1); });
            const double tu = time_cold(st, reps, [&] { k::hc_pre_fused_fp8(dqd, dsd, dqu, dsu, dwi, dnm, dx, m8, i8, a8, v8, T, D, R, kEps, alpha_d, alpha_i, st, q88, 2); });
            std::printf("  %d    %8.1f      %8.1f\n", T, td, tu);
        }
    }
    std::printf("hc_fp8_test: %s\n", ok ? "GREEN" : (falsify ? "RED (the falsifier was seen)" : "RED"));
    return ok ? 0 : 1;
}
