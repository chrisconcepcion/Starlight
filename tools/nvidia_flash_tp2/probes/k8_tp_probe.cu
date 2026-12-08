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

#include "slgguf/kernels/native_mmvq.hpp"
#include "k8_tp.h"

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));               \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

namespace k8 = starlight::flash_next::k8;

static float key2f(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k & 0x7fffffffu) : ~k;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int main(int argc, char** argv) {
    const int n_in = 2560;
    const int n_out = argc > 1 ? std::atoi(argv[1]) : 70656;
    const int dev = argc > 2 ? std::atoi(argv[2]) : 0;
    CK(cudaSetDevice(dev));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    if (!k8::supported(n_in, n_out)) {
        std::fprintf(stderr, "K8 does not support %d x %d\n", n_in, n_out);
        return 2;
    }
    const size_t nb = static_cast<size_t>(n_out) * (n_in / 256);
    std::vector<unsigned char> w(nb * 210);
    std::mt19937_64 rng(1234);
    for (auto& b : w) b = static_cast<unsigned char>(rng());
    for (size_t i = 0; i < nb; ++i) {
        unsigned char* blk = w.data() + i * 210;
        for (int j = 0; j < 16; ++j) blk[192 + j] = static_cast<unsigned char>(static_cast<signed char>(static_cast<int>(rng() % 41) - 20));
        const __half d = __float2half(0.002f + 0.018f * static_cast<float>(rng() % 1000) / 1000.f);
        std::memcpy(blk + 208, &d, 2);
    }
    std::vector<float> x(n_in);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& v : x) v = nd(rng);
    std::vector<unsigned char> valid(static_cast<size_t>(n_out), 1);
    for (int r = 0; r < n_out; r += 7) valid[r] = 0;
    k8::Excl excl;
    excl.n = 3;
    excl.id[0] = 5;
    excl.id[1] = 100;
    excl.id[2] = n_out - 3;

    void *dw, *dq, *dsh, *dflush;
    float *dx, *dy, *dk;
    unsigned long long* dg;
    unsigned char* dv;
    const size_t q8b = slgguf::kernels::native_q8_1_bytes(n_in, 1);
    CK(cudaMalloc(&dw, w.size()));
    CK(cudaMalloc(&dq, q8b));
    CK(cudaMalloc(&dsh, k8::shadow_bytes(n_in, n_out)));
    CK(cudaMalloc(&dx, n_in * sizeof(float)));
    CK(cudaMalloc(&dy, static_cast<size_t>(n_out) * sizeof(float)));
    CK(cudaMalloc(&dk, static_cast<size_t>(n_out) * sizeof(float)));
    CK(cudaMalloc(&dg, sizeof(unsigned long long)));
    CK(cudaMalloc(&dv, static_cast<size_t>(n_out)));
    const size_t flush_bytes = 256u << 20;
    CK(cudaMalloc(&dflush, flush_bytes));
    CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dx, x.data(), n_in * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, valid.data(), valid.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(dg, 0, sizeof(unsigned long long)));

    slgguf::kernels::native_quantize_q8_1(dx, dq, n_in, 1, s);
    slgguf::kernels::native_q6_k_mmvq(dw, dq, dy, n_in, n_out, 1, s);
    k8::build_shadow(dw, dsh, n_in, n_out, s);
    CK(cudaStreamSynchronize(s));
    CK(cudaGetLastError());
    std::vector<float> exact(n_out), got(n_out), scores(n_out);
    CK(cudaMemcpy(exact.data(), dy, exact.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int bad = 0;
    {
        k8::scan(dsh, dq, dk, dg, 1, n_in, n_out, nullptr, k8::Excl{}, s);
        k8::rescore(dw, dq, dk, dg, 1, INFINITY, n_in, n_out, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaGetLastError());
        CK(cudaMemcpy(got.data(), dk, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
        long diff = 0;
        for (int r = 0; r < n_out; ++r)
            if (std::memcmp(&got[r], &exact[r], 4) != 0) {
                if (diff < 5) std::printf("  row %d: K8 %.9g (0x%08x), donor %.9g (0x%08x)\n", r, got[r], *reinterpret_cast<uint32_t*>(&got[r]), exact[r], *reinterpret_cast<uint32_t*>(&exact[r]));
                ++diff;
            }
        std::printf("1. window +inf: %ld of %d rows differ from the donor's matvec (bitwise)  %s\n", diff, n_out, diff == 0 ? "OK" : "FAIL");
        bad += diff != 0;
    }
    {
        const unsigned epoch = 2;
        k8::scan(dsh, dq, dk, dg, epoch, n_in, n_out, dv, excl, s);
        CK(cudaStreamSynchronize(s));
        CK(cudaMemcpy(scores.data(), dk, scores.size() * sizeof(float), cudaMemcpyDeviceToHost));
        unsigned long long gw = 0;
        CK(cudaMemcpy(&gw, dg, sizeof(gw), cudaMemcpyDeviceToHost));
        float hmax = -INFINITY;
        int hbest = -1;
        for (int r = 0; r < n_out; ++r) {
            bool ok = valid[r] != 0;
            for (int e = 0; e < excl.n; ++e)
                if (excl.id[e] == r) ok = false;
            if (ok && scores[r] > hmax) { hmax = scores[r]; hbest = r; }
        }
        const float dmax = key2f(static_cast<uint32_t>(gw));
        const bool epoch_ok = static_cast<unsigned>(gw >> 32) == epoch;
        std::printf("2. maximum word: epoch %u (want %u), device max %.9g, host max %.9g at row %d  %s\n", static_cast<unsigned>(gw >> 32), epoch, dmax, hmax, hbest, (epoch_ok && dmax == hmax) ? "OK" : "FAIL");
        bad += !(epoch_ok && dmax == hmax);
        for (const float delta : {0.5f, 2.f, 6.f, 20.f}) {
            CK(cudaMemcpy(dk, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice));
            k8::rescore(dw, dq, dk, dg, epoch, delta, n_in, n_out, s);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(got.data(), dk, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            long inside = 0, wrong = 0, leaked = 0;
            for (int r = 0; r < n_out; ++r) {
                const bool want_in = scores[r] >= hmax - delta;
                if (want_in) {
                    ++inside;
                    if (std::memcmp(&got[r], &exact[r], 4) != 0) ++wrong;
                } else if (!(std::isinf(got[r]) && got[r] < 0)) {
                    ++leaked;
                }
            }
            std::printf("   window %5.1f: %ld rows rescored, %ld differ from the donor, %ld rows outside the window are not -inf  %s\n", static_cast<double>(delta), inside, wrong, leaked, (wrong == 0 && leaked == 0) ? "OK" : "FAIL");
            bad += !(wrong == 0 && leaked == 0);
        }
    }
    {
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0));
        CK(cudaEventCreate(&e1));
        const int reps = 300;
        float t_donor = 0.f, t_k8 = 0.f, t_scan = 0.f;
        unsigned epoch = 10;
        for (int pass = 0; pass < 3; ++pass) {
            float tot = 0.f;
            for (int i = 0; i < reps; ++i) {
                CK(cudaMemsetAsync(dflush, i & 0xff, flush_bytes, s));
                CK(cudaEventRecord(e0, s));
                if (pass == 0) {
                    slgguf::kernels::native_q6_k_mmvq(dw, dq, dy, n_in, n_out, 1, s);
                } else {
                    ++epoch;
                    k8::scan(dsh, dq, dk, dg, epoch, n_in, n_out, dv, excl, s);
                    if (pass == 1) k8::rescore(dw, dq, dk, dg, epoch, 8.f, n_in, n_out, s);
                }
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                tot += ms;
            }
            (pass == 0 ? t_donor : pass == 1 ? t_k8 : t_scan) = tot / reps * 1000.f;
        }
        std::printf("3. cold-L2 time per call: donor matvec %.1f us, K8 scan + rescore (window 8) %.1f us (scan alone %.1f us)  -> %.1f us saved per draft step on this half\n", static_cast<double>(t_donor), static_cast<double>(t_k8),
                    static_cast<double>(t_scan), static_cast<double>(t_donor - t_k8));
        for (int pass = 0; pass < 2; ++pass) {
            float tot = 0.f;
            for (int i = 0; i < reps; ++i) {
                CK(cudaEventRecord(e0, s));
                if (pass == 0) {
                    slgguf::kernels::native_q6_k_mmvq(dw, dq, dy, n_in, n_out, 1, s);
                } else {
                    ++epoch;
                    k8::scan(dsh, dq, dk, dg, epoch, n_in, n_out, dv, excl, s);
                    k8::rescore(dw, dq, dk, dg, epoch, 8.f, n_in, n_out, s);
                }
                CK(cudaEventRecord(e1, s));
                CK(cudaEventSynchronize(e1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                tot += ms;
            }
            std::printf("   warm-L2 (back to back): %s %.1f us\n", pass == 0 ? "donor matvec" : "K8 scan + rescore", static_cast<double>(tot / reps * 1000.f));
        }
    }
    std::printf("%s\n", bad == 0 ? "K8 PROBE OK" : "K8 PROBE FAILED");
    return bad == 0 ? 0 : 1;
}
