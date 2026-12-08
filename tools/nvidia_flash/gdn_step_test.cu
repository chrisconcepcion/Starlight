#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "targets/qwen3_8_flash_next/impl/kernels.h"

namespace k = starlight::flash_next::k;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                \
            return 2;                                                                                      \
        }                                                                                                  \
    } while (0)

#define CKX(x)                                                                                             \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                \
            std::exit(2);                                                                                  \
        }                                                                                                  \
    } while (0)

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::exit(2);
    }
    return static_cast<T*>(p);
}

int main(int argc, char** argv) {
    int reps = 20, nk = 16, nv = 48;
    std::uint64_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--reps") reps = std::atoi(next());
        else if (a == "--seed") seed = std::strtoull(next(), nullptr, 10);
        else if (a == "--nk") nk = std::atoi(next());
        else if (a == "--nv") nv = std::atoi(next());
    }
    const int Tmax = 1031;
    const std::size_t C = std::size_t(2 * nk + nv) * 128;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hqkv(std::size_t(Tmax) * C), hg(std::size_t(Tmax) * nv), hb(hg.size()), hS(std::size_t(nv) * 128 * 128);
    for (int t = 0; t < Tmax; ++t) {
        float* row = &hqkv[std::size_t(t) * C];
        for (std::size_t i = 0; i < C; ++i) row[i] = nd(rng);
        for (int hh = 0; hh < 2 * nk; ++hh) {
            double ss = 0;
            for (int d = 0; d < 128; ++d) ss += double(row[hh * 128 + d]) * row[hh * 128 + d];
            const float inv = float(1.0 / std::sqrt(ss));
            for (int d = 0; d < 128; ++d) row[hh * 128 + d] *= inv;
        }
    }
    for (std::size_t i = 0; i < hg.size(); ++i) {
        hg[i] = -0.02f - 0.9f * std::abs(nd(rng)) / 3.f;
        hb[i] = 1.f / (1.f + std::exp(-nd(rng)));
    }
    for (auto& x : hS) x = 0.1f * nd(rng);

    float* dqkv = dalloc<float>(hqkv.size());
    float *dg = dalloc<float>(hg.size()), *db = dalloc<float>(hb.size());
    float *dS0 = dalloc<float>(hS.size()), *dSa = dalloc<float>(hS.size()), *dSb = dalloc<float>(hS.size());
    float *doa = dalloc<float>(std::size_t(Tmax) * nv * 128), *dob = dalloc<float>(std::size_t(Tmax) * nv * 128);
    CK(cudaMemcpy(dqkv, hqkv.data(), hqkv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, hb.data(), hb.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dS0, hS.data(), hS.size() * 4, cudaMemcpyHostToDevice));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const std::size_t flush_bytes = std::size_t(128) << 20;
    unsigned char* flush = dalloc<unsigned char>(flush_bytes);

    int bad_cases = 0, cases = 0;
    std::vector<float> ha(std::size_t(Tmax) * nv * 128), hbb(ha.size()), hSa(hS.size()), hSb(hS.size());
    for (const bool modulo : {true, false}) {
        for (int T : {1, 2, 3, 4, 5, 8, 17, 64, 552, 1031}) {
            if (!modulo && T != 64 && T != 3) continue;
            CK(cudaMemcpy(dSa, dS0, hS.size() * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(dSb, dS0, hS.size() * 4, cudaMemcpyDeviceToDevice));
            CK(cudaMemset(doa, 0xFF, std::size_t(T) * nv * 128 * 4));
            CK(cudaMemset(dob, 0xFF, std::size_t(T) * nv * 128 * 4));
            k::gdn_step_ref(dSa, dqkv, dg, db, doa, T, nk, nv, modulo, st);
            k::gdn_step(dSb, dqkv, dg, db, dob, T, nk, nv, modulo, st);
            CK(cudaStreamSynchronize(st));
            CK(cudaGetLastError());
            CK(cudaMemcpy(ha.data(), doa, std::size_t(T) * nv * 128 * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hbb.data(), dob, std::size_t(T) * nv * 128 * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hSa.data(), dSa, hS.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hSb.data(), dSb, hS.size() * 4, cudaMemcpyDeviceToHost));
            std::size_t out_diff = 0, s_diff = 0, nonfinite = 0;
            for (std::size_t i = 0; i < std::size_t(T) * nv * 128; ++i) {
                if (std::memcmp(&ha[i], &hbb[i], 4) != 0) ++out_diff;
                if (!std::isfinite(ha[i])) ++nonfinite;
            }
            for (std::size_t i = 0; i < hS.size(); ++i)
                if (std::memcmp(&hSa[i], &hSb[i], 4) != 0) ++s_diff;
            ++cases;
            const bool bad = out_diff || s_diff || nonfinite;
            if (bad) ++bad_cases;
            std::printf("T=%-5d modulo=%d: out words differing %zu of %zu, state words differing %zu of %zu, reference non-finite %zu  %s\n", T, int(modulo), out_diff, std::size_t(T) * nv * 128, s_diff, hS.size(),
                        nonfinite, bad ? "DIFFERS" : "identical");
        }
    }

    auto time_us = [&](auto&& fn, bool cold) -> double {
        fn();
        CKX(cudaStreamSynchronize(st));
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
            if (cold) CKX(cudaMemsetAsync(flush, r, flush_bytes, st));
            CKX(cudaEventRecord(e0, st));
            fn();
            CKX(cudaEventRecord(e1, st));
            CKX(cudaEventSynchronize(e1));
            float ms = 0;
            CKX(cudaEventElapsedTime(&ms, e0, e1));
            t.push_back(1000.0 * ms);
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };
    for (int cold = 0; cold < 2; ++cold) {
        std::printf("time per call, %s cache (median of %d): ", cold ? "cold" : "warm", reps);
        for (int T : {1, 3, 8, 64, 552, 1031}) {
            const double a = time_us([&] { k::gdn_step_ref(dSa, dqkv, dg, db, doa, T, nk, nv, true, st); }, cold != 0);
            const double b = time_us([&] { k::gdn_step(dSb, dqkv, dg, db, dob, T, nk, nv, true, st); }, cold != 0);
            std::printf("T=%d ref %.1f us new %.1f us (%.2fx) | ", T, a, b, a / b);
        }
        std::printf("\n");
    }
    CK(cudaGetLastError());
    if (bad_cases) {
        std::printf("RED  gdn_step: %d of %d cases are not bit-identical to the reference kernel\n", bad_cases, cases);
        return 1;
    }
    std::printf("GREEN  (%d cases, every out row and state word bit-identical)\n", cases);
    return 0;
}
