#include <cuda_fp16.h>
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

#include "targets/qwen3_8_flash_next/impl/kernels.h"

namespace k = starlight::flash_next::k;

#define CK(x)                                                                                          \
    do {                                                                                               \
        cudaError_t e_ = (x);                                                                          \
        if (e_ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_));    \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return static_cast<T*>(p);
}

int main(int argc, char** argv) {
    int ctx = 40000, T = 240, reps = 20, nref = 8;
    std::uint64_t seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--ctx") ctx = std::atoi(next());
        else if (a == "--rows") T = std::atoi(next());
        else if (a == "--reps") reps = std::atoi(next());
        else if (a == "--seed") seed = std::strtoull(next(), nullptr, 10);
        else if (a == "--ref") nref = std::atoi(next());
    }
    const int H = 24, KV = 2, hd = 256, max_ctx = ctx, sel_w = 513, nblk = max_ctx / 4;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hk(std::size_t(KV) * max_ctx * hd), hv(hk.size());
    for (auto& x : hk) x = nd(rng);
    for (auto& x : hv) x = nd(rng);
    const int Tmax = std::max(T, 128);
    std::vector<float> hq(std::size_t(Tmax) * H * hd), hg(std::size_t(Tmax) * H * 2 * hd);
    for (auto& x : hq) x = nd(rng);
    for (auto& x : hg) x = nd(rng) * 1.4f;
    std::vector<int> nk(Tmax), sel(std::size_t(Tmax) * sel_w, 0);
    const int edge[] = {1, 2, 4, 5, 255, 256, 257, 511, 513, 1024, 2051, 2052};
    for (int t = 0; t < Tmax; ++t) {
        nk[t] = t < int(sizeof(edge) / sizeof(edge[0])) ? edge[t] : 1 + int(rng() % 2052);
        const int nb = (nk[t] + 3) / 4;
        std::vector<int> ids(nblk);
        for (int b = 0; b < nblk; ++b) ids[b] = b;
        for (int b = 0; b < nb; ++b) std::swap(ids[b], ids[b + int(rng() % (nblk - b))]);
        for (int b = 0; b < nb; ++b) sel[std::size_t(t) * sel_w + b] = ids[b];
    }

    float *dk = dalloc<float>(hk.size()), *dv = dalloc<float>(hv.size()), *dq = dalloc<float>(hq.size()), *dg = dalloc<float>(hg.size());
    CK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
    int *dsel = dalloc<int>(sel.size()), *dnk = dalloc<int>(nk.size());
    CK(cudaMemcpy(dsel, sel.data(), sel.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dnk, nk.data(), nk.size() * 4, cudaMemcpyHostToDevice));
    const std::size_t rows = std::size_t(KV) * max_ctx;
    unsigned char* kq = dalloc<unsigned char>(rows * 128);
    unsigned char* vq = dalloc<unsigned char>(rows * 128);
    __half* ksc = dalloc<__half>(rows * 8);
    __half* vsc = dalloc<__half>(rows * 8);
    k::kv_quantize_rows(dk, kq, ksc, int(rows), k::kKvQ4, nullptr);
    k::kv_quantize_rows(dv, vq, vsc, int(rows), k::kKvQ4, nullptr);
    CK(cudaDeviceSynchronize());
    {
        std::vector<unsigned char> bq(rows * 128);
        std::vector<__half> bs(rows * 8);
        auto dequant = [&](unsigned char* d_, __half* ds, std::vector<float>& out) {
            CK(cudaMemcpy(bq.data(), d_, bq.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(bs.data(), ds, bs.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            for (std::size_t r = 0; r < rows; ++r)
                for (int d = 0; d < hd; ++d) {
                    const unsigned byte = bq[r * 128 + (d >> 1)];
                    const int nib = (d & 1) ? int(byte >> 4) : int(byte & 15u);
                    out[r * hd + d] = float(nib - 8) * __half2float(bs[r * 8 + (d >> 5)]);
                }
        };
        dequant(kq, ksc, hk);
        dequant(vq, vsc, hv);
    }
    float* ws = dalloc<float>(k::qsa_split_ws_bytes(H, hd, max_ctx) / 4 + 16);
    float *o_new = dalloc<float>(std::size_t(Tmax) * H * hd), *o_old = dalloc<float>(std::size_t(Tmax) * H * hd), *o_one = dalloc<float>(std::size_t(H) * hd);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    auto run_new = [&](int r0, int n, float* out) {
        k::qsa_attn_sel_mma(dq + std::size_t(r0) * H * hd, dg + std::size_t(r0) * H * 2 * hd, kq, vq, ksc, vsc, dsel + std::size_t(r0) * sel_w, dnk + r0, sel_w, out, ws, n, H, KV, hd, max_ctx, st);
    };
    auto run_old = [&](int r0, int n, int chunk, float* out) {
        k::qsa_attn_split_sel(dq + std::size_t(r0) * H * hd, dg + std::size_t(r0) * H * 2 * hd, kq, vq, ksc, vsc, k::kKvQ4, dsel + std::size_t(r0) * sel_w, dnk + r0, sel_w, out, ws, n, chunk, H, KV, hd,
                              max_ctx, st);
    };
    const std::size_t flush_bytes = std::size_t(128) << 20;
    unsigned char* flush = dalloc<unsigned char>(flush_bytes);
    auto time_us = [&](auto&& fn, bool cold) {
        fn();
        CK(cudaStreamSynchronize(st));
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
            if (cold) CK(cudaMemsetAsync(flush, r, flush_bytes, st));
            CK(cudaEventRecord(e0, st));
            fn();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t.push_back(1000.0 * ms);
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };

    CK(cudaMemset(o_new, 0xFF, std::size_t(Tmax) * H * hd * 4));
    run_new(0, T, o_new);
    for (int r = 0; r < T; r += 60) run_old(r, std::min(60, T - r), 128, o_old + std::size_t(r) * H * hd);
    CK(cudaStreamSynchronize(st));
    CK(cudaGetLastError());
    std::vector<float> ho_new(std::size_t(T) * H * hd), ho_old(ho_new.size());
    CK(cudaMemcpy(ho_new.data(), o_new, ho_new.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_old.data(), o_old, ho_old.size() * 4, cudaMemcpyDeviceToHost));
    std::size_t bad = 0;
    double num = 0, den = 0;
    for (std::size_t i = 0; i < ho_new.size(); ++i) {
        if (!std::isfinite(ho_new[i])) { ++bad; continue; }
        const double d = double(ho_new[i]) - double(ho_old[i]);
        num += d * d;
        den += double(ho_old[i]) * ho_old[i];
    }
    const double rel_vs_old = std::sqrt(num / den);
    std::printf("rows %d (nkeys 1..2052), H=%d KV=%d: new vs fp32 split kernel rel-L2 %.3e, non-finite %zu\n", T, H, KV, rel_vs_old, bad);

    std::vector<int> rs;
    for (int t = 0; t < std::min(T, nref); ++t) rs.push_back(t);
    rs.push_back(T - 1);
    double n_new = 0, n_old = 0, d_ref = 0;
    for (int t : rs) {
        const int n = nk[t];
        for (int h = 0; h < H; ++h) {
            const int kvh = h / (H / KV);
            std::vector<double> sc(n);
            double m = -1e300;
            for (int j = 0; j < n; ++j) {
                const std::size_t row = std::size_t(kvh) * max_ctx + std::size_t(sel[std::size_t(t) * sel_w + j / 4]) * 4 + (j & 3);
                double a = 0;
                for (int d = 0; d < hd; ++d) a += double(hq[(std::size_t(t) * H + h) * hd + d]) * hk[row * hd + d];
                sc[j] = a / 16.0;
                m = std::max(m, sc[j]);
            }
            double z = 0;
            for (int j = 0; j < n; ++j) { sc[j] = std::exp(sc[j] - m); z += sc[j]; }
            for (int d = 0; d < hd; ++d) {
                double acc = 0;
                for (int j = 0; j < n; ++j) {
                    const std::size_t row = std::size_t(kvh) * max_ctx + std::size_t(sel[std::size_t(t) * sel_w + j / 4]) * 4 + (j & 3);
                    acc += sc[j] * hv[row * hd + d];
                }
                const double gate = hg[(std::size_t(t) * H + h) * 2 * hd + hd + d];
                const double ref = acc / z / (1.0 + std::exp(-gate));
                const std::size_t ix = (std::size_t(t) * H + h) * hd + d;
                const double vn = std::isfinite(ho_new[ix]) ? double(ho_new[ix]) : 1e30;
                n_new += (vn - ref) * (vn - ref);
                n_old += (ho_old[ix] - ref) * (ho_old[ix] - ref);
                d_ref += ref * ref;
            }
        }
    }
    const double rel_new = std::sqrt(n_new / d_ref), rel_old = std::sqrt(n_old / d_ref);
    std::printf("vs fp64 reference (%zu rows x 24 heads): tensor-core kernel rel-L2 %.3e, fp32 split kernel rel-L2 %.3e\n", rs.size(), rel_new, rel_old);

    int differ = 0, checked = 0;
    for (int t : {0, 3, 5, 9, 11, 112, 113, 114, T / 2, T - 1}) {
        if (t < 0 || t >= T) continue;
        CK(cudaMemset(o_one, 0xFF, std::size_t(H) * hd * 4));
        run_new(t, 1, o_one);
        CK(cudaStreamSynchronize(st));
        std::vector<float> one(std::size_t(H) * hd);
        CK(cudaMemcpy(one.data(), o_one, one.size() * 4, cudaMemcpyDeviceToHost));
        ++checked;
        if (std::memcmp(one.data(), &ho_new[std::size_t(t) * H * hd], one.size() * 4) != 0) ++differ;
    }
    std::printf("a row alone vs the same row in the %d-row call: %d of %d differ\n", T, differ, checked);

    for (int cold = 0; cold < 2; ++cold) {
        std::printf("time per call, %s cache (median of %d): ", cold ? "cold" : "warm", reps);
        for (int n : {1, 3, 8}) {
            const double a = time_us([&] { run_old(0, n, 32, o_old); }, cold), b = time_us([&] { run_new(0, n, o_new); }, cold);
            std::printf("T=%d old(32) %.1f us new %.1f us (%.1fx) | ", n, a, b, a / b);
        }
        for (int n : {60, 128}) {
            const double a = time_us([&] { for (int r = 0; r < n; r += 60) run_old(r, std::min(60, n - r), 128, o_old); }, cold), b = time_us([&] { run_new(0, n, o_new); }, cold);
            std::printf("T=%d old(128, slices of 60) %.1f us new %.1f us (%.1fx) | ", n, a, b, a / b);
        }
        std::printf("\n");
    }
    CK(cudaGetLastError());

    const bool ok = bad == 0 && rel_new < 2.0e-3 && rel_vs_old < 2.0e-3 && differ == 0 && std::isfinite(rel_new) && std::isfinite(rel_vs_old);
    if (!ok) {
        std::printf("RED  gathered attention: non-finite %zu, rel-L2 %.3e vs fp64 / %.3e vs the fp32 kernel over all rows (limit 2e-3), %d rows differ alone-vs-batch\n", bad, rel_new, rel_vs_old, differ);
        return 1;
    }
    std::printf("GREEN\n");
    return 0;
}
