#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "targets/qwen3_8_flash_next/impl/kernels.h"

namespace starlight::flash_next {
bool qsa_flash_supported(int H, int KV, int hd);
void qsa_flash_wmma_q4(const float* q, const float* qg, const void* kc, const void* vc, const void* ksc, const void* vsc, float* o, int T, int pos0, int H, int KV, int hd, int max_ctx,
                       void* stream);
}

namespace nf = starlight::flash_next;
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
    int ctx = 4096, pos0 = -1, T = 1024, reps = 5, nref = 6;
    std::uint64_t seed = 1;
    double qscale = 1.0;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() { return argv[++i]; };
        if (a == "--ctx") ctx = std::atoi(next());
        else if (a == "--pos0") pos0 = std::atoi(next());
        else if (a == "--tokens") T = std::atoi(next());
        else if (a == "--reps") reps = std::atoi(next());
        else if (a == "--seed") seed = std::strtoull(next(), nullptr, 10);
        else if (a == "--ref") nref = std::atoi(next());
        else if (a == "--scale") qscale = std::atof(next());
    }
    if (pos0 < 0) pos0 = ctx - T;
    const int H = 24, KV = 2, hd = 256, max_ctx = pos0 + T;
    if (!nf::qsa_flash_supported(H, KV, hd)) { std::fprintf(stderr, "unsupported geometry\n"); return 2; }
    std::printf("T=%d pos0=%d (keys per token %d..%d, mean %.0f), H=%d KV=%d hd=%d\n", T, pos0, pos0 + 1, pos0 + T, pos0 + 0.5 * T, H, KV, hd);

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> hk(std::size_t(KV) * max_ctx * hd), hv(hk.size()), hq(std::size_t(T) * H * hd), hg(std::size_t(T) * H * 2 * hd);
    for (auto& x : hk) x = nd(rng);
    for (auto& x : hv) x = nd(rng);
    for (auto& x : hq) x = float(qscale) * nd(rng);
    for (auto& x : hg) x = nd(rng) * 1.4f;

    float *dk = dalloc<float>(hk.size()), *dv = dalloc<float>(hv.size()), *dq = dalloc<float>(hq.size()), *dg = dalloc<float>(hg.size());
    float *o_ref = dalloc<float>(hq.size()), *o_new = dalloc<float>(hq.size());
    CK(cudaMemcpy(dk, hk.data(), hk.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), hv.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dg, hg.data(), hg.size() * 4, cudaMemcpyHostToDevice));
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
        auto dequant = [&](unsigned char* dq_, __half* ds, std::vector<float>& out) {
            CK(cudaMemcpy(bq.data(), dq_, bq.size(), cudaMemcpyDeviceToHost));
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
    std::printf("kv cache: q4 (%zu rows quantised through kv_quantize_rows)\n", rows);
    float* ws = dalloc<float>(k::qsa_split_ws_bytes(H, hd, max_ctx) / 4 + 16);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    auto run_ref = [&]() {
        for (int s0 = 0; s0 < T; s0 += k::kMaxT) {
            const int Ts = std::min(k::kMaxT, T - s0);
            k::qsa_attn_split(dq + std::size_t(s0) * H * hd, dg + std::size_t(s0) * H * 2 * hd, kq, vq, ksc, vsc, k::kKvQ4, o_ref + std::size_t(s0) * H * hd, ws, Ts, pos0 + s0, H, KV, hd, max_ctx, 0, st);
        }
    };
    auto run_new = [&]() { nf::qsa_flash_wmma_q4(dq, dg, kq, vq, ksc, vsc, o_new, T, pos0, H, KV, hd, max_ctx, st); };
    auto time_ms = [&](auto&& fn) {
        fn();
        CK(cudaStreamSynchronize(st));
        std::vector<double> t;
        for (int r = 0; r < reps; ++r) {
            CK(cudaEventRecord(e0, st));
            fn();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            t.push_back(ms);
        }
        std::sort(t.begin(), t.end());
        return t[t.size() / 2];
    };
    CK(cudaMemset(o_new, 0xFF, hq.size() * 4));
    const double ms_ref = time_ms(run_ref);
    const double ms_new = time_ms(run_new);
    CK(cudaGetLastError());
    CK(cudaMemset(o_new, 0xFF, hq.size() * 4));
    run_ref();
    run_new();
    CK(cudaStreamSynchronize(st));
    std::vector<float> ho_ref(hq.size()), ho_new(hq.size());
    CK(cudaMemcpy(ho_ref.data(), o_ref, ho_ref.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho_new.data(), o_new, ho_new.size() * 4, cudaMemcpyDeviceToHost));

    double num = 0, den = 0, mx = 0;
    std::size_t bad = 0;
    for (std::size_t i = 0; i < ho_new.size(); ++i) {
        if (!std::isfinite(ho_new[i])) { ++bad; continue; }
        const double d = double(ho_new[i]) - double(ho_ref[i]);
        num += d * d;
        den += double(ho_ref[i]) * ho_ref[i];
        mx = std::max(mx, std::fabs(d));
    }
    std::printf("new vs split kernel (all %zu outputs): rel-L2 %.3e, max |diff| %.3e, non-finite %zu\n", ho_new.size(), std::sqrt(num / den), mx, bad);

    std::vector<int> rows_s;
    rows_s.push_back(0);
    rows_s.push_back(T - 1);
    if (T > 17) { rows_s.push_back(15); rows_s.push_back(16); }
    for (int i = int(rows_s.size()); i < nref; ++i) rows_s.push_back(int(rng() % T));
    double n_new = 0, n_ref = 0, d_ref = 0;
    for (int t : rows_s) {
        const int n = pos0 + t + 1;
        for (int h = 0; h < H; ++h) {
            const int kvh = h / (H / KV);
            std::vector<double> sc(n);
            double m = -1e300;
            for (int j = 0; j < n; ++j) {
                double a = 0;
                const float* kr = &hk[(std::size_t(kvh) * max_ctx + j) * hd];
                const float* qr = &hq[(std::size_t(t) * H + h) * hd];
                for (int d = 0; d < hd; ++d) a += double(qr[d]) * kr[d];
                sc[j] = a / 16.0;
                m = std::max(m, sc[j]);
            }
            double z = 0;
            for (int j = 0; j < n; ++j) { sc[j] = std::exp(sc[j] - m); z += sc[j]; }
            for (int d = 0; d < hd; ++d) {
                double acc = 0;
                for (int j = 0; j < n; ++j) acc += sc[j] * hv[(std::size_t(kvh) * max_ctx + j) * hd + d];
                const double gate = hg[(std::size_t(t) * H + h) * 2 * hd + hd + d];
                const double ref = acc / z / (1.0 + std::exp(-gate));
                const std::size_t ix = (std::size_t(t) * H + h) * hd + d;
                const double vn = std::isfinite(ho_new[ix]) ? double(ho_new[ix]) : 1e30;
                n_new += (vn - ref) * (vn - ref);
                n_ref += (ho_ref[ix] - ref) * (ho_ref[ix] - ref);
                d_ref += ref * ref;
            }
        }
    }
    std::printf("vs fp64 reference (%d tokens x 24 heads): MMA rel-L2 %.3e, split kernel rel-L2 %.3e\n", int(rows_s.size()), std::sqrt(n_new / d_ref), std::sqrt(n_ref / d_ref));

    const double flops = 4.0 * H * hd * (double(pos0) * T + 0.5 * double(T) * (T + 1));
    std::printf("time: split kernel (slices of 8) %.3f ms | MMA flash %.3f ms  = %.1fx   (%.1f us/token vs %.1f us/token; MMA %.1f TFLOPS on the causal work)\n", ms_ref, ms_new, ms_ref / ms_new,
                1000.0 * ms_ref / T, 1000.0 * ms_new / T, flops / (ms_new * 1e9));
    return bad == 0 ? 0 : 1;
}
