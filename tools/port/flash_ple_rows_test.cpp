#include "kernels.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace k = starlight::flash_next::k;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "FAIL %s:%d %s -> %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            std::exit(3);                                                                                  \
        }                                                                                                  \
    } while (0)

static uint64_t rng_state = 0x243f6a8885a308d3ULL;
static float urand() {
    uint64_t z = (rng_state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return static_cast<float>(static_cast<double>(z >> 11) / 4503599627370496.0 - 1.0);
}

static float* dev_copy(const std::vector<float>& h) {
    float* d = nullptr;
    CK(cudaMalloc(&d, h.size() * sizeof(float)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice));
    return d;
}

int main(int argc, char** argv) {
    std::string falsify;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--falsify" && i + 1 < argc) falsify = argv[++i];
    constexpr int C = 10240, K = 4, DIL = 3, H = DIL * (K - 1);
    const int dil_rows = falsify == "dil1" ? 1 : DIL;
    const int cases[] = {1, 7, 8, 9, 10, 100, 1024, 1031};
    int fails = 0;
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    std::vector<uint16_t> cw(std::size_t(C) * K);
    for (auto& w : cw) w = __half_as_ushort(__float2half(0.5f * urand()));
    uint16_t* d_cw = nullptr;
    CK(cudaMalloc(&d_cw, cw.size() * 2));
    CK(cudaMemcpy(d_cw, cw.data(), cw.size() * 2, cudaMemcpyHostToDevice));

    for (int T : cases) {
        std::vector<float> x(std::size_t(T) * C), gv(std::size_t(T) * C), gvn(std::size_t(T) * C), hist(std::size_t(C) * H);
        for (auto& v : x) v = urand();
        for (auto& v : gv) v = urand();
        for (auto& v : gvn) v = urand();
        for (auto& v : hist) v = urand();

        float *xr = dev_copy(x), *gvd = dev_copy(gv), *gvnd = dev_copy(gvn), *hr = dev_copy(hist);
        for (int r0 = 0; r0 < T; r0 += 8) {
            const int Ts = std::min(8, T - r0);
            k::ple_conv_add(xr + std::size_t(r0) * C, gvd + std::size_t(r0) * C, gvnd + std::size_t(r0) * C, d_cw, hr, Ts, C, K, DIL, s);
        }
        float *xc = dev_copy(x), *hc = dev_copy(hist);
        if (falsify == "noroll") {
            const int T1 = T / 2;
            if (T1 > 0) k::ple_conv_add_rows(xc, gvd, gvnd, d_cw, hc, T1, C, K, dil_rows, s);
            CK(cudaMemcpyAsync(hc, hist.data(), hist.size() * sizeof(float), cudaMemcpyHostToDevice, s));
            if (T - T1 > 0) k::ple_conv_add_rows(xc + std::size_t(T1) * C, gvd + std::size_t(T1) * C, gvnd + std::size_t(T1) * C, d_cw, hc, T - T1, C, K, dil_rows, s);
        } else {
            const int T1 = T / 2;
            if (T1 > 0) k::ple_conv_add_rows(xc, gvd, gvnd, d_cw, hc, T1, C, K, dil_rows, s);
            k::ple_conv_add_rows(xc + std::size_t(T1) * C, gvd + std::size_t(T1) * C, gvnd + std::size_t(T1) * C, d_cw, hc, T - T1, C, K, dil_rows, s);
        }
        CK(cudaStreamSynchronize(s));
        std::vector<float> xo(x.size()), xe(x.size()), ho(hist.size()), he(hist.size());
        CK(cudaMemcpy(xe.data(), xr, xe.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(xo.data(), xc, xo.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(he.data(), hr, he.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ho.data(), hc, ho.size() * 4, cudaMemcpyDeviceToHost));
        const std::size_t bx = std::memcmp(xe.data(), xo.data(), xe.size() * 4) ? 1 : 0, bh = std::memcmp(he.data(), ho.data(), he.size() * 4) ? 1 : 0;
        std::size_t nx = 0;
        for (std::size_t i = 0; i < xe.size(); ++i) nx += std::memcmp(&xe[i], &xo[i], 4) != 0;
        const bool pass = !bx && !bh;
        std::printf("CASE T=%-5d x %s (%zu of %zu elements differ)  history %s\n", T, bx ? "DIFFERS" : "identical", nx, xe.size(), bh ? "DIFFERS" : "identical");
        if (!pass) ++fails;
        cudaFree(xr); cudaFree(gvd); cudaFree(gvnd); cudaFree(hr); cudaFree(xc); cudaFree(hc);
    }
    cudaFree(d_cw);
    const int n = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    std::printf("SUMMARY %s: %d of %d cases PASS%s\n", falsify.empty() ? "ple_conv_add_rows vs ple_conv_add" : ("falsifier " + falsify).c_str(), n - fails, n,
                falsify.empty() ? "" : (fails ? "  (RED, as it must be)" : "  (still GREEN: the cell cannot see this fault)"));
    return fails ? 1 : 0;
}
