#include "tap.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace starlight::flash_next::dflash2 {
namespace {

__global__ void hc_mean_k(const float* __restrict__ x, int HC, int D, float* __restrict__ out) {
    const int t = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s = 0.f;
        for (int h = 0; h < HC; ++h) s += x[(std::size_t(t) * HC + h) * D + d];
        out[std::size_t(t) * D + d] = s * (1.f / float(HC));
    }
}

struct Tap {
    bool init = false, on = false;
    std::string path;
    std::vector<int> layers;
    int D = 0;
    std::vector<float> feat;
    std::vector<std::int64_t> tok;
    std::vector<float> stage;
    float* dev = nullptr;
    std::size_t dev_rows = 0;
    std::size_t n_pos = 0;
    int first = 0;

    void setup() {
        init = true;
        const char* p = std::getenv("STARLIGHT_FN_DFLASH_DUMP");
        if (!p || !*p) return;
        path = p;
        if (const char* fr = std::getenv("STARLIGHT_FN_DFLASH_FROM")) first = std::max(0, std::atoi(fr));
        const char* t = std::getenv("STARLIGHT_FN_DFLASH_TAPS");
        std::string spec = (t && *t) ? t : "4,5,14,15,24,25,34,35,44,45";
        for (std::size_t i = 0; i < spec.size();) {
            const std::size_t j = spec.find(',', i);
            layers.push_back(std::atoi(spec.substr(i, j == std::string::npos ? std::string::npos : j - i).c_str()));
            if (j == std::string::npos) break;
            i = j + 1;
        }
        on = !layers.empty();
        if (on) {
            tok.reserve(20480);
            feat.reserve(std::size_t(20480) * layers.size() * 2560);
            std::fprintf(stderr, "[flash_next] STARLIGHT_FN_DFLASH_DUMP: tapping %zu layers from position %d, writing %s at exit\n", layers.size(), first, path.c_str());
        }
    }

    void flush() {
        if (!on || n_pos == 0) return;
        std::FILE* f = std::fopen(path.c_str(), "wb");
        if (!f) {
            std::fprintf(stderr, "[flash_next] STARLIGHT_FN_DFLASH_DUMP: cannot write %s\n", path.c_str());
            return;
        }
        const int32_t hdr[3] = {int32_t(n_pos), int32_t(layers.size()), int32_t(D)};
        std::fwrite(first > 0 ? "DF2TAP03" : "DF2TAP02", 1, 8, f);
        std::fwrite(hdr, sizeof(hdr), 1, f);
        if (first > 0) {
            const int32_t fp = int32_t(first);
            std::fwrite(&fp, sizeof(fp), 1, f);
        }
        std::vector<int32_t> ls(layers.begin(), layers.end());
        std::fwrite(ls.data(), sizeof(int32_t), ls.size(), f);
        std::fwrite(tok.data(), sizeof(std::int64_t), n_pos, f);
        std::fwrite(feat.data(), sizeof(float), n_pos * layers.size() * std::size_t(D), f);
        std::fclose(f);
        std::fprintf(stderr, "[flash_next] STARLIGHT_FN_DFLASH_DUMP: %zu positions x %zu layers x %d written to %s\n", n_pos, layers.size(), D, path.c_str());
        on = false;
    }
    ~Tap() { flush(); }
};

Tap& tap() {
    static Tap t;
    if (!t.init) t.setup();
    return t;
}

}

bool tap_on() { return tap().on; }

void tap_rows(int layer, const float* x, int T, int pos0, int HC, int D, const std::vector<std::int64_t>& hist, int hist_off, cudaStream_t s) {
    Tap& t = tap();
    if (!t.on) return;
    const auto it = std::find(t.layers.begin(), t.layers.end(), layer);
    if (it == t.layers.end()) return;
    if (pos0 + T <= t.first) return;
    const std::size_t li = std::size_t(it - t.layers.begin()), nl = t.layers.size();
    t.D = D;
    if (t.dev_rows < std::size_t(T)) {
        if (t.dev) cudaFree(t.dev);
        t.dev_rows = std::size_t(T);
        if (cudaMalloc(reinterpret_cast<void**>(&t.dev), t.dev_rows * D * sizeof(float)) != cudaSuccess) {
            std::fprintf(stderr, "[flash_next] STARLIGHT_FN_DFLASH_DUMP: cudaMalloc failed\n");
            t.on = false;
            return;
        }
    }
    hc_mean_k<<<T, 256, 0, s>>>(x, HC, D, t.dev);
    t.stage.resize(std::size_t(T) * D);
    cudaMemcpyAsync(t.stage.data(), t.dev, std::size_t(T) * D * sizeof(float), cudaMemcpyDeviceToHost, s);
    cudaStreamSynchronize(s);
    const std::size_t need = std::size_t(pos0) + T - std::size_t(t.first);
    if (t.tok.size() < need) {
        const std::size_t cap = need + 1024;
        t.tok.resize(cap, -1);
        t.feat.resize(cap * nl * D, 0.f);
    }
    t.n_pos = std::max(t.n_pos, need);
    for (int r = 0; r < T; ++r) {
        const std::size_t p = std::size_t(pos0) + r;
        if (p < std::size_t(t.first)) continue;
        const std::size_t i = p - std::size_t(t.first);
        std::memcpy(&t.feat[(i * nl + li) * D], &t.stage[std::size_t(r) * D], std::size_t(D) * sizeof(float));
        if (p + hist_off < hist.size()) t.tok[i] = hist[p + hist_off];
    }
}

}
