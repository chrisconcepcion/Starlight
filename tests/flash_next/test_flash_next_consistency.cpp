#include "engine.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::flash_next;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

std::vector<int> parse_list(const std::string& v) {
    std::vector<int> out;
    std::size_t i = 0;
    while (i < v.size()) {
        std::size_t j = v.find(',', i);
        if (j == std::string::npos) j = v.size();
        const std::string tok = v.substr(i, j - i);
        const auto x = tok.find('x');
        const int n = std::stoi(tok.substr(0, x));
        const int m = x == std::string::npos ? 1 : std::stoi(tok.substr(x + 1));
        for (int k = 0; k < m; ++k) out.push_back(n);
        i = j + 1;
    }
    return out;
}

std::vector<int> parse_layers(const char* s, int n_layers) {
    std::vector<int> out;
    const std::string v = s ? s : "all";
    if (v == "all") {
        for (int i = 0; i < n_layers; ++i) out.push_back(i);
        return out;
    }
    std::size_t i = 0;
    while (i < v.size()) {
        std::size_t j = v.find(',', i);
        if (j == std::string::npos) j = v.size();
        const std::string tok = v.substr(i, j - i);
        const auto dash = tok.find('-');
        if (dash == std::string::npos) out.push_back(std::stoi(tok));
        else
            for (int l = std::stoi(tok.substr(0, dash)); l <= std::stoi(tok.substr(dash + 1)); ++l) out.push_back(l);
        i = j + 1;
    }
    return out;
}

constexpr const char* kDefaultIds =
    "248045,846,198,3710,369,279,6511,314,9338,30,248046,198,248045,74455,198,248068,198,760,1156,369,9859,883,279,6511,314,9338,13,1061,369,264,4145,57879,3296,13,561,4087,"
    "369,11751,11,864,682,978,279,6511,364,22892,13,353,1220,5707,5774,321,9077,13";

}

int main() {
    const char* gguf_path = std::getenv("STARLIGHT_FLASH_NEXT_GGUF");
    if (!gguf_path) {
        std::puts("SKIP: set STARLIGHT_FLASH_NEXT_GGUF (first shard)");
        return 77;
    }
    try {
        auto model = std::make_shared<artifact::GgufModel>(artifact::GgufModel::open_split(gguf_path));
        std::vector<std::int32_t> ids;
        for (int v : parse_list(std::getenv("STARLIGHT_FN_IDS") ? std::getenv("STARLIGHT_FN_IDS") : kDefaultIds)) ids.push_back(v);
        const int T = static_cast<int>(ids.size());
        std::vector<std::vector<int>> plans;
        {
            const std::string pv = std::getenv("STARLIGHT_FN_PLANS") ? std::getenv("STARLIGHT_FN_PLANS") : "8;1x" + std::to_string(T);
            std::size_t i = 0;
            while (i <= pv.size()) {
                std::size_t j = pv.find(';', i);
                if (j == std::string::npos) j = pv.size();
                std::string one = pv.substr(i, j - i);
                if (!one.empty()) {
                    auto p = parse_list(one);
                    if (one.find(',') == std::string::npos && one.find('x') == std::string::npos) {
                        p.clear();
                        for (int q = 0; q < T; q += std::stoi(one)) p.push_back(std::min(std::stoi(one), T - q));
                    }
                    int sum = 0;
                    for (int n : p) {
                        if (n < 1 || n > 8) throw std::runtime_error("every chunk must hold 1..8 tokens");
                        sum += n;
                    }
                    if (sum != T) throw std::runtime_error("plan '" + one + "' sums to " + std::to_string(sum) + " tokens, the sequence has " + std::to_string(T));
                    plans.push_back(std::move(p));
                }
                i = j + 1;
            }
        }
        if (plans.size() < 2) throw std::runtime_error("need at least two plans (reference + one to compare)");
        const double tol = std::getenv("STARLIGHT_FN_TOL") ? std::atof(std::getenv("STARLIGHT_FN_TOL")) : 1e-3;

        EngineOptions opt;
        opt.max_ctx = std::max(64, T + 8);
        Engine eng(model, opt);
        const Config& c = eng.config();
        const int S = c.stream_elems();
        const auto layers = parse_layers(std::getenv("STARLIGHT_FLASH_NEXT_LAYERS"), c.L);
        std::printf("flash_next consistency: T=%d tokens, %zu plans (reference: %zu chunks), %zu layers, gate %.1e\n", T, plans.size(), plans[0].size(), layers.size(), tol);

        float* x_dev = nullptr;
        ck(cudaMalloc(&x_dev, std::size_t(8) * S * sizeof(float)), "alloc x");

        auto run_layer = [&](int i, const std::vector<float>* x_in, const std::vector<int>& plan) {
            std::vector<float> out(std::size_t(T) * S);
            eng.reset();
            int p0 = 0;
            for (int Tc : plan) {
                eng.embed(ids.data() + p0, Tc, x_dev);
                if (x_in) ck(cudaMemcpyAsync(x_dev, x_in->data() + std::size_t(p0) * S, std::size_t(Tc) * S * sizeof(float), cudaMemcpyHostToDevice, eng.stream()), "upload");
                ck(cudaStreamSynchronize(eng.stream()), "sync");
                LayerTrace tr;
                eng.layer(i, x_dev, Tc, p0, &tr);
                std::memcpy(out.data() + std::size_t(p0) * S, tr.out.data(), std::size_t(Tc) * S * sizeof(float));
                p0 += Tc;
            }
            return out;
        };

        std::vector<std::vector<float>> ref_out(c.L);
        {
            const std::vector<float>* prev = nullptr;
            for (int i : layers) {
                ref_out[i] = run_layer(i, i == layers.front() ? nullptr : prev, plans[0]);
                prev = &ref_out[i];
                eng.release_layer(i);
            }
        }
        int failures = 0;
        std::printf("%5s %-4s", "layer", "kind");
        for (std::size_t p = 1; p < plans.size(); ++p) std::printf("  plan%-2zu max-rel  @pos  #pos>1e-6", p);
        std::printf("\n");
        for (std::size_t li = 0; li < layers.size(); ++li) {
            const int i = layers[li];
            const std::vector<float>* x_in = li == 0 ? nullptr : &ref_out[layers[li - 1]];
            std::printf("%5d %-4s", i, c.is_qsa(i) ? "QSA" : "GDN");
            for (std::size_t p = 1; p < plans.size(); ++p) {
                const auto out = run_layer(i, x_in, plans[p]);
                double worst = 0;
                int worst_pos = 0, over = 0;
                for (int t = 0; t < T; ++t) {
                    double mx = 0, ref = 0;
                    for (int s = 0; s < S; ++s) {
                        mx = std::max(mx, std::fabs(double(out[std::size_t(t) * S + s]) - double(ref_out[i][std::size_t(t) * S + s])));
                        ref = std::max(ref, std::fabs(double(ref_out[i][std::size_t(t) * S + s])));
                    }
                    const double e = mx / (ref + 1e-30);
                    if (e > 1e-6) ++over;
                    if (e > worst) {
                        worst = e;
                        worst_pos = t;
                    }
                }
                std::printf("  %17.3e  %4d  %9d%s", worst, worst_pos, over, worst > tol ? "  FAIL" : "");
                if (worst > tol) ++failures;
            }
            std::printf("\n");
            eng.release_layer(i);
        }
        cudaFree(x_dev);
        if (failures) {
            std::printf("FAIL: %d (layer, plan) cells moved by more than %.1e when only the chunking changed\n", failures, tol);
            return 1;
        }
        std::puts("OK flash_next consistency: chunking does not change any layer's output beyond the gate");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
