#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "slgguf/kernels/native_mmvq.hpp"

using namespace slgguf::kernels;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } } while (0)

namespace {

struct TypeInfo { const char* name; int id; };
const TypeInfo kTypes[] = {{"Q4_K", 12}, {"Q5_K", 13}, {"Q6_K", 14}, {"IQ4_NL", 20}, {"IQ4_XS", 23}, {"Q8_0", 8}};

struct Shape { const char* name; int n_in; int n_out; };
const Shape kShapes[] = {
    {"qkv", 2560, 10240},
    {"gate", 2560, 6144},
    {"ssm_out", 6144, 2560},
    {"q", 2560, 12288},
    {"kv", 2560, 512},
    {"sh_gu", 2560, 640},
    {"sh_down", 640, 2560},
    {"head", 2560, 141312},
};

__global__ void fill_k(uint32_t* p, size_t n, uint32_t seed) {
    for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
        uint32_t x = uint32_t(i) * 2654435761u + seed;
        x ^= x >> 15; x *= 0x2c1b3c6du; x ^= x >> 12; x *= 0x297a2d39u; x ^= x >> 15;
        p[i] = x;
    }
}

std::vector<int> parse_list(const char* s) {
    std::vector<int> v;
    for (const char* p = s; *p;) { v.push_back(std::atoi(p)); while (*p && *p != ',') ++p; if (*p == ',') ++p; }
    return v;
}

}

int main(int argc, char** argv) {
    std::string shape_f, type_f;
    std::vector<int> ncols = {1, 2, 3, 4};
    int graph_n = 64, reps = 5, exact = 1, verify = 0;
    size_t min_set_mib = 256;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) { std::fprintf(stderr, "missing value for %s\n", a.c_str()); std::exit(2); } return argv[++i]; };
        if (a == "--shape") shape_f = next();
        else if (a == "--type") type_f = next();
        else if (a == "--ncols") ncols = parse_list(next());
        else if (a == "--graph-n") graph_n = std::atoi(next());
        else if (a == "--reps") reps = std::atoi(next());
        else if (a == "--set-mib") min_set_mib = size_t(std::atoi(next()));
        else if (a == "--exact") exact = std::atoi(next());
        else if (a == "--verify") verify = std::atoi(next());
        else { std::fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    CK(cudaSetDevice(0));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s, %d SMs, L2 %d MiB; native_mmvq_mma_available=%d\n", prop.name, prop.multiProcessorCount, prop.l2CacheSize >> 20, int(native_mmvq_mma_available()));
    native_mmvq_set_mma(true);
    native_mmvq_set_multi_exact(exact != 0);

    cudaStream_t st;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::printf("%-8s %-8s %5s %9s %9s %8s\n", "type", "shape", "ncol", "us/call", "GB/s", "weight");
    for (const auto& t : kTypes) {
        if (!type_f.empty() && type_f != t.name) continue;
        for (const auto& s : kShapes) {
            if (!shape_f.empty() && shape_f != s.name) continue;
            if (s.n_in % 256 != 0 && t.id != 20 && t.id != 8) continue;
            if (s.n_in % 32 != 0) continue;
            const size_t wbytes = native_mmvq_weight_bytes(t.id, s.n_in, s.n_out);
            const int copies = int(std::max<size_t>(4, (min_set_mib << 20) / wbytes + 1));
            std::vector<void*> w(copies);
            for (int c = 0; c < copies; ++c) { CK(cudaMalloc(&w[c], wbytes)); fill_k<<<256, 256, 0, st>>>(static_cast<uint32_t*>(w[c]), wbytes / 4, 1234567u + 17u * c); }
            const int maxc = 8;
            const size_t xbytes = native_q8_1_bytes(s.n_in, maxc);
            void* x = nullptr; float* y = nullptr; float* xf = nullptr;
            CK(cudaMalloc(&x, xbytes)); CK(cudaMalloc(&y, sizeof(float) * size_t(maxc) * s.n_out)); CK(cudaMalloc(&xf, sizeof(float) * size_t(maxc) * s.n_in));
            {
                std::vector<float> h(size_t(maxc) * s.n_in);
                uint32_t r = 12345u;
                for (auto& v : h) { r = r * 1664525u + 1013904223u; v = (float(r >> 8) / float(1 << 24)) * 2.f - 1.f; }
                CK(cudaMemcpyAsync(xf, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice, st));
                CK(cudaStreamSynchronize(st));
            }
            for (int nc : ncols) {
                native_quantize_q8_1(xf, x, s.n_in, nc, st);
                CK(cudaStreamSynchronize(st));
                cudaGraph_t g; cudaGraphExec_t ge;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                for (int i = 0; i < graph_n; ++i) native_mmvq(t.id, w[i % copies], x, y, s.n_in, s.n_out, nc, st);
                CK(cudaStreamEndCapture(st, &g));
                CK(cudaGraphInstantiate(&ge, g, 0));
                cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
                for (int i = 0; i < 3; ++i) CK(cudaGraphLaunch(ge, st));
                CK(cudaStreamSynchronize(st));
                std::vector<float> ms;
                for (int r = 0; r < reps; ++r) {
                    CK(cudaEventRecord(e0, st)); CK(cudaGraphLaunch(ge, st)); CK(cudaEventRecord(e1, st)); CK(cudaEventSynchronize(e1));
                    float m; CK(cudaEventElapsedTime(&m, e0, e1)); ms.push_back(m);
                }
                std::sort(ms.begin(), ms.end());
                const double us = ms[ms.size() / 2] * 1000.0 / graph_n;
                std::printf("%-8s %-8s %5d %9.2f %9.1f %7.2fMB\n", t.name, s.name, nc, us, double(wbytes) / (us * 1e3), double(wbytes) / 1e6);
                if (verify && nc > 1) {
                    const size_t xs = native_q8_1_bytes(s.n_in, 1);
                    std::vector<float> ym(size_t(nc) * s.n_out), y1(s.n_out);
                    native_mmvq(t.id, w[0], x, y, s.n_in, s.n_out, nc, st);
                    CK(cudaStreamSynchronize(st));
                    CK(cudaMemcpy(ym.data(), y, ym.size() * sizeof(float), cudaMemcpyDeviceToHost));
                    size_t bad = 0;
                    for (int c = 0; c < nc; ++c) {
                        native_mmvq(t.id, w[0], static_cast<const char*>(x) + c * xs, y, s.n_in, s.n_out, 1, st);
                        CK(cudaStreamSynchronize(st));
                        CK(cudaMemcpy(y1.data(), y, y1.size() * sizeof(float), cudaMemcpyDeviceToHost));
                        for (int r = 0; r < s.n_out; ++r) if (std::memcmp(&y1[r], &ym[size_t(c) * s.n_out + r], 4) != 0) ++bad;
                    }
                    std::printf("   verify ncols=%d: %zu of %zu outputs differ from the single-column call (%s)\n", nc, bad, size_t(nc) * s.n_out, bad ? "NOT bit-identical" : "bit-identical");
                }
                CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            }
            for (auto p : w) CK(cudaFree(p));
            CK(cudaFree(x)); CK(cudaFree(y)); CK(cudaFree(xf));
        }
    }
    return 0;
}
