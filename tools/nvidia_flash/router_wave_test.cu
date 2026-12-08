#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "../port/flash_hip/dense_decode.h"

namespace starlight::flash_next {
bool router_topk_exact(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, void* stream, std::int32_t* ids_host, std::int32_t ids_tag, int fence);
}

namespace starlight::flash_next::k {
namespace {
__global__ void fault_ulp_k(float* w, int T, int K) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T) reinterpret_cast<unsigned*>(w)[static_cast<std::size_t>(t) * K] ^= 1u;
}
}
bool router_topk_wave(const float* logits, std::int32_t* ids, float* w, int T, int n_exp, int K, hipStream_t s, std::int32_t* ids_host, std::int32_t ids_tag, bool) {
    if (!starlight::flash_next::router_topk_exact(logits, ids, w, T, n_exp, K, s, ids_host, ids_tag, 1)) return false;
    fault_ulp_k<<<(T + 127) / 128, 128, 0, s>>>(w, T, K);
    return true;
}
}

#define main router_wave_shared_main
#include "../port/flash_hip/router_wave_test.cpp"
#undef main

static int mode3_cells() {
    hipStream_t st;
    CK(hipStreamCreate(&st));
    const int NE = 512, K = 10;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.f, 1.f);
    int cells = 0, bad_cells = 0;
    for (int T : {1, 2, 5, 8, 9, 64, 1024}) {
        for (int shape = 0; shape < 2; ++shape) {
            std::vector<float> lg(std::size_t(T) * NE);
            for (auto& v : lg) {
                v = nd(rng) * 2.f;
                if (shape) v = std::round(v * 4.f) * 0.25f;
            }
            const std::size_t n = std::size_t(T) * K;
            auto* d_l = dalloc<float>(lg.size());
            CK(hipMemcpy(d_l, lg.data(), lg.size() * 4, hipMemcpyHostToDevice));
            auto *d_i0 = dalloc<std::int32_t>(n), *d_i1 = dalloc<std::int32_t>(n);
            auto *d_w0 = dalloc<float>(n), *d_w1 = dalloc<float>(n);
            std::int32_t *hp0 = nullptr, *hp1 = nullptr, *hd0 = nullptr, *hd1 = nullptr;
            CK(hipHostMalloc(reinterpret_cast<void**>(&hp0), n * 4, hipHostMallocMapped));
            CK(hipHostMalloc(reinterpret_cast<void**>(&hp1), n * 4, hipHostMallocMapped));
            CK(hipHostGetDevicePointer(reinterpret_cast<void**>(&hd0), hp0, 0));
            CK(hipHostGetDevicePointer(reinterpret_cast<void**>(&hd1), hp1, 0));
            for (std::size_t i = 0; i < n; ++i) hp0[i] = hp1[i] = (0x2A5 << 12) | 0x1F;
            const std::int32_t tag = 0x5A5A5 << 12;
            nf::k::router_topk(d_l, d_i0, d_w0, T, NE, K, st, hd0, tag);
            const bool ran = nf::router_topk_exact(d_l, d_i1, d_w1, T, NE, K, st, hd1, tag, 3);
            CK(hipStreamSynchronize(st));
            std::vector<std::int32_t> i0(n), i1(n);
            std::vector<float> w0(n), w1(n);
            CK(hipMemcpy(i0.data(), d_i0, n * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(i1.data(), d_i1, n * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(w0.data(), d_w0, n * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(w1.data(), d_w1, n * 4, hipMemcpyDeviceToHost));
            long long ci = 0, cw = 0, ch = 0;
            for (std::size_t i = 0; i < n; ++i) {
                ci += i0[i] != i1[i];
                cw += std::memcmp(&w0[i], &w1[i], 4) != 0;
                ch += hp1[i] != (i1[i] | tag) || hp1[i] != hp0[i];
            }
            ++cells;
            if (!ran || ci || cw || ch) ++bad_cells;
            std::printf("  mode 3, T=%-5d shape %d: ids differ %lld, weight bits differ %lld, mirror words wrong %lld%s\n", T, shape, ci, cw, ch, ran ? "" : "  (kernel refused)");
            hipFree(d_l); hipFree(d_i0); hipFree(d_i1); hipFree(d_w0); hipFree(d_w1); hipHostFree(hp0); hipHostFree(hp1);
        }
    }
    std::printf("mode 3: %d / %d cells bit-identical\n", cells - bad_cells, cells);
    return bad_cells;
}

int main(int argc, char** argv) {
    const int rc = router_wave_shared_main(argc, argv);
    const int bad3 = mode3_cells();
    const bool ok = rc == 0 && bad3 == 0;
    std::printf("VERDICT %s: shared cells %s, mode 3 %s\n", ok ? "GREEN" : "RED", rc == 0 ? "GREEN" : "RED", bad3 == 0 ? "GREEN" : "RED");
    return ok ? 0 : 1;
}
