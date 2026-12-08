#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

namespace detail = starlight::ops::detail;
using PairC16 = detail::Q3MmaR64C16S2W4;

struct Bufs {
    void* w = nullptr;
    void* x = nullptr;
    void* o = nullptr;
    Bufs(int n, int k, int t) {
        const std::size_t groups = static_cast<std::size_t>(n) * k / 64;
        const std::size_t wsize = groups * 24 + groups * 2 + 256;
        if (cudaMalloc(&w, wsize) != cudaSuccess) { std::printf("OOM w\n"); std::exit(1); }
        if (cudaMalloc(&x, static_cast<std::size_t>(k) * t * 2) != cudaSuccess) {
            std::printf("OOM x\n"); std::exit(1);
        }
        if (cudaMalloc(&o, static_cast<std::size_t>(n) * t * 2) != cudaSuccess) {
            std::printf("OOM o\n"); std::exit(1);
        }
        cudaMemset(w, 0x5A, wsize);
        cudaMemset(x, 0x3C, static_cast<std::size_t>(k) * t * 2);
    }
    ~Bufs() { cudaFree(w); cudaFree(x); cudaFree(o); }
};

template <class Call>
float steady_us(const Call& call, int iters) {
    for (int i = 0; i < 20; ++i) { call(); }
    cudaDeviceSynchronize();
    cudaEvent_t beg, end;
    cudaEventCreate(&beg);
    cudaEventCreate(&end);
    cudaEventRecord(beg);
    for (int i = 0; i < iters; ++i) { call(); }
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, beg, end);
    cudaEventDestroy(beg);
    cudaEventDestroy(end);
    return ms / iters * 1e3f;
}

void probe(int rows, int k, int grid_x, const char* tag) {
    Bufs bufs(rows, k, 4);
    const auto* xp = static_cast<const __nv_bfloat16*>(bufs.x);
    const auto* codes = static_cast<const std::uint8_t*>(bufs.w);
    const auto* scales = static_cast<const std::uint16_t*>(static_cast<const void*>(
        codes + (static_cast<std::size_t>(rows) * k / 64) * 24));
    auto* op = static_cast<__nv_bfloat16*>(bufs.o);
    const float t = steady_us(
        [&] {
            const dim3 grid(static_cast<unsigned>(grid_x), 1u, 1u);
            detail::q3_rowsplit_gemm_mma_kernel<PairC16, false, detail::Q3MmaEpilogue::Store>
                <<<grid, PairC16::kThreads, 0, 0>>>(
                    xp, codes, scales, nullptr, op, static_cast<std::int32_t>(rows),
                    static_cast<std::int32_t>(k), 4, static_cast<std::int32_t>(k));
        },
        150);
    std::printf("RESULT %s rows=%d k=%d grid=%d steady=%.2f\n", tag, rows, k, grid_x, t);
    std::fflush(stdout);
}

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    probe(2048, 2560, 32, "P1_n2048_ks2");
    probe(3072, 2560, 48, "P2_n3072_ks2");
    probe(6144, 2560, 96, "P3_n6144_ks2_ctas96");
    probe(6144, 2560, 192, "P4_n6144_ks2_ctas192");
    probe(2048, 1280, 128, "P5_n2048_ks4");
    probe(3072, 1280, 192, "P6_n3072_ks4");
    probe(2048, 2560, 64, "P7_n2048_ks2_ctas64");
    probe(3072, 2560, 96, "P8_n3072_ks2_ctas96");
    probe(6144, 1280, 384, "P9_n6144_ks4_ctas384");
    probe(6144, 640, 768, "P10_n6144_ks8_ctas768");
    std::printf("DONE\n");
    return 0;
}
