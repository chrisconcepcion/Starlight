#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"
#include "ops/linear/q3/q3_rowsplit_gemm_pair_ksplit.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

namespace detail = starlight::ops::detail;
using PairC16 = detail::Q3MmaR64C16S2W4;
using KSplit = detail::Q3PairKSplitSchedule;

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

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    const int ns[] = {2048, 3072, 6144};
    int go_shapes = 0;
    for (int n : ns) {
        Bufs bufs(n, 5120, 4);
        const auto* xp = static_cast<const __nv_bfloat16*>(bufs.x);
        const auto* codes = static_cast<const std::uint8_t*>(bufs.w);
        const auto* scales = static_cast<const std::uint16_t*>(static_cast<const void*>(
            codes + (static_cast<std::size_t>(n) * 5120 / 64) * 24));
        auto* op = static_cast<__nv_bfloat16*>(bufs.o);
        const int ctas = n / 64;
        const float c16 = steady_us(
            [&] {
                const dim3 grid(static_cast<unsigned>(ctas), 1u, 1u);
                detail::q3_rowsplit_gemm_mma_kernel<PairC16, false, detail::Q3MmaEpilogue::Store>
                    <<<grid, PairC16::kThreads, 0, 0>>>(xp, codes, scales, nullptr, op, n, 5120,
                                                        4, 5120);
            },
            200);
        const float ksp = steady_us(
            [&] {
                const dim3 grid(static_cast<unsigned>(ctas), 1u, 1u);
                detail::q3_rowsplit_gemm_pair_ksplit_kernel<KSplit>
                    <<<grid, KSplit::kThreads, 0, 0>>>(xp, codes, scales, op, n, 5120, 4, 5120);
            },
            200);
        const float cut = (c16 - ksp) / c16 * 100.f;
        if (cut >= 20.f) { ++go_shapes; }
        std::printf("RESULT n=%d k=5120 T=4 c16=%.2fus ksplit=%.2fus cut=%.1f%%\n", n, c16, ksp,
                    cut);
        std::fflush(stdout);
    }
    std::printf("GO-GATE (>=20%% cut at >=2 of 3 shapes): %s (%d shapes met)\n",
                go_shapes >= 2 ? "GO" : "NO-GO", go_shapes);
    return 0;
}
