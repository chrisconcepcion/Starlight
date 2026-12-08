#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

namespace {

namespace detail = starlight::ops::detail;

using PairC16 = detail::Q3MmaR64C16S2W4;
using PairC16W8 = detail::Q3RowSplitMmaGemmSchedule<64, 16, 16, 8, 2, 6,
                                                    detail::Q3FragmentPipeline::PingPong,
                                                    starlight::ops::Cache::ca>;
struct Q3NoDecodeAtom {
    static __device__ __forceinline__ __nv_bfloat162 decode_pair(
        const std::uint8_t*, const std::uint8_t*, std::int64_t, int) {
        return __floats2bfloat162_rn(0.f, 1.f);
    }
};
using PairC16NoDecode = detail::Q3RowSplitMmaGemmSchedule<
    64, 16, 16, 16, 2, 12, detail::Q3FragmentPipeline::PingPong, starlight::ops::Cache::ca,
    starlight::ops::Cache::ca, 24, Q3NoDecodeAtom>;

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

template <class Call>
float isolated_kernel_us(const Call& call, int reps) {
    cudaEvent_t beg, end;
    cudaEventCreate(&beg);
    cudaEventCreate(&end);
    for (int i = 0; i < 10; ++i) { call(); }
    cudaDeviceSynchronize();
    float total = 0.f;
    for (int i = 0; i < reps; ++i) {
        cudaEventRecord(beg);
        call();
        cudaEventRecord(end);
        cudaEventSynchronize(end);
        float ms = 0.f;
        cudaEventElapsedTime(&ms, beg, end);
        total += ms * 1e3f;
    }
    cudaEventDestroy(beg);
    cudaEventDestroy(end);
    return total / reps;
}

template <class Schedule, bool Full>
void direct_launch(const __nv_bfloat16* x, const std::uint8_t* codes,
                   const std::uint16_t* scales, __nv_bfloat16* out, int rows, int k, int cols,
                   int grid_x, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>(grid_x),
                    static_cast<unsigned>((cols + Schedule::kBlockCols - 1) / Schedule::kBlockCols),
                    1u);
    detail::q3_rowsplit_gemm_mma_kernel<Schedule, Full, detail::Q3MmaEpilogue::Store>
        <<<grid, Schedule::kThreads, 0, s>>>(x, codes, scales, nullptr, out,
                                             static_cast<std::int32_t>(rows),
                                             static_cast<std::int32_t>(k),
                                             static_cast<std::int32_t>(cols),
                                             static_cast<std::int32_t>(k));
}

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    const int ns[] = {2048, 3072, 6144};

    for (int n : ns) {
        Bufs bufs(n, 5120, 4);
        const auto* xp = static_cast<const __nv_bfloat16*>(bufs.x);
        const auto* codes = static_cast<const std::uint8_t*>(bufs.w);
        const auto* scales = static_cast<const std::uint16_t*>(static_cast<const void*>(
            codes + (static_cast<std::size_t>(n) * 5120 / 64) * 24));
        auto* op = static_cast<__nv_bfloat16*>(bufs.o);
        const int ctas = n / 64;

        const float e3 = steady_us(
            [&] { direct_launch<PairC16, false>(xp, codes, scales, op, 64, 5120, 4, 1, 0); },
            200);
        const float e3i = isolated_kernel_us(
            [&] { direct_launch<PairC16, false>(xp, codes, scales, op, 64, 5120, 4, 1, 0); },
            30);
        const float e4 = steady_us(
            [&] {
                direct_launch<PairC16NoDecode, false>(xp, codes, scales, op, n, 5120, 4, ctas, 0);
            },
            200);
        const float e4b = steady_us(
            [&] {
                direct_launch<PairC16NoDecode, false>(xp, codes, scales, op, 64, 5120, 4, 1, 0);
            },
            200);
        const float full_steady = steady_us(
            [&] { direct_launch<PairC16, false>(xp, codes, scales, op, n, 5120, 4, ctas, 0); },
            200);
        const float full_iso = isolated_kernel_us(
            [&] { direct_launch<PairC16, false>(xp, codes, scales, op, n, 5120, 4, ctas, 0); },
            30);
        const float e6 = steady_us(
            [&] { direct_launch<PairC16W8, false>(xp, codes, scales, op, n, 5120, 4, ctas, 0); },
            200);
        std::printf(
            "RESULT n=%d ctas=%d full_steady=%.2f full_iso=%.2f solo1cta=%.2f "
            "solo1cta_iso=%.2f nodecode=%.2f nodecode_1cta=%.2f w8=%.2f\n",
            n, ctas, full_steady, full_iso, e3, e3i, e4, e4b, e6);
        std::fflush(stdout);
    }

    const int ns5[] = {2048, 4096, 8192, 16384};
    for (int n : ns5) {
        Bufs bufs(n, 5120, 4);
        const auto* xp = static_cast<const __nv_bfloat16*>(bufs.x);
        const auto* codes = static_cast<const std::uint8_t*>(bufs.w);
        const auto* scales = static_cast<const std::uint16_t*>(static_cast<const void*>(
            codes + (static_cast<std::size_t>(n) * 5120 / 64) * 24));
        auto* op = static_cast<__nv_bfloat16*>(bufs.o);
        const int ctas = n / 64;
        const float t = steady_us(
            [&] { direct_launch<PairC16, false>(xp, codes, scales, op, n, 5120, 4, ctas, 0); },
            100);
        std::printf("RESULT E5 n=%d ctas=%d steady=%.2f us_per_cta=%.3f\n", n, ctas, t,
                    t * 1000.f / ctas);
        std::fflush(stdout);
    }
    std::printf("DONE\n");
    return 0;
}
