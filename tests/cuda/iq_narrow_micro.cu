#include "ops/linear/iq/iq_gemv.cuh"
#include "ops/linear/iq/iq_mma.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace starlight::ops::detail::iq;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        const cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) { std::printf("CUDA error %s at line %d\n", cudaGetErrorString(e_), __LINE__); return 1; } \
    } while (0)

__global__ void fill_bytes(std::uint8_t* p, std::size_t n, std::uint32_t seed) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U + seed;
        h ^= h >> 15; h *= 2246822519U; h ^= h >> 13; h *= 3266489917U; h ^= h >> 16;
        p[i] = static_cast<std::uint8_t>(h);
    }
}
__global__ void fix_scales(std::uint8_t* p, std::size_t nblocks, int bs) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < nblocks; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        p[i * bs] = 0x00; p[i * bs + 1] = 0x3C;
    }
}
__global__ void fill_bf16(std::uint16_t* p, std::size_t n) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U;
        h ^= h >> 15; h *= 2246822519U; h ^= h >> 13;
        const float v = (static_cast<int>(h & 0xFFFFU) - 32768) * (1.0f / 16384.0f);
        p[i] = static_cast<std::uint16_t>(__float_as_uint(v) >> 16);
    }
}

static bool g_pair = false;

static int run(int fmt_arg, int N, int K, int T, int iters) {
    const bool swi = fmt_arg >= 10;
    const int fmt  = swi ? fmt_arg - 10 : fmt_arg;
    const int NW   = swi ? 2 * N : N;
    const int bs = block_bytes(fmt);
    const std::size_t wbytes = static_cast<std::size_t>(NW) * (K / 256) * bs;
    const int copies = static_cast<int>((std::size_t{400} << 20) / wbytes + 1);
    std::vector<std::uint8_t*> w(copies);
    for (int c = 0; c < copies; ++c) {
        CK(cudaMalloc(&w[c], wbytes));
        fill_bytes<<<1024, 256>>>(w[c], wbytes, 17 + c);
        fix_scales<<<1024, 256>>>(w[c], static_cast<std::size_t>(NW) * (K / 256), bs);
    }
    std::uint16_t *x = nullptr, *out = nullptr;
    std::uint8_t *act_m = nullptr, *act_g = nullptr;
    CK(cudaMalloc(&x, static_cast<std::size_t>(T) * K * 2));
    CK(cudaMalloc(&out, static_cast<std::size_t>(T) * N * 2));
    CK(cudaMalloc(&act_m, mma_act_bytes(64, K)));
    CK(cudaMalloc(&act_g, act_scratch_bytes(8, K)));
    fill_bf16<<<256, 256>>>(x, static_cast<std::size_t>(T) * K);
    CK(cudaDeviceSynchronize());
    int sms = 0, mclk = 0, bus = 0;
    CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
    CK(cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, 0));
    CK(cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, 0));
    const double peak_attr = 2.0 * mclk * 1e3 * (bus / 8.0) / 1e9;
    const double peak = sms <= 40 ? 448.0 : 896.0;
    mma_configure_all();

    auto bench = [&](const char* name, auto&& launch) -> double {
        for (int i = 0; i < copies + 2; ++i) { launch(i); }
        CK(cudaDeviceSynchronize());
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0));
        for (int i = 0; i < iters; ++i) { launch(i); }
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        CK(cudaGetLastError());
        const double us = ms * 1000.0 / iters;
        const double gbs = static_cast<double>(wbytes) / (us * 1e-6) / 1e9;
        std::printf("%-8s fmt=%d N=%d K=%d T=%d : %8.2f us  %6.1f GB/s  (%5.1f %% of %.0f)   [%d SMs, %.1f MB weights]\n", name, fmt_arg, N, K, T, us, gbs, 100.0 * gbs / peak, peak, sms,
                    wbytes / 1e6);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        return us;
    };

    if (mma_supported(fmt, N, K, T)) {
        const int tp = mma_tokpad(T);
        launch_quantize_mma(x, act_m, K, T, tp, false, 16, fmt, nullptr);
        CK(cudaDeviceSynchronize());
        const MmaShape sh = mma_shape(fmt, swi ? 2 : 1, N >> 4, tp / 8);
        std::printf("matrix path block shape: %d warps, K split %d  -> grid %d blocks\n", sh.warps, sh.ks, ((N >> 4) + sh.warps / sh.ks - 1) / (sh.warps / sh.ks));
        if (swi) {
            bench("mma", [&](int i) { launch_mma<2>(fmt, tp, w[i % copies], act_m, N, K, T, SwigluMmaEpilogue{out, N}, nullptr); });
        } else {
            bench("mma", [&](int i) { launch_mma<1>(fmt, tp, w[i % copies], act_m, N, K, T, StoreEpilogue{out, N}, nullptr); });
        }
    }
    if (T <= 8) {
        const int tp = pad_columns(T);
        launch_quantize(x, act_g, K, T, tp, false, 16, nullptr);
        CK(cudaDeviceSynchronize());
        if (swi) {
            bench("gemv", [&](int i) { launch_swiglu(fmt, tp, T, w[i % copies], act_g, N, K, sms, out, nullptr); });
        } else {
            bench("gemv", [&](int i) { launch_gemv(fmt, tp, T, w[i % copies], act_g, N, K, sms, StoreEpilogue{out, N}, nullptr); });
        }
    }
    if (g_pair && !swi && mma_supported(fmt, N, K, T)) {
        const int tp = mma_tokpad(T);
        const int npairs = copies < 32 ? copies : 32;
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        cudaGraph_t g;
        cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int j = 0; j < npairs; ++j) {
            launch_quantize_mma(x, act_m, K, T, tp, false, 16, fmt, st);
            launch_mma<1>(fmt, tp, w[j], act_m, N, K, T, StoreEpilogue{out, N}, st);
        }
        CK(cudaStreamEndCapture(st, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 4; ++i) { CK(cudaGraphLaunch(ge, st)); }
        CK(cudaStreamSynchronize(st));
        const int reps = (iters / npairs) > 4 ? (iters / npairs) : 4;
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaEventRecord(e0, st));
        for (int i = 0; i < reps; ++i) { CK(cudaGraphLaunch(ge, st)); }
        CK(cudaEventRecord(e1, st));
        CK(cudaEventSynchronize(e1));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        CK(cudaGetLastError());
        const double us = ms * 1000.0 / (static_cast<double>(reps) * npairs);
        std::printf("%-8s fmt=%d N=%d K=%d T=%d : %8.2f us per quantize + matrix pair (graph of %d pairs x %d)   [%d SMs]\n", "pair", fmt_arg, N, K, T, us, npairs, reps, sms);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(st));
    }
    (void)peak_attr;
    for (int c = 0; c < copies; ++c) { CK(cudaFree(w[c])); }
    CK(cudaFree(x)); CK(cudaFree(out)); CK(cudaFree(act_m)); CK(cudaFree(act_g));
    return 0;
}

int main(int argc, char** argv) {
    int iters = 400, i = 1;
    if (i < argc && std::string(argv[i]) == "--iters" && i + 1 < argc) { iters = std::atoi(argv[i + 1]); i += 2; }
    if (i < argc && std::string(argv[i]) == "--pair") { g_pair = true; i += 1; }
    if (argc - i < 4 || (argc - i) % 4 != 0) { std::printf("usage: iq_narrow_micro [--iters N] [--pair] FMT N K T [FMT N K T ...]\n"); return 2; }
    for (; i + 3 < argc; i += 4) {
        if (run(std::atoi(argv[i]), std::atoi(argv[i + 1]), std::atoi(argv[i + 2]), std::atoi(argv[i + 3]), iters) != 0) { return 1; }
    }
    return 0;
}
