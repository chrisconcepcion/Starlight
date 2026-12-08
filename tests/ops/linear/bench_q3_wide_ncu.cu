#include "ops/linear/q3/q3_rowsplit_gemm_mma.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

namespace detail = starlight::ops::detail;

using WideCG = detail::Q3MmaR64C32S2W4CG;
using WideCGPRMT = detail::Q3MmaR64C32S2W4CGPRMT;

constexpr int kRows = 5120;
constexpr int kK = 17408;
constexpr int kT = 4;
constexpr int kNBuf = 4;
constexpr int kLaunchesPerArm = 6;

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("DEV %s cc=%d.%d SMs=%d L2=%.1f MiB smem/SM=%zu smem-optin/block=%zu "
                "smem-static-block=%zu regs/SM=%d warp-slots/SM=%d maxThr/SM=%d\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1 << 20),
                prop.sharedMemPerMultiprocessor, prop.sharedMemPerBlockOptin,
                prop.sharedMemPerBlock, prop.regsPerMultiprocessor,
                prop.maxThreadsPerMultiProcessor / 32, prop.maxThreadsPerMultiProcessor);
    std::printf("ARMS CG(smem=%d) CGPRMT(smem=%d) shape=%dx%d T=%d NBUF=%d launches/arm=%d\n",
                WideCG::kSharedBytes, WideCGPRMT::kSharedBytes, kRows, kK, kT, kNBuf,
                kLaunchesPerArm);
    std::fflush(stdout);

    std::mt19937 rng(314159u);
    const std::size_t groups = static_cast<std::size_t>(kRows) * (kK / 64);
    const std::size_t wsize = groups * 24 + groups * 2 + 256;

    std::vector<void*> wbufs(kNBuf, nullptr);
    std::vector<std::uint8_t> codes(groups * 24);
    std::vector<std::uint16_t> scales(groups);
    for (int b = 0; b < kNBuf; ++b) {
        if (cudaMalloc(&wbufs[b], wsize) != cudaSuccess) {
            std::printf("OOM weight buffer %d/%d (allocator is the gate)\n", b, kNBuf);
            return 1;
        }
        for (auto& byte : codes) { byte = static_cast<std::uint8_t>(rng()); }
        for (auto& s : scales) {
            const float f = 0.001f + 0.999f * (static_cast<float>(rng() % 10000) / 10000.f);
            s = __half_as_ushort(__float2half_rn(f));
        }
        cudaMemcpy(wbufs[b], codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(static_cast<std::uint8_t*>(wbufs[b]) + codes.size(), scales.data(),
                   scales.size() * 2, cudaMemcpyHostToDevice);
    }

    void* x = nullptr;
    void* o = nullptr;
    std::vector<__nv_bfloat16> xh(static_cast<std::size_t>(kK) * kT);
    for (auto& v : xh) {
        v = __float2bfloat16_rn(-1.f + 2.f * (static_cast<float>(rng() % 20001) / 10000.f));
    }
    if (cudaMalloc(&x, xh.size() * 2) != cudaSuccess) { std::printf("OOM x\n"); return 1; }
    if (cudaMalloc(&o, static_cast<std::size_t>(kRows) * kT * 2) != cudaSuccess) {
        std::printf("OOM o\n"); return 1;
    }
    cudaMemcpy(x, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice);
    const auto* xp = static_cast<const __nv_bfloat16*>(x);

    const dim3 grid(static_cast<unsigned>(kRows / 64), 1u, 1u);
    std::printf("GRID %u CTAs x %d thr (shape %dx%d, k_tiles=%d)\n", grid.x, WideCGPRMT::kThreads,
                kRows, kK, kK / 64);
    std::fflush(stdout);

    for (int rep = 0; rep < kLaunchesPerArm; ++rep) {
        for (int which = 0; which < 2; ++which) {
            void* w = wbufs[rep % kNBuf];
            if (which == 0) {
                detail::q3_rowsplit_gemm_mma_kernel<WideCG, false, detail::Q3MmaEpilogue::Store>
                    <<<grid, WideCG::kThreads, 0, 0>>>(
                        xp, static_cast<const std::uint8_t*>(w),
                        reinterpret_cast<const std::uint16_t*>(
                            static_cast<const std::uint8_t*>(w) + groups * 24),
                        nullptr, static_cast<__nv_bfloat16*>(o), kRows, kK, kT, kK);
            } else {
                detail::q3_rowsplit_gemm_mma_kernel<WideCGPRMT, false,
                                                    detail::Q3MmaEpilogue::Store>
                    <<<grid, WideCGPRMT::kThreads, 0, 0>>>(
                        xp, static_cast<const std::uint8_t*>(w),
                        reinterpret_cast<const std::uint16_t*>(
                            static_cast<const std::uint8_t*>(w) + groups * 24),
                        nullptr, static_cast<__nv_bfloat16*>(o), kRows, kK, kT, kK);
            }
            if (cudaGetLastError() != cudaSuccess) {
                std::printf("RED launch error rep=%d arm=%d: %s\n", rep, which,
                            cudaGetErrorString(cudaGetLastError()));
                return 1;
            }
        }
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("RED sync error %s\n", cudaGetErrorString(cudaGetLastError()));
        return 1;
    }
    std::printf("DONE bench_q3_wide_ncu (%d launches x 2 arms, all clean)\n",
                kLaunchesPerArm);
    for (void* w : wbufs) { cudaFree(w); }
    cudaFree(x);
    cudaFree(o);
    return 0;
}
