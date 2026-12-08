#include "core/device.h"
#include "core/tensor.h"
#include "ops/linear/q3/q3_rowsplit_gemv.cuh"
#include "ops/linear/q3/q3_rowsplit_gemv_pipe.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

using namespace starlight;
namespace detail = starlight::ops::detail;

constexpr int kIters = 200;

template <int kN, int kK>
float time_arm(const __nv_bfloat16* x, const std::uint8_t* codes, const std::uint16_t* scales,
               __nv_bfloat16* out, int arm , int iters) {
    cudaEvent_t beg, end;
    cudaEventCreate(&beg);
    cudaEventCreate(&end);
    for (int i = 0; i < 20; ++i) {
        if (arm == 0) { detail::q3_rowsplit_gemv_launch_kernel<kN, kK, false>(x, codes, scales, out, 0); }
        else { detail::q3_rowsplit_gemv_pipe_launch<kN, kK, false>(x, codes, scales, out, 0); }
    }
    cudaDeviceSynchronize();
    cudaEventRecord(beg);
    for (int i = 0; i < iters; ++i) {
        if (arm == 0) { detail::q3_rowsplit_gemv_launch_kernel<kN, kK, false>(x, codes, scales, out, 0); }
        else { detail::q3_rowsplit_gemv_pipe_launch<kN, kK, false>(x, codes, scales, out, 0); }
    }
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
    struct Case { int k; };
    const Case cases[] = {{6144}, {3072}, {17408}, {8704}};
    constexpr int kN = 5120;
    const std::size_t groups = static_cast<std::size_t>(kN) * 17408 / 64;
    std::vector<std::uint8_t> payload(groups * 24 + groups * 2 + 256, 0x5A);
    void* wmem = nullptr;
    if (cudaMalloc(&wmem, payload.size()) != cudaSuccess) { return 1; }
    cudaMemcpy(wmem, payload.data(), payload.size(), cudaMemcpyHostToDevice);
    void* xmem = nullptr;
    if (cudaMalloc(&xmem, static_cast<std::size_t>(17408) * 2) != cudaSuccess) { return 1; }
    cudaMemset(xmem, 0x3C, 17408 * 2);
    void* omem = nullptr;
    if (cudaMalloc(&omem, static_cast<std::size_t>(kN) * 2) != cudaSuccess) { return 1; }
    const auto* xp = static_cast<const __nv_bfloat16*>(xmem);
    const auto* codes = static_cast<const std::uint8_t*>(wmem);
    const auto* scales = reinterpret_cast<const std::uint16_t*>(static_cast<std::uint8_t*>(wmem) + groups * 24);
    auto* out = static_cast<__nv_bfloat16*>(omem);

    std::printf("T=1 GEMV decode, kN=%d (us/call, %d iters)\n", kN, kIters);
    for (const Case& c : cases) {
        const std::size_t g = static_cast<std::size_t>(kN) * c.k / 64;
        (void)g;
        setenv("STARLIGHT_Q3_GEMV_PIPE", "0", 1);
        unsetenv("STARLIGHT_Q3_GEMV_T2");
        const float plain = time_arm<kN, 6144>(xp, codes, scales, out, 0, kIters);
        (void)plain;
        float p{}, pi{}, t2{};
#define CASE(KK)                                                                            \
        do {                                                                                \
            setenv("STARLIGHT_Q3_GEMV_PIPE", "0", 1); unsetenv("STARLIGHT_Q3_GEMV_T2");           \
            p = time_arm<kN, KK>(xp, codes, scales, out, 0, kIters);                        \
            setenv("STARLIGHT_Q3_GEMV_PIPE", "1", 1); unsetenv("STARLIGHT_Q3_GEMV_T2");           \
            pi = time_arm<kN, KK>(xp, codes, scales, out, 1, kIters);                       \
            setenv("STARLIGHT_Q3_GEMV_PIPE", "1", 1); setenv("STARLIGHT_Q3_GEMV_T2", "1", 1);     \
            t2 = time_arm<kN, KK>(xp, codes, scales, out, 1, kIters);                       \
        } while (0)
        if (c.k == 6144) { CASE(6144); }
        else if (c.k == 3072) { CASE(3072); }
        else if (c.k == 17408) { CASE(17408); }
        else { CASE(8704); }
#undef CASE
        unsetenv("STARLIGHT_Q3_GEMV_PIPE");
        unsetenv("STARLIGHT_Q3_GEMV_T2");
        std::printf("RESULT k=%d plain=%.2fus pipe=%.2fus pipe+T2=%.2fus  pipe_gain=%.1f%% t2_vs_plain=%.1f%%\n",
                    c.k, p, pi, t2, (p - pi) / p * 100, (p - t2) / p * 100);
    }

    {
        constexpr int kN2 = 12288;
        constexpr int kK2 = 5120;
        const std::size_t groups2 = static_cast<std::size_t>(kN2) * 6144 / 64;
        std::vector<std::uint8_t> payload2(groups2 * 24 + groups2 * 2 + 256, 0x5A);
        void* wmem2 = nullptr;
        if (cudaMalloc(&wmem2, payload2.size()) != cudaSuccess) { return 1; }
        cudaMemcpy(wmem2, payload2.data(), payload2.size(), cudaMemcpyHostToDevice);
        void* omem2 = nullptr;
        if (cudaMalloc(&omem2, static_cast<std::size_t>(kN2) * 2) != cudaSuccess) { return 1; }
        const auto* codes2 = static_cast<const std::uint8_t*>(wmem2);
        const auto* scales2 = reinterpret_cast<const std::uint16_t*>(
            static_cast<std::uint8_t*>(wmem2) + groups2 * 24);
        auto* out2 = static_cast<__nv_bfloat16*>(omem2);
        std::printf("T=1 GEMV decode, kN=%d (us/call, %d iters)\n", kN2, kIters);
        setenv("STARLIGHT_Q3_GEMV_PIPE", "0", 1);
        unsetenv("STARLIGHT_Q3_GEMV_T2");
        const float p12288 = time_arm<kN2, kK2>(xp, codes2, scales2, out2, 0, kIters);
        setenv("STARLIGHT_Q3_GEMV_PIPE", "1", 1);
        unsetenv("STARLIGHT_Q3_GEMV_T2");
        const float pi12288 = time_arm<kN2, kK2>(xp, codes2, scales2, out2, 1, kIters);
        setenv("STARLIGHT_Q3_GEMV_PIPE", "1", 1);
        setenv("STARLIGHT_Q3_GEMV_T2", "1", 1);
        const float t212288 = time_arm<kN2, kK2>(xp, codes2, scales2, out2, 1, kIters);
        unsetenv("STARLIGHT_Q3_GEMV_PIPE");
        unsetenv("STARLIGHT_Q3_GEMV_T2");
        std::printf("RESULT k=%d plain=%.2fus pipe=%.2fus pipe+T2=%.2fus  pipe_gain=%.1f%% t2_vs_plain=%.1f%%\n",
                    kK2, p12288, pi12288, t212288,
                    (p12288 - pi12288) / p12288 * 100, (p12288 - t212288) / p12288 * 100);
        cudaFree(wmem2);
        cudaFree(omem2);
    }
    return 0;
}
