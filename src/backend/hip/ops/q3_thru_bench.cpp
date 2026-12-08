#include "backend/hip/ops/q4g64_gemv.h"
#include "backend/hip/ops/qlow_g64_gemv.h"
#include "core/device.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
template <typename F>
float time_us(F&& fn, hipStream_t st, int iters = 40) {
    for (int i = 0; i < 8; ++i) fn(st);
    hipEvent_t a, b;
    hipEventCreate(&a);
    hipEventCreate(&b);
    hipEventRecord(a, st);
    for (int i = 0; i < iters; ++i) fn(st);
    hipEventRecord(b, st);
    hipEventSynchronize(b);
    float ms = 0.f;
    hipEventElapsedTime(&ms, a, b);
    hipEventDestroy(a);
    hipEventDestroy(b);
    return ms * 1000.f / iters;
}
}

int main(int argc, char** argv) {
    const int n_rows = std::getenv("ROWS") ? std::atoi(std::getenv("ROWS")) : 34816;
    const int kK = std::getenv("KK") ? std::atoi(std::getenv("KK")) : 5120;
    const int tokens = std::getenv("TT") ? std::atoi(std::getenv("TT")) : 16;
    hipStream_t st;
    STARLIGHT_GPU_CHECK(hipStreamCreate(&st));

    const std::int64_t groups = kK / 64;
    const std::int64_t q4_cb = static_cast<std::int64_t>(n_rows) * groups * 32;
    const std::int64_t sb = static_cast<std::int64_t>(n_rows) * groups * 2;
    const std::int64_t q3_cb = static_cast<std::int64_t>(n_rows) * groups * 24;

    std::vector<std::uint8_t> q4(static_cast<std::size_t>(q4_cb + sb));
    std::vector<std::uint8_t> q3(static_cast<std::size_t>(q3_cb + sb));
    std::mt19937 rng(20261114u);
    for (auto& b : q4) b = static_cast<std::uint8_t>(rng() & 0xff);
    for (auto& b : q3) b = static_cast<std::uint8_t>(rng() & 0xff);
    for (std::int64_t i = 0; i < sb / 2; ++i) {
        const float s = 0.002f * (1.0f + static_cast<float>(rng() % 150));
        _Float16 h = static_cast<_Float16>(s);
        std::uint16_t bits;
        std::memcpy(&bits, &h, 2);
        std::memcpy(&q4[q4_cb + i * 2], &bits, 2);
        std::memcpy(&q3[q3_cb + i * 2], &bits, 2);
    }
    std::uint8_t *d_q4 = nullptr, *d_q3 = nullptr;
    STARLIGHT_GPU_CHECK(hipMalloc(&d_q4, q4.size()));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_q4, q4.data(), q4.size(), hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMalloc(&d_q3, q3.size()));
    STARLIGHT_GPU_CHECK(hipMemcpy(d_q3, q3.data(), q3.size(), hipMemcpyHostToDevice));

    std::vector<std::uint16_t> hx(static_cast<std::size_t>(tokens) * kK);
    for (std::size_t i = 0; i < hx.size(); ++i) {
        const float f = 0.005f * (1.0f + static_cast<float>((i * 37) % 400));
        std::uint32_t b;
        std::memcpy(&b, &f, 4);
        hx[i] = static_cast<std::uint16_t>(b >> 16);
    }
    std::uint16_t *dx = nullptr, *dout = nullptr;
    STARLIGHT_GPU_CHECK(hipMalloc(&dx, hx.size() * 2));
    STARLIGHT_GPU_CHECK(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice));
    STARLIGHT_GPU_CHECK(hipMalloc(&dout, static_cast<std::size_t>(tokens) * n_rows * 2));

    const char* only = std::getenv("ARM_ONLY");
    const double gb_q4 = (q4_cb + sb) / 1e9;
    const double gb_q3 = (q3_cb + sb) / 1e9;

    if (!only || std::strcmp(only, "q4") == 0) {
        const float us = time_us([&](hipStream_t s) {
            starlight::hip_backend::ops::q4g64_gemv_batch(
                d_q4, reinterpret_cast<const std::uint16_t*>(d_q4 + q4_cb), dx, dout,
                n_rows, kK, tokens, s);
        }, st);
        STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
        std::printf("T=%d %-4s %8.1f us  %6.0f GB/s (payload %.2f GB)\n",
                    tokens, "q4", us, gb_q4 / (us / 1e6), gb_q4);
    }
    if (!only || std::strcmp(only, "q3") == 0) {
        const float us = time_us([&](hipStream_t s) {
            starlight::hip_backend::ops::q3g64_gemv_batch(
                d_q3, reinterpret_cast<const std::uint16_t*>(d_q3 + q3_cb), dx, dout,
                n_rows, kK, tokens, s);
        }, st);
        STARLIGHT_GPU_CHECK(hipStreamSynchronize(st));
        std::printf("T=%d %-4s %8.1f us  %6.0f GB/s (payload %.2f GB)\n",
                    tokens, "q3", us, gb_q3 / (us / 1e6), gb_q3);
    }
    std::printf("DONE q3_thru_bench\n");
    return 0;
}
