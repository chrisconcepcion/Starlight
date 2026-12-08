#include "core/device.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdio>
#include <random>
#include <vector>

__global__ __launch_bounds__(128, 4) void probe_a(const uint4* __restrict__ w, int groups_per_row,
                                                  int rows, unsigned* __restrict__ sink) {
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5;
    const int row0 = blockIdx.x * 16;
    const int row = row0 + (lane & 15), half = lane >> 4;
    const uint4* p = reinterpret_cast<const uint4*>(
        reinterpret_cast<const unsigned char*>(w) +
        (long)row * groups_per_row * 32) + half;
    unsigned acc = 0;
    for (int g = wave; g < groups_per_row; g += 4) {
        const uint4 v = p[(long)g * 2];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefU) *sink = acc;
}

__global__ __launch_bounds__(256, 2) void probe_b(const uint4* __restrict__ w, int q_per_row,
                                                  int rows, float* __restrict__ sink) {
    const int tid = threadIdx.x + blockIdx.x * blockDim.x;
    if (tid >= rows) return;
    const uint4* p = w + (long)tid * q_per_row * 2;
    auto vld = [&](long i) {
        uint4 v = p[i];
        asm volatile("" : : "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
        return v;
    };
    __half2 acc = __float2half2_rn(0.f);
    uint4 a = vld(0), b = (q_per_row > 1) ? vld(1) : a;
    for (int q = 0; q + 1 < q_per_row; q += 2) {
        const uint4 nxt_a = vld((long)q + 2), nxt_b = vld((long)q + 3);
        const unsigned* ws = reinterpret_cast<const unsigned*>(&a);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 hv = __builtin_bit_cast(__half2, ws[u]);
            acc = __hfma2(hv, __float2half2_rn(0.001f), acc);
        }
        const unsigned* ws2 = reinterpret_cast<const unsigned*>(&b);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const __half2 hv = __builtin_bit_cast(__half2, ws2[u]);
            acc = __hfma2(hv, __float2half2_rn(0.001f), acc);
        }
        a = nxt_a; b = nxt_b;
    }
    if (__low2float(acc) == 12345.678f) *sink = 1.f;
}

template <typename F> float us(F&& f, hipStream_t st) {
    for (int i = 0; i < 10; ++i) f(st);
    hipEvent_t a, b; hipEventCreate(&a); hipEventCreate(&b);
    hipEventRecord(a, st);
    for (int i = 0; i < 50; ++i) f(st);
    hipEventRecord(b, st); hipEventSynchronize(b);
    float ms; hipEventElapsedTime(&ms, a, b);
    hipEventDestroy(a); hipEventDestroy(b);
    return ms * 1000.f / 50.f;
}

int main() {
    hipStream_t st; STARLIGHT_GPU_CHECK(hipStreamCreate(&st));
    const int rows = 34816, k = 5120, group = 64;
    const int groups_per_row = k / group;
    const size_t bytes_a = (size_t)rows * groups_per_row * 32;
    std::vector<unsigned char> pl(bytes_a);
    std::mt19937 rng(7); for (auto& c : pl) c = rng() & 0xff;
    unsigned char* d; STARLIGHT_GPU_CHECK(hipMalloc(&d, bytes_a));
    STARLIGHT_GPU_CHECK(hipMemcpy(d, pl.data(), bytes_a, hipMemcpyHostToDevice));
    unsigned* sink; STARLIGHT_GPU_CHECK(hipMalloc(&sink, 4));
    float* fsink; STARLIGHT_GPU_CHECK(hipMalloc(&fsink, 4));

    {
        const float t = us([&](hipStream_t s) {
            probe_a<<<rows / 16, 128, 0, s>>>(reinterpret_cast<const uint4*>(d),
                                              groups_per_row, rows, sink);
        }, st);
        std::printf("A our-pattern loads-only : %7.1f us  %6.0f GB/s\n", t, bytes_a / 1e9 / (t / 1e6));
    }
    {
        const int q32 = (int)(bytes_a / ((size_t)rows * 32));
        const float t = us([&](hipStream_t s) {
            probe_b<<<(rows + 255) / 256, 256, 0, s>>>(reinterpret_cast<const uint4*>(d), q32, rows, fsink);
        }, st);
        std::printf("B their-shape ring2+fma  : %7.1f us  %6.0f GB/s\n", t, bytes_a / 1e9 / (t / 1e6));
    }
    return 0;
}
