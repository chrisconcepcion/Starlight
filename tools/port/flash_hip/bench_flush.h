#pragma once
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdio>
#include <cstdlib>

namespace bench_flush_detail {
inline void* g_buf = nullptr;
inline unsigned* g_sink = nullptr;
constexpr std::size_t kBytes = std::size_t(256) << 20;
static __global__ void read_k(const uint4* __restrict__ p, std::size_t n16, unsigned* sink) {
    unsigned acc = 0;
    for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n16; i += std::size_t(gridDim.x) * blockDim.x) {
        const uint4 v = p[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) *sink = acc;
}
}


inline void bench_flush_init() {
    if (bench_flush_detail::g_buf) return;
    if (hipMalloc(&bench_flush_detail::g_buf, bench_flush_detail::kBytes) != hipSuccess || hipMemset(bench_flush_detail::g_buf, 0x5a, bench_flush_detail::kBytes) != hipSuccess ||
        hipMalloc(reinterpret_cast<void**>(&bench_flush_detail::g_sink), 16) != hipSuccess) {
        std::fprintf(stderr, "bench_flush_init: hipMalloc / hipMemset failed\n");
        std::exit(1);
    }
    (void)hipDeviceSynchronize();
}
inline void bench_flush(hipStream_t st) {
    bench_flush_detail::read_k<<<2048, 256, 0, st>>>(static_cast<const uint4*>(bench_flush_detail::g_buf), bench_flush_detail::kBytes / 16, bench_flush_detail::g_sink);
}

