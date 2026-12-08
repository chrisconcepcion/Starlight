#include "core/arena.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace {

__global__ void read_anchor_kernel(const uint4* __restrict__ p, std::size_t n_vec, unsigned* sink) {
    unsigned acc = 0;
    for (std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_vec;
         i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        uint4 v;
        asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p + i));
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x9e3779b9u) { sink[0] = acc; }
}

double bench_read_anchor_gbs_impl(std::size_t bytes) {
    starlight::DeviceBuffer a(bytes), s(256);
    a.fill(1);
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const std::size_t n_vec = bytes / 16;
    const int blocks        = 36 * 8 * 4;
    for (int i = 0; i < 2; ++i) {
        read_anchor_kernel<<<blocks, 256>>>(static_cast<const uint4*>(a.p), n_vec,
                                            static_cast<unsigned*>(s.p));
    }
    cudaEventRecord(e0);
    constexpr int kReps = 10;
    for (int i = 0; i < kReps; ++i) {
        read_anchor_kernel<<<blocks, 256>>>(static_cast<const uint4*>(a.p), n_vec,
                                            static_cast<unsigned*>(s.p));
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (static_cast<double>(bytes) * kReps / (ms * 1e-3)) / 1e9;
}


}

double bench_read_anchor_gbs(std::size_t bytes) { return bench_read_anchor_gbs_impl(bytes); }
