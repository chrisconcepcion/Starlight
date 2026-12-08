#include "ops/common/memory.cuh"

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

using starlight::ops::cp_async;
using starlight::ops::Cache;

template <int Bytes, Cache Policy>
__global__ void stream_kernel(const std::uint8_t* __restrict__ src, std::uint8_t* sink,
                              std::int64_t per_thread_chunks, int bytes_per_chunk_stride) {
    extern __shared__ __align__(16) std::uint8_t smem[];
    const std::int64_t tid = static_cast<std::int64_t>(blockIdx.x) * blockDim.x +
                             static_cast<std::int64_t>(threadIdx.x);
    const std::int64_t nthreads = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = 0; i < per_thread_chunks; ++i) {
        const std::int64_t chunk = tid + i * nthreads;
        const std::uint8_t* g = src + chunk * bytes_per_chunk_stride;
        std::uint8_t* s = &smem[threadIdx.x * Bytes];
        cp_async<Bytes, Policy>(s, g);
    }
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        asm volatile("cp.async.commit_group;\n" ::);
    }
    asm volatile("cp.async.wait_group 0;\n" ::);
    if (threadIdx.x == 0) { sink[0] = smem[0]; }
}

template <int Bytes, Cache Policy>
float time_stream(const std::uint8_t* src, std::uint8_t* sink, std::int64_t total_bytes,
                  int stride, int threads, int grid, int reps) {
    const std::int64_t smem_bytes = static_cast<std::int64_t>(threads) * Bytes;
    cudaFuncSetAttribute(stream_kernel<Bytes, Policy>,
                         cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_bytes));
    const std::int64_t nthreads = static_cast<std::int64_t>(grid) * threads;
    const std::int64_t per_thread_chunks = total_bytes / (nthreads * Bytes);
    const dim3 g(static_cast<unsigned>(grid));
    const dim3 b(static_cast<unsigned>(threads));
    for (int i = 0; i < 3; ++i) {
        stream_kernel<Bytes, Policy><<<g, b, smem_bytes>>>(src, sink, per_thread_chunks, stride);
    }
    cudaDeviceSynchronize();
    cudaEvent_t beg, end;
    cudaEventCreate(&beg);
    cudaEventCreate(&end);
    cudaEventRecord(beg);
    for (int i = 0; i < reps; ++i) {
        stream_kernel<Bytes, Policy><<<g, b, smem_bytes>>>(src, sink, per_thread_chunks, stride);
    }
    cudaEventRecord(end);
    cudaEventSynchronize(end);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, beg, end);
    cudaEventDestroy(beg);
    cudaEventDestroy(end);
    const float total_s = ms / 1000.f * static_cast<float>(reps);
    const float gbs = static_cast<float>(total_bytes) / (total_s * 1e9f);
    return gbs;
}

}

int main() {
    if (cudaSetDevice(0) != cudaSuccess) { std::printf("SKIP no cuda\n"); return 77; }
    int dev = 0;
    cudaGetDevice(&dev);
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, dev);
    std::printf("DEV %s SMs=%d smemPerSM=%zu\n", prop.name, prop.multiProcessorCount,
                static_cast<size_t>(prop.sharedMemPerMultiprocessor));

    const std::int64_t total_bytes = 7290000000LL;
    const int threads = 256;
    const int grid = prop.multiProcessorCount * 4;
    const int reps = 5;

    std::uint8_t* src = nullptr;
    std::uint8_t* sink = nullptr;
    if (cudaMalloc(&src, static_cast<size_t>(total_bytes) + 64) != cudaSuccess) {
        std::printf("OOM src\n"); return 1;
    }
    if (cudaMalloc(&sink, 256) != cudaSuccess) { std::printf("OOM sink\n"); return 1; }
    cudaMemset(src, 0x5A, static_cast<size_t>(total_bytes) + 64);

    const float gbs_ca8 = time_stream<8, Cache::ca>(src, sink, total_bytes, 8, threads, grid, reps);
    const float gbs_cg16 = time_stream<16, Cache::cg>(src, sink, total_bytes, 16, threads, grid, reps);

    std::printf("RESULT total_bytes=%lld threads=%d grid=%d reps=%d\n",
                static_cast<long long>(total_bytes), threads, grid, reps);
    std::printf("RESULT CA8  (current q3)  = %.1f GB/s\n", gbs_ca8);
    std::printf("RESULT CG16 (the fix)     = %.1f GB/s\n", gbs_cg16);
    const float ratio = (gbs_ca8 > 0.f) ? (gbs_cg16 / gbs_ca8) : 0.f;
    const bool alive = (gbs_cg16 >= gbs_ca8 * 1.08f);
    std::printf("RESULT ratio CG16/CA8 = %.3f (GO gate: >= 1.08)\n", ratio);
    std::printf("VERDICT: %s\n", alive ? "ALIVE (staging can be >=8% faster with cg; run the full-kernel A/B)"
                                       : "CHECK/DEAD (staging not >=8% faster with cg; see work order)");
    cudaFree(src);
    cudaFree(sink);
    return 0;
}
