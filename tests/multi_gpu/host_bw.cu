#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define CK(x)                                                                                            \
    do {                                                                                                 \
        const cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } \
    } while (0)

template <int kUnroll>
__global__ void write_kernel(const uint4* __restrict__ src, uint4* host_dst, std::size_t n_vec) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n_vec; i += stride * kUnroll) {
        uint4 v[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) { const std::size_t j = i + u * stride; if (j < n_vec) { v[u] = src[j]; } }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) { const std::size_t j = i + u * stride; if (j < n_vec) { host_dst[j] = v[u]; } }
    }
}

template <int kUnroll>
__global__ void read_kernel(const uint4* host_src, uint4* dst, std::size_t n_vec) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n_vec; i += stride * kUnroll) {
        uint4 v[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const std::size_t j = i + u * stride;
            if (j < n_vec) { asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(host_src + j) : "memory"); }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) { const std::size_t j = i + u * stride; if (j < n_vec) { dst[j] = v[u]; } }
    }
}

template <int kUnroll>
__global__ void rw_kernel(const uint4* __restrict__ src, uint4* host_w, const uint4* host_r, uint4* dst, std::size_t n_vec) {
    const int half = gridDim.x / 2;
    const bool writer = static_cast<int>(blockIdx.x) < half;
    const int bi = writer ? blockIdx.x : blockIdx.x - half;
    const std::size_t stride = static_cast<std::size_t>(half) * blockDim.x;
    for (std::size_t i = bi * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n_vec; i += stride * kUnroll) {
        uint4 v[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const std::size_t j = i + u * stride;
            if (j < n_vec) {
                if (writer) { v[u] = src[j]; }
                else { asm volatile("ld.volatile.global.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(host_r + j) : "memory"); }
            }
        }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const std::size_t j = i + u * stride;
            if (j < n_vec) { if (writer) { host_w[j] = v[u]; } else { dst[j] = v[u]; } }
        }
    }
}

int main(int argc, char** argv) {
    int mb = 8, iters = 40;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--mb" && i + 1 < argc) { mb = std::atoi(argv[++i]); }
        else if (a == "--iters" && i + 1 < argc) { iters = std::atoi(argv[++i]); }
    }
    const std::size_t bytes = static_cast<std::size_t>(mb) << 20;
    const std::size_t n_vec = bytes / 16;
    void *dev_a[2], *dev_b[2], *host[2];
    cudaStream_t st[2];
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaMalloc(&dev_a[r], bytes));
        CK(cudaMalloc(&dev_b[r], bytes));
        CK(cudaMemset(dev_a[r], 0x5a, bytes));
        CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
        CK(cudaHostAlloc(&host[r], bytes, cudaHostAllocPortable | cudaHostAllocMapped));
        std::memset(host[r], 0xa5, bytes);
    }
    std::printf("payload %d MiB per direction, %d iterations\n", mb, iters);
    auto timed = [&](const char* name, int cards, auto&& issue_one) {
        for (int it = 0; it < 4; ++it) { for (int r = 0; r < cards; ++r) { issue_one(r); } }
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaStreamSynchronize(st[r])); }
        cudaEvent_t e0[2], e1[2];
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventCreate(&e0[r])); CK(cudaEventCreate(&e1[r])); CK(cudaEventRecord(e0[r], st[r])); }
        for (int it = 0; it < iters; ++it) { for (int r = 0; r < cards; ++r) { issue_one(r); } }
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventRecord(e1[r], st[r])); }
        float ms[2] = {0, 0};
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventSynchronize(e1[r])); CK(cudaEventElapsedTime(&ms[r], e0[r], e1[r])); }
        const double t = std::max(ms[0], cards > 1 ? ms[1] : 0.0f) / iters / 1e3;
        std::printf("%-52s %d card%s %8.1f us  %6.2f GB/s per card\n", name, cards, cards > 1 ? "s" : " ", t * 1e6, bytes / t / 1e9);
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventDestroy(e0[r])); CK(cudaEventDestroy(e1[r])); }
    };
    for (const int cards : {1, 2}) {
        timed("copy engine D2H (cudaMemcpyAsync)", cards, [&](int r) { CK(cudaSetDevice(r)); CK(cudaMemcpyAsync(host[r], dev_a[r], bytes, cudaMemcpyDeviceToHost, st[r])); });
        timed("copy engine H2D (cudaMemcpyAsync)", cards, [&](int r) { CK(cudaSetDevice(r)); CK(cudaMemcpyAsync(dev_b[r], host[r], bytes, cudaMemcpyHostToDevice, st[r])); });
    }
    for (const int blocks : {8, 16, 36, 72}) {
        for (const int cards : {1, 2}) {
            char name[96];
            std::snprintf(name, sizeof(name), "kernel write to host, %2d blocks x 512", blocks);
            timed(name, cards, [&](int r) { CK(cudaSetDevice(r)); write_kernel<4><<<blocks, 512, 0, st[r]>>>(static_cast<const uint4*>(dev_a[r]), static_cast<uint4*>(host[r]), n_vec); });
            std::snprintf(name, sizeof(name), "kernel read from host, %2d blocks x 512", blocks);
            timed(name, cards, [&](int r) { CK(cudaSetDevice(r)); read_kernel<4><<<blocks, 512, 0, st[r]>>>(static_cast<const uint4*>(host[r]), static_cast<uint4*>(dev_b[r]), n_vec); });
            std::snprintf(name, sizeof(name), "kernel write+read at once, %2d blocks x 512", blocks);
            timed(name, cards, [&](int r) { CK(cudaSetDevice(r)); rw_kernel<4><<<blocks, 512, 0, st[r]>>>(static_cast<const uint4*>(dev_a[r]), static_cast<uint4*>(host[r]), static_cast<const uint4*>(host[1 - r]), static_cast<uint4*>(dev_b[r]), n_vec); });
        }
    }
    return 0;
}
