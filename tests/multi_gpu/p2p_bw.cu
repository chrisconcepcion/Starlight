#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#define CK(x)                                                                                            \
    do {                                                                                                 \
        const cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } \
    } while (0)

template <int kMode, int kUnroll>
__global__ void push_kernel(const uint4* __restrict__ src, uint4* dst, std::size_t n_vec) {
    const std::size_t stride = static_cast<std::size_t>(gridDim.x) * blockDim.x;
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n_vec; i += stride * kUnroll) {
        uint4 v[kUnroll];
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) { const std::size_t j = i + u * stride; if (j < n_vec) { v[u] = src[j]; } }
#pragma unroll
        for (int u = 0; u < kUnroll; ++u) {
            const std::size_t j = i + u * stride;
            if (j < n_vec) {
                if (kMode == 0) { dst[j] = v[u]; }
                else if (kMode == 1) { asm volatile("st.volatile.global.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst + j), "r"(v[u].x), "r"(v[u].y), "r"(v[u].z), "r"(v[u].w) : "memory"); }
                else { asm volatile("st.global.cs.v4.u32 [%0], {%1,%2,%3,%4};" ::"l"(dst + j), "r"(v[u].x), "r"(v[u].y), "r"(v[u].z), "r"(v[u].w) : "memory"); }
            }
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
    void *buf[2], *dst[2];
    cudaStream_t st[2];
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaMalloc(&buf[r], bytes));
        CK(cudaMalloc(&dst[r], bytes));
        CK(cudaMemset(buf[r], 0x11 * (r + 1), bytes));
        CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
        const cudaError_t e = cudaDeviceEnablePeerAccess(1 - r, 0);
        if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { CK(e); }
        (void)cudaGetLastError();
    }
    auto timed = [&](const char* name, bool both, auto&& issue_one) {
        for (int it = 0; it < 4; ++it) { issue_one(0); if (both) { issue_one(1); } }
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaStreamSynchronize(st[r])); }
        cudaEvent_t e0[2], e1[2];
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventCreate(&e0[r])); CK(cudaEventCreate(&e1[r])); CK(cudaEventRecord(e0[r], st[r])); }
        for (int it = 0; it < iters; ++it) { issue_one(0); if (both) { issue_one(1); } }
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventRecord(e1[r], st[r])); }
        float ms[2] = {0, 0};
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventSynchronize(e1[r])); CK(cudaEventElapsedTime(&ms[r], e0[r], e1[r])); }
        const double t = std::max(ms[0], both ? ms[1] : 0.0f) / iters / 1e3;
        std::printf("%-44s %-5s %8.1f us/copy  %6.2f GB/s per direction\n", name, both ? "both" : "one", t * 1e6, bytes / t / 1e9);
        for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventDestroy(e0[r])); CK(cudaEventDestroy(e1[r])); }
    };
    std::printf("payload %d MiB, %d iterations\n", mb, iters);
    for (const bool both : {false, true}) {
        timed("copy engine cudaMemcpyPeerAsync", both, [&](int r) { CK(cudaMemcpyPeerAsync(dst[1 - r], 1 - r, buf[r], r, bytes, st[r])); });
    }
    for (const int blocks : {4, 8, 16, 36, 72}) {
        for (const int mode : {0, 1, 2}) {
            for (const bool both : {false, true}) {
                char name[80];
                std::snprintf(name, sizeof(name), "SM store kernel, %2d blocks x 512, %s", blocks, mode == 0 ? "st.global      " : mode == 1 ? "st.volatile    " : "st.global.cs   ");
                timed(name, both, [&](int r) {
                    CK(cudaSetDevice(r));
                    if (mode == 0) { push_kernel<0, 4><<<blocks, 512, 0, st[r]>>>(static_cast<const uint4*>(buf[r]), static_cast<uint4*>(dst[1 - r]), n_vec); }
                    else if (mode == 1) { push_kernel<1, 4><<<blocks, 512, 0, st[r]>>>(static_cast<const uint4*>(buf[r]), static_cast<uint4*>(dst[1 - r]), n_vec); }
                    else { push_kernel<2, 4><<<blocks, 512, 0, st[r]>>>(static_cast<const uint4*>(buf[r]), static_cast<uint4*>(dst[1 - r]), n_vec); }
                });
            }
        }
    }
    {
        CK(cudaSetDevice(0));
        CK(cudaMemsetAsync(dst[1], 0, bytes, st[0]));
        CK(cudaMemcpyPeerAsync(dst[1], 1, buf[0], 0, bytes, st[0]));
        CK(cudaStreamSynchronize(st[0]));
        unsigned char h[16];
        CK(cudaSetDevice(1));
        CK(cudaMemcpy(h, dst[1], 16, cudaMemcpyDeviceToHost));
        std::printf("check: peer buffer starts with 0x%02x (expected 0x11)\n", h[0]);
    }
    return 0;
}
