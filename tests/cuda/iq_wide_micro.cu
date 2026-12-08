#include "ops/linear/iq/iq_wide.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

int main(int argc, char** argv) {
    if (argc < 7) { std::printf("usage: iq_wide_micro FMT NS N K T KS [ITERS]\n"); return 2; }
    const int fmt = std::atoi(argv[1]), ns = std::atoi(argv[2]), N = std::atoi(argv[3]), K = std::atoi(argv[4]), T = std::atoi(argv[5]), ks = std::atoi(argv[6]);
    const int iters = argc > 7 ? std::atoi(argv[7]) : 40;
    const int bs = block_bytes(fmt);
    const std::size_t wbytes = static_cast<std::size_t>(N) * ns * (K / 256) * bs;
    const int copies = static_cast<int>((std::size_t{300} << 20) / wbytes + 1);
    std::vector<std::uint8_t*> w(copies);
    for (int c = 0; c < copies; ++c) {
        CK(cudaMalloc(&w[c], wbytes));
        fill_bytes<<<1024, 256>>>(w[c], wbytes, 17 + c);
        fix_scales<<<1024, 256>>>(w[c], static_cast<std::size_t>(N) * ns * (K / 256), bs);
    }
    std::uint16_t *x = nullptr, *out = nullptr;
    std::uint8_t* act = nullptr;
    float* ws = nullptr;
    CK(cudaMalloc(&x, static_cast<std::size_t>(T) * K * 2));
    CK(cudaMalloc(&out, static_cast<std::size_t>(T) * N * 2));
    CK(cudaMalloc(&act, static_cast<std::size_t>(2) * K * 128 + 4096));
    CK(cudaMalloc(&ws, wide_ws_bytes(ks > 1 ? ks : 1, T, N)));
    fill_bf16<<<256, 256>>>(x, static_cast<std::size_t>(T) * K);
    CK(cudaDeviceSynchronize());
    launch_quantize_wide(x, act, K, T, false, 16, fmt, nullptr);
    CK(cudaDeviceSynchronize());
    wide_configure_all();
    auto run = [&](int i) {
        if (ns == 2) { launch_wide<2>(fmt, w[i % copies], act, N, K, T, SwigluMmaEpilogue{out, N}, nullptr, ws, 1); }
        else { launch_wide<1>(fmt, w[i % copies], act, N, K, T, StoreEpilogue{out, N}, nullptr, ws, ks); }
    };
    for (int i = 0; i < copies + 2; ++i) { run(i); }
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) { run(i); }
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaGetLastError());
    const double us = ms * 1000.0 / iters;
    const double ops = 2.0 * N * ns * static_cast<double>(K) * T;
    const int tok_k = wide_tok(T);
    const double ops_pad = 2.0 * N * ns * static_cast<double>(K) * tok_k;
    std::printf("fmt=%d ns=%d N=%d K=%d T=%d(tok %d) ks=%d : %8.1f us  %6.1f TOPS (useful)  %6.1f TOPS (tile)  %6.1f GB/s\n", fmt, ns, N, K, T, tok_k, ks, us,
                ops / (us * 1e-6) / 1e12, ops_pad / (us * 1e-6) / 1e12, static_cast<double>(wbytes) / (us * 1e-6) / 1e9);
#ifdef STARLIGHT_WIDE_TRACE
    {
        std::vector<unsigned long long> tr(4 * 8 * 4);
        unsigned long long zero[4 * 8 * 4] = {0};
        CK(cudaMemcpyToSymbol(g_wide_trace, zero, sizeof(zero)));
        run(0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpyFromSymbol(tr.data(), g_wide_trace, tr.size() * 8));
        const int cnt = K / 256;
        std::printf("trace (cycles per super-block iteration, %d iterations): wait | decode+matrix | fold\n", cnt);
        for (int b = 0; b < 2; ++b) {
            for (int wv = 0; wv < 8; ++wv) {
                const unsigned long long* t = &tr[(b * 8 + wv) * 4];
                std::printf("  blk %d warp %d : %7.0f | %7.0f | %7.0f   (sum %7.0f)\n", b, wv, double(t[0]) / cnt, double(t[1]) / cnt, double(t[2]) / cnt,
                            double(t[0] + t[1] + t[2]) / cnt);
            }
        }
    }
#endif
    return 0;
}
