#include "core/multi_gpu/two_shot_allreduce.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nccl.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                            \
    do {                                                                                                 \
        const cudaError_t e_ = (x);                                                                      \
        if (e_ != cudaSuccess) { std::printf("CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } \
    } while (0)
#define NK(x)                                                                                            \
    do {                                                                                                 \
        const ncclResult_t e_ = (x);                                                                     \
        if (e_ != ncclSuccess) { std::printf("NCCL error %s at %s:%d\n", ncclGetErrorString(e_), __FILE__, __LINE__); std::exit(2); } \
    } while (0)

__global__ void fill_ints(__nv_bfloat16* p, std::size_t n, int rank, int salt) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const int v = rank == 0 ? static_cast<int>((i * 7 + salt) % 61) - 30 : static_cast<int>((i * 13 + salt) % 47) + 20;
        p[i] = __float2bfloat16(static_cast<float>(v));
    }
}

__global__ void check_ints(const __nv_bfloat16* p, std::size_t n, int salt, unsigned long long* bad) {
    for (std::size_t i = blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x; i < n; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
        const int want = (static_cast<int>((i * 7 + salt) % 61) - 30) + (static_cast<int>((i * 13 + salt) % 47) + 20);
        if (__bfloat162float(p[i]) != static_cast<float>(want)) { atomicAdd(bad, 1ULL); }
    }
}

int main(int argc, char** argv) {
    int iters = 50, warm = 8, hidden = 5120;
    std::string mode = "both";
    std::vector<int> tokens = {1, 16, 64, 128, 256, 512, 1024, 2048};
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--iters" && i + 1 < argc) { iters = std::atoi(argv[++i]); }
        else if (a == "--warm" && i + 1 < argc) { warm = std::atoi(argv[++i]); }
        else if (a == "--hidden" && i + 1 < argc) { hidden = std::atoi(argv[++i]); }
        else if (a == "--mode" && i + 1 < argc) { mode = argv[++i]; }
        else if (a == "--sizes" && i + 1 < argc) {
            tokens.clear();
            std::string s = argv[++i];
            std::size_t pos = 0;
            while (pos < s.size()) {
                const std::size_t c = s.find(',', pos);
                tokens.push_back(std::atoi(s.substr(pos, c == std::string::npos ? std::string::npos : c - pos).c_str()));
                if (c == std::string::npos) break;
                pos = c + 1;
            }
        } else { std::printf("unknown option %s\n", a.c_str()); return 2; }
    }
    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    if (ndev < 2) { std::printf("need two devices (found %d)\n", ndev); return 2; }
    const bool do_nccl = mode == "nccl" || mode == "both";
    const bool do_two = mode == "two_shot" || mode == "both";
    const std::size_t max_elems = static_cast<std::size_t>(*std::max_element(tokens.begin(), tokens.end())) * hidden;

    cudaStream_t st[2];
    __nv_bfloat16* buf[2];
    unsigned long long* bad[2];
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        CK(cudaStreamCreateWithFlags(&st[r], cudaStreamNonBlocking));
        CK(cudaMalloc(&buf[r], max_elems * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&bad[r], sizeof(unsigned long long)));
    }
    for (int r = 0; r < 2; ++r) {
        CK(cudaSetDevice(r));
        int peer = 1 - r, can = 0;
        CK(cudaDeviceCanAccessPeer(&can, r, peer));
        std::printf("device %d can access peer %d: %d\n", r, peer, can);
        if (can) { const cudaError_t e = cudaDeviceEnablePeerAccess(peer, 0); if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) { CK(e); } }
    }
    (void)cudaGetLastError();

    ncclComm_t comms[2];
    if (do_nccl) {
        int devs[2] = {0, 1};
        NK(ncclCommInitAll(comms, 2, devs));
    }
    starlight::multi_gpu::TwoShotAllReduce two;
    if (do_two) { two.init(max_elems); }

    std::printf("hidden %d, iters %d (+%d warm); nccl env:", hidden, iters, warm);
    for (const char* k : {"NCCL_PROTO", "NCCL_ALGO", "NCCL_MIN_NCHANNELS", "NCCL_MAX_NCHANNELS", "NCCL_P2P_LEVEL", "NCCL_P2P_DISABLE", "NCCL_NTHREADS", "NCCL_BUFFSIZE"}) {
        if (const char* v = std::getenv(k)) { std::printf(" %s=%s", k, v); }
    }
    std::printf("\n%8s %10s | %-9s %9s %9s | %-9s %9s %9s %s\n", "tokens", "bytes", "nccl", "us/op", "GB/s", "two_shot", "us/op", "GB/s", "exact");

    int failures = 0;
    for (const int tok : tokens) {
        const std::size_t n = static_cast<std::size_t>(tok) * hidden;
        const double bytes = static_cast<double>(n) * 2.0;
        double us_n = -1, us_t = -1;
        bool exact_n = true, exact_t = true;

        for (int pass = 0; pass < 2; ++pass) {
            if ((pass == 0 && !do_nccl) || (pass == 1 && !do_two)) { continue; }
            for (int r = 0; r < 2; ++r) {
                CK(cudaSetDevice(r));
                fill_ints<<<256, 256, 0, st[r]>>>(buf[r], n, r, tok);
                CK(cudaMemsetAsync(bad[r], 0, sizeof(unsigned long long), st[r]));
            }
            auto issue = [&](int count) {
                if (pass == 0) {
                    for (int it = 0; it < count; ++it) {
                        NK(ncclGroupStart());
                        for (int r = 0; r < 2; ++r) { NK(ncclAllReduce(buf[r], buf[r], n, ncclBfloat16, ncclSum, comms[r], st[r])); }
                        NK(ncclGroupEnd());
                    }
                } else {
                    for (int it = 0; it < count; ++it) { two.launch(buf[0], buf[1], n, st[0], st[1]); }
                }
            };
            issue(1);
            for (int r = 0; r < 2; ++r) {
                CK(cudaSetDevice(r));
                check_ints<<<256, 256, 0, st[r]>>>(buf[r], n, tok, bad[r]);
            }
            unsigned long long h_bad[2] = {0, 0};
            for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaMemcpyAsync(&h_bad[r], bad[r], sizeof(h_bad[r]), cudaMemcpyDeviceToHost, st[r])); CK(cudaStreamSynchronize(st[r])); }
            const bool exact = h_bad[0] == 0 && h_bad[1] == 0;
            if (!exact) {
                std::printf("   MISMATCH (%s, %d tokens): %llu / %llu wrong elements on rank 0 / 1\n", pass == 0 ? "nccl" : "two_shot", tok, h_bad[0], h_bad[1]);
                ++failures;
                if (pass == 1) {
                    std::printf("   timed_out: rank0 %d rank1 %d\n", two.timed_out(0) ? 1 : 0, two.timed_out(1) ? 1 : 0);
                    for (int r = 0; r < 2; ++r) {
                        CK(cudaSetDevice(r));
                        __nv_bfloat16 h[16];
                        CK(cudaMemcpy(h, buf[r], sizeof(h), cudaMemcpyDeviceToHost));
                        std::printf("   rank %d first 16:", r);
                        for (int i = 0; i < 16; ++i) { std::printf(" %g", static_cast<double>(__bfloat162float(h[i]))); }
                        std::printf("\n");
                    }
                    std::printf("   expected     :");
                    for (int i = 0; i < 16; ++i) { std::printf(" %d", ((i * 7 + tok) % 61 - 30) + ((i * 13 + tok) % 47 + 20)); }
                    std::printf("\n");
                }
            }
            cudaEvent_t e0[2], e1[2];
            for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventCreate(&e0[r])); CK(cudaEventCreate(&e1[r])); }
            issue(warm);
            for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaStreamSynchronize(st[r])); }
            for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventRecord(e0[r], st[r])); }
            issue(iters);
            for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventRecord(e1[r], st[r])); }
            float ms[2];
            for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventSynchronize(e1[r])); CK(cudaEventElapsedTime(&ms[r], e0[r], e1[r])); }
            const double us = 1000.0 * std::max(ms[0], ms[1]) / iters;
            if (pass == 0) { us_n = us; exact_n = exact; } else { us_t = us; exact_t = exact; }
            for (int r = 0; r < 2; ++r) { CK(cudaSetDevice(r)); CK(cudaEventDestroy(e0[r])); CK(cudaEventDestroy(e1[r])); }
        }
        std::printf("%8d %10.0f | %-9s %9.1f %9.2f | %-9s %9.1f %9.2f %s\n", tok, bytes, do_nccl ? "" : "-", us_n, us_n > 0 ? bytes / us_n / 1e3 : 0.0,
                    do_two ? "" : "-", us_t, us_t > 0 ? bytes / us_t / 1e3 : 0.0, (exact_n && exact_t) ? "ok" : "WRONG");
    }
    std::printf("%s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
}
