#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>

namespace {
const char* err(cublasStatus_t s) {
    switch (s) {
    case CUBLAS_STATUS_SUCCESS: return "ok";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "not initialized";
    case CUBLAS_STATUS_INVALID_VALUE: return "invalid value";
    default: return "cublas error";
    }
}
}

int main() {
    cublasHandle_t h;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) { std::printf("cublasCreate failed\n"); return 1; }
    cudaStream_t stream;
    cudaStreamCreate(&stream);
    cublasSetStream(h, stream);

    const struct { const char* name; int n, k; } shapes[] = {
        {"mlp/fc1 5120->17408", 17408, 5120},
        {"mlp/fc2 17408->5120", 5120, 17408},
        {"attn/qkv 5120->4096", 4096, 5120},
    };
    const int Ms[] = {256, 512, 1024, 2048, 4096};
    cudaEvent_t ev0, ev1;
    cudaEventCreate(&ev0);
    cudaEventCreate(&ev1);

    for (const auto& s : shapes) {
        __nv_bfloat16 *w = nullptr, *x = nullptr, *out = nullptr;
        const std::uint64_t wb = std::uint64_t(s.n) * s.k * 2;
        std::uint64_t xb = 0, ob = 0;
        for (int M : Ms) {
            xb = std::max(xb, std::uint64_t(s.k) * M * 2);
            ob = std::max(ob, std::uint64_t(s.n) * M * 2);
        }
        if (cudaMalloc(&w, wb) != cudaSuccess || cudaMalloc(&x, xb) != cudaSuccess ||
            cudaMalloc(&out, ob) != cudaSuccess) {
            std::printf("cudaMalloc failed\n"); return 1;
        }
        cudaMemset(w, 0x3C, wb);
        cudaMemset(x, 0x3C, xb);

        std::printf("== %s\n", s.name);
        for (int M : Ms) {
            const float alpha = 1.f, beta = 0.f;
            cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.n, M, s.k, &alpha, w, CUDA_R_16BF, s.k, x,
                         CUDA_R_16BF, s.k, &beta, out, CUDA_R_16BF, s.n, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT);
            const int reps = 20;
            cudaEventRecord(ev0);
            for (int r = 0; r < reps; ++r) {
                cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.n, M, s.k, &alpha, w, CUDA_R_16BF, s.k,
                             x, CUDA_R_16BF, s.k, &beta, out, CUDA_R_16BF, s.n, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT);
            }
            cudaEventRecord(ev1);
            cudaEventSynchronize(ev1);
            float ms = 0.f;
            cudaEventElapsedTime(&ms, ev0, ev1);
            ms /= reps;
            const double tflops = 2.0 * M * s.n * s.k / (double)ms / 1e9;
            std::printf("  M=%5d  %8.3f ms  %7.1f TFLOPS\n", M, ms, tflops);
        }
        cudaFree(w);
        cudaFree(x);
        cudaFree(out);
    }
    cublasDestroy(h);
    cudaStreamDestroy(stream);
    std::puts("CUBLAS BENCH DONE");
    return 0;
}
