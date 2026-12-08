#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
static size_t freeb() { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return f; }
static void gemm(cublasHandle_t h) {
    const int n = 2048, T = 512;
    void *w, *x, *y;
    cudaMalloc(&w, size_t(n) * n * 2); cudaMalloc(&x, size_t(n) * T * 2); cudaMalloc(&y, size_t(n) * T * 4);
    cudaMemset(w, 0, size_t(n) * n * 2); cudaMemset(x, 0, size_t(n) * T * 2);
    const float a = 1.f, b = 0.f;
    cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, n, T, n, &a, w, CUDA_R_16BF, n, x, CUDA_R_16BF, n, &b, y, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    cudaDeviceSynchronize();
    cudaFree(w); cudaFree(x); cudaFree(y);
}
int main(int argc, char** argv) {
    if (argc > 1) setenv("CUBLAS_WORKSPACE_CONFIG", argv[1], 1);
    cudaFree(0);
    cudaStream_t s1, s2;
    cudaStreamCreateWithFlags(&s1, cudaStreamNonBlocking);
    const size_t f0 = freeb();
    cublasHandle_t h1; cublasCreate(&h1); cublasSetStream(h1, s1);
    void* ws1; cudaMalloc(&ws1, 32u << 20); cublasSetWorkspace(h1, ws1, 32u << 20);
    gemm(h1);
    const size_t f1 = freeb();
    cudaStreamCreateWithFlags(&s2, cudaStreamNonBlocking);
    const size_t f1b = freeb();
    cublasHandle_t h2; cublasCreate(&h2); cublasSetStream(h2, s2);
    const size_t f2 = freeb();
    void* ws2; cudaMalloc(&ws2, 32u << 20); cublasSetWorkspace(h2, ws2, 32u << 20);
    gemm(h2);
    const size_t f3 = freeb();
    std::printf("first handle (create + 32 MiB ws + warm gemm): %.1f MiB\n", double(f0 - f1) / 1048576.0);
    std::printf("second stream: %.1f MiB\n", double(f1 - f1b) / 1048576.0);
    std::printf("second cublasCreate: %.1f MiB\n", double(f1b - f2) / 1048576.0);
    std::printf("second workspace + warm gemm: %.1f MiB (the workspace alone is 32)\n", double(f2 - f3) / 1048576.0);
    return 0;
}
