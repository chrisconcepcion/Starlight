#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::printf("cuda error %s at %d\n", cudaGetErrorString(e), __LINE__); std::exit(1); } } while (0)
#define BK(x) do { cublasStatus_t bk_st = (x); if (bk_st != CUBLAS_STATUS_SUCCESS) { std::printf("cublas error %d at %d\n", (int)bk_st, __LINE__); std::exit(1); } } while (0)

struct Shape { int n_in, n_out, T; };

__global__ void bf16_to_f16_k(const uint4* __restrict__ in, uint4* __restrict__ out, size_t n8) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = in[i];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
        unsigned o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            __half2 h = __floats2half2_rn(__uint_as_float(w[k] << 16), __uint_as_float(w[k] & 0xFFFF0000u));
            o[k] = *reinterpret_cast<unsigned*>(&h);
        }
        out[i] = make_uint4(o[0], o[1], o[2], o[3]);
    }
}
__global__ void f16_to_f32_k(const uint4* __restrict__ in, float4* __restrict__ out, size_t n8) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = in[i];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
        float2 f[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) f[k] = __half22float2(*reinterpret_cast<const __half2*>(&w[k]));
        out[2 * i] = make_float4(f[0].x, f[0].y, f[1].x, f[1].y);
        out[2 * i + 1] = make_float4(f[2].x, f[2].y, f[3].x, f[3].y);
    }
}

static void *g_X16 = nullptr, *g_Y16 = nullptr;
static float time_it(cublasHandle_t h, int mode, const Shape& s, void* W, void* X, void* Y, int iters) {
    const float alpha = 1.f, beta = 0.f;
    const __half ha = __float2half(1.f), hb = __float2half(0.f);
    auto call = [&]() {
        if (mode == 0)
            BK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.n_out, s.T, s.n_in, &alpha, W, CUDA_R_16BF, s.n_in, X, CUDA_R_16BF, s.n_in, &beta, Y, CUDA_R_32F, s.n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        else if (mode == 1)
            BK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.n_out, s.T, s.n_in, &alpha, W, CUDA_R_16F, s.n_in, X, CUDA_R_16F, s.n_in, &beta, Y, CUDA_R_32F, s.n_out, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        else if (mode == 2)
            BK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.n_out, s.T, s.n_in, &ha, W, CUDA_R_16F, s.n_in, X, CUDA_R_16F, s.n_in, &hb, Y, CUDA_R_16F, s.n_out, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        else {
            const size_t nx8 = (size_t) s.n_in * s.T / 8, ny8 = (size_t) s.n_out * s.T / 8;
            bf16_to_f16_k<<<(unsigned) std::min<size_t>((nx8 + 255) / 256, 2048), 256>>>((const uint4*) X, (uint4*) g_X16, nx8);
            BK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, s.n_out, s.T, s.n_in, &ha, W, CUDA_R_16F, s.n_in, g_X16, CUDA_R_16F, s.n_in, &hb, g_Y16, CUDA_R_16F, s.n_out, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            f16_to_f32_k<<<(unsigned) std::min<size_t>((ny8 + 255) / 256, 2048), 256>>>((const uint4*) g_Y16, (float4*) Y, ny8);
        }
    };
    for (int i = 0; i < 5; ++i) call();
    CK(cudaDeviceSynchronize());
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) call();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    return ms / iters;
}

int main() {
    cublasHandle_t h;
    BK(cublasCreate(&h));
    void* ws; CK(cudaMalloc(&ws, 32u << 20)); BK(cublasSetWorkspace(h, ws, 32u << 20));
    const Shape shapes[] = {{2560, 10240, 512}, {2560, 12288, 512}, {2560, 6144, 512}, {6144, 2560, 512}, {320, 10240, 512}, {10240, 320, 512}, {2560, 2560, 512},
                            {2560, 512, 512}, {2560, 640, 512}, {640, 2560, 512}, {2560, 10240, 1024}, {2560, 12288, 1024}, {6144, 2560, 1024}, {2560, 6144, 1024}, {10240, 4, 512}, {2560, 48, 512}};
    size_t maxw = 0, maxx = 0, maxy = 0;
    for (const Shape& s : shapes) { maxw = std::max(maxw, (size_t)s.n_in * s.n_out); maxx = std::max(maxx, (size_t)s.n_in * s.T); maxy = std::max(maxy, (size_t)s.n_out * s.T); }
    void *W, *X, *Y;
    CK(cudaMalloc(&W, maxw * 2)); CK(cudaMalloc(&X, maxx * 2)); CK(cudaMalloc(&Y, maxy * 4));
    CK(cudaMalloc(&g_X16, maxx * 2)); CK(cudaMalloc(&g_Y16, maxy * 2)); CK(cudaMemset(g_X16, 0x11, maxx * 2)); CK(cudaMemset(g_Y16, 0x11, maxy * 2));
    CK(cudaMemset(W, 0x11, maxw * 2)); CK(cudaMemset(X, 0x11, maxx * 2)); CK(cudaMemset(Y, 0, maxy * 4));
    std::printf("%-28s %10s %10s %10s %10s    %8s %8s %8s %8s  TFLOPS (wrap = X convert + f16acc GEMM + Y convert)\n", "shape (n_in n_out T)", "bf16>f32", "f16>f32", "f16>f16", "wrap", "bf16", "f16f32", "f16acc", "wrap");
    for (const Shape& s : shapes) {
        const double fl = 2.0 * s.n_in * s.n_out * s.T;
        const float a = time_it(h, 0, s, W, X, Y, 50), b = time_it(h, 1, s, W, X, Y, 50), c = time_it(h, 2, s, W, X, Y, 50), d = time_it(h, 3, s, W, X, Y, 50);
        std::printf("%5d %6d %5d           %8.1f us %8.1f us %8.1f us %8.1f us   %8.1f %8.1f %8.1f %8.1f\n", s.n_in, s.n_out, s.T, a * 1e3, b * 1e3, c * 1e3, d * 1e3, fl / (a * 1e-3) / 1e12,
                    fl / (b * 1e-3) / 1e12, fl / (c * 1e-3) / 1e12, fl / (d * 1e-3) / 1e12);
    }
    return 0;
}
