#include <hip/hip_runtime.h>
#include <hipblaslt/hipblaslt.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define HK(x) do { hipError_t e__ = (x); if (e__ != hipSuccess) { std::printf("HIP ERR %s at %d: %s\n", #x, __LINE__, hipGetErrorString(e__)); std::exit(1); } } while (0)
#define LK(x) do { hipblasStatus_t s__ = (x); if (s__ != HIPBLAS_STATUS_SUCCESS) { std::printf("hipBLASLt ERR %s at %d: %d\n", #x, __LINE__, (int)s__); std::exit(1); } } while (0)

struct Shape { int n_in, n_out, T; };


template <class F>
static double bench(hipStream_t s, hipEvent_t ea, hipEvent_t eb, int reps, F&& f) {
    for (int i = 0; i < 3; ++i) f();
    HK(hipStreamSynchronize(s));
    double best = 1e30;
    for (int rep = 0; rep < 4; ++rep) {
        HK(hipEventRecord(ea, s));
        for (int i = 0; i < reps; ++i) f();
        HK(hipEventRecord(eb, s));
        HK(hipEventSynchronize(eb));
        float ms = 0;
        HK(hipEventElapsedTime(&ms, ea, eb));
        best = std::min(best, double(ms) / reps);
    }
    return best * 1e3;
}

int main(int argc, char** argv) {
    int n_algos = 200, reps = 20;
    std::vector<Shape> shapes;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--algos") && i + 1 < argc) n_algos = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else { Shape sh; if (std::sscanf(argv[i], "%d,%d,%d", &sh.n_in, &sh.n_out, &sh.T) == 3) shapes.push_back(sh); }
    }
    if (shapes.empty()) shapes = {{10240, 320, 1024}, {320, 10240, 1024}, {10240, 4, 1024}, {2560, 10240, 1024}, {2560, 6144, 1024}, {6144, 2560, 1024}, {2560, 12288, 1024},
                                  {2560, 512, 1024}, {2560, 48, 1024}, {2560, 640, 4096}, {640, 2560, 4096}, {2560, 1, 4096}, {10240, 320, 4096}, {320, 10240, 4096}};
    hipStream_t st;
    HK(hipStreamCreate(&st));
    hipEvent_t ea, eb;
    HK(hipEventCreate(&ea));
    HK(hipEventCreate(&eb));
    rocblas_handle rb;
    if (rocblas_create_handle(&rb) != rocblas_status_success) return 1;
    rocblas_set_stream(rb, st);
    hipblasLtHandle_t lt;
    LK(hipblasLtCreate(&lt));
    const size_t ws_bytes = 256u << 20;
    void* ws;
    HK(hipMalloc(&ws, ws_bytes));
    std::printf("%-22s %10s %10s | %10s %10s | %10s %8s %6s | %s\n", "n_in x n_out  T", "rocblas us", "TFLOPS", "lt top1 us", "TFLOPS", "best us", "TFLOPS", "rank", "algos / speedup over rocblas");
    for (const Shape& sh : shapes) {
        void *W, *X, *Y;
        HK(hipMalloc(&W, size_t(sh.n_in) * sh.n_out * 2));
        HK(hipMalloc(&X, size_t(sh.T) * sh.n_in * 2));
        HK(hipMalloc(&Y, size_t(sh.T) * sh.n_out * 4));
        HK(hipMemset(W, 0x3c, size_t(sh.n_in) * sh.n_out * 2));
        HK(hipMemset(X, 0x3c, size_t(sh.T) * sh.n_in * 2));
        const float alpha = 1.f, beta = 0.f;
        const double flops = 2.0 * sh.T * sh.n_in * sh.n_out;
        const double rb_us = bench(st, ea, eb, reps, [&] {
            rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none, sh.n_out, sh.T, sh.n_in, &alpha, W, rocblas_datatype_bf16_r, sh.n_in, X, rocblas_datatype_bf16_r, sh.n_in, &beta, Y,
                            rocblas_datatype_f32_r, sh.n_out, Y, rocblas_datatype_f32_r, sh.n_out, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        });
        hipblasLtMatmulDesc_t op;
        LK(hipblasLtMatmulDescCreate(&op, HIPBLAS_COMPUTE_32F, HIP_R_32F));
        const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
        LK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
        LK(hipblasLtMatmulDescSetAttribute(op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
        hipblasLtMatrixLayout_t A, B, C;
        LK(hipblasLtMatrixLayoutCreate(&A, HIP_R_16BF, sh.n_in, sh.n_out, sh.n_in));
        LK(hipblasLtMatrixLayoutCreate(&B, HIP_R_16BF, sh.n_in, sh.T, sh.n_in));
        LK(hipblasLtMatrixLayoutCreate(&C, HIP_R_32F, sh.n_out, sh.T, sh.n_out));
        hipblasLtMatmulPreference_t pref;
        LK(hipblasLtMatmulPreferenceCreate(&pref));
        LK(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof ws_bytes));
        std::vector<hipblasLtMatmulHeuristicResult_t> res;
        res.resize(size_t(n_algos));
        int got = 0;
        const hipblasStatus_t hs = hipblasLtMatmulAlgoGetHeuristic(lt, op, A, B, C, C, pref, n_algos, res.data(), &got);
        double top1 = -1, best = 1e30;
        int best_rank = -1;
        if (hs == HIPBLAS_STATUS_SUCCESS)
            for (int r = 0; r < got; ++r) {
                if (res[size_t(r)].state != HIPBLAS_STATUS_SUCCESS) continue;
                const hipblasLtMatmulAlgo_t algo = res[size_t(r)].algo;
                bool ok = true;
                const double us = bench(st, ea, eb, reps, [&] {
                    if (hipblasLtMatmul(lt, op, &alpha, W, A, X, B, &beta, Y, C, Y, C, &algo, ws, ws_bytes, st) != HIPBLAS_STATUS_SUCCESS) ok = false;
                });
                if (!ok) continue;
                if (r == 0) top1 = us;
                if (us < best) { best = us; best_rank = r; }
            }
        std::printf("%5d x %-6d T=%-5d %10.1f %10.1f | %10.1f %10.1f | %10.1f %8.1f %6d | %d algos, %.2fx\n", sh.n_in, sh.n_out, sh.T, rb_us, flops / rb_us / 1e6, top1, top1 > 0 ? flops / top1 / 1e6 : 0.0, best < 1e29 ? best : -1.0,
                    best < 1e29 ? flops / best / 1e6 : 0.0, best_rank, got, best < 1e29 ? rb_us / best : 0.0);
        std::fflush(stdout);
        hipblasLtMatmulPreferenceDestroy(pref);
        hipblasLtMatrixLayoutDestroy(A);
        hipblasLtMatrixLayoutDestroy(B);
        hipblasLtMatrixLayoutDestroy(C);
        hipblasLtMatmulDescDestroy(op);
        hipFree(W);
        hipFree(X);
        hipFree(Y);
    }
    return 0;
}
