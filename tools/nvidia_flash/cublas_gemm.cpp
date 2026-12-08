#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>

namespace starlight::flash_next {

#if defined(STARLIGHT_FN_CUDA_F16ACC)
void f16acc_x_to_f16(const std::uint16_t* in, void* out, std::size_t n, unsigned int* st, void* stream);
void f16acc_y_to_f32(const void* in, float* out, std::size_t n, unsigned int* st, void* stream);
#endif

namespace {
constexpr std::size_t kWorkspace = 32u << 20;
constexpr std::size_t kStWords = 32 * 65;

[[noreturn]] void die(const char* what, int code) {
    std::fprintf(stderr, "flash_next: cuBLAS failure in %s (status %d)\n", what, code);
    std::abort();
}

struct Handle {
    cublasHandle_t h = nullptr;
    void* ws = nullptr;
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    cudaStream_t stream = nullptr;
    unsigned* st = nullptr;
    long f16_calls = 0;
#endif
};

struct ShapeLog {
    std::map<std::tuple<int, int, int>, long> m;
    bool on = std::getenv("STARLIGHT_FN_RB_LOG") != nullptr;
    ~ShapeLog() {
        if (!on) return;
        for (const auto& kv : m) std::fprintf(stderr, "flash_next: rb_gemm shape n_in=%d n_out=%d T=%d calls=%ld\n", std::get<0>(kv.first), std::get<1>(kv.first), std::get<2>(kv.first), kv.second);
    }
};
ShapeLog g_shapes;

void gemm_impl(Handle* hd, const std::uint16_t* W, const std::uint16_t* X, float* Y, int n_in, int n_out, int T, float alpha) {
    const float beta = 0.f;
    const cublasStatus_t st = cublasGemmEx(hd->h, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &alpha, W, CUDA_R_16BF, n_in, X, CUDA_R_16BF, n_in, &beta, Y, CUDA_R_32F, n_out,
                                           CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) die("cublasGemmEx", static_cast<int>(st));
}

#if defined(STARLIGHT_FN_CUDA_F16ACC)
void gemm_f16_impl(Handle* hd, const void* W16, const void* X16, void* Y16, int n_in, int n_out, int T, float alpha) {
    const __half ha = __float2half_rn(alpha), hb = __float2half_rn(0.f);
    const cublasStatus_t st = cublasGemmEx(hd->h, CUBLAS_OP_T, CUBLAS_OP_N, n_out, T, n_in, &ha, W16, CUDA_R_16F, n_in, X16, CUDA_R_16F, n_in, &hb, Y16, CUDA_R_16F, n_out,
                                           CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) die("cublasGemmEx (fp16 accumulate)", static_cast<int>(st));
}
#endif
}

void* rb_create(void* stream) {
    static const int ws_cfg = setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8", 0);
    (void)ws_cfg;
    auto* hd = new Handle();
    if (const cublasStatus_t st = cublasCreate(&hd->h); st != CUBLAS_STATUS_SUCCESS) die("cublasCreate", static_cast<int>(st));
    if (const cublasStatus_t st = cublasSetStream(hd->h, static_cast<cudaStream_t>(stream)); st != CUBLAS_STATUS_SUCCESS) die("cublasSetStream", static_cast<int>(st));
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    hd->stream = static_cast<cudaStream_t>(stream);
    if (cudaMalloc(reinterpret_cast<void**>(&hd->st), kStWords * sizeof(unsigned)) == cudaSuccess) {
        (void)cudaMemset(hd->st, 0, kStWords * sizeof(unsigned));
    } else {
        (void)cudaGetLastError();
        hd->st = nullptr;
    }
#endif
    if (const cudaError_t e = cudaMalloc(&hd->ws, kWorkspace); e != cudaSuccess) {
        (void)cudaGetLastError();
        hd->ws = nullptr;
        std::fprintf(stderr, "flash_next: no device memory for the cuBLAS workspace (%zu MiB): the library allocates its own on the first GEMM\n", kWorkspace >> 20);
    } else if (const cublasStatus_t st = cublasSetWorkspace(hd->h, hd->ws, kWorkspace); st != CUBLAS_STATUS_SUCCESS) {
        die("cublasSetWorkspace", static_cast<int>(st));
    }
    std::fprintf(stderr, "flash_next: prefill GEMMs through cuBLAS (bf16 x bf16 -> f32, tensor-op heuristic per shape, %zu MiB workspace)\n", hd->ws ? kWorkspace >> 20 : std::size_t(0));
    return hd;
}

void rb_destroy(void* handle) {
    auto* hd = static_cast<Handle*>(handle);
    if (!hd) return;
#if defined(STARLIGHT_FN_CUDA_F16ACC)
    if (hd->f16_calls > 0 && hd->st) {
        unsigned v[3] = {0, 0, 0};
        static unsigned all[kStWords];
        if (cudaDeviceSynchronize() == cudaSuccess && cudaMemcpy(all, hd->st, sizeof all, cudaMemcpyDeviceToHost) == cudaSuccess) {
            for (int l = 0; l < 65; ++l) {
                v[0] += all[32 * l + 0];
                v[1] = all[32 * l + 1] > v[1] ? all[32 * l + 1] : v[1];
                v[2] = all[32 * l + 2] > v[2] ? all[32 * l + 2] : v[2];
            }
            float my, mx;
            std::memcpy(&my, &v[1], sizeof my);
            std::memcpy(&mx, &v[2], sizeof mx);
            std::fprintf(stderr, "flash_next: fp16-accumulate dense GEMMs: %ld calls, %u non-finite values%s, max |Y| %.1f, max |X| %.2f (fp16 limit 65504)\n", hd->f16_calls, v[0],
                         v[0] ? "  <-- THE RESULTS ARE WRONG, set STARLIGHT_FN_PG_F16ACC=0" : "", my, mx);
        } else {
            (void)cudaGetLastError();
        }
    }
    if (hd->st) cudaFree(hd->st);
#endif
    if (hd->h) cublasDestroy(hd->h);
    if (hd->ws) cudaFree(hd->ws);
    delete hd;
}

void rb_gemm(void* handle, const std::uint16_t* W, const std::uint16_t* X, float* Y, int n_in, int n_out, int T, float alpha) {
    if (g_shapes.on) ++g_shapes.m[std::make_tuple(n_in, n_out, T)];
    gemm_impl(static_cast<Handle*>(handle), W, X, Y, n_in, n_out, T, alpha);
}

#if defined(STARLIGHT_FN_CUDA_F16ACC)
void rb_gemm_f16(void* handle, const std::uint16_t* W16, const std::uint16_t* X, float* Y, void* x16, void* y16, int n_in, int n_out, int T, float alpha, bool convert_x) {
    auto* hd = static_cast<Handle*>(handle);
    if (!hd->st) die("fp16-accumulate counters (the counters' device memory was not there at create)", 0);
    if (g_shapes.on) ++g_shapes.m[std::make_tuple(n_in, n_out, -T)];
    ++hd->f16_calls;
    if (convert_x) f16acc_x_to_f16(X, x16, std::size_t(n_in) * std::size_t(T), hd->st, hd->stream);
    gemm_f16_impl(hd, W16, x16, y16, n_in, n_out, T, alpha);
    f16acc_y_to_f32(y16, Y, std::size_t(n_out) * std::size_t(T), hd->st, hd->stream);
}

void rb_gemm_f16_raw(void* handle, const std::uint16_t* W16, const void* x16, void* y16, int n_in, int n_out, int T, float alpha) {
    auto* hd = static_cast<Handle*>(handle);
    if (!hd->st) die("fp16-accumulate counters (the counters' device memory was not there at create)", 0);
    if (g_shapes.on) ++g_shapes.m[std::make_tuple(n_in, n_out, -T)];
    ++hd->f16_calls;
    gemm_f16_impl(hd, W16, x16, y16, n_in, n_out, T, alpha);
}

unsigned* rb_f16_counters(void* handle) { return static_cast<Handle*>(handle)->st; }

void rb_warm_f16(void* handle) {
    constexpr int n_in = 2048, n_out = 2048, T = 512;
    void* buf[3] = {nullptr, nullptr, nullptr};
    const std::size_t bytes[3] = {std::size_t(n_in) * n_out * 2, std::size_t(n_in) * T * 2, std::size_t(n_out) * T * 2};
    bool ok = true;
    for (int i = 0; i < 3 && ok; ++i) {
        ok = cudaMalloc(&buf[i], bytes[i]) == cudaSuccess;
        if (ok) ok = cudaMemset(buf[i], 0, bytes[i]) == cudaSuccess;
    }
    if (ok) {
        gemm_f16_impl(static_cast<Handle*>(handle), buf[0], buf[1], buf[2], n_in, n_out, T, 1.f);
        ok = cudaDeviceSynchronize() == cudaSuccess;
    }
    if (!ok) (void)cudaGetLastError();
    for (void* b : buf)
        if (b) (void)cudaFree(b);
}

#endif

void rb_warm(void* handle) {
    constexpr int n_in = 2048, n_out = 2048, T = 1024;
    void* buf[3] = {nullptr, nullptr, nullptr};
    const std::size_t bytes[3] = {std::size_t(n_in) * n_out * 2, std::size_t(n_in) * T * 2, std::size_t(n_out) * T * 4};
    bool ok = true;
    for (int i = 0; i < 3 && ok; ++i) {
        ok = cudaMalloc(&buf[i], bytes[i]) == cudaSuccess;
        if (ok) ok = cudaMemset(buf[i], 0, bytes[i]) == cudaSuccess;
    }
    if (ok) {
        gemm_impl(static_cast<Handle*>(handle), static_cast<const std::uint16_t*>(buf[0]), static_cast<const std::uint16_t*>(buf[1]), static_cast<float*>(buf[2]), n_in, n_out, T, 1.f);
        ok = cudaDeviceSynchronize() == cudaSuccess;
    }
    if (!ok) (void)cudaGetLastError();
    for (void* b : buf)
        if (b) (void)cudaFree(b);
}

}
