#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#if defined(STARLIGHT_FN_HIPBLASLT)
#include <hipblaslt/hipblaslt.h>
#endif

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <tuple>
#include <vector>


namespace starlight::flash_next {

namespace {
[[noreturn]] void die(const char* what, int code) {
    std::fprintf(stderr, "flash_next: BLAS failure in %s (status %d)\n", what, code);
    std::abort();
}

#if defined(STARLIGHT_FN_HIPBLASLT)
constexpr std::size_t kLtWorkspace = 32u << 20;

struct Plan {
    hipblasLtMatmulDesc_t op = nullptr;
    hipblasLtMatrixLayout_t A = nullptr, B = nullptr, C = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    std::size_t ws = 0;
    bool ok = false;
};
#endif

struct Handle {
    rocblas_handle rb = nullptr;
#if defined(STARLIGHT_FN_HIPBLASLT)
    bool use_lt = true;
    bool tune_lt = false;
    hipblasLtHandle_t lt = nullptr;
    hipStream_t stream = nullptr;
    void* ws = nullptr;
    hipblasLtMatmulPreference_t pref = nullptr;
    std::map<std::tuple<int, int, int>, Plan> plans;
#endif
};
}


void* rb_create(void* stream) {
    auto* h = new Handle();
    if (const rocblas_status st = rocblas_create_handle(&h->rb); st != rocblas_status_success) die("rocblas_create_handle", static_cast<int>(st));
    if (const rocblas_status st = rocblas_set_stream(h->rb, static_cast<hipStream_t>(stream)); st != rocblas_status_success) die("rocblas_set_stream", static_cast<int>(st));
#if defined(STARLIGHT_FN_HIPBLASLT)
    if (const char* g = std::getenv("STARLIGHT_FN_GEMM")) h->use_lt = std::strcmp(g, "rocblas") != 0;
    if (h->use_lt) {
        h->stream = static_cast<hipStream_t>(stream);
        if (const hipblasStatus_t st = hipblasLtCreate(&h->lt); st != HIPBLAS_STATUS_SUCCESS) die("hipblasLtCreate", static_cast<int>(st));
        if (const hipError_t e = hipMalloc(&h->ws, kLtWorkspace); e != hipSuccess) {
            (void)hipGetLastError();
            h->ws = nullptr;
            hipblasLtDestroy(h->lt);
            h->lt = nullptr;
            h->use_lt = false;
            std::fprintf(stderr, "flash_next: no device memory for the hipBLASLt workspace (%zu MiB): prefill GEMMs through rocBLAS\n", kLtWorkspace >> 20);
            return h;
        }
        if (const hipblasStatus_t st = hipblasLtMatmulPreferenceCreate(&h->pref); st != HIPBLAS_STATUS_SUCCESS) die("hipblasLtMatmulPreferenceCreate", static_cast<int>(st));
        const std::size_t ws = kLtWorkspace;
        if (const hipblasStatus_t st = hipblasLtMatmulPreferenceSetAttribute(h->pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof ws); st != HIPBLAS_STATUS_SUCCESS)
            die("hipblasLtMatmulPreferenceSetAttribute", static_cast<int>(st));
        int dev = 0;
        hipDeviceProp_t prop{};
        if (hipGetDevice(&dev) == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess) {
            if (std::strncmp(prop.gcnArchName, "gfx1100", 7) == 0) h->tune_lt = true;
        }
        if (const char* t = std::getenv("STARLIGHT_FN_LT_TUNE")) h->tune_lt = std::atoi(t) != 0;
        std::fprintf(stderr, "flash_next: prefill GEMMs through hipBLASLt directly (%s cached per shape, %zu MiB workspace)\n",
                     h->tune_lt ? "heuristic ranks 4/5 preferred (the MI16x16x1 tiles 0..3 are 5-15x slower on gfx1100, gemm_tune.cpp)" : "heuristic pick", ws >> 20);
    } else {
        std::fprintf(stderr, "flash_next: prefill GEMMs through rocBLAS (STARLIGHT_FN_GEMM=rocblas)\n");
    }
#endif
    return h;
}

void rb_destroy(void* handle) {
    auto* h = static_cast<Handle*>(handle);
    if (!h) return;
#if defined(STARLIGHT_FN_HIPBLASLT)
    for (auto& kv : h->plans) {
        Plan& p = kv.second;
        if (p.A) hipblasLtMatrixLayoutDestroy(p.A);
        if (p.B) hipblasLtMatrixLayoutDestroy(p.B);
        if (p.C) hipblasLtMatrixLayoutDestroy(p.C);
        if (p.op) hipblasLtMatmulDescDestroy(p.op);
    }
    if (h->pref) hipblasLtMatmulPreferenceDestroy(h->pref);
    if (h->ws) (void)hipFree(h->ws);
    if (h->lt) hipblasLtDestroy(h->lt);
#endif
    if (h->rb) rocblas_destroy_handle(h->rb);
    delete h;
}


namespace {
struct ShapeLog {
    std::map<std::tuple<int, int, int>, long> m;
    bool on = std::getenv("STARLIGHT_FN_RB_LOG") != nullptr;
    ~ShapeLog() {
        if (!on) return;
        for (const auto& kv : m) std::fprintf(stderr, "flash_next: rb_gemm shape n_in=%d n_out=%d T=%d calls=%ld\n", std::get<0>(kv.first), std::get<1>(kv.first), std::get<2>(kv.first), kv.second);
    }
};
ShapeLog g_shapes;

void gemm_rocblas(rocblas_handle rb, const std::uint16_t* W, const std::uint16_t* X, float* Y, int n_in, int n_out, int T, float alpha) {
    const float beta = 0.f;
    const rocblas_status st = rocblas_gemm_ex(rb, rocblas_operation_transpose, rocblas_operation_none, n_out, T, n_in, &alpha, W, rocblas_datatype_bf16_r, n_in, X, rocblas_datatype_bf16_r, n_in,
                                              &beta, Y, rocblas_datatype_f32_r, n_out, Y, rocblas_datatype_f32_r, n_out, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    if (st != rocblas_status_success) die("rocblas_gemm_ex", static_cast<int>(st));
}

#if defined(STARLIGHT_FN_HIPBLASLT)
Plan& plan_for(Handle& h, int n_in, int n_out, int T) {
    const auto key = std::make_tuple(n_in, n_out, T);
    auto it = h.plans.find(key);
    if (it != h.plans.end()) return it->second;
    Plan& p = h.plans[key];
    auto lk = [](hipblasStatus_t s, const char* what) {
        if (s != HIPBLAS_STATUS_SUCCESS) die(what, static_cast<int>(s));
    };
    lk(hipblasLtMatmulDescCreate(&p.op, HIPBLAS_COMPUTE_32F, HIP_R_32F), "hipblasLtMatmulDescCreate");
    const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    lk(hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta), "hipblasLtMatmulDescSetAttribute(TRANSA)");
    lk(hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb), "hipblasLtMatmulDescSetAttribute(TRANSB)");
    lk(hipblasLtMatrixLayoutCreate(&p.A, HIP_R_16BF, n_in, n_out, n_in), "hipblasLtMatrixLayoutCreate(A)");
    lk(hipblasLtMatrixLayoutCreate(&p.B, HIP_R_16BF, n_in, T, n_in), "hipblasLtMatrixLayoutCreate(B)");
    lk(hipblasLtMatrixLayoutCreate(&p.C, HIP_R_32F, n_out, T, n_out), "hipblasLtMatrixLayoutCreate(C)");
    constexpr int kMaxAlgos = 16;
    hipblasLtMatmulHeuristicResult_t res[kMaxAlgos];
    int got = 0;
    const int req = h.tune_lt ? kMaxAlgos : 4;
    const hipblasStatus_t hs = hipblasLtMatmulAlgoGetHeuristic(h.lt, p.op, p.A, p.B, p.C, p.C, h.pref, req, res, &got);
    if (hs == HIPBLAS_STATUS_SUCCESS) {
        if (h.tune_lt && got > 4) {
            const int pref_idx = (n_out <= 512 && got > 5 && res[5].state == HIPBLAS_STATUS_SUCCESS && res[5].workspaceSize <= kLtWorkspace) ? 5 : 4;
            for (int i = pref_idx; i < got; ++i)
                if (res[i].state == HIPBLAS_STATUS_SUCCESS && res[i].workspaceSize <= kLtWorkspace) {
                    p.algo = res[i].algo;
                    p.ws = res[i].workspaceSize;
                    p.ok = true;
                    break;
                }
        }
        if (!p.ok) {
            for (int i = 0; i < got; ++i)
                if (res[i].state == HIPBLAS_STATUS_SUCCESS && res[i].workspaceSize <= kLtWorkspace) {
                    p.algo = res[i].algo;
                    p.ws = res[i].workspaceSize;
                    p.ok = true;
                    break;
                }
        }
    }
    if (!p.ok) std::fprintf(stderr, "flash_next: hipBLASLt has no algorithm for n_in=%d n_out=%d T=%d (status %d, %d results): this shape goes through rocBLAS\n", n_in, n_out, T, static_cast<int>(hs), got);
    return p;
}
#endif
}

namespace {
void gemm_impl(Handle* h, const std::uint16_t* W, const std::uint16_t* X, float* Y, int n_in, int n_out, int T, float alpha) {
#if defined(STARLIGHT_FN_HIPBLASLT)
    if (h->use_lt) {
        Plan& p = plan_for(*h, n_in, n_out, T);
        if (p.ok) {
            const float beta = 0.f;
            const hipblasStatus_t st = hipblasLtMatmul(h->lt, p.op, &alpha, W, p.A, X, p.B, &beta, Y, p.C, Y, p.C, &p.algo, h->ws, p.ws, h->stream);
            if (st != HIPBLAS_STATUS_SUCCESS) die("hipblasLtMatmul", static_cast<int>(st));
            return;
        }
    }
#endif
    gemm_rocblas(h->rb, W, X, Y, n_in, n_out, T, alpha);
}
}

void rb_gemm(void* handle, const std::uint16_t* W, const std::uint16_t* X, float* Y, int n_in, int n_out, int T, float alpha) {
    if (g_shapes.on) ++g_shapes.m[std::make_tuple(n_in, n_out, T)];
    gemm_impl(static_cast<Handle*>(handle), W, X, Y, n_in, n_out, T, alpha);
}


void rb_warm(void* handle) {
    constexpr int n_in = 2048, n_out = 2048, T = 1024;
    void* buf[3] = {nullptr, nullptr, nullptr};
    const std::size_t bytes[3] = {std::size_t(n_in) * n_out * 2, std::size_t(n_in) * T * 2, std::size_t(n_out) * T * 4};
    bool ok = true;
    for (int i = 0; i < 3 && ok; ++i) {
        ok = hipMalloc(&buf[i], bytes[i]) == hipSuccess;
        if (ok) ok = hipMemset(buf[i], 0, bytes[i]) == hipSuccess;
    }
    if (ok) {
        gemm_impl(static_cast<Handle*>(handle), static_cast<const std::uint16_t*>(buf[0]), static_cast<const std::uint16_t*>(buf[1]), static_cast<float*>(buf[2]), n_in, n_out, T, 1.f);
        ok = hipDeviceSynchronize() == hipSuccess;
    }
    if (!ok) (void)hipGetLastError();
    for (void* b : buf)
        if (b) (void)hipFree(b);
}

}
