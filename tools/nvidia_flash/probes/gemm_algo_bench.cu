#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) { std::fprintf(stderr, "%s:%d CUDA %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); std::exit(2); } \
    } while (0)
#define CB(x)                                                                                   \
    do {                                                                                        \
        cublasStatus_t s_ = (x);                                                                \
        if (s_ != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "%s:%d cuBLAS %d\n", __FILE__, __LINE__, int(s_)); std::exit(2); } \
    } while (0)

namespace {
struct Shape { int n_in, n_out, T; };

__global__ void fill_k(__half* p, size_t n, unsigned seed, float scale) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = unsigned(i) * 2654435761u + seed;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    p[i] = __float2half(((x & 0xffff) / 65535.f - 0.5f) * scale);
}
__global__ void fill_bf_k(__nv_bfloat16* p, size_t n, unsigned seed, float scale) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned x = unsigned(i) * 2654435761u + seed;
    x ^= x >> 15; x *= 2246822519u; x ^= x >> 13; x *= 3266489917u; x ^= x >> 16;
    p[i] = __float2bfloat16(((x & 0xffff) / 65535.f - 0.5f) * scale);
}

struct Cand {
    cublasLtMatmulAlgo_t algo;
    size_t ws = 0;
    int id = 0, tile = 0, stages = 0, swz = 0, custom = 0, splitk = 0, red = 0;
    float us = 0;
    bool same = false;
    bool from_heur = false;
};

std::vector<Shape> parse_shapes(const char* s) {
    std::vector<Shape> v;
    std::string t(s);
    size_t p = 0;
    while (p < t.size()) {
        size_t q = t.find(';', p);
        if (q == std::string::npos) q = t.size();
        Shape sh{};
        if (std::sscanf(t.substr(p, q - p).c_str(), "%d,%d,%d", &sh.n_in, &sh.n_out, &sh.T) == 3) v.push_back(sh);
        p = q + 1;
    }
    return v;
}
}

int main(int argc, char** argv) {
    std::string shapes = "2560,10240,512;2560,6144,512;2560,12288,512;6144,2560,512;10240,328,512;320,10240,512";
    int top = 8, reps = 40;
    bool bf16 = false;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--shapes") && i + 1 < argc) shapes = argv[++i];
        else if (!std::strcmp(argv[i], "--top") && i + 1 < argc) top = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = std::atoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--bf16")) bf16 = true;
    }
    setenv("CUBLAS_WORKSPACE_CONFIG", ":16:8", 0);
    cublasHandle_t h; CB(cublasCreate(&h));
    cublasLtHandle_t lt; CB(cublasLtCreate(&lt));
    cudaStream_t st; CK(cudaStreamCreate(&st)); CB(cublasSetStream(h, st));
    const size_t kWs = 32u << 20;
    void* ws; CK(cudaMalloc(&ws, kWs)); CB(cublasSetWorkspace(h, ws, kWs));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("device %s  SMs %d  cc %d.%d  compute %s\n", prop.name, prop.multiProcessorCount, prop.major, prop.minor, bf16 ? "bf16 x bf16 -> f32 (CUBLAS_COMPUTE_32F)" : "fp16 x fp16 -> fp16, fp16 accumulate (CUBLAS_COMPUTE_16F)");
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));

    for (const Shape& sh : parse_shapes(shapes.c_str())) {
        const int m = sh.n_out, n = sh.T, k = sh.n_in;
        const size_t nW = size_t(m) * k, nX = size_t(n) * k, nY = size_t(m) * n;
        const size_t ysz = bf16 ? 4 : 2;
        void *W, *X, *Y, *Yc;
        CK(cudaMalloc(&W, nW * 2)); CK(cudaMalloc(&X, nX * 2)); CK(cudaMalloc(&Y, nY * ysz)); CK(cudaMalloc(&Yc, nY * ysz));
        if (bf16) {
            fill_bf_k<<<unsigned((nW + 255) / 256), 256, 0, st>>>(static_cast<__nv_bfloat16*>(W), nW, 1, 0.05f);
            fill_bf_k<<<unsigned((nX + 255) / 256), 256, 0, st>>>(static_cast<__nv_bfloat16*>(X), nX, 2, 2.f);
        } else {
            fill_k<<<unsigned((nW + 255) / 256), 256, 0, st>>>(static_cast<__half*>(W), nW, 1, 0.05f);
            fill_k<<<unsigned((nX + 255) / 256), 256, 0, st>>>(static_cast<__half*>(X), nX, 2, 2.f);
        }
        CK(cudaStreamSynchronize(st));
        const __half ha = __float2half(1.f), hb = __float2half(0.f);
        const float fa = 1.f, fb = 0.f;
        auto run_default = [&](void* out) {
            if (bf16) CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &fa, W, CUDA_R_16BF, k, X, CUDA_R_16BF, k, &fb, out, CUDA_R_32F, m, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            else CB(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &ha, W, CUDA_R_16F, k, X, CUDA_R_16F, k, &hb, out, CUDA_R_16F, m, CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };
        auto time_it = [&](auto&& fn, int warm, int nrep) {
            for (int i = 0; i < warm; ++i) fn();
            CK(cudaEventRecord(e0, st));
            for (int i = 0; i < nrep; ++i) fn();
            CK(cudaEventRecord(e1, st));
            CK(cudaEventSynchronize(e1));
            float ms = 0; CK(cudaEventElapsedTime(&ms, e0, e1));
            return ms * 1000.f / nrep;
        };
        auto def_fn = [&]() { run_default(Y); };
        def_fn(); CK(cudaStreamSynchronize(st));
        const float us_def = time_it(def_fn, 5, reps);
        const double flop = 2.0 * m * n * double(k);
        std::printf("\n== n_in=%d n_out=%d T=%d  (M=%d N=%d K=%d, tiles of 128x128: %d x %d = %d CTAs on %d SMs)\n", k, m, n, m, n, k, (m + 127) / 128, (n + 127) / 128, ((m + 127) / 128) * ((n + 127) / 128), prop.multiProcessorCount);
        std::printf("   cublasGemmEx default: %8.1f us  %6.1f TFLOPS\n", us_def, flop / (us_def * 1e-6) / 1e12);

        cublasLtMatmulDesc_t op;
        CB(cublasLtMatmulDescCreate(&op, bf16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_16F, bf16 ? CUDA_R_32F : CUDA_R_16F));
        cublasOperation_t ta = CUBLAS_OP_T, tb = CUBLAS_OP_N;
        CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta));
        CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb));
        cublasLtMatrixLayout_t Ad, Bd, Cd;
        const cudaDataType in_t = bf16 ? CUDA_R_16BF : CUDA_R_16F, out_t = bf16 ? CUDA_R_32F : CUDA_R_16F;
        CB(cublasLtMatrixLayoutCreate(&Ad, in_t, k, m, k));
        CB(cublasLtMatrixLayoutCreate(&Bd, in_t, k, n, k));
        CB(cublasLtMatrixLayoutCreate(&Cd, out_t, m, n, m));
        cublasLtMatmulPreference_t pref;
        CB(cublasLtMatmulPreferenceCreate(&pref));
        CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &kWs, sizeof kWs));

        std::vector<Cand> cands;
        auto describe = [&](Cand& c) {
            size_t w = 0;
            cublasLtMatmulAlgoConfigGetAttribute(&c.algo, CUBLASLT_ALGO_CONFIG_ID, &c.id, sizeof c.id, &w);
            cublasLtMatmulAlgoConfigGetAttribute(&c.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &c.tile, sizeof c.tile, &w);
            cublasLtMatmulAlgoConfigGetAttribute(&c.algo, CUBLASLT_ALGO_CONFIG_STAGES_ID, &c.stages, sizeof c.stages, &w);
            cublasLtMatmulAlgoConfigGetAttribute(&c.algo, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &c.swz, sizeof c.swz, &w);
            cublasLtMatmulAlgoConfigGetAttribute(&c.algo, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &c.custom, sizeof c.custom, &w);
            cublasLtMatmulAlgoConfigGetAttribute(&c.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &c.splitk, sizeof c.splitk, &w);
            cublasLtMatmulAlgoConfigGetAttribute(&c.algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &c.red, sizeof c.red, &w);
        };
        {
            std::vector<cublasLtMatmulHeuristicResult_t> res(64);
            int nres = 0;
            CB(cublasLtMatmulAlgoGetHeuristic(lt, op, Ad, Bd, Cd, Cd, pref, 64, res.data(), &nres));
            for (int i = 0; i < nres; ++i) {
                if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
                Cand c; c.algo = res[i].algo; c.ws = res[i].workspaceSize; c.from_heur = true; describe(c);
                cands.push_back(c);
            }
            std::printf("   heuristic returned %d algorithms\n", nres);
        }
        {
            int ids[256], nid = 0;
            CB(cublasLtMatmulAlgoGetIds(lt, bf16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_16F, bf16 ? CUDA_R_32F : CUDA_R_16F, in_t, in_t, out_t, out_t, 256, ids, &nid));
            for (int ai = 0; ai < nid; ++ai) {
                cublasLtMatmulAlgo_t algo;
                if (cublasLtMatmulAlgoInit(lt, bf16 ? CUBLAS_COMPUTE_32F : CUBLAS_COMPUTE_16F, bf16 ? CUDA_R_32F : CUDA_R_16F, in_t, in_t, out_t, out_t, ids[ai], &algo) != CUBLAS_STATUS_SUCCESS) continue;
                size_t w = 0;
                std::vector<uint32_t> tiles(512), stages(512);
                size_t ntile_b = 0, nst_b = 0;
                cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_TILE_IDS, tiles.data(), tiles.size() * 4, &ntile_b);
                cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_STAGES_IDS, stages.data(), stages.size() * 4, &nst_b);
                int nt = int(ntile_b / 4), ns = int(nst_b / 4);
                if (nt == 0) { tiles[0] = 0; nt = 1; }
                if (ns == 0) { stages[0] = 0; ns = 1; }
                int swz_max = 0, cust_max = 0;
                cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT, &swz_max, sizeof swz_max, &w);
                cublasLtMatmulAlgoCapGetAttribute(&algo, CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX, &cust_max, sizeof cust_max, &w);
                for (int ti = 0; ti < nt; ++ti)
                    for (int si = 0; si < ns; ++si)
                        for (int sw = 0; sw <= std::min(swz_max, 1); ++sw)
                            for (int co = 0; co <= std::min(cust_max, 3); ++co) {
                                cublasLtMatmulAlgo_t a = algo;
                                const int one = 1, zero = 0;
                                const uint32_t tid = tiles[ti], sid = stages[si];
                                if (nt > 0 && ntile_b) cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_TILE_ID, &tid, sizeof tid);
                                if (ns > 0 && nst_b) cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_STAGES_ID, &sid, sizeof sid);
                                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &one, sizeof one);
                                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, &sw, sizeof sw);
                                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, &co, sizeof co);
                                cublasLtMatmulAlgoConfigSetAttribute(&a, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &zero, sizeof zero);
                                cublasLtMatmulHeuristicResult_t chk{};
                                if (cublasLtMatmulAlgoCheck(lt, op, Ad, Bd, Cd, Cd, &a, &chk) != CUBLAS_STATUS_SUCCESS) continue;
                                if (chk.state != CUBLAS_STATUS_SUCCESS || chk.workspaceSize > kWs) continue;
                                Cand c; c.algo = a; c.ws = chk.workspaceSize; describe(c);
                                cands.push_back(c);
                            }
            }
            std::printf("   %zu valid configurations (heuristic list + sweep, split-K 1 unless the heuristic chose otherwise)\n", cands.size());
        }
        std::vector<Cand> uniq;
        for (const Cand& c : cands) {
            bool dup = false;
            for (const Cand& u : uniq) if (!std::memcmp(&u.algo, &c.algo, sizeof c.algo)) { dup = true; break; }
            if (!dup) uniq.push_back(c);
        }
        cands.swap(uniq);
        std::vector<unsigned char> ref(nY * ysz), got(nY * ysz);
        CK(cudaMemcpy(ref.data(), Y, nY * ysz, cudaMemcpyDeviceToHost));
        for (Cand& c : cands) {
            auto fn = [&]() {
                cublasStatus_t s = cublasLtMatmul(lt, op, bf16 ? static_cast<const void*>(&fa) : static_cast<const void*>(&ha), W, Ad, X, Bd, bf16 ? static_cast<const void*>(&fb) : static_cast<const void*>(&hb), Yc, Cd, Yc, Cd, &c.algo, ws, kWs, st);
                if (s != CUBLAS_STATUS_SUCCESS) c.us = -1;
            };
            c.us = 0;
            fn();
            if (cudaStreamSynchronize(st) != cudaSuccess || c.us < 0) { (void)cudaGetLastError(); c.us = 1e9f; continue; }
            CK(cudaMemcpy(got.data(), Yc, nY * ysz, cudaMemcpyDeviceToHost));
            c.same = std::memcmp(ref.data(), got.data(), ref.size()) == 0;
            c.us = time_it(fn, 2, 6);
        }
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.us < b.us; });
        const int nshow = std::min<int>(top, int(cands.size()));
        for (int i = 0; i < nshow; ++i) {
            Cand& c = cands[i];
            auto fn = [&]() { (void)cublasLtMatmul(lt, op, bf16 ? static_cast<const void*>(&fa) : static_cast<const void*>(&ha), W, Ad, X, Bd, bf16 ? static_cast<const void*>(&fb) : static_cast<const void*>(&hb), Yc, Cd, Yc, Cd, &c.algo, ws, kWs, st); };
            c.us = time_it(fn, 5, reps);
        }
        std::sort(cands.begin(), cands.begin() + nshow, [](const Cand& a, const Cand& b) { return a.us < b.us; });
        const float us_def2 = time_it(def_fn, 5, reps);
        std::printf("   cublasGemmEx default (again): %8.1f us\n", us_def2);
        std::printf("   %-3s %-5s %-5s %-6s %-4s %-6s %-6s %-5s %-9s %-8s %-7s %s\n", "#", "algo", "tile", "stages", "swz", "custom", "splitK", "red", "us", "TFLOPS", "vs def", "bits==default");
        for (int i = 0; i < nshow; ++i) {
            const Cand& c = cands[i];
            std::printf("   %-3d %-5d %-5d %-6d %-4d %-6d %-6d %-5d %-9.1f %-8.1f %+6.1f%% %s%s\n", i, c.id, c.tile, c.stages, c.swz, c.custom, c.splitk, c.red, c.us, flop / (c.us * 1e-6) / 1e12, (c.us / us_def2 - 1.f) * 100.f, c.same ? "yes" : "NO", c.from_heur ? "  (heuristic list)" : "");
        }
        const Cand* best = nullptr;
        for (const Cand& c : cands) if (c.same && c.splitk <= 1 && c.red == 0 && c.us < 1e8f) { best = &c; break; }
        if (best) {
            Cand b = *best;
            auto fn = [&]() { (void)cublasLtMatmul(lt, op, bf16 ? static_cast<const void*>(&fa) : static_cast<const void*>(&ha), W, Ad, X, Bd, bf16 ? static_cast<const void*>(&fb) : static_cast<const void*>(&hb), Yc, Cd, Yc, Cd, &b.algo, ws, kWs, st); };
            const float us_b = time_it(fn, 5, reps), us_d = time_it(def_fn, 5, reps);
            std::printf("   BEST bit-identical: algo %d tile %d stages %d swz %d custom %d: %.1f us vs default %.1f us (%+.1f %%)\n", b.id, b.tile, b.stages, b.swz, b.custom, us_b, us_d, (us_b / us_d - 1.f) * 100.f);
        } else {
            std::printf("   no bit-identical candidate timed\n");
        }
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(Ad); cublasLtMatrixLayoutDestroy(Bd); cublasLtMatrixLayoutDestroy(Cd);
        cublasLtMatmulDescDestroy(op);
        CK(cudaFree(W)); CK(cudaFree(X)); CK(cudaFree(Y)); CK(cudaFree(Yc));
    }
    return 0;
}
