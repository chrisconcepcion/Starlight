#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "targets/qwen3_8_flash_next/impl/kernels.h"

namespace k = starlight::flash_next::k;
namespace starlight::flash_next {
bool moe_combine_fast(const void* rows, const float* w, const float* sgate_logit, const float* shared, float* out, int T, int K, int D, bool rows16, void* stream);
bool moe_combine_fast_sh16(const void* rows, const float* w, const float* sgate_logit, const void* shared16, float* out, int T, int K, int D, void* stream);
}
namespace nf = starlight::flash_next;

#define CK(x)                                                                                              \
    do {                                                                                                   \
        cudaError_t e_ = (x);                                                                              \
        if (e_ != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                \
            return 2;                                                                                      \
        }                                                                                                  \
    } while (0)

template <class T> static T* dalloc(std::size_t n) {
    void* p = nullptr;
    if (cudaMalloc(&p, n * sizeof(T)) != cudaSuccess) {
        std::fprintf(stderr, "cudaMalloc failed\n");
        std::exit(2);
    }
    return static_cast<T*>(p);
}

__global__ void to_half_k(const float* __restrict__ in, unsigned short* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned short hb;
    asm("cvt.rn.satfinite.f16.f32 %0, %1;" : "=h"(hb) : "f"(in[i]));
    out[i] = hb;
}
__global__ void widen_k(const unsigned short* __restrict__ in, float* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __half2float(__ushort_as_half(in[i]));
}
__global__ void oracle_fma_combine_k(const float* __restrict__ rows, const float* __restrict__ w, const float* __restrict__ sgl,
                                     const float* __restrict__ shared, float* __restrict__ out, int K, int D, bool unfused_fault) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float a = 0.f;
    for (int k = 0; k < K; ++k) a = fmaf(w[t * K + k], rows[((size_t) t * K + k) * D + c], a);
    float y = a;
    if (shared != nullptr && sgl != nullptr) {
        const float sg = 1.f / (1.f + expf(-sgl[t]));
        y = unfused_fault ? __fadd_rn(a, __fmul_rn(sg, shared[(size_t) t * D + c]))
                          : fmaf(sg, shared[(size_t) t * D + c], a);
    }
    out[(size_t) t * D + c] = y;
}
__global__ void oracle_fma_inject_k(const float* __restrict__ rows, const float* __restrict__ w, const float* __restrict__ sgl,
                                    const float* __restrict__ shared, float* __restrict__ x, const float* __restrict__ inj,
                                    int K, int D, bool unfused_fault) {
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= D) return;
    float a = 0.f;
    for (int k = 0; k < K; ++k) a = fmaf(w[t * K + k], rows[((size_t) t * K + k) * D + c], a);
    float y = a;
    if (shared != nullptr && sgl != nullptr) {
        const float sg = 1.f / (1.f + expf(-sgl[t]));
        y = unfused_fault ? __fadd_rn(a, __fmul_rn(sg, shared[(size_t) t * D + c]))
                          : fmaf(sg, shared[(size_t) t * D + c], a);
    }
#pragma unroll
    for (int s = 0; s < 4; ++s) x[(size_t) t * 4 * D + (size_t) s * D + c] += y * inj[t * 4 + s];
}

static long diff_words(const std::vector<float>& a, const std::vector<float>& b) {
    long n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::uint32_t x, y;
        std::memcpy(&x, &a[i], 4);
        std::memcpy(&y, &b[i], 4);
        n += x != y;
    }
    return n;
}

int main(int argc, char** argv) {
    int fault = 0;
    unsigned seed = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--fault" && i + 1 < argc) fault = std::atoi(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = static_cast<unsigned>(std::atoi(argv[++i]));
    }
    struct Shape { int T, K, D; };
    const Shape shapes[] = {{1, 10, 2560}, {7, 10, 2560}, {512, 10, 2560}, {2048, 10, 2560}, {33, 8, 512}, {64, 16, 1024}, {5, 1, 64}};
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::uniform_real_distribution<float> ud(0.01f, 1.f);
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    long bad_f32 = 0, bad_f16 = 0, bad_range = 0, bad_sh16 = 0, bad_oracle = 0, bad_inj = 0;
    int cells = 0;
    for (const Shape& sh : shapes) {
        const std::size_t nrow = static_cast<std::size_t>(sh.T) * sh.K * sh.D;
        std::vector<float> rows(nrow), w(static_cast<std::size_t>(sh.T) * sh.K), sgl(sh.T), shared(static_cast<std::size_t>(sh.T) * sh.D);
        for (auto& v : rows) v = nd(rng) * 3.f * (ud(rng) > 0.995f ? 300.f : 1.f);
        for (int t = 0; t < sh.T; ++t) {
            float s = 0.f;
            for (int j = 0; j < sh.K; ++j) { w[static_cast<std::size_t>(t) * sh.K + j] = ud(rng); s += w[static_cast<std::size_t>(t) * sh.K + j]; }
            for (int j = 0; j < sh.K; ++j) w[static_cast<std::size_t>(t) * sh.K + j] /= s;
            sgl[t] = nd(rng) * 3.f;
        }
        for (auto& v : shared) v = nd(rng);
        float* d_rows = dalloc<float>(nrow);
        float* d_w = dalloc<float>(w.size());
        float* d_sgl = dalloc<float>(sgl.size());
        float* d_sh = dalloc<float>(shared.size());
        float* d_ref = dalloc<float>(shared.size());
        float* d_out = dalloc<float>(shared.size());
        unsigned short* d_h = dalloc<unsigned short>(nrow);
        float* d_rt = dalloc<float>(nrow);
        CK(cudaMemcpy(d_rows, rows.data(), nrow * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sgl, sgl.data(), sgl.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh, shared.data(), shared.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> ref(shared.size()), out(shared.size());

        k::moe_combine(d_rows, d_w, d_sgl, d_sh, d_ref, sh.T, sh.K, sh.D, st);
        float* d_wf = d_w;
        if (fault == 1) {
            d_wf = dalloc<float>(w.size());
            std::vector<float> w2 = w;
            w2[w2.size() - 1] = std::nextafter(w2[w2.size() - 1], 2.f);
            CK(cudaMemcpy(d_wf, w2.data(), w2.size() * 4, cudaMemcpyHostToDevice));
        }
        if (!nf::moe_combine_fast(d_rows, d_wf, d_sgl, d_sh, d_out, sh.T, sh.K, sh.D, false, st)) { std::printf("moe_combine_fast refused T=%d K=%d D=%d\n", sh.T, sh.K, sh.D); return 2; }
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(ref.data(), d_ref, ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost));
        const long d32 = diff_words(ref, out);
        bad_f32 += d32;

        to_half_k<<<static_cast<unsigned>((nrow + 255) / 256), 256, 0, st>>>(d_rows, d_h, nrow);
        widen_k<<<static_cast<unsigned>((nrow + 255) / 256), 256, 0, st>>>(d_h, d_rt, nrow);
        k::moe_combine(d_rt, d_w, d_sgl, d_sh, d_ref, sh.T, sh.K, sh.D, st);
        if (fault == 2 && sh.T > 1) {
            CK(cudaMemcpyAsync(d_rt + static_cast<std::size_t>(sh.K - 1) * sh.D, d_rt + static_cast<std::size_t>(sh.K) * sh.D + static_cast<std::size_t>(sh.K - 1) * sh.D, static_cast<std::size_t>(sh.D) * 4, cudaMemcpyDeviceToDevice, st));
            k::moe_combine(d_rt, d_w, d_sgl, d_sh, d_ref, sh.T, sh.K, sh.D, st);
        }
        if (!nf::moe_combine_fast(d_h, d_w, d_sgl, d_sh, d_out, sh.T, sh.K, sh.D, true, st)) { std::printf("moe_combine_fast (fp16) refused T=%d K=%d D=%d\n", sh.T, sh.K, sh.D); return 2; }
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(ref.data(), d_ref, ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost));
        const long d16 = diff_words(ref, out);
        bad_f16 += d16;

        unsigned short* d_sh16 = dalloc<unsigned short>(shared.size());
        float* d_shw = dalloc<float>(shared.size());
        to_half_k<<<static_cast<unsigned>((shared.size() + 255) / 256), 256, 0, st>>>(d_sh, d_sh16, shared.size());
        widen_k<<<static_cast<unsigned>((shared.size() + 255) / 256), 256, 0, st>>>(d_sh16, d_shw, shared.size());
        if (fault == 3) {
            float two[2];
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(two, d_shw, 8, cudaMemcpyDeviceToHost));
            std::swap(two[0], two[1]);
            CK(cudaMemcpy(d_shw, two, 8, cudaMemcpyHostToDevice));
        }
        k::moe_combine(d_rt, d_w, d_sgl, d_shw, d_ref, sh.T, sh.K, sh.D, st);
        if (!nf::moe_combine_fast_sh16(d_h, d_w, d_sgl, d_sh16, d_out, sh.T, sh.K, sh.D, st)) { std::printf("moe_combine_fast_sh16 refused T=%d K=%d D=%d\n", sh.T, sh.K, sh.D); return 2; }
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(ref.data(), d_ref, ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost));
        const long ds = diff_words(ref, out);
        bad_sh16 += ds;
        cudaFree(d_sh16); cudaFree(d_shw);

        const dim3 grid(static_cast<unsigned>((sh.D + 255) / 256), static_cast<unsigned>(sh.T));
        k::moe_combine(d_rows, d_w, d_sgl, d_sh, d_ref, sh.T, sh.K, sh.D, st);
        oracle_fma_combine_k<<<grid, 256, 0, st>>>(d_rows, d_w, d_sgl, d_sh, d_out, sh.K, sh.D, fault == 4);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(ref.data(), d_ref, ref.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(out.data(), d_out, out.size() * 4, cudaMemcpyDeviceToHost));
        const long dora = diff_words(ref, out);
        bad_oracle += dora;

        const std::size_t xlen = static_cast<std::size_t>(sh.T) * 4 * sh.D;
        std::vector<float> xinit(xlen), inj(static_cast<std::size_t>(sh.T) * 4), xref(xlen), xout(xlen);
        for (auto& v : xinit) v = nd(rng);
        for (auto& v : inj) v = nd(rng);
        float* d_xref = dalloc<float>(xlen);
        float* d_xout = dalloc<float>(xlen);
        float* d_inj = dalloc<float>(inj.size());
        CK(cudaMemcpy(d_xref, xinit.data(), xlen * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xout, xinit.data(), xlen * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_inj, inj.data(), inj.size() * 4, cudaMemcpyHostToDevice));
        k::moe_combine_inject(d_rows, d_w, d_sgl, d_sh, d_xref, d_inj, sh.T, sh.K, sh.D, st);
        oracle_fma_inject_k<<<grid, 256, 0, st>>>(d_rows, d_w, d_sgl, d_sh, d_xout, d_inj, sh.K, sh.D, fault == 4);
        CK(cudaGetLastError());
        CK(cudaStreamSynchronize(st));
        CK(cudaMemcpy(xref.data(), d_xref, xlen * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(xout.data(), d_xout, xlen * 4, cudaMemcpyDeviceToHost));
        const long dinj = diff_words(xref, xout);
        bad_inj += dinj;
        cudaFree(d_xref); cudaFree(d_xout); cudaFree(d_inj);

        std::printf("  T=%-5d K=%-2d D=%-5d f32 rows: %ld words differ   fp16 rows: %ld words differ   fp16 rows + fp16 shared: %ld words differ   fma oracle/inj: %ld/%ld\n",
                    sh.T, sh.K, sh.D, d32, d16, ds, dora, dinj);
        ++cells;
        if (d_wf != d_w) cudaFree(d_wf);
        cudaFree(d_rows); cudaFree(d_w); cudaFree(d_sgl); cudaFree(d_sh); cudaFree(d_ref); cudaFree(d_out); cudaFree(d_h); cudaFree(d_rt);
    }

    {
        const float in_h[8] = {1.0f, 70000.f, -70000.f, 65519.f, INFINITY, -INFINITY, NAN, 1e-9f};
        const unsigned short want[8] = {0x3C00, 0x7BFF, 0xFBFF, 0x7BFF, 0x7BFF, 0xFBFF, 0, 0};
        float* d_in = dalloc<float>(8);
        unsigned short* d_o = dalloc<unsigned short>(8);
        CK(cudaMemcpy(d_in, in_h, sizeof in_h, cudaMemcpyHostToDevice));
        to_half_k<<<1, 32, 0, st>>>(d_in, d_o, 8);
        unsigned short got[8];
        CK(cudaMemcpy(got, d_o, sizeof got, cudaMemcpyDeviceToHost));
        for (int i = 0; i < 6; ++i)
            if (got[i] != want[i]) { ++bad_range; std::printf("  range cell %d: %g -> 0x%04x, want 0x%04x\n", i, in_h[i], got[i], want[i]); }
        if ((got[6] & 0x7C00) != 0x7C00 || (got[6] & 0x03FF) == 0) { ++bad_range; std::printf("  range cell 6: NaN -> 0x%04x is not a NaN\n", got[6]); }
        cudaFree(d_in); cudaFree(d_o);
    }
    const bool ok = bad_f32 == 0 && bad_f16 == 0 && bad_range == 0 && bad_sh16 == 0 && bad_oracle == 0 && bad_inj == 0;
    std::printf("moe_combine: %d shape cells, f32 words differing %ld, fp16 words differing %ld, fp16-shared words differing %ld, fma-oracle differing %ld, fma-inject differing %ld, range cells wrong %ld\nVERDICT %s\n",
                cells, bad_f32, bad_f16, bad_sh16, bad_oracle, bad_inj, bad_range, ok ? "GREEN" : "RED");
    return ok ? 0 : 1;
}
