#include "qx8_staged_format.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <vector>

namespace a275 {
void copy_lut(unsigned char*);
void run_stage(const void*, int, int, unsigned char*, unsigned char*, unsigned char*, cudaStream_t);
void run_gemm(const unsigned char*, const unsigned char*, const unsigned char*,
              const unsigned char*, const unsigned char*, void*, int, int, int, int, int,
              cudaStream_t);
int  sync(cudaStream_t);
}

namespace {
using starlight::tools::qx8::e4m3fn_to_f32;
using starlight::tools::qx8::f32_to_bf16_rn;
using starlight::tools::qx8::bf16_to_f32;
using starlight::tools::qx8::qx8_f32_to_f16_exact;

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++failures;
}
bool zeq(std::uint8_t a, std::uint8_t c) {
    return a == c || ((a & 0x7F) == 0 && (c & 0x7F) == 0);
}
}

int main() {
    std::printf("275-GOLDEN: e4m3 verify pipeline vs A6 single-home reference (T=6 band)\n");
    {
        unsigned char lut[16];
        a275::copy_lut(lut);
        double want[16]; for (int c = 0; c < 16; ++c) want[c] = (c ^ 8) - 8;
        int bad = 0;
        for (int c = 0; c < 16; ++c) {
            const double v = e4m3fn_to_f32(lut[c]);
            if (std::fabs(v - want[c]) > 0.0) { ++bad;
                std::printf("    LUT c=%d -> %.6f want %.1f\n", c, v, want[c]); }
        }
        check(bad == 0, "LUT(16) == decode_pair values exactly (-8..7, all-e4m3-normal)");
    }
    constexpr int k = 5120, t = 6;
    std::mt19937 g(20260915u);
    for (const int n : {2048, 3072, 6144}) {
        std::vector<float> hx(static_cast<size_t>(k) * t);
        std::uniform_real_distribution<float> d(-0.02f, 0.02f);
        for (auto& v : hx) v = d(g);
        std::vector<std::uint16_t> hbx(hx.size());
        for (size_t i = 0; i < hx.size(); ++i) hbx[i] = f32_to_bf16_rn(hx[i]);
        std::vector<std::uint8_t> hc(static_cast<size_t>(n) * (k / 2));
        for (auto& v : hc) v = static_cast<std::uint8_t>(g());
        std::vector<std::uint16_t> hs(static_cast<size_t>(n) * (k / 64));
        std::uniform_real_distribution<float> ds(0.001f, 0.01f);
        for (auto& v : hs) v = qx8_f32_to_f16_exact(ds(g));
        std::vector<std::uint8_t> he0(static_cast<size_t>(8) * k), he1(static_cast<size_t>(8) * k),
                                    hp(static_cast<size_t>(8) * (k / 32));
        {
            std::vector<float> zero32(32, 0.0f);
            for (int col = 0; col < 8; ++col)
                for (int b = 0; b < k / 32; ++b) {
                    std::vector<float> blk(32, 0.0f);
                    if (col < t) for (int q = 0; q < 32; ++q)
                        blk[q] = bf16_to_f32(hbx[(size_t)col * k + (size_t)b * 32 + q]);
                    auto o = starlight::tools::qx8::xf8s_quantize_block32(blk.data());
                    std::memcpy(&he0[(size_t)col * k + b * 32], o.e0, 32);
                    std::memcpy(&he1[(size_t)col * k + b * 32], o.e1, 32);
                    hp[(size_t)col * (k / 32) + b] = o.scale_byte;
                    (void)zero32;
                }
        }
        __nv_bfloat16 *dx; std::uint8_t *dc, *dsc, *de0, *de1, *dpb, *doutb;
        std::vector<__nv_bfloat16> hcx(hx.size());
        for (size_t i = 0; i < hx.size(); ++i) hcx[i] = __float2bfloat16(bf16_to_f32(hbx[i]));
        cudaMalloc(&dx, hcx.size() * 2); cudaMemcpy(dx, hcx.data(), hcx.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&dc, hc.size());  cudaMemcpy(dc, hc.data(), hc.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&dsc, hs.size() * 2); cudaMemcpy(dsc, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&de0, he0.size()); cudaMalloc(&de1, he1.size()); cudaMalloc(&dpb, hp.size());
        cudaMalloc(&doutb, sizeof(__nv_bfloat16) * (size_t)n * 8);
        a275::run_stage(dx, k, t, de0, de1, dpb, 0);
        {
            std::vector<std::uint8_t> ge0(he0.size()), ge1(he1.size()), gp(hp.size());
            cudaMemcpy(ge0.data(), de0, ge0.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(ge1.data(), de1, ge1.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(gp.data(), dpb, gp.size(), cudaMemcpyDeviceToHost);
            size_t bad = 0, tot = 0;
            for (size_t i = 0; i < ge0.size(); ++i) { ++tot; if (!zeq(ge0[i], he0[i])) ++bad; }
            for (size_t i = 0; i < ge1.size(); ++i) { ++tot; if (!zeq(ge1[i], he1[i])) ++bad; }
            if (bad == 0) { for (size_t i = 0; i < gp.size(); ++i) { ++tot; if (gp[i] != hp[i]) ++bad; } }
            char msg[128];
            std::snprintf(msg, sizeof msg, "n=%d: device staging == A6 reference, %zu/%zu (zeros value-equal)", n, tot - bad, tot);
            check(bad == 0, msg);
            if (bad) {
                long shown = 0;
                for (size_t i = 0; i < ge0.size() && shown < 6; ++i)
                    if (!zeq(ge0[i], he0[i]) || !zeq(ge1[i], he1[i])) {
                        std::printf("    dev e0=%02x/%02x e1=%02x/%02x vs ref  col=%zu q=%zu x=%.9g\n",
                                    ge0[i], he0[i], ge1[i], he1[i], i / (size_t)k, i % (size_t)k,
                                    bf16_to_f32(hbx[i])); ++shown; }
                for (size_t i = 0; i < gp.size() && shown < 6; ++i)
                    if (gp[i] != hp[i]) { std::printf("    scale dev=%02x ref=%02x at %zu\n", gp[i], hp[i], i); ++shown; }
            }
        }
        cudaMemcpy(de0, he0.data(), he0.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(de1, he1.data(), he1.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dpb, hp.data(), hp.size(), cudaMemcpyHostToDevice);
        a275::run_gemm(de0, de1, dpb, dc, dsc, doutb, n, n, k, t, k / 64, 0);
        std::vector<__nv_bfloat16> hout((size_t)n * 8);
        cudaMemcpy(hout.data(), doutb, hout.size() * 2, cudaMemcpyDeviceToHost);
        double acc = 0, ref2 = 0, mx = 0;
        for (int row = 0; row < n; ++row) {
            for (int col = 0; col < t; ++col) {
                double a0 = 0, a1 = 0;
                double sum = 0;
                for (int s = 0; s < k / 32; ++s) {
                    double c0 = 0, c1 = 0;
                    const int g = s >> 1;
                    for (int q = 0; q < 32; ++q) {
                        const int kb = s * 32 + q;
                        const int nib = (hc[(size_t)row * (k / 2) + (kb >> 1)] >> ((kb & 1) * 4)) & 0xF;
                        const double w = (nib ^ 8) - 8;
                        c0 += w * e4m3fn_to_f32(he0[(size_t)col * k + kb]);
                        c1 += w * e4m3fn_to_f32(he1[(size_t)col * k + kb]);
                    }
                    const double sw = bf16_to_f32(0), dummy = 0; (void)sw; (void)dummy;
                    const __half hh = *reinterpret_cast<const __half*>(&hs[(size_t)row * (k / 64) + g]);
                    const double sx = std::ldexp(1.0, (int)hp[(size_t)col * (k / 32) + s] - 127);
                    sum += __half2float(hh) * sx * (c0 + c1 / 16.0);
                    (void)a0; (void)a1;
                }
                const double got = __bfloat162float(hout[(size_t)col * n + row]);
                acc += (got - sum) * (got - sum);
                ref2 += sum * sum;
                if (std::fabs(got - sum) > mx) mx = std::fabs(got - sum);
            }
        }
        char msg[200];
        std::snprintf(msg, sizeof msg, "n=%d t=6 GEMM vs model: rel_l2=%.2e max=%.2e (store floor 3.9e-3 class)",
                      n, std::sqrt(acc / std::max(1e-300, ref2)), mx);
        check(std::sqrt(acc / std::max(1e-300, ref2)) < 6e-3, msg);
        std::printf("  [INFO] %s\n", msg);
        cudaFree(dx); cudaFree(dc); cudaFree(dsc); cudaFree(de0); cudaFree(de1); cudaFree(dpb); cudaFree(doutb);
    }
    std::printf("%s 275_GOLDEN_E4M3_VERIFY (%d failures)\n", failures ? "FAIL" : "OK", failures);
    return failures == 0 ? 0 : 1;
}
