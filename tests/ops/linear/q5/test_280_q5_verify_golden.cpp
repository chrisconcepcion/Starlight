#include "qx8_staged_format.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <vector>
#include <random>

namespace a280 {
void copy_lut(unsigned char*);
void run_gemm(const unsigned char*, const unsigned char*, const unsigned char*,
              const unsigned char*, const unsigned char*, const unsigned char*,
              void*, int, int, int, int, int);
}
namespace a275 {
void run_stage(const void*, int, int, unsigned char*, unsigned char*, unsigned char*, cudaStream_t);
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
inline int q5_value(int e5) { return ((e5 ^ 0x10) - 0x10); }
}

int main() {
    std::printf("280-GOLDEN: Q5 e4m3 verify admission (LUT32, staging reuse, GEMM vs model @3584/3072 x5120 t=6)\n");
    {
        unsigned char lut[32];
        a280::copy_lut(lut);
        int bad = 0;
        for (int e5 = 0; e5 < 32; ++e5) {
            const double want = static_cast<double>(q5_value(e5));
            const double got = e4m3fn_to_f32(lut[e5]);
            if (got != want) { ++bad; std::printf("    LUT e5=%d got %.6f want %.6f\n", e5, got, want); }
        }
        check(bad == 0, "Q5 LUT(32) == (e5^0x10)-0x10 for every code, e4m3-exact (OFFSET-BIAS law, A6-281 trap-proof)");
    }
    constexpr int k = 5120, t = 6;
    for (const int n : {3584, 3072}) {
        std::mt19937 g(280u + n);
        std::uniform_real_distribution<float> d(-0.02f, 0.02f);
        std::vector<float> hx(static_cast<size_t>(k) * t);
        for (auto& v : hx) v = d(g);
        std::vector<std::uint16_t> hbx(hx.size());
        for (size_t i = 0; i < hx.size(); ++i) hbx[i] = f32_to_bf16_rn(hx[i]);
        const int groups = k / 64;
        std::vector<std::uint8_t> codes(static_cast<size_t>(n) * groups * 32),
                                  high(static_cast<size_t>(n) * groups * 8);
        for (auto& v : codes) v = static_cast<std::uint8_t>(g());
        for (auto& v : high) v = static_cast<std::uint8_t>(g());
        std::vector<std::uint16_t> hs(static_cast<size_t>(n) * groups);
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
                }
        }
        __nv_bfloat16 *dx; std::uint8_t *dc, *dh, *dsc, *de0, *de1, *dpb, *doutb;
        cudaMalloc(&dx, hbx.size() * 2); cudaMalloc(&dc, codes.size()); cudaMalloc(&dh, high.size());
        cudaMalloc(&dsc, hs.size() * 2);
        cudaMalloc(&de0, he0.size()); cudaMalloc(&de1, he1.size()); cudaMalloc(&dpb, hp.size());
        cudaMalloc(&doutb, sizeof(__nv_bfloat16) * (size_t)n * 8);
        std::vector<__nv_bfloat16> hcx(hx.size());
        for (size_t i = 0; i < hx.size(); ++i) hcx[i] = __float2bfloat16(bf16_to_f32(hbx[i]));
        cudaMemcpy(dx, hcx.data(), hcx.size() * 2, cudaMemcpyHostToDevice);
        a275::run_stage(dx, k, t, de0, de1, dpb, 0);
        {
            std::vector<std::uint8_t> ge0(he0.size()), ge1(he1.size()), gp(hp.size());
            cudaMemcpy(ge0.data(), de0, ge0.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(ge1.data(), de1, ge1.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(gp.data(), dpb, gp.size(), cudaMemcpyDeviceToHost);
            size_t bad = 0;
            for (size_t i = 0; i < ge0.size(); ++i) if (!zeq(ge0[i], he0[i]) || !zeq(ge1[i], he1[i])) ++bad;
            for (size_t i = 0; i < gp.size(); ++i) if (gp[i] != hp[i]) ++bad;
            char msg[128]; std::snprintf(msg, sizeof msg, "n=%d: staging == A6 reference re-verified at the q5 cell (%zu bytes checked)", n, ge0.size() * 2 + gp.size());
            check(bad == 0, msg);
        }
        cudaMemcpy(dc, codes.data(), codes.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dh, high.data(), high.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dsc, hs.data(), hs.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(de0, he0.data(), he0.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(de1, he1.data(), he1.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dpb, hp.data(), hp.size(), cudaMemcpyHostToDevice);
        a280::run_gemm(de0, de1, dpb, dc, dh, dsc, doutb, n, n, k, t, groups);
        cudaDeviceSynchronize();
        std::vector<__nv_bfloat16> hout((size_t)n * 8);
        cudaMemcpy(hout.data(), doutb, hout.size() * 2, cudaMemcpyDeviceToHost);
        double acc = 0, ref2 = 0, mx = 0;
        for (int row = 0; row < n; ++row) {
            auto wval = [&](int kk) -> double {
                const int g = kk >> 6, c = kk & 63;
                const std::uint8_t byte = codes[(size_t)row * groups * 32 + g * 32 + (c >> 1)];
                const std::uint8_t nib = (c & 1) ? (byte >> 4) : (byte & 0xF);
                const std::uint8_t hb = high[(size_t)row * groups * 8 + g * 8 + (c >> 3)];
                const int e5 = nib | (((hb >> (c & 7)) & 1) << 4);
                return static_cast<double>(q5_value(e5));
            };
            for (int col = 0; col < t; ++col) {
                double sum = 0;
                for (int s = 0; s < k / 32; ++s) {
                    double c0 = 0, c1 = 0;
                    for (int q = 0; q < 32; ++q) {
                        const int kk = s * 32 + q;
                        c0 += wval(kk) * e4m3fn_to_f32(he0[(size_t)col * k + kk]);
                        c1 += wval(kk) * e4m3fn_to_f32(he1[(size_t)col * k + kk]);
                    }
                    const std::uint16_t sb = hs[(size_t)row * groups + (s >> 1)];
                    const double sw = static_cast<double>(__half2float(*reinterpret_cast<const __half*>(&sb)));
                    const double sx = std::ldexp(1.0, (int)hp[(size_t)col * (k / 32) + s] - 127);
                    sum += sw * sx * (c0 + c1 / 16.0);
                }
                const double got = __bfloat162float(hout[(size_t)col * n + row]);
                acc += (got - sum) * (got - sum); ref2 += sum * sum;
                if (std::fabs(got - sum) > mx) mx = std::fabs(got - sum);
            }
        }
        char msg[200];
        std::snprintf(msg, sizeof msg, "n=%d t=6 GEMM vs model: rel_l2=%.2e max=%.2e (store-floor class)",
                      n, std::sqrt(acc / std::max(1e-300, ref2)), mx);
        check(std::sqrt(acc / std::max(1e-300, ref2)) < 6e-3, msg);
        std::printf("  [INFO] %s\n", msg);
        cudaFree(dx); cudaFree(dc); cudaFree(dh); cudaFree(dsc); cudaFree(de0); cudaFree(de1); cudaFree(dpb); cudaFree(doutb);
    }
    std::printf("%s 280_GOLDEN_Q5_VERIFY (%d failures)\n", failures ? "FAIL" : "OK", failures);
    return failures == 0 ? 0 : 1;
}
