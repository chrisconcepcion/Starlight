#include "ops/linear/q2/q2_rowsplit_gemv.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {

constexpr int kN = 64;
constexpr int kK = 5120;
constexpr int kGroups = kK / 64;
constexpr int kCodeBytesPerGroup = 8;

}

int main() {
    std::mt19937_64 rng(20260920);
    std::uniform_real_distribution<float> xdist(-2.0F, 2.0F);
    std::uniform_real_distribution<float> sdist(0.01F, 0.5F);
    std::uniform_int_distribution<int> bitdist(0, 1);

    std::vector<__nv_bfloat16> x(kK);
    for (auto& v : x) { v = __float2bfloat16_rn(xdist(rng)); }
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(kN) * kGroups * kCodeBytesPerGroup);
    for (auto& b : codes) { b = static_cast<std::uint8_t>(bitdist(rng) ? 0xFF : 0x00); }
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(kN) * kGroups);
    for (auto& s : scales) { s = __half_as_ushort(__float2half(sdist(rng))); }

    std::vector<double> ref(kN, 0.0);
    for (int n = 0; n < kN; ++n) {
        double acc = 0.0;
        for (int g = 0; g < kGroups; ++g) {
            const float s = __half2float(__ushort_as_half(
                scales[static_cast<std::size_t>(n) * kGroups + g]));
            for (int i = 0; i < 64; ++i) {
                const std::uint8_t b =
                    codes[(static_cast<std::size_t>(n) * kGroups + g) * kCodeBytesPerGroup +
                          i / 8];
                const int bit = (b >> (7 - (i % 8))) & 1;
                acc += static_cast<double>(s) * static_cast<double>(2 * bit - 1) *
                       static_cast<double>(__bfloat162float(x[g * 64 + i]));
            }
        }
        ref[n] = acc;
    }

    __nv_bfloat16 *d_x, *d_out;
    std::uint8_t* d_codes;
    std::uint16_t* d_scales;
    cudaMalloc(&d_x, kK * sizeof(__nv_bfloat16));
    cudaMalloc(&d_codes, codes.size());
    cudaMalloc(&d_scales, scales.size() * sizeof(std::uint16_t));
    cudaMalloc(&d_out, kN * sizeof(__nv_bfloat16));
    cudaMemcpy(d_x, x.data(), kK * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice);
    cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, scales.data(), scales.size() * sizeof(std::uint16_t),
               cudaMemcpyHostToDevice);

    constexpr int kWarpsPerBlock = 4;
    const int grid = (kN + kWarpsPerBlock - 1) / kWarpsPerBlock;
    starlight::ops::detail::q2_rowsplit_gemv_kernel<kN, kK, false, false, 0, false, false, true>
        <<<grid, kWarpsPerBlock * 32, 0, 0>>>(d_x, d_codes, d_scales, d_out, nullptr, 0);
    std::vector<__nv_bfloat16> out1(kN);
    cudaMemcpy(out1.data(), d_out, kN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

    starlight::ops::detail::q2_rowsplit_gemv_kernel<kN, kK, false, false, 0, false, false, true>
        <<<grid, kWarpsPerBlock * 32, 0, 0>>>(d_x, d_codes, d_scales, d_out, nullptr, 0);
    std::vector<__nv_bfloat16> out2(kN);
    cudaMemcpy(out2.data(), d_out, kN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);

    int fails = 0;
    double num = 0.0, den = 0.0;
    int ulp_violations = 0;
    for (int n = 0; n < kN; ++n) {
        const __nv_bfloat16 ref_b = __float2bfloat16_rn(static_cast<float>(ref[n]));
        const float diff = std::abs(__bfloat162float(out1[n]) - __bfloat162float(ref_b));
        if (diff > 0.01F) {
            ++ulp_violations;
            printf("  row %d: |dy| = %.4f (ref %.4f)\n", n, diff,
                   static_cast<float>(ref[n]));
        }
        const double d = static_cast<double>(__bfloat162float(out1[n])) - ref[n];
        num += d * d;
        den += ref[n] * ref[n];
    }
    const double rel_l2 = std::sqrt(num / den);
    printf("check1 accuracy: rel-L2 = %.3e (vs bf16-rounded ref, violations %d)\n",
           rel_l2, ulp_violations);
    if (ulp_violations > 0) { ++fails; printf("  FAIL: exceeds 1 output ulp\n"); }
    for (int n = 0; n < kN; ++n) {
        if (out1[n] != out2[n]) { ++fails; printf("  FAIL: nondeterministic at row %d\n", n); break; }
    }
    printf("check2 determinism: %s\n", fails == 0 ? "OK" : "FAIL");
    codes[0] ^= 0x80;
    cudaMemcpy(d_codes, codes.data(), codes.size(), cudaMemcpyHostToDevice);
    starlight::ops::detail::q2_rowsplit_gemv_kernel<kN, kK, false, false, 0, false, false, true>
        <<<grid, kWarpsPerBlock * 32, 0, 0>>>(d_x, d_codes, d_scales, d_out, nullptr, 0);
    std::vector<__nv_bfloat16> out3(kN);
    cudaMemcpy(out3.data(), d_out, kN * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost);
    const float moved = std::abs(__bfloat162float(out3[0]) - __bfloat162float(out1[0]));
    const double expect_move = 2.0 * std::abs(static_cast<double>(
        __half2float(__ushort_as_half(scales[0]))) *
        static_cast<double>(__bfloat162float(x[0])));
    printf("check3 bit-flip: |dy| = %.4e (expected ~%.4e)\n", moved, expect_move);
    if (moved < 0.25 * expect_move) { ++fails; printf("  FAIL: output did not move\n"); }

    printf(fails == 0 ? "OK: Q1 GEMV GOLDEN GREEN\n" : "FAIL: Q1 GEMV GOLDEN RED (%d)\n", fails);
    return fails == 0 ? 0 : 1;
}
