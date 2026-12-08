#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace starlight::ops::detail;

float independent_decode(const std::uint8_t* codes16, int i, float scale) {
    const int byte_idx = i >> 2;
    const int shift    = (i & 3) * 2;
    const int q        = (codes16[byte_idx] >> shift) & 0x3;
    return static_cast<float>((q ^ 0x2) - 0x2) * scale;
}

struct Shape {
    int n;
    int k;
};

int test_shape(const Shape& shape, std::uint32_t seed) {
    const int N = shape.n;
    const int K = shape.k;
    const int n_groups = K / 64;

    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> wdist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);

    std::vector<float> W(static_cast<std::size_t>(N) * K);
    std::vector<float> x(static_cast<std::size_t>(K));
    for (float& v : W) { v = wdist(gen); }
    for (float& v : x) { v = xdist(gen); }

    std::vector<std::uint8_t> codes(static_cast<std::size_t>(N) * n_groups * 16);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(N) * n_groups);
    for (int n = 0; n < N; ++n) {
        const float* wrow   = W.data() + static_cast<std::size_t>(n) * K;
        std::uint8_t* crow  = codes.data() + static_cast<std::size_t>(n) * n_groups * 16;
        std::uint16_t* srow = scales.data() + static_cast<std::size_t>(n) * n_groups;
        for (int g = 0; g < n_groups; ++g) {
            q2_quantize_group(wrow + static_cast<std::size_t>(g) * 64, crow + g * 16, &srow[g]);
        }
    }

    int decode_mismatches = 0;
    for (int n = 0; n < N && decode_mismatches == 0; ++n) {
        const std::uint8_t* crow  = codes.data() + static_cast<std::size_t>(n) * n_groups * 16;
        const std::uint16_t* srow = scales.data() + static_cast<std::size_t>(n) * n_groups;
        for (int g = 0; g < n_groups; ++g) {
            const float scale = q2_f16_to_f32_host(srow[g]);
            const std::uint8_t* cg = crow + static_cast<std::size_t>(g) * 16;
            for (int i = 0; i < 64; ++i) {
                const float a = q2_decode_one(cg, i, scale);
                const float b = independent_decode(cg, i, scale);
                if (std::memcmp(&a, &b, sizeof(float)) != 0) { ++decode_mismatches; }
            }
        }
    }

    std::vector<double> out_q2(static_cast<std::size_t>(N), 0.0);
    q2_gemv_reference(x.data(), codes.data(), scales.data(), out_q2.data(), N, K);

    std::vector<double> out_dequant(static_cast<std::size_t>(N), 0.0);
    for (int n = 0; n < N; ++n) {
        const std::uint8_t* crow  = codes.data() + static_cast<std::size_t>(n) * n_groups * 16;
        const std::uint16_t* srow = scales.data() + static_cast<std::size_t>(n) * n_groups;
        double acc                = 0.0;
        for (int g = 0; g < n_groups; ++g) {
            const float scale = q2_f16_to_f32_host(srow[g]);
            const std::uint8_t* cg = crow + static_cast<std::size_t>(g) * 16;
            for (int i = 0; i < 64; ++i) {
                const float w   = independent_decode(cg, i, scale);
                const double xv = static_cast<double>(x[static_cast<std::size_t>(g) * 64 + i]);
                acc += static_cast<double>(w) * xv;
            }
        }
        out_dequant[n] = acc;
    }
    double max_gemv_diff = 0.0;
    for (int n = 0; n < N; ++n) {
        max_gemv_diff = std::max(max_gemv_diff, std::fabs(out_q2[n] - out_dequant[n]));
    }

    std::vector<double> out_fp32(static_cast<std::size_t>(N), 0.0);
    for (int n = 0; n < N; ++n) {
        const float* wrow = W.data() + static_cast<std::size_t>(n) * K;
        double acc        = 0.0;
        for (int k = 0; k < K; ++k) {
            acc += static_cast<double>(wrow[k]) * static_cast<double>(x[k]);
        }
        out_fp32[n] = acc;
    }
    double dot_qf = 0.0, dot_qq = 0.0, dot_ff = 0.0, diff_l2 = 0.0, ref_l2 = 0.0;
    for (int n = 0; n < N; ++n) {
        dot_qf += out_q2[n] * out_fp32[n];
        dot_qq += out_q2[n] * out_q2[n];
        dot_ff += out_fp32[n] * out_fp32[n];
        diff_l2 += (out_q2[n] - out_fp32[n]) * (out_q2[n] - out_fp32[n]);
        ref_l2 += out_fp32[n] * out_fp32[n];
    }
    const double cosine = dot_qf / (std::sqrt(dot_qq) * std::sqrt(dot_ff) + 1e-12);
    const double rel_l2 = std::sqrt(diff_l2) / (std::sqrt(ref_l2) + 1e-12);

    int failures = 0;
    if (decode_mismatches != 0) {
        std::fprintf(stderr, "  Q2 N=%d K=%d: decode_mismatches=%d\n", N, K, decode_mismatches);
        ++failures;
    }
    if (max_gemv_diff > 1e-6) {
        std::fprintf(stderr, "  Q2 N=%d K=%d: GEMV math mismatch max_diff=%.3e\n", N, K,
                     max_gemv_diff);
        ++failures;
    }
    if (cosine < 0.70) {
        std::fprintf(stderr, "  Q2 N=%d K=%d: cosine too low=%.4f\n", N, K, cosine);
        ++failures;
    }

    std::printf("  Q2 N=%d K=%d OK  decode_ok=%s gemv_maxdiff=%.2e cosine=%.4f rel_l2=%.4f\n", N, K,
                decode_mismatches == 0 ? "yes" : "NO", max_gemv_diff, cosine, rel_l2);
    return failures;
}

}

int main() {
    std::printf("Q2_A16_CPU GEMV conformance (no CUDA)\n");
    int failures = 0;
    failures += test_shape({5120, 6144}, 201u);
    failures += test_shape({5120, 17408}, 202u);
    failures += test_shape({5120, 3072}, 207u);
    failures += test_shape({5120, 8704}, 208u);
    failures += test_shape({1152, 1152}, 203u);
    failures += test_shape({256, 512}, 204u);
    failures += test_shape({1024, 2048}, 205u);
    failures += test_shape({64, 64}, 206u);
    if (failures == 0) {
        std::printf("OK Q2_A16_CPU\n");
        return 0;
    }
    std::printf("FAIL Q2_A16_CPU (%d)\n", failures);
    return 1;
}
