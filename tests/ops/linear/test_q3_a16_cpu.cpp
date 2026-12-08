#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace starlight::ops::detail;

float independent_decode(const std::uint8_t* codes24, int i, float scale) {
    const int pack   = i >> 3;
    const int within = i & 7;
    const int offset = pack * 3;
    const std::uint32_t val24 =
        (static_cast<std::uint32_t>(codes24[offset + 2]) << 16) |
        (static_cast<std::uint32_t>(codes24[offset + 1]) << 8) |
        (static_cast<std::uint32_t>(codes24[offset + 0]));
    const int q = static_cast<int>((val24 >> (within * 3)) & 0x7u);
    const int signed_q = (q ^ 0x4) - 0x4;
    return static_cast<float>(signed_q) * scale;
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

    std::vector<std::uint8_t> codes(static_cast<std::size_t>(N) * n_groups * 24);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(N) * n_groups);
    for (int n = 0; n < N; ++n) {
        const float* wrow   = W.data() + static_cast<std::size_t>(n) * K;
        std::uint8_t* crow  = codes.data() + static_cast<std::size_t>(n) * n_groups * 24;
        std::uint16_t* srow = scales.data() + static_cast<std::size_t>(n) * n_groups;
        for (int g = 0; g < n_groups; ++g) {
            q3_quantize_group(wrow + static_cast<std::size_t>(g) * 64, crow + g * 24, &srow[g]);
        }
    }

    int decode_mismatches = 0;
    for (int n = 0; n < N && decode_mismatches == 0; ++n) {
        const std::uint8_t* crow  = codes.data() + static_cast<std::size_t>(n) * n_groups * 24;
        const std::uint16_t* srow = scales.data() + static_cast<std::size_t>(n) * n_groups;
        for (int g = 0; g < n_groups; ++g) {
            const float scale = f16_to_f32_host(srow[g]);
            const std::uint8_t* cg = crow + static_cast<std::size_t>(g) * 24;
            for (int i = 0; i < 64; ++i) {
                const float a = q3_decode_one(cg, i, scale);
                const float b = independent_decode(cg, i, scale);
                if (std::memcmp(&a, &b, sizeof(float)) != 0) { ++decode_mismatches; }
            }
        }
    }

    std::vector<double> out_q3(static_cast<std::size_t>(N), 0.0);
    q3_gemv_reference(x.data(), codes.data(), scales.data(), out_q3.data(), N, K);

    std::vector<double> out_dequant(static_cast<std::size_t>(N), 0.0);
    for (int n = 0; n < N; ++n) {
        const std::uint8_t* crow  = codes.data() + static_cast<std::size_t>(n) * n_groups * 24;
        const std::uint16_t* srow = scales.data() + static_cast<std::size_t>(n) * n_groups;
        double acc                = 0.0;
        for (int g = 0; g < n_groups; ++g) {
            const float scale = f16_to_f32_host(srow[g]);
            const std::uint8_t* cg = crow + static_cast<std::size_t>(g) * 24;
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
        max_gemv_diff = std::max(max_gemv_diff, std::fabs(out_q3[n] - out_dequant[n]));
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
        dot_qf += out_q3[n] * out_fp32[n];
        dot_qq += out_q3[n] * out_q3[n];
        dot_ff += out_fp32[n] * out_fp32[n];
        diff_l2 += (out_q3[n] - out_fp32[n]) * (out_q3[n] - out_fp32[n]);
        ref_l2 += out_fp32[n] * out_fp32[n];
    }
    const double cosine  = dot_qf / (std::sqrt(dot_qq) * std::sqrt(dot_ff) + 1e-12);
    const double rel_l2  = std::sqrt(diff_l2) / (std::sqrt(ref_l2) + 1e-12);

    int failures = 0;
    if (decode_mismatches != 0) {
        std::fprintf(stderr, "  Q3 N=%d K=%d: decode_mismatches=%d\n", N, K, decode_mismatches);
        ++failures;
    }
    if (max_gemv_diff > 1e-6) {
        std::fprintf(stderr, "  Q3 N=%d K=%d: GEMV math mismatch max_diff=%.3e\n", N, K,
                     max_gemv_diff);
        ++failures;
    }
    if (cosine < 0.95) {
        std::fprintf(stderr, "  Q3 N=%d K=%d: cosine too low=%.4f\n", N, K, cosine);
        ++failures;
    }

    std::printf("  Q3 N=%d K=%d OK  decode_ok=%s gemv_maxdiff=%.2e cosine=%.4f rel_l2=%.4f\n", N, K,
                decode_mismatches == 0 ? "yes" : "NO", max_gemv_diff, cosine, rel_l2);
    return failures;
}

int test_multitoken(const Shape& shape, int T, std::uint32_t seed) {
    const int N = shape.n;
    const int K = shape.k;
    const int n_groups = K / 64;
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> wdist(-1.5f, 1.5f);
    std::vector<std::uint8_t> codes(static_cast<std::size_t>(N) * n_groups * 24, 0);
    std::vector<std::uint16_t> scales(static_cast<std::size_t>(N) * n_groups);
    std::vector<float> x(static_cast<std::size_t>(K) * T);
    for (std::size_t idx = 0; idx < codes.size(); ++idx) {
        codes[idx] = static_cast<std::uint8_t>(gen() & 0xffu);
    }
    for (auto& s : scales) {
        s = static_cast<std::uint16_t>(gen() & 0x7fu);
    }
    for (auto& v : x) v = wdist(gen);

    std::vector<double> oracle(static_cast<std::size_t>(N) * T);
    for (int t = 0; t < T; ++t) {
        q3_gemv_reference(x.data() + static_cast<std::size_t>(t) * K, codes.data(), scales.data(),
                          oracle.data() + static_cast<std::size_t>(t) * N, N, K);
    }

    constexpr int kTokens = 8;
    std::vector<double> twin(static_cast<std::size_t>(N) * T, 0.0);
    const int chunks      = (T + kTokens - 1) / kTokens;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int t_begin  = chunk * kTokens;
        const int tokens_here = std::min(kTokens, T - t_begin);
        for (int row = 0; row < N; ++row) {
            const std::uint8_t* row_codes   = codes.data() + static_cast<std::size_t>(row) * n_groups * 24;
            const std::uint16_t* row_scales = scales.data() + static_cast<std::size_t>(row) * n_groups;
            std::vector<float> acc(tokens_here, 0.0f);
            for (int g = 0; g < n_groups; ++g) {
                const float scale = f16_to_f32_host(row_scales[g]);
                const std::uint8_t* cg = row_codes + static_cast<std::size_t>(g) * 24;
                for (int i = 0; i < 64; ++i) {
                    const float w = q3_decode_one(cg, i, scale);
                    for (int ti = 0; ti < tokens_here; ++ti) {
                        acc[ti] = std::fma(w, x[static_cast<std::size_t>(t_begin + ti) * K +
                                                        static_cast<std::size_t>(g) * 64 + i],
                                           acc[ti]);
                    }
                }
            }
            for (int ti = 0; ti < tokens_here; ++ti) {
                twin[static_cast<std::size_t>(t_begin + ti) * N + row] = acc[ti];
            }
        }
    }

    double max_rel = 0.0;
    for (std::size_t i = 0; i < twin.size(); ++i) {
        const double denom = std::max(1.0, std::fabs(oracle[i]));
        max_rel            = std::max(max_rel, std::fabs(twin[i] - oracle[i]) / denom);
    }
    const int rc = max_rel < 1e-5 ? 0 : 1;
    std::printf("  Q3 N=%d K=%d T=%d %s twin_max_rel=%.2e (host-twin of SIMT chunking)\n", N, K, T,
                rc == 0 ? "OK" : "FAIL", max_rel);
    return rc;
}

}

int main() {
    std::printf("Q3_A16_CPU GEMV conformance (no CUDA)\n");
    int failures = 0;
    failures += test_shape({5120, 6144}, 101u);
    failures += test_shape({5120, 17408}, 102u);
    failures += test_shape({5120, 3072}, 107u);
    failures += test_shape({5120, 8704}, 108u);
    failures += test_shape({1152, 1152}, 103u);
    failures += test_shape({256, 512}, 104u);
    failures += test_shape({1024, 2048}, 105u);
    failures += test_shape({64, 64}, 106u);
    failures += test_multitoken({5120, 6144}, 3u, 111u);
    failures += test_multitoken({5120, 17408}, 8u, 112u);
    failures += test_multitoken({5120, 3072}, 8u, 114u);
    failures += test_multitoken({5120, 8704}, 5u, 115u);
    failures += test_multitoken({5120, 17408}, 12u, 116u);
    failures += test_multitoken({256, 512}, 5u, 113u);
    if (failures == 0) {
        std::printf("OK Q3_A16_CPU\n");
        return 0;
    }
    std::printf("FAIL Q3_A16_CPU (%d)\n", failures);
    return 1;
}
