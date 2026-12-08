#include "ops/linear/q3/q3_rowsplit_storage.h"
#include "ops/quantized_weight.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

namespace {

using namespace starlight;
using namespace starlight::test::quantized_weight;
using namespace starlight::ops::detail;

struct Shape {
    int n;
    int k;
};

int test_shape(const Shape& shape, std::uint32_t seed) {
    const int N = shape.n;
    const int K = shape.k;

    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> wdist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> xdist(-2.0f, 2.0f);

    std::vector<float> source(static_cast<std::size_t>(N) * K);
    std::vector<float> x(static_cast<std::size_t>(K));
    for (float& v : source) { v = wdist(gen); }
    for (float& v : x) { v = xdist(gen); }

    PackedWeight pw = pack_q3_row_split(source, N, K);
    if (pw.weight.qtype != QType::Q3G64_F16S) {
        std::fprintf(stderr, "  q3 fixture qtype mismatch\n");
        return 1;
    }
    if (pw.weight.qhigh != nullptr) {
        std::fprintf(stderr, "  q3 fixture must not carry a high plane\n");
        return 1;
    }

    const std::uint8_t* codes  = pw.payload.data();
    const std::uint16_t* scales = reinterpret_cast<const std::uint16_t*>(
        pw.payload.data() + pw.scale_plane_offset);
    std::vector<double> out_q3(static_cast<std::size_t>(N), 0.0);
    q3_gemv_reference(x.data(), codes, scales, out_q3.data(), N, K);

    double worst_oracle_diff = 0.0;
    double dot_qf = 0.0, dot_qq = 0.0, dot_ff = 0.0, diff_l2 = 0.0, ref_l2 = 0.0;
    for (int n = 0; n < N; ++n) {
        const double oracle = dot_fp64(pw, n, x.data(), K);
        worst_oracle_diff    = std::max(worst_oracle_diff, std::fabs(oracle - out_q3[n]));

        double fp32 = 0.0;
        for (int k = 0; k < K; ++k) {
            fp32 += static_cast<double>(source[static_cast<std::size_t>(n) * K + k]) *
                    static_cast<double>(x[k]);
        }
        dot_qf += out_q3[n] * fp32;
        dot_qq += out_q3[n] * out_q3[n];
        dot_ff += fp32 * fp32;
        diff_l2 += (out_q3[n] - fp32) * (out_q3[n] - fp32);
        ref_l2 += fp32 * fp32;
    }
    const double cosine = dot_qf / (std::sqrt(dot_qq) * std::sqrt(dot_ff) + 1e-12);
    const double rel_l2 = std::sqrt(diff_l2) / (std::sqrt(ref_l2) + 1e-12);

    int row_view_failures = 0;
    for (int r : {0, N / 2, N - 1}) {
        if (r < 0 || r >= N) { continue; }
        Weight row_w = pw.device_row_view(pw.payload.data(), r, 1);
        const std::int32_t padded_k_r = row_w.padded_shape[1];
        const std::int32_t kg_r        = padded_k_r / 64;
        const std::uint8_t* rcode =
            static_cast<const std::uint8_t*>(row_w.qdata);
        const std::uint16_t* rscale =
            static_cast<const std::uint16_t*>(row_w.scales);
        for (int c = 0; c < K; c += 7) {
            const int group = c / 64;
            const int lane  = c - group * 64;
            const std::uint16_t sh = rscale[group];
            const float scale =
                starlight::test::quantized_weight::detail::f16_to_f32(sh);
            const float w = starlight::ops::detail::q3_decode_one(
                rcode + static_cast<std::size_t>(group) * 24, lane, scale);
            const double expected = logical_weight_fp64(pw, r, c);
            if (std::fabs(static_cast<double>(w) - expected) > 1e-6) {
                ++row_view_failures;
            }
        }
    }

    int failures = 0;
    if (worst_oracle_diff > 1e-6) {
        std::fprintf(stderr, "  Q3 N=%d K=%d: kernel-math vs oracle diff=%.3e\n", N, K,
                     worst_oracle_diff);
        ++failures;
    }
    if (row_view_failures != 0) {
        std::fprintf(stderr, "  Q3 N=%d K=%d: device_row_view decode mismatches=%d\n", N, K,
                     row_view_failures);
        ++failures;
    }
    if (cosine < 0.95) {
        std::fprintf(stderr, "  Q3 N=%d K=%d: cosine too low=%.4f\n", N, K, cosine);
        ++failures;
    }
    std::printf("  Q3 quant N=%d K=%d OK  oracle_diff=%.2e cosine=%.4f rel_l2=%.4f\n", N, K,
                worst_oracle_diff, cosine, rel_l2);
    return failures;
}

}

int main() {
    std::printf("Q3_A16 quantizer (real fixture) CPU conformance (no CUDA)\n");
    int failures = 0;
    failures += test_shape({5120, 6144}, 201u);
    failures += test_shape({5120, 17408}, 202u);
    failures += test_shape({256, 512}, 203u);
    failures += test_shape({1024, 2048}, 204u);
    if (failures == 0) {
        std::printf("OK Q3_A16_QUANT\n");
        return 0;
    }
    std::printf("FAIL Q3_A16_QUANT (%d)\n", failures);
    return 1;
}
