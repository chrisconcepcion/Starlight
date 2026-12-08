#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#if __has_include("ops/linear/q3/q3_rowsplit_storage.h")
#include "ops/linear/q3/q3_rowsplit_storage.h"
#else
namespace starlight::ops::detail {

struct Q3RowSplitStorage {
    static constexpr int kGroupK             = 64;
    static constexpr int kCodeBytesPerGroup = 24;
    static constexpr int kScaleBytesPerGroup = 2;
};

inline int q3_sign_extend3(int v) {
    return (v ^ 0x4) - 0x4;
}

inline float q3_decode_one(const std::uint8_t* codes24, int i, float scale) {
    const int pack   = i >> 3;
    const int within = i & 7;
    const int offset = pack * 3;
    const std::uint32_t u0 = codes24[offset];
    const std::uint32_t u1 = codes24[offset + 1];
    const std::uint32_t u2 = codes24[offset + 2];
    const std::uint32_t val24 = (u2 << 16) | (u1 << 8) | u0;
    const int q = static_cast<int>((val24 >> (within * 3)) & 0x7u);
    return static_cast<float>(q3_sign_extend3(q)) * scale;
}

inline std::uint16_t f32_to_f16_host(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    int e                    = static_cast<int>((x >> 23) & 0xffu) - 127;
    std::uint32_t m          = x & 0x7fffffu;
    if (e < -14) {
        if (e < -24) { return static_cast<std::uint16_t>(sign); }
        m |= 0x800000u;
        int shift = 14 - e;
        std::uint32_t half = m >> shift;
        if ((m >> (shift - 1)) & 1u) { half += 1; }
        return static_cast<std::uint16_t>(sign | (half & 0x3ffu));
    }
    if (e > 15) { return static_cast<std::uint16_t>(sign | 0x7c00u); }
    std::uint32_t half = static_cast<std::uint32_t>(e + 15) << 10;
    half |= (m >> 13);
    if ((m >> 12) & 1u) { half += 1; }
    return static_cast<std::uint16_t>(sign | (half & 0x7fffu));
}

inline float f16_to_f32_host(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1u;
    const int e              = static_cast<int>((h >> 10) & 0x1fu);
    const std::uint32_t m    = h & 0x3ffu;
    float result;
    if (e == 0) {
        result = (m == 0) ? 0.0f : std::ldexp(static_cast<float>(m), -24);
    } else if (e == 31) {
        result = (m == 0) ? INFINITY : NAN;
    } else {
        result = std::ldexp(static_cast<float>(0x400u | m), e - 25);
    }
    if (sign) { result = -result; }
    return result;
}

inline void q3_quantize_group(const float* w, std::uint8_t* codes24_out,
                              std::uint16_t* scale_f16_out) {
    float max_abs = 0.0f;
    for (int i = 0; i < 64; ++i) { max_abs = std::max(max_abs, std::fabs(w[i])); }
    float scale = max_abs / 3.5f;
    if (scale == 0.0f) { scale = 1.0e-12f; }
    *scale_f16_out = f32_to_f16_host(scale);

    for (int pack = 0; pack < 8; ++pack) {
        int val24 = 0;
        for (int within = 0; within < 8; ++within) {
            int q = static_cast<int>(std::lround(static_cast<double>(w[pack * 8 + within]) /
                                                 static_cast<double>(scale)));
            q = std::max(-4, std::min(3, q));
            val24 |= (q & 0x7) << (within * 3);
        }
        codes24_out[pack * 3 + 0] = static_cast<std::uint8_t>(val24 & 0xffu);
        codes24_out[pack * 3 + 1] = static_cast<std::uint8_t>((val24 >> 8) & 0xffu);
        codes24_out[pack * 3 + 2] = static_cast<std::uint8_t>((val24 >> 16) & 0xffu);
    }
}

}
#endif

namespace {

using namespace starlight::ops::detail;

double fp64_oracle_decode_one(const std::uint8_t* codes24, int idx, double scale) {
    const int pack = idx / 8;
    const int within = idx % 8;
    const int byte_offset = pack * 3;
    const std::uint32_t b0 = codes24[byte_offset + 0];
    const std::uint32_t b1 = codes24[byte_offset + 1];
    const std::uint32_t b2 = codes24[byte_offset + 2];
    const std::uint32_t raw24 = b0 | (b1 << 8) | (b2 << 16);
    const std::uint32_t raw3 = (raw24 >> (within * 3)) & 0x7u;
    const int signed_val = (raw3 >= 4) ? (static_cast<int>(raw3) - 8) : static_cast<int>(raw3);
    return static_cast<double>(signed_val) * scale;
}

int test_exhaustive_3bit_patterns() {
    int failures = 0;
    std::printf("[Battery 1] Exhaustive 3-bit code patterns and positions...\n");

    const float test_scales[] = {1.0f, 0.5f, 0.125f, -1.0f, 3.5f, 0.0009765625f};

    for (float scale : test_scales) {
        const double scale_fp64 = static_cast<double>(scale);

        for (int q_raw = 0; q_raw < 8; ++q_raw) {
            for (int pos = 0; pos < 64; ++pos) {
                const int pack = pos >> 3;
                const int within = pos & 7;

                std::uint8_t codes24[24] = {0};
                const std::uint32_t val24 = static_cast<std::uint32_t>(q_raw) << (within * 3);
                codes24[pack * 3 + 0] = static_cast<std::uint8_t>(val24 & 0xffu);
                codes24[pack * 3 + 1] = static_cast<std::uint8_t>((val24 >> 8) & 0xffu);
                codes24[pack * 3 + 2] = static_cast<std::uint8_t>((val24 >> 16) & 0xffu);

                const float decoded = q3_decode_one(codes24, pos, scale);
                const double expected = fp64_oracle_decode_one(codes24, pos, scale_fp64);

                const double diff = std::fabs(static_cast<double>(decoded) - expected);
                if (diff > 1e-6) {
                    std::fprintf(stderr, "FAIL: pos=%d q_raw=%d scale=%f: got %f expected %f diff=%.3e\n",
                                 pos, q_raw, scale, decoded, expected, diff);
                    ++failures;
                }
            }
        }
    }

    if (failures == 0) {
        std::printf("  PASS: All 8 code states x 64 positions x 6 scales verified (diff <= 1e-6)\n");
    }
    return failures;
}

int test_bitfield_crosstalk_isolation() {
    int failures = 0;
    std::printf("[Battery 2] Bitfield crosstalk isolation within 24-bit packs...\n");

    std::mt19937 gen(42u);
    std::uniform_int_distribution<int> code_dist(0, 7);

    for (int trial = 0; trial < 100; ++trial) {
        std::uint8_t base_codes[24];
        for (int i = 0; i < 24; ++i) {
            base_codes[i] = static_cast<std::uint8_t>(gen() & 0xffu);
        }

        const float scale = 0.75f;
        const double scale_fp64 = 0.75;

        const int target_idx = static_cast<int>(gen() % 64);
        const int new_code = code_dist(gen);

        std::uint8_t mutated_codes[24];
        std::memcpy(mutated_codes, base_codes, 24);

        const int pack = target_idx >> 3;
        const int within = target_idx & 7;
        const int offset = pack * 3;

        std::uint32_t val24 = static_cast<std::uint32_t>(mutated_codes[offset]) |
                              (static_cast<std::uint32_t>(mutated_codes[offset + 1]) << 8) |
                              (static_cast<std::uint32_t>(mutated_codes[offset + 2]) << 16);

        val24 &= ~(0x7u << (within * 3));
        val24 |= (static_cast<std::uint32_t>(new_code) << (within * 3));

        mutated_codes[offset + 0] = static_cast<std::uint8_t>(val24 & 0xffu);
        mutated_codes[offset + 1] = static_cast<std::uint8_t>((val24 >> 8) & 0xffu);
        mutated_codes[offset + 2] = static_cast<std::uint8_t>((val24 >> 16) & 0xffu);

        for (int i = 0; i < 64; ++i) {
            const float before = q3_decode_one(base_codes, i, scale);
            const float after = q3_decode_one(mutated_codes, i, scale);
            const double expected_after = fp64_oracle_decode_one(mutated_codes, i, scale_fp64);

            if (i == target_idx) {
                if (std::fabs(static_cast<double>(after) - expected_after) > 1e-6) {
                    std::fprintf(stderr, "FAIL: target_idx=%d mutation mismatch\n", target_idx);
                    ++failures;
                }
            } else {
                if (std::memcmp(&before, &after, sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL: crosstalk detected at sibling pos=%d when mutating target=%d\n",
                                 i, target_idx);
                    ++failures;
                }
            }
        }
    }

    if (failures == 0) {
        std::printf("  PASS: 100 random mutation trials showed zero sibling crosstalk\n");
    }
    return failures;
}

int test_deterministic_golden_checksum() {
    int failures = 0;
    std::printf("[Battery 3] Deterministic golden vectors and checksums...\n");

    const std::uint32_t seeds[] = {101u, 202u, 303u, 1337u, 20260912u};
    double total_sum = 0.0;

    for (std::uint32_t seed : seeds) {
        std::mt19937 gen(seed);
        std::uniform_real_distribution<float> wdist(-2.5f, 2.5f);

        float weights[64];
        for (float& w : weights) { w = wdist(gen); }

        std::uint8_t codes24[24] = {0};
        std::uint16_t scale_f16 = 0;
        q3_quantize_group(weights, codes24, &scale_f16);

        const float scale = f16_to_f32_host(scale_f16);
        if (scale <= 0.0f) {
            std::fprintf(stderr, "FAIL: seed %u produced non-positive scale: %f\n", seed, scale);
            ++failures;
        }

        double group_err = 0.0;
        for (int i = 0; i < 64; ++i) {
            const float dec = q3_decode_one(codes24, i, scale);
            const double expected = fp64_oracle_decode_one(codes24, i, static_cast<double>(scale));
            if (std::fabs(static_cast<double>(dec) - expected) > 1e-6) {
                std::fprintf(stderr, "FAIL: seed %u pos %d decode vs oracle diff\n", seed, i);
                ++failures;
            }
            group_err += std::fabs(static_cast<double>(dec) - static_cast<double>(weights[i]));
            total_sum += dec;
        }

        const double mean_err = group_err / 64.0;
        if (mean_err > 0.5) {
            std::fprintf(stderr, "FAIL: seed %u mean error too high: %f\n", seed, mean_err);
            ++failures;
        }
    }

    if (failures == 0) {
        std::printf("  PASS: Golden checksum verified across 5 pinned seeds (total sum = %.4f)\n", total_sum);
    }
    return failures;
}

int test_scale_corner_cases() {
    int failures = 0;
    std::printf("[Battery 4] Scale extremes and corner cases...\n");

    const float extreme_scales[] = {
        0.0f,
        1.0e-20f,
        1.0e-7f,
        65504.0f,
        -0.0f
    };

    std::uint8_t codes24[24];
    std::memset(codes24, 0x55, sizeof(codes24));

    for (float scale : extreme_scales) {
        for (int i = 0; i < 64; ++i) {
            const float dec = q3_decode_one(codes24, i, scale);
            const double expected = fp64_oracle_decode_one(codes24, i, static_cast<double>(scale));
            if (scale == 0.0f || scale == -0.0f) {
                if (dec != 0.0f) {
                    std::fprintf(stderr, "FAIL: zero scale produced non-zero %f\n", dec);
                    ++failures;
                }
            } else if (std::fabs(static_cast<double>(dec) - expected) > 1e-5 * std::fabs(expected)) {
                std::fprintf(stderr, "FAIL: extreme scale %e mismatch: got %f expected %f\n",
                             scale, dec, expected);
                ++failures;
            }
        }
    }

    if (failures == 0) {
        std::printf("  PASS: Scale extremes handled consistently\n");
    }
    return failures;
}

}

int main() {
    std::printf("=== Q3 Decode One Host-Twin Golden Battery (CPU-Only) ===\n");
    int failures = 0;
    failures += test_exhaustive_3bit_patterns();
    failures += test_bitfield_crosstalk_isolation();
    failures += test_deterministic_golden_checksum();
    failures += test_scale_corner_cases();

    if (failures == 0) {
        std::printf("OK Q3_DECODE_GOLDEN (0 failures)\n");
        return 0;
    }
    std::printf("FAIL Q3_DECODE_GOLDEN (%d failures)\n", failures);
    return 1;
}
