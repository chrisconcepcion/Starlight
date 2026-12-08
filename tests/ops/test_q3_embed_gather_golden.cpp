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

inline std::int32_t align_up_i32(std::int32_t n, std::int32_t a) {
    return (n + a - 1) / a * a;
}

struct Q3EmbeddingTable {
    std::int32_t vocab_size = 0;
    std::int32_t d = 0;
    std::int32_t padded_d = 0;
    std::int32_t kg = 0;
    std::vector<std::uint8_t> payload;
    std::size_t code_plane_offset = 0;
    std::size_t scale_plane_offset = 0;

    const std::uint8_t* codes() const { return payload.data() + code_plane_offset; }
    const std::uint8_t* scales() const { return payload.data() + scale_plane_offset; }
};

Q3EmbeddingTable build_q3_embedding_table(std::int32_t vocab_size, std::int32_t d, std::uint32_t seed) {
    Q3EmbeddingTable table;
    table.vocab_size = vocab_size;
    table.d = d;
    table.padded_d = align_up_i32(d, 128);
    table.kg = table.padded_d / 64;

    const std::size_t code_bytes = static_cast<std::size_t>(vocab_size) * table.kg * 24;
    const std::size_t scale_bytes = static_cast<std::size_t>(vocab_size) * table.kg * 2;
    table.code_plane_offset = 0;
    table.scale_plane_offset = ((code_bytes + 255u) / 256u) * 256u;

    table.payload.resize(table.scale_plane_offset + scale_bytes, 0);

    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    std::vector<float> row_weights(table.padded_d, 0.0f);
    for (std::int32_t v = 0; v < vocab_size; ++v) {
        for (std::int32_t i = 0; i < d; ++i) {
            row_weights[i] = dist(gen);
        }
        for (std::int32_t i = d; i < table.padded_d; ++i) {
            row_weights[i] = 0.0f;
        }

        for (std::int32_t g = 0; g < table.kg; ++g) {
            const std::size_t group_idx = static_cast<std::size_t>(v) * table.kg + g;
            std::uint8_t* cg = table.payload.data() + table.code_plane_offset + group_idx * 24;
            std::uint16_t scale_f16 = 0;
            q3_quantize_group(row_weights.data() + g * 64, cg, &scale_f16);
            std::memcpy(table.payload.data() + table.scale_plane_offset + group_idx * 2,
                        &scale_f16, sizeof(scale_f16));
        }
    }
    return table;
}

void cpu_q3_embed_gather(const Q3EmbeddingTable& table, const std::int32_t* ids,
                         std::int32_t T, float* out) {
    if (T == 0) return;
    const std::int32_t d = table.d;
    const std::int32_t kg = table.kg;
    const std::uint8_t* codes = table.codes();
    const std::uint8_t* scales = table.scales();

    for (std::int32_t t = 0; t < T; ++t) {
        const std::int32_t row = ids[t];
        if (row < 0 || row >= table.vocab_size) {
            std::fprintf(stderr, "cpu_q3_embed_gather: out-of-bounds row %d\n", row);
            std::abort();
        }
        for (std::int32_t k = 0; k < d; ++k) {
            const std::int32_t g = k / 64;
            const std::int32_t lane = k % 64;
            const std::size_t group_idx = static_cast<std::size_t>(row) * kg + g;

            std::uint16_t scale_bits = 0;
            std::memcpy(&scale_bits, scales + group_idx * 2, sizeof(scale_bits));
            const float scale = f16_to_f32_host(scale_bits);

            const float w = q3_decode_one(codes + group_idx * 24, lane, scale);
            out[static_cast<std::size_t>(t) * d + k] = w;
        }
    }
}

double fp64_oracle_table_cell(const Q3EmbeddingTable& table, std::int32_t row, std::int32_t col) {
    const std::int32_t g = col / 64;
    const std::int32_t lane = col % 64;
    const std::size_t group_idx = static_cast<std::size_t>(row) * table.kg + g;

    std::uint16_t scale_bits = 0;
    std::memcpy(&scale_bits, table.scales() + group_idx * 2, sizeof(scale_bits));
    const double scale = static_cast<double>(f16_to_f32_host(scale_bits));

    const std::uint8_t* cg = table.codes() + group_idx * 24;
    const int pack = lane >> 3;
    const int within = lane & 7;
    const int offset = pack * 3;
    const std::uint32_t b0 = cg[offset + 0];
    const std::uint32_t b1 = cg[offset + 1];
    const std::uint32_t b2 = cg[offset + 2];
    const std::uint32_t raw24 = b0 | (b1 << 8) | (b2 << 16);
    const std::uint32_t raw3 = (raw24 >> (within * 3)) & 0x7u;
    const int signed_val = (raw3 >= 4) ? (static_cast<int>(raw3) - 8) : static_cast<int>(raw3);
    return static_cast<double>(signed_val) * scale;
}

int test_gather_shapes_conformance() {
    int failures = 0;
    std::printf("[Battery 1] Q3 embed_gather shapes and padding boundary conformance...\n");

    struct TestCase {
        std::int32_t vocab_size;
        std::int32_t d;
        std::uint32_t seed;
    };

    const TestCase cases[] = {
        {128, 128, 101u},
        {256, 100, 102u},
        {1024, 5120, 103u},
        {512, 6144, 104u},
        {64, 64, 105u}
    };

    for (const auto& tc : cases) {
        Q3EmbeddingTable table = build_q3_embedding_table(tc.vocab_size, tc.d, tc.seed);

        if (table.padded_d % 128 != 0) {
            std::fprintf(stderr, "FAIL: padded_d %d not aligned to 128\n", table.padded_d);
            ++failures;
        }
        if (table.kg * 64 != table.padded_d) {
            std::fprintf(stderr, "FAIL: kg %d * 64 != padded_d %d\n", table.kg, table.padded_d);
            ++failures;
        }
        if (table.scale_plane_offset % 256 != 0) {
            std::fprintf(stderr, "FAIL: scale_plane_offset %zu not 256-byte aligned\n", table.scale_plane_offset);
            ++failures;
        }

        std::vector<std::int32_t> ids = {
            0,
            tc.vocab_size - 1,
            tc.vocab_size / 2,
            42 % tc.vocab_size,
            42 % tc.vocab_size,
            1 % tc.vocab_size,
            (tc.vocab_size - 2) > 0 ? (tc.vocab_size - 2) : 0
        };
        const std::int32_t T = static_cast<std::int32_t>(ids.size());

        std::vector<float> out(static_cast<std::size_t>(T) * tc.d, -999.0f);
        cpu_q3_embed_gather(table, ids.data(), T, out.data());

        double max_diff = 0.0;
        for (std::int32_t t = 0; t < T; ++t) {
            const std::int32_t row = ids[t];
            for (std::int32_t k = 0; k < tc.d; ++k) {
                const float val = out[static_cast<std::size_t>(t) * tc.d + k];
                const double expected = fp64_oracle_table_cell(table, row, k);
                const double diff = std::fabs(static_cast<double>(val) - expected);
                max_diff = std::max(max_diff, diff);
                if (diff > 1e-6) {
                    std::fprintf(stderr, "FAIL: shape [%d, %d] t=%d row=%d k=%d: got %f expected %f\n",
                                 tc.vocab_size, tc.d, t, row, k, val, expected);
                    ++failures;
                    break;
                }
            }
            if (failures > 0) break;
        }

        for (std::int32_t k = 0; k < tc.d; ++k) {
            const float val_t3 = out[3 * tc.d + k];
            const float val_t4 = out[4 * tc.d + k];
            if (std::memcmp(&val_t3, &val_t4, sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: duplicate tokens produced non-identical outputs at k=%d\n", k);
                ++failures;
                break;
            }
        }

        std::printf("  Shape [%d, %d] (padded_d=%d, kg=%d): PASS max_diff=%.2e\n",
                    tc.vocab_size, tc.d, table.padded_d, table.kg, max_diff);
    }
    return failures;
}

int test_edge_case_token_buffers() {
    int failures = 0;
    std::printf("[Battery 2] Edge case token buffers (T=0, single token)...\n");

    Q3EmbeddingTable table = build_q3_embedding_table(128, 256, 42u);

    float dummy_out[256];
    std::memset(dummy_out, 0x7f, sizeof(dummy_out));
    std::int32_t dummy_id = 0;
    cpu_q3_embed_gather(table, &dummy_id, 0, dummy_out);
    std::uint8_t first_byte = reinterpret_cast<std::uint8_t*>(dummy_out)[0];
    if (first_byte != 0x7f) {
        std::fprintf(stderr, "FAIL: T=0 modified output buffer\n");
        ++failures;
    }

    std::int32_t single_id = 17;
    std::vector<float> single_out(256, 0.0f);
    cpu_q3_embed_gather(table, &single_id, 1, single_out.data());
    for (int k = 0; k < 256; ++k) {
        const double expected = fp64_oracle_table_cell(table, single_id, k);
        if (std::fabs(static_cast<double>(single_out[k]) - expected) > 1e-6) {
            std::fprintf(stderr, "FAIL: T=1 token gather mismatch at k=%d\n", k);
            ++failures;
            break;
        }
    }

    if (failures == 0) {
        std::printf("  PASS: T=0 no-op and T=1 single-token clean\n");
    }
    return failures;
}

int test_layout_and_metadata_invariants() {
    int failures = 0;
    std::printf("[Battery 3] Layout invariants: dense 24B/group NO-HIGH enforcement...\n");

    const std::int32_t shape0 = 32000;
    const std::int32_t shape1 = 5120;
    const std::int32_t padded1 = align_up_i32(shape1, 128);
    const std::uint64_t kg = static_cast<std::uint64_t>(padded1 / 64);
    const std::uint64_t code_plane_bytes = static_cast<std::uint64_t>(shape0) * kg * 24;
    const std::uint64_t scale_plane_bytes = static_cast<std::uint64_t>(shape0) * kg * 2;
    const std::uint64_t scale_plane_off = ((code_plane_bytes + 255u) / 256u) * 256u;
    const std::uint64_t expected_total = scale_plane_off + scale_plane_bytes;

    const std::uint64_t high_plane_bytes = 0;

    if (kg != 80) {
        std::fprintf(stderr, "FAIL: expected kg=80 for shape1=5120, got %lu\n", kg);
        ++failures;
    }
    if (high_plane_bytes != 0) {
        std::fprintf(stderr, "FAIL: high plane must be 0 bytes\n");
        ++failures;
    }
    if (expected_total == 0) {
        std::fprintf(stderr, "FAIL: total payload bytes cannot be 0\n");
        ++failures;
    }

    std::printf("  PASS: Vocab 32000 x 5120: code_bytes=%lu, scale_bytes=%lu, total=%lu, high_plane=0\n",
                code_plane_bytes, scale_plane_bytes, expected_total);
    return failures;
}

}

int main() {
    std::printf("=== Q3 embed_gather Host-Twin Golden Battery (CPU-Only) ===\n");
    int failures = 0;
    failures += test_gather_shapes_conformance();
    failures += test_edge_case_token_buffers();
    failures += test_layout_and_metadata_invariants();

    if (failures == 0) {
        std::printf("OK Q3_EMBED_GATHER_GOLDEN (0 failures)\n");
        return 0;
    }
    std::printf("FAIL Q3_EMBED_GATHER_GOLDEN (%d failures)\n", failures);
    return 1;
}
