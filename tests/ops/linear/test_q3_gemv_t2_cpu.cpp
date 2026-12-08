#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

using namespace starlight::ops::detail;

namespace {

int failures = 0;

void expect_bits_equal(float a, float b, const char* what) {
    std::uint32_t ua, ub;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    if (ua != ub) {
        if (++failures < 20) {
            std::fprintf(stderr, "FAIL %s: bits %08x (%.9g) vs %08x (%.9g)\n", what, ua, a, ub,
                         b);
        }
    }
}

void run_cell1_packs() {
    const float scales[] = {1.0f, 0x1p-20f};
    const char* wide = std::getenv("T2_EXHAUSTIVE_PACKS");
    const bool all_packs = wide && wide[0] != '0';
    for (const float scale : scales) {
        for (std::uint32_t v = 0; v < (1u << 24); ++v) {
            std::uint8_t codes24[24];
            std::memset(codes24, 0, sizeof(codes24));
            codes24[0] = static_cast<std::uint8_t>(v);
            codes24[1] = static_cast<std::uint8_t>(v >> 8);
            codes24[2] = static_cast<std::uint8_t>(v >> 16);
            for (int lane = 0; lane < (all_packs ? 32 : 4); ++lane) {
                float w0, w1;
                q3_decode_pair_even(codes24, lane, scale, w0, w1);
                expect_bits_equal(w0, q3_decode_one(codes24, 2 * lane, scale), "cell1 w0");
                expect_bits_equal(w1, q3_decode_one(codes24, 2 * lane + 1, scale), "cell1 w1");
            }
        }
        std::printf("cell1 scale=%.9g exhaustive done, failures so far %d\n", scale, failures);
        if (failures) { return; }
    }
}

void run_cell2_groups() {
    std::mt19937_64 rng(20260914ULL);
    const float scales[] = {1.0f, -1.0f, 1.00097656f, 0x1p-20f};
    for (int trial = 0; trial < 200000; ++trial) {
        std::uint8_t codes24[24];
        for (int b = 0; b < 24; b += 8) {
            const std::uint64_t r = rng();
            std::memcpy(&codes24[b], &r, 8);
        }
        const float scale = scales[rng() % 4];
        for (int lane = 0; lane < 32; ++lane) {
            float w0, w1;
            q3_decode_pair_even(codes24, lane, scale, w0, w1);
            expect_bits_equal(w0, q3_decode_one(codes24, 2 * lane, scale), "cell2 w0");
            expect_bits_equal(w1, q3_decode_one(codes24, 2 * lane + 1, scale), "cell2 w1");
        }
        if (failures) { return; }
    }
}

}

int main() {
    run_cell2_groups();
    std::printf("cell2 (200k random groups x 32 lanes) done, failures so far %d\n", failures);
    if (!failures) { run_cell1_packs(); }
    std::printf("%s Q3_GEMV_T2_EQUIVALENCE cpu cell (%d failures)\n", failures == 0 ? "OK" : "FAIL",
                failures);
    return failures == 0 ? 0 : 1;
}
