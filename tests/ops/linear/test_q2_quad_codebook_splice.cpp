#include "ops/linear/q2/q2_quad_codebook_splice.h"
#include "ops/linear/q2/q2_quad_codebook_storage.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace starlight::ops::detail;

int main() {
    int failures = 0;
    auto check = [&](bool ok, const char* what) {
        std::printf("%s: %s\n", ok ? "PASS" : "FAIL", what);
        if (!ok) { ++failures; }
    };

    {
        float id[256][4];
        q2_quad_codebook_identity(id);
        std::uint8_t remap[256];
        q2_quad_codebook_build_remap(remap, id);
        bool lut_ok = true;
        for (int b = 0; b < 256; ++b) { lut_ok = lut_ok && remap[b] == b; }
        check(lut_ok, "identity remap is the identity permutation (remap[b]==b, all 256)");

        std::mt19937 rng(20260919u);
        const int rows = 17, pg = 96;
        const std::int64_t groups = static_cast<std::int64_t>(rows) * pg;
        std::vector<std::uint8_t> codes(groups * 16);
        for (auto& b : codes) { b = static_cast<std::uint8_t>(rng()); }
        const std::vector<std::uint8_t> orig = codes;
        std::vector<std::uint16_t> scales(groups);
        for (auto& s : scales) { s = static_cast<std::uint16_t>(rng() & 0xFFFF); }
        const std::size_t n = q2_quad_codebook_splice_table(codes.data(), scales.data(),
                                                            rows, pg, remap);
        check(n == static_cast<std::size_t>(groups) &&
                  std::memcmp(codes.data(), orig.data(), codes.size()) == 0,
              "identity splice is a byte-exact no-op over arbitrary bytes (17x96 groups)");
    }

    {
        std::uint8_t remap[256];
        q2_quad_codebook_build_remap(remap, kQ2QuadCodebook);
        bool ok = true;
        int mismatches = 0;
        std::mt19937 rng(777u);
        for (int trial = 0; trial < 4096; ++trial) {
            const int raw = static_cast<int>(rng() & 0xFF);
            float q[4];
            for (int s = 0; s < 4; ++s) {
                const int u = (raw >> (2 * s)) & 0x3;
                q[s] = static_cast<float>((u ^ 0x2) - 0x2);
            }
            int best = -1;
            double best_d = 0.0;
            for (int e = 0; e < 256; ++e) {
                double d = 0.0;
                for (int s = 0; s < 4; ++s) {
                    const double diff = static_cast<double>(q[s]) -
                                        static_cast<double>(kQ2QuadCodebook[e][s]);
                    d += diff * diff;
                }
                if (best < 0 || d < best_d) { best_d = d; best = e; }
            }
            if (remap[raw] != best) { ++mismatches; ok = false; }
        }
        check(ok, "remap agrees with independent brute-force argmin (4096 random raws)");
        (void)mismatches;
    }

    {
        std::uint8_t remap[256];
        q2_quad_codebook_build_remap(remap, kQ2QuadCodebook);
        std::mt19937 rng(99u);
        bool ok = true;
        for (int trial = 0; trial < 2048; ++trial) {
            std::uint8_t group[16];
            for (int b = 0; b < 16; ++b) { group[b] = static_cast<std::uint8_t>(rng()); }
            for (int b = 0; b < 16; ++b) { group[b] = remap[group[b]]; }
            const float scale = 0.03125f + static_cast<float>(rng() & 0xFF) / 256.0f;
            for (int i = 0; i < 64; ++i) {
                const float w = q2_quad_decode_one(group, i, scale);
                const float expect = kQ2QuadCodebook[group[i >> 2]][i & 3] * scale;
                if (std::memcmp(&w, &expect, 4) != 0) { ok = false; }
            }
        }
        check(ok, "q2_quad_decode_one(spliced bytes) == book[slot]*scale, all 64 weights");
    }

    std::printf("%s\n", failures ? "CELL RED" : "CELL GREEN");
    return failures ? 1 : 0;
}
