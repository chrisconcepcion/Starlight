#include "ops/linear/q2/q2_pair_codebook_splice.h"
#include "ops/linear/q2/q2_codebook_storage.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
    }
}

int test_side_entry_of(const std::uint8_t* group_codes, int pair_idx) {
    const int byte_idx = pair_idx >> 1;
    const int shift    = (pair_idx & 1) * 4;
    return (group_codes[byte_idx] >> shift) & 0xF;
}

void test_side_raw_codes(const std::uint8_t* group_codes, int pair_idx, int& u0, int& u1) {
    const int i0 = 2 * pair_idx;
    const int i1 = 2 * pair_idx + 1;
    u0 = (group_codes[i0 >> 2] >> ((i0 & 3) * 2)) & 0x3;
    u1 = (group_codes[i1 >> 2] >> ((i1 & 3) * 2)) & 0x3;
}

int test_side_argmin(int q0, int q1, const float table[16][2]) {
    int best = 0;
    long double best_d =
        (static_cast<long double>(q0) - table[0][0]) * (static_cast<long double>(q0) - table[0][0]) +
        (static_cast<long double>(q1) - table[0][1]) * (static_cast<long double>(q1) - table[0][1]);
    for (int e = 1; e < 16; ++e) {
        const long double a = static_cast<long double>(q0) - table[e][0];
        const long double b = static_cast<long double>(q1) - table[e][1];
        const long double d = a * a + b * b;
        if (d < best_d) {
            best_d = d;
            best   = e;
        }
    }
    return best;
}

struct ShapeRun {
    std::int64_t rows;
    std::int64_t padded_groups;
};

}

int main() {
    const starlight::ops::detail::Q2Codebook identity = starlight::ops::detail::q2_codebook_identity();
    const auto& fitted = starlight::ops::detail::kQ2PairCodebookE4M3;

    const ShapeRun shapes[] = {{3, 80}, {17, 96}, {3, 128}, {17, 128}};

    for (int e = 0; e < 16; ++e) {
        const int code_a = e & 0x3;
        const int code_b = (e >> 2) & 0x3;
        check(identity.v[e][0] == static_cast<float>((code_a ^ 0x2) - 0x2) &&
                  identity.v[e][1] == static_cast<float>((code_b ^ 0x2) - 0x2),
              "identity entry " + std::to_string(e) + " holds the (u^2)-2 lattice");
    }

    std::mt19937 rng(0x51C0DE00);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> word_dist(0, 65535);
    std::size_t identity_groups_total = 0;
    for (int seed = 0; seed < 8; ++seed) {
        for (const ShapeRun& s : shapes) {
            const std::size_t groups =
                static_cast<std::size_t>(s.rows * s.padded_groups);
            std::vector<std::uint8_t> codes(groups * 16);
            std::vector<std::uint16_t> scales(groups);
            for (auto& b : codes) { b = static_cast<std::uint8_t>(byte_dist(rng)); }
            for (auto& w : scales) { w = static_cast<std::uint16_t>(word_dist(rng)); }
            const std::vector<std::uint8_t> codes_before = codes;
            const std::vector<std::uint16_t> scales_before = scales;

            const std::size_t rc = starlight::ops::detail::q2_pair_codebook_splice_table(
                codes.data(), scales.data(), s.rows, s.padded_groups, identity.v);

            check(rc == groups, "identity splice returns rows*padded_groups");
            check(std::memcmp(codes.data(), codes_before.data(), codes.size()) == 0,
                  "identity splice is byte-exact no-op on arbitrary bytes (seed " +
                      std::to_string(seed) + ", pg " + std::to_string(s.padded_groups) + ")");
            check(std::memcmp(scales.data(), scales_before.data(), scales.size() * 2) == 0,
                  "scale plane untouched");
            identity_groups_total += groups;
        }
    }

    {
        const ShapeRun s{5, 96};
        const std::size_t groups = static_cast<std::size_t>(s.rows * s.padded_groups);
        std::vector<std::uint8_t> codes(groups * 16);
        std::vector<std::uint16_t> scales(groups);
        for (auto& b : codes) { b = static_cast<std::uint8_t>(byte_dist(rng)); }
        const std::vector<std::uint8_t> codes_before = codes;
        const std::uint16_t degenerate[4] = {0x0000, 0x8000, 0x7C00, 0xFC00};
        for (int flavor = 0; flavor < 4; ++flavor) {
            for (auto& w : scales) { w = degenerate[flavor]; }
            const std::size_t rc = starlight::ops::detail::q2_pair_codebook_splice_table(
                codes.data(), scales.data(), s.rows, s.padded_groups, identity.v);
            check(rc == groups, "degenerate-scale splice runs");
            check(std::memcmp(codes.data(), codes_before.data(), codes.size()) == 0,
                  "identity no-op holds at scale bits 0x" + std::to_string(degenerate[flavor]));
        }
    }

    {
        auto build_exact_group = [&](int entry, float scale, std::vector<std::uint8_t>& codes,
                                     std::vector<std::uint16_t>& scales) {
            codes.assign(16, 0);
            scales.assign(1, starlight::ops::detail::q2_f32_to_f16_host(scale));
            for (int b = 0; b < 16; ++b) { codes[b] = static_cast<std::uint8_t>(entry * 0x11); }
        };
        for (int e = 0; e < 16; ++e) {
            for (const float group_scale : {1.0f, 0.25f, -3.5f}) {
                std::vector<std::uint8_t> codes;
                std::vector<std::uint16_t> scales;
                build_exact_group(e, group_scale, codes, scales);
                const std::size_t rc = starlight::ops::detail::q2_pair_codebook_splice_table(
                    codes.data(), scales.data(), 1, 1, identity.v);
                check(rc == 1, "exact-hit splice runs");
                std::uint8_t expected[16];
                std::memset(expected, static_cast<std::uint8_t>(e * 0x11), 16);
                check(std::memcmp(codes.data(), expected, 16) == 0,
                      "identity exact-hit entry " + std::to_string(e) + " -> all-nibbles-" +
                          std::to_string(e) + " at scale " + std::to_string(group_scale));
            }
        }
        {
            std::vector<std::uint8_t> codes;
            std::vector<std::uint16_t> scales;
            build_exact_group(5, 1.0f, codes, scales);
            check(identity.v[5][0] == 1.0f && identity.v[5][1] == 1.0f,
                  "entry 5 of the identity table is (+1,+1)");
            starlight::ops::detail::q2_pair_codebook_splice_table(codes.data(), scales.data(), 1, 1,
                                                               identity.v);
            std::uint8_t e5[16];
            std::memset(e5, 0x55, 16);
            check(std::memcmp(codes.data(), e5, 16) == 0,
                  "hand-built entry-5 group splices to all-nibbles-5 (bytes 0x55)");
        }
        float permuted[16][2];
        std::memcpy(permuted, identity.v, sizeof(permuted));
        std::swap(permuted[5], permuted[9]);
        {
            std::vector<std::uint8_t> codes5, codes9;
            std::vector<std::uint16_t> scales;
            build_exact_group(5, 1.0f, codes5, scales);
            build_exact_group(9, 1.0f, codes9, scales);
            starlight::ops::detail::q2_pair_codebook_splice_table(codes5.data(), scales.data(), 1, 1,
                                                               permuted);
            starlight::ops::detail::q2_pair_codebook_splice_table(codes9.data(), scales.data(), 1, 1,
                                                               permuted);
            std::uint8_t n9[16], n5[16];
            std::memset(n9, 0x99, 16);
            std::memset(n5, 0x55, 16);
            check(std::memcmp(codes5.data(), n9, 16) == 0,
                  "permuted(5<->9): entry-5 group re-splices to all-nibbles-9");
            check(std::memcmp(codes9.data(), n5, 16) == 0,
                  "permuted(5<->9): entry-9 group re-splices to all-nibbles-5");
        }
    }

    {
        const ShapeRun s{4, 80};
        const std::size_t groups = static_cast<std::size_t>(s.rows * s.padded_groups);
        const std::size_t pairs_total = groups * 32;
        std::vector<std::uint8_t> codes(groups * 16);
        std::vector<std::uint16_t> scales(groups);
        for (auto& b : codes) { b = static_cast<std::uint8_t>(byte_dist(rng)); }
        for (auto& w : scales) {
            std::uint16_t w_bits = 0;
            do { w_bits = static_cast<std::uint16_t>(word_dist(rng)); }
            while ((w_bits & 0x7C00) == 0x7C00 || (w_bits & 0x7FFF) == 0);
            w = w_bits;
        }
        const std::vector<std::uint8_t> codes_before = codes;

        const std::size_t rc = starlight::ops::detail::q2_pair_codebook_splice(
            codes.data(), scales.data(), s.rows, s.padded_groups);
        check(rc == groups, "fitted splice returns group count");

        starlight::ops::detail::Q2Codebook fitted_cb{};
        std::memcpy(fitted_cb.v, fitted, sizeof(fitted_cb.v));

        std::size_t mismatches = 0;
        std::size_t roundtrip_fail = 0;
        std::size_t ties = 0;
        std::size_t changed_nibbles = 0;
        for (std::size_t g = 0; g < groups; ++g) {
            const float scale =
                starlight::ops::detail::q2_f16_to_f32_host(scales[g]);
            const std::uint8_t* cg_before = codes_before.data() + g * 16;
            const std::uint8_t* cg_after = codes.data() + g * 16;
            for (int p = 0; p < 32; ++p) {
                int u0, u1;
                test_side_raw_codes(cg_before, p, u0, u1);
                const int q0 = (u0 ^ 0x2) - 0x2;
                const int q1 = (u1 ^ 0x2) - 0x2;
                const int want = test_side_argmin(q0, q1, fitted);
                long double bd = 1.0e4000L;
                for (int e = 0; e < 16; ++e) {
                    const long double d =
                        (q0 - fitted[e][0]) * (q0 - fitted[e][0]) + (q1 - fitted[e][1]) * (q1 - fitted[e][1]);
                    if (d < bd) bd = d;
                }
                int tie_count = 0;
                for (int e = 0; e < 16; ++e) {
                    const long double d =
                        (q0 - fitted[e][0]) * (q0 - fitted[e][0]) + (q1 - fitted[e][1]) * (q1 - fitted[e][1]);
                    if (d == bd) ++tie_count;
                }
                ties += (tie_count > 1) ? 1 : 0;

                const int got = test_side_entry_of(cg_after, p);
                if (got != want) { ++mismatches; }
                changed_nibbles += (got != ((u0 | (u1 << 2)) & 0xF)) ? 1 : 0;

                const float w0 = starlight::ops::detail::q2_codebook_decode_one(cg_after, 2 * p,
                                                                             fitted_cb, scale);
                const float w1 = starlight::ops::detail::q2_codebook_decode_one(cg_after, 2 * p + 1,
                                                                             fitted_cb, scale);
                if (!(w0 == fitted_cb.v[got][0] * scale) || !(w1 == fitted_cb.v[got][1] * scale)) {
                    ++roundtrip_fail;
                }
            }
        }
        check(mismatches == 0, "brute-force argmin agreement (mismatches=" +
                                   std::to_string(mismatches) + " of " +
                                   std::to_string(pairs_total) + ")");
        check(roundtrip_fail == 0, "consumer-law decode roundtrip (fail=" +
                                       std::to_string(roundtrip_fail) + ")");
        std::printf(
            "check4 stats: pairs=%zu mismatched=%zu roundtrip_fail=%zu exact_ties=%zu "
            "nibbles_changed=%zu (%.4f%%)\n",
            pairs_total, mismatches, roundtrip_fail, ties, changed_nibbles,
            100.0 * static_cast<double>(changed_nibbles) / static_cast<double>(pairs_total));
    }

    {
        check(starlight::ops::detail::q2_pair_codebook_splice_table(nullptr, nullptr, 1, 1,
                                                                 identity.v) == 0,
              "null codes/scales returns 0");
        std::vector<std::uint8_t> guard_codes(16, 0);
        std::vector<std::uint16_t> guard_scales(1, 0x3C00);
        check(starlight::ops::detail::q2_pair_codebook_splice_table(
                  guard_codes.data(), guard_scales.data(), 1, 1, nullptr) == 0,
              "null table returns 0");
        std::vector<std::uint8_t> codes(3 * 128 * 16, 0xAB);
        std::vector<std::uint16_t> scales(3 * 128, 0x3C00);
        check(starlight::ops::detail::q2_pair_codebook_splice_table(codes.data(), scales.data(), -1,
                                                                 128, identity.v) == 0,
              "negative rows returns 0");
        check(starlight::ops::detail::q2_pair_codebook_splice_table(codes.data(), scales.data(), 3,
                                                                 0, identity.v) == 0,
              "zero padded_groups returns 0");
        std::vector<std::uint8_t> codes2(3 * 128 * 16);
        std::vector<std::uint16_t> scales2(3 * 128, 0x3C00);
        for (std::size_t i = 0; i < codes2.size(); ++i) {
            codes2[i] = static_cast<std::uint8_t>(i * 7 + 3);
        }
        const std::vector<std::uint8_t> codes2_before = codes2;
        starlight::ops::detail::q2_pair_codebook_splice_table(codes2.data(), scales2.data(), 3, 128,
                                                           identity.v);
        check(std::memcmp(codes2.data(), codes2_before.data(), codes2.size()) == 0,
              "identity no-op over 3x128-group plane (stride exercised)");
    }

    std::printf("identity_noop_groups=%zu\n", identity_groups_total);
    if (g_failures == 0) {
        std::printf("ALL CHECKS GREEN\n");
        return 0;
    }
    std::printf("FAILURES: %d\n", g_failures);
    return 1;
}
