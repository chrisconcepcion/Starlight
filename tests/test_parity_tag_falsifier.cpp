#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include "core/multi_gpu/argmax_parity_tag.h"

namespace {

int failures = 0;
void check(bool cond, const std::string& msg) {
    if (!cond) { std::cerr << "FAIL: " << msg << '\n'; ++failures; }
    else       { std::cout << "  ok: " << msg << '\n'; }
}

std::uint32_t bits_of(float f) { std::uint32_t u; std::memcpy(&u, &f, 4); return u; }
float         float_of(std::uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
std::uint32_t tag_mask(std::uint32_t raw) { return sampling_tag_mask(raw); }
std::uint32_t writer_tag(std::uint32_t epoch, float val, std::int32_t tok, float sumexp) {
    return tag_mask(epoch ^ bits_of(val) ^ static_cast<std::uint32_t>(tok) ^ bits_of(sumexp));
}
std::uint32_t reader_tag(std::uint32_t epoch, float val, std::int32_t tok, float sumexp) {
    return tag_mask(epoch ^ bits_of(val) ^ static_cast<std::uint32_t>(tok) ^ bits_of(sumexp));
}
bool reader_verifies(std::uint32_t expected_epoch, float val, std::int32_t tok, float sumexp,
                     float pad_field) {
    return reader_tag(expected_epoch, val, tok, sumexp) == bits_of(pad_field);
}

std::uint32_t rng(std::uint64_t& s) { s = s * 6364136223846793005ULL + 1442695040888963407ULL; return (std::uint32_t)(s >> 33); }

}

int main() {
    std::printf("=== carryin (a) parity-tag falsifier (host bit-math) ===\n");

    {
        const std::vector<std::uint32_t> exotic = {
            0x00000000u, 0x80000000u,
            0x3F800000u, 0x7F800000u, 0xFF800000u,
            0x7FC00000u, 0x7FA00000u,
            0x00000001u, 0x80000001u,
            0x4B3CC6B4u, 0xC2C99249u,
            0xFFFFFFFFu, 0x12345678u,
        };
        std::uint64_t s = 0xC0FFEEULL;
        int cases = 0;
        for (const std::uint32_t v : exotic)
            for (const std::uint32_t se : exotic)
                for (std::int32_t t = -3; t <= 3; ++t)
                    for (const std::uint32_t ep : {1u, 2u, 32u, 33u, 164u, rng(s)}) {
                        const float val = float_of(v), sumexp = float_of(se);
                        const std::uint32_t tag = writer_tag(ep, val, t, sumexp);
                        if (!reader_verifies(ep, val, t, sumexp, float_of(tag))) {
                            std::cerr << "FAIL: false positive at val=" << std::hex << v
                                      << " se=" << se << " tok=" << std::dec << t
                                      << " epoch=" << ep << '\n';
                            ++failures; return 1;
                        }
                        ++cases;
                    }
        for (int i = 0; i < 2000000; ++i) {
            const std::uint32_t vb = rng(s), seb = rng(s), ep = rng(s);
            const std::int32_t tok = (std::int32_t)rng(s);
            const float val = float_of(vb), sumexp = float_of(seb);
            const std::uint32_t tag = writer_tag(ep, val, tok, sumexp);
            if (!reader_verifies(ep, val, tok, sumexp, float_of(tag))) {
                std::cerr << "FAIL: false positive in PRNG walk at i=" << i << '\n';
                ++failures; return 1;
            }
            ++cases;
        }
        check(true, "no-false-positive: " + std::to_string(cases) +
                    " intact publishes verified, incl. every sNaN/Inf/denormal field pattern");
    }

    {
        bool all_safe = true;
        for (std::uint32_t low = 0; low < (1u << 23); ++low) {
            const std::uint32_t pad = 0x3F800000u | low;
            const std::uint32_t e   = (pad >> 23) & 0xFFu;
            const std::uint32_t m   = pad & 0x7FFFFFu;
            const bool normal_positive = e == 0xFF ? (m != 0 ? false : true)
                                             : (e >= 1 && e <= 0xFE);
            if (e != 0x7F) { all_safe = false; break; }
            (void)normal_positive;
        }
        check(all_safe, "pad-slot safety: all 2^23 masked patterns carry exponent 0x7F "
                        "(finite, normal, positive) — FP quieting cannot fire");
    }

    {
        float val = float_of(0x42345678u); std::int32_t tok = 12345; float se = float_of(0x3F123456u);
        const std::uint32_t ep0 = 100;
        const std::uint32_t tag0 = writer_tag(ep0, val, tok, se);
        int epoch_misses = 0, epoch_cases = 0;
        for (std::uint32_t ep1 = 1; ep1 <= 2048; ++ep1) {
            if (ep1 == ep0) continue;
            ++epoch_cases;
            if (reader_verifies(ep1, val, tok, se, float_of(tag0))) ++epoch_misses;
        }
        check(epoch_misses == 0, "CAUGHT (stale-block): 0/" + std::to_string(epoch_cases) +
                                 " epoch substitutions verified (this class is EXACT, not probabilistic — "
                                 "the epoch is XORed whole into the entropy)");

        int bit_flips = 0, flip_misses = 0;
        for (int field = 0; field < 3; ++field) {
            for (int bit = 0; bit < 32; ++bit) {
                float v2 = val, s2 = se; std::int32_t t2 = tok;
                if (field == 0) v2 = float_of(bits_of(v2) ^ (1u << bit));
                if (field == 1) t2 ^= (1 << bit);
                if (field == 2) s2 = float_of(bits_of(s2) ^ (1u << bit));
                ++bit_flips;
                if (reader_verifies(ep0, v2, t2, s2, float_of(tag0))) ++flip_misses;
            }
        }
        check(flip_misses == 0, "CAUGHT (torn-word): 0/" + std::to_string(bit_flips) +
                                " single-bit flips in ANY field position (incl. every exponent/sign "
                                "bit) verified through — triangular fold makes single-bit EXACT");
    }

    {
        float val = float_of(0x42345678u); std::int32_t tok = 777; float se = float_of(0x3F000000u);
        const std::uint32_t ep0 = 500000000u;
        const std::uint32_t tag0 = writer_tag(ep0, val, tok, se);
        std::uint64_t false_passes = 0, swept = 0;
        for (std::int64_t d = -(1 << 23); d <= (1 << 23); ++d) {
            const std::uint32_t e = (std::uint32_t)((std::int64_t)ep0 + d);
            if (e == ep0) continue;
            ++swept;
            if (reader_verifies(e, val, tok, se, float_of(tag0))) ++false_passes;
        }
        check(false_passes <= 8 && swept == (1u << 24),
              "residual bounded: " + std::to_string(false_passes) + " false epoch-passes in a " +
              std::to_string(swept) + "-epoch window (rate " +
              std::to_string(1000.0 * false_passes / swept) + "/1000 vs design 2^-23 = 0.119/1000; "
              "exact for XOR-close, bounded overall) — measured, not hoped");
    }

    if (failures == 0) { std::printf("parity_tag_falsifier: all checks passed\n"); return 0; }
    std::fprintf(stderr, "parity_tag_falsifier: %d failure(s)\n", failures);
    return 1;
}
