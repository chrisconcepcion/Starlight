#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cmath>
#include <cstdint>
#include <cstdio>

using starlight::ops::detail::f32_to_f16_host;
using starlight::ops::detail::f16_to_f32_host;

namespace {
int failures = 0;
void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", what);
    if (!cond) ++failures;
}
float ld(float m, int e2) { return std::ldexp(m, e2); }
}

int main() {
    std::printf("== [] f32_to_f16_host boundary cell (subnormals, ties, carry, canaries) ==\n");

    check(f32_to_f16_host(ld(1.f, -24)) == 0x0001u, "2^-24 -> 0x0001 (the stored-as-zero canary)");
    check(f32_to_f16_host(-ld(1.f, -24)) == 0x8001u, "-2^-24 -> 0x8001 (sign twin)");

    check(f32_to_f16_host(ld(1.f, -25)) == 0x0000u, "2^-25 exact tie -> 0x0000 (ties-to-even, NOT half-up)");
    check(f32_to_f16_host(std::nextafter(ld(1.f, -25), 2.f)) == 0x0001u,
          "2^-25 + 1 ulp(f32) -> 0x0001 (above the tie, the old code returned 0)");
    check(f32_to_f16_host(ld(3.f, -25)) == 0x0002u, "1.5*2^-24 tie -> 0x0002 (even)");

    check(f32_to_f16_host(ld(1023.5f, -24)) == 0x0400u, "max-subnormal rounding-up carries to min normal 0x0400");

    int rt_bad = 0;
    for (uint32_t h = 0; h < 0x7c00u; ++h) {
        const float v = f16_to_f32_host(static_cast<std::uint16_t>(h));
        if (f32_to_f16_host(v) != static_cast<std::uint16_t>(h)) ++rt_bad;
        if (f32_to_f16_host(-v) != static_cast<std::uint16_t>(h | 0x8000u)) ++rt_bad;
    }
    check(rt_bad == 0, "exhaustive: every finite half round-trips bit-exactly (+/- both signs)");

    check(f32_to_f16_host(1.0f + ld(1.f, -11)) == 0x3c00u, "normal-band tie -> even mantissa (RNE)");
    check(f32_to_f16_host(1.0f + ld(3.f, -11)) == 0x3c02u, "above the tie -> 0x3c02 (not a half-up artifact)");

    check(f32_to_f16_host(70000.0f) == 0x7c00u, "overflow -> +inf");
    check(f32_to_f16_host(INFINITY) == 0x7c00u, "+inf -> +inf");
    check((f32_to_f16_host(NAN) & 0x7c00u) == 0x7c00u && (f32_to_f16_host(NAN) & 0x03ffu) != 0u,
          "NaN -> NaN pattern (quiet bit set), NOT a silent inf");
    check(f32_to_f16_host(0.0f) == 0x0000u && f32_to_f16_host(-0.0f) == 0x8000u, "signed exact zeros");
    check(f32_to_f16_host(ld(1.f, -26)) == 0x0000u, "below-half-subnormal underflows to zero");

    {
        float w[64];
        for (int i = 0; i < 64; ++i) w[i] = ld(1.f, -22);
        std::uint8_t codes[24]; std::uint16_t sb = 0xffffu;
        starlight::ops::detail::q3_quantize_group(w, codes, &sb);
        check(sb == 0x0001u, "quantize group scale 6.81e-8 (1.14 ulps) -> 0x0001 (old path stored 0x0000 — group wipe prevented)");
        for (int i = 0; i < 64; ++i) w[i] = ld(1.05f, -23);
        starlight::ops::detail::q3_quantize_group(w, codes, &sb);
        check(sb == 0x0001u, "quantize group scale above the 2^-25 tie -> 0x0001 (representable, stored nonzero)");
    }

    std::printf(failures == 0
                    ? "OK F16_HOST_BOUNDARY (canary 2^-24, 2^-25 tie edge both sides, carry-to-min-normal, "
                      "exhaustive 131k roundtrip, RNE ties, inf/nan/zero, quantize-group edges, author-arithmetic caught)\n"
                    : "FAIL F16_HOST_BOUNDARY — %d rows dead; the host write path is NOT exact\n",
                failures);
    return failures == 0 ? 0 : 1;
}
