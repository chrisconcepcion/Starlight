#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "host_dequant.h"

namespace hq = starlight::flash_next::hostq;

static float ref_e4m3(unsigned c) {
    const int s = (c >> 7) & 1, e = (c >> 3) & 15, m = c & 7;
    if (e == 15 && m == 7) return std::nanf("");
    const float v = e == 0 ? std::ldexp(static_cast<float>(m), -9) : std::ldexp(static_cast<float>(8 + m), e - 10);
    return s ? -v : v;
}
static float bf16_to_float(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
static bool same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || (std::memcmp(&a, &b, 4) == 0) || (a == b); }

int main() {
    int bad = 0;
    for (unsigned c = 0; c < 256; ++c)
        if (!same(hq::e4m3_to_float(static_cast<std::uint8_t>(c)), ref_e4m3(c))) {
            if (bad++ < 5) std::printf("  FAIL code 0x%02x: got %g want %g\n", c, hq::e4m3_to_float(static_cast<std::uint8_t>(c)), ref_e4m3(c));
        }
    std::printf("  %s  all 256 E4M3 codes equal the reference definition\n", bad ? "FAIL" : "PASS");
    int anchors = 0;
    anchors += hq::e4m3_to_float(0x38) == 1.0f;
    anchors += hq::e4m3_to_float(0x7e) == 448.0f;
    anchors += hq::e4m3_to_float(0xfe) == -448.0f;
    anchors += hq::e4m3_to_float(0x01) == std::ldexp(1.0f, -9);
    anchors += std::isnan(hq::e4m3_to_float(0x7f)) && std::isnan(hq::e4m3_to_float(0xff));
    anchors += hq::e4m3_to_float(0x00) == 0.0f;
    std::printf("  %s  anchors: 1.0, +-448, 2^-9, both NaN codes, zero (%d of 6)\n", anchors == 6 ? "PASS" : "FAIL", anchors);
    if (anchors != 6) ++bad;

    std::mt19937 rng(41);
    const int n_in = 96, n_out = 7;
    std::vector<std::uint8_t> q(n_in * n_out), sc(n_in / 32 * n_out);
    for (auto& x : q) {
        do x = static_cast<std::uint8_t>(rng()); while ((x & 0x7f) == 0x7f);
    }
    for (auto& x : sc) x = static_cast<std::uint8_t>(110 + rng() % 30);
    std::vector<std::uint16_t> out(q.size());
    hq::mxfp8_to_bf16(q.data(), sc.data(), n_in, n_out, out.data());
    int mism = 0, inexact = 0;
    for (int r = 0; r < n_out; ++r)
        for (int j = 0; j < n_in; ++j) {
            const float want = ref_e4m3(q[r * n_in + j]) * std::ldexp(1.0f, static_cast<int>(sc[r * (n_in / 32) + j / 32]) - 127);
            const float got = bf16_to_float(out[r * n_in + j]);
            if (!same(got, want)) ++mism;
            if (got != want) ++inexact;
        }
    std::printf("  %s  a random %d x %d matrix expands to the float products exactly (%d mismatches, %d inexact)\n", mism || inexact ? "FAIL" : "PASS", n_out, n_in, mism, inexact);
    if (mism || inexact) ++bad;
    std::printf("mxfp8_expand_test: %s\n", bad ? "RED" : "GREEN");
    return bad ? 1 : 0;
}
