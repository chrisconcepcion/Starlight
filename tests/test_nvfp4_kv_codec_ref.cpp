#include "ops/kernel/nvfp4_kv_codec_ref.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

void check_eq_u32(std::uint32_t got, std::uint32_t want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s — got 0x%08x want 0x%08x\n", what, got, want);
        ++failures;
    }
}

void check_eq_u8(unsigned got, unsigned want, const char* what) {
    if (got != want) {
        std::fprintf(stderr, "FAIL: %s — got 0x%02x want 0x%02x\n", what, got, want);
        ++failures;
    }
}

float to_bf16(float v) {
    std::uint32_t bits;
    std::memcpy(&bits, &v, 4);
    std::uint32_t lsb = (bits >> 16) & 1;
    bits += 0x7FFF + lsb;
    bits &= 0xFFFF0000;
    std::memcpy(&v, &bits, 4);
    return v;
}

float lcg_next(std::uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    const float unit = static_cast<float>(state >> 8) / 16777216.0f;
    return to_bf16((unit * 2.0f - 1.0f) * 5.7f);
}

void test_e2m1_decode_table() {
    static constexpr float kWant[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    for (int p = 0; p < 16; ++p) {
        const float got = starlight::ops::nvfp4::decode_e2m1(static_cast<std::uint8_t>(p));
        check(std::memcmp(&got, &kWant[p], 4) == 0 || got == kWant[p],
              "e2m1 decode table entry");
    }
}

void test_e2m1_roundtrip_all_patterns() {
    for (int p = 0; p < 16; ++p) {
        const float v      = starlight::ops::nvfp4::decode_e2m1(static_cast<std::uint8_t>(p));
        const auto back    = starlight::ops::nvfp4::encode_e2m1(v);
        check_eq_u8(back, p, "e2m1 decode->encode identity");
    }
}

void test_e2m1_rn_ties() {
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(2.5f), 0x4, "e2m1 tie 2.5 -> 2.0");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(3.5f), 0x6, "e2m1 tie 3.5 -> 4.0");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(0.25f), 0x0, "e2m1 tie 0.25 -> 0.0");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(0.75f), 0x2, "e2m1 tie 0.75 -> 1.0");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(5.0f), 0x6, "e2m1 tie 5.0 -> 4.0 (then sat region)");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(100.0f), 0x7, "e2m1 saturate +");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(-100.0f), 0xF, "e2m1 saturate -");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(-1.5f), 0xB, "e2m1 -1.5");
}

void test_e4m3_roundtrip_all_bytes() {
    for (int b = 0; b < 256; ++b) {
        const auto bits = static_cast<std::uint8_t>(b);
        const float v   = starlight::ops::nvfp4::decode_e4m3(bits);
        if (std::isnan(v)) {
            check(bits == 0x7F || bits == 0xFF, "only the FN patterns are NaN");
            continue;
        }
        if (b == 0x80) {
            check_eq_u8(starlight::ops::nvfp4::encode_e4m3(v), 0x80, "e4m3 -0.0 identity");
            continue;
        }
        check_eq_u8(starlight::ops::nvfp4::encode_e4m3(v), bits, "e4m3 decode->encode identity");
    }
}

void test_e4m3_specials() {
    check_eq_u8(starlight::ops::nvfp4::encode_e4m3(448.0f), 0x7E, "e4m3 max finite");
    check_eq_u8(starlight::ops::nvfp4::encode_e4m3(-448.0f), 0xFE, "e4m3 max finite neg");
    check_eq_u8(starlight::ops::nvfp4::encode_e4m3(464.0f), 0x7E, "e4m3 satfinite clamp at 464");
    check_eq_u8(starlight::ops::nvfp4::encode_e4m3(0x1p-9f), 0x01, "e4m3 smallest subnormal");
    check_eq_u8(starlight::ops::nvfp4::encode_e4m3(0x1p-6f), 0x08, "e4m3 smallest normal 2^-6");
    check_eq_u8(starlight::ops::nvfp4::encode_e4m3(0x1p-11f), 0x00, "e4m3 below subnormal half -> 0");
    check_eq_u8(starlight::ops::nvfp4::encode_e4m3(1.0f), 0x38, "e4m3 1.0");
}

void test_e2m1_satfinite_class() {
    auto nanp = std::nanf("");
    auto neg_nan_bits = std::uint32_t{0xFFC00000u};
    float neg_nan;
    std::memcpy(&neg_nan, &neg_nan_bits, 4);
    std::uint32_t collapse_bits = 0x4D0007EDu;
    float collapse_v;
    std::memcpy(&collapse_v, &collapse_bits, 4);
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(nanp), 0x7, "e2m1 +NaN -> +MAXNORM");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(neg_nan), 0x7,
                "e2m1 -NaN -> +MAXNORM (sign discarded)");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(std::numeric_limits<float>::infinity()), 0x7,
                "e2m1 +inf -> +MAXNORM");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(-std::numeric_limits<float>::infinity()), 0xF,
                "e2m1 -inf keeps sign");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(collapse_v), 0x7, "e2m1 2^27+ collapse point");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(-3.4e25f), 0xF, "e2m1 far-grid keeps sign");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(5.9999995f), 0x7, "6-ulp still -> 6");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(5.0f), 0x6, "5.0 tie -> 4.0");
    check_eq_u8(starlight::ops::nvfp4::encode_e2m1(1.6e7f), 0x7, "2^24-scale value unchanged");
}

void test_quantize_golden() {
    using starlight::ops::nvfp4::quantize_k16;
    {
        float g[16] = {6.0f};
        const auto r = quantize_k16(g);
        check_eq_u8(r.scale, 0x38, "case A scale byte");
        check_eq_u32(r.codes_lo, 0x00000007u, "case A codes_lo");
        check_eq_u32(r.codes_hi, 0u, "case A codes_hi");
    }
    {
        float g[16] = {0.0f};
        const auto r = quantize_k16(g);
        check_eq_u8(r.scale, 0x00, "case B zero scale");
        check_eq_u32(r.codes_lo, 0u, "case B codes_lo");
        check_eq_u32(r.codes_hi, 0u, "case B codes_hi");
    }
    {
        float g[16];
        std::fill(g, g + 16, 0.5f);
        const auto r = quantize_k16(g);
        check_eq_u8(r.scale, 0x1B, "case C scale byte");
        check_eq_u32(r.codes_lo, 0x77777777u, "case C codes_lo");
        check_eq_u32(r.codes_hi, 0x77777777u, "case C codes_hi");
        float out[16];
        starlight::ops::nvfp4::dequantize_k16(reinterpret_cast<const std::uint8_t*>(&r.codes_lo),
                                           r.scale, out);
        check(std::fabs(out[0] - 0.515625f) < 1e-6f, "case C dequant value 6x0.0859375");
    }
    {
        float g[16] = {1.2f, -3.4f, 0.7f, 6.0f};
        const auto r = quantize_k16(g);
        check_eq_u8(r.scale, 0x38, "case D scale byte");
        check_eq_u32(r.codes_lo, 0x000071D2u, "case D codes_lo");
        check_eq_u32(r.codes_hi, 0u, "case D codes_hi");
    }
    {
        float g[16] = {6.3f};
        const auto r = quantize_k16(g);
        check_eq_u8(r.scale, 0x38, "case E scale byte");
        check_eq_u32(r.codes_lo, 0x00000007u, "case E saturate code");
    }
    {
        float g[16];
        std::fill(g, g + 16, 1e-6f);
        const auto r = quantize_k16(g);
        check_eq_u8(r.scale, 0x00, "case F underflow scale");
        check_eq_u32(r.codes_lo, 0u, "case F escape codes");
    }
    {
        float g[16] = {2.0f, 3.0f};
        const auto r = quantize_k16(g);
        check_eq_u8(r.scale, 0x30, "case G scale byte");
        check_eq_u32(r.codes_lo & 0xFFu, 0x76u, "case G low-nibble-first packing");
    }
}

void test_roundtrip_error_bound() {
    using starlight::ops::nvfp4::quantize_k16;
    using starlight::ops::nvfp4::dequantize_k16;
    std::uint32_t state = 0x20260906u;
    float max_rel = 0.0f;
    float max_rel_at = 0.0f;
    for (int iter = 0; iter < 4096; ++iter) {
        float g[16];
        for (int i = 0; i < 16; ++i) { g[i] = lcg_next(state); }
        const auto r = quantize_k16(g);
        if (r.scale == 0) { continue; }
        float out[16];
        dequantize_k16(reinterpret_cast<const std::uint8_t*>(&r.codes_lo), r.scale, out);
        for (int i = 0; i < 16; ++i) {
            const float denom = std::fabs(g[i]);
            if (denom < 1e-30f) { continue; }
            const float rel = std::fabs(out[i] - g[i]) / denom;
            if (rel > max_rel) { max_rel = rel; max_rel_at = g[i]; }
        }
    }
    std::printf("nvfp4 roundtrip: max_rel=%.6f at x=%.4f\n", max_rel, max_rel_at);
    check(max_rel <= 1.0f + 1e-6f, "roundtrip max rel error <= 1.0 (sign-preserving RN bound)");
}

}

int main() {
    test_e2m1_decode_table();
    test_e2m1_roundtrip_all_patterns();
    test_e2m1_rn_ties();
    test_e4m3_roundtrip_all_bytes();
    test_e4m3_specials();
    test_e2m1_satfinite_class();
    test_quantize_golden();
    test_roundtrip_error_bound();
    if (failures == 0) {
        std::printf("nvfp4_kv_codec_ref: ALL PASS\n");
        return 0;
    }
    std::printf("nvfp4_kv_codec_ref: %d FAILURES\n", failures);
    return 1;
}
