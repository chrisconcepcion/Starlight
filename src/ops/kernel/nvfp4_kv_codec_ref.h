#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace starlight::ops::nvfp4 {

inline constexpr int kNvfp4HeadDim = 256;
inline constexpr int kNvfp4Group   = 16;
inline constexpr int kNvfp4Groups  = kNvfp4HeadDim / kNvfp4Group;

inline float decode_e2m1(std::uint8_t code4) {
    static constexpr float kTable[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    return kTable[code4 & 0x0F];
}

inline float decode_e4m3(std::uint8_t bits) {
    const bool sign    = (bits & 0x80) != 0;
    const int exponent = (bits >> 3) & 0x0F;
    const int mantissa = bits & 0x07;
    if (exponent == 0x0F && mantissa == 0x07) {
        return std::nanf("") ;
    }
    float value;
    if (exponent == 0) {
        value = static_cast<float>(mantissa) * 0x1p-9f;
    } else {
        value = std::ldexp(1.0f + static_cast<float>(mantissa) / 8.0f, exponent - 7);
    }
    return sign ? -value : value;
}

inline std::uint8_t encode_e2m1(float v) {
    const bool sign = std::signbit(v);
    const float a   = std::fabs(v);
    if (!(a <= 6.0f)) {
        return std::isnan(v) ? std::uint8_t{0x7}
                             : static_cast<std::uint8_t>(sign ? 0xF : 0x7);
    }
    std::uint8_t best       = 0;
    float best_dist         = -1.0f;
    for (std::uint8_t p = 0; p < 8; ++p) {
        static constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const float dist = std::fabs(a - kMag[p]);
        if (best_dist < 0.0f || dist < best_dist ||
            (dist == best_dist && (p & 1) == 0 && (best & 1) != 0)) {
            best      = p;
            best_dist = dist;
        }
    }
    return static_cast<std::uint8_t>(sign ? (best | 0x8) : best);
}

inline std::uint8_t pack_e2m1x2(float even, float odd) {
    return static_cast<std::uint8_t>(encode_e2m1(even) | (encode_e2m1(odd) << 4));
}

inline std::uint8_t encode_e4m3(float v) {
    if (std::isnan(v)) { return 0x7F; }
    const bool sign = std::signbit(v);
    const float a   = std::fabs(v);
    if (a >= 464.0f) {
        return static_cast<std::uint8_t>(sign ? 0xFE : 0x7E);
    }
    if (a < 0x1p-10f) {
        return static_cast<std::uint8_t>(sign ? 0x80 : 0x00);
    }
    int e;
    std::frexp(a, &e);
    int p = e - 1;
    const float u = std::ldexp(a, 3 - p);
    int m = static_cast<int>(u);
    const float frac = u - static_cast<float>(m);
    if (frac > 0.5f || (frac == 0.5f && (m & 1) != 0)) { ++m; }
    if (m == 16) { m = 8; ++p; }
    const int exp_field = p + 7;
    if (exp_field <= 0) {
        const float su = std::ldexp(a, 9);
        int sub        = static_cast<int>(su);
        const float sfrac = su - static_cast<float>(sub);
        if (sfrac > 0.5f || (sfrac == 0.5f && (sub & 1) != 0)) { ++sub; }
        if (sub >= 8) {
            return static_cast<std::uint8_t>(sign ? 0x88 : 0x08);
        }
        return static_cast<std::uint8_t>((sign ? 0x80 : 0x00) | static_cast<std::uint8_t>(sub));
    }
    return static_cast<std::uint8_t>((sign ? 0x80 : 0x00) |
                                     static_cast<std::uint8_t>((exp_field << 3) | (m - 8)));
}

struct Nvfp4QuantizedK16Ref {
    std::uint32_t codes_lo;
    std::uint32_t codes_hi;
    std::uint8_t scale;
};

inline Nvfp4QuantizedK16Ref quantize_k16(const float* source,
                                         float input_scale_divisor = 1.0f) {
    float max_abs = 0.0f;
    for (int i = 0; i < 16; ++i) {
        max_abs = std::fmax(max_abs, std::fabs(source[i]));
    }
    Nvfp4QuantizedK16Ref result{0u, 0u, 0u};
    const float scale_unencoded = (input_scale_divisor * max_abs) / 6.0f;
    result.scale                = encode_e4m3(scale_unencoded);
    if (result.scale == 0) { return result; }
    const float decoded = decode_e4m3(result.scale);
    std::uint8_t bytes[8];
    for (int pair = 0; pair < 8; ++pair) {
        const float y0 = (source[2 * pair] * input_scale_divisor) / decoded;
        const float y1 = (source[2 * pair + 1] * input_scale_divisor) / decoded;
        bytes[pair]    = pack_e2m1x2(y0, y1);
    }
    std::memcpy(&result.codes_lo, bytes, 4);
    std::memcpy(&result.codes_hi, bytes + 4, 4);
    return result;
}

inline void dequantize_k16(const std::uint8_t* codes8, std::uint8_t scale_byte,
                           float* out16) {
    const float s = decode_e4m3(scale_byte);
    for (int pair = 0; pair < 8; ++pair) {
        out16[2 * pair]     = decode_e2m1(codes8[pair] & 0x0F) * s;
        out16[2 * pair + 1] = decode_e2m1(codes8[pair] >> 4) * s;
    }
}

}
