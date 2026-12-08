#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace starlight::ops::i4_host {

inline constexpr int kHeadDim   = 256;
inline constexpr int kGroupSize = 64;
inline constexpr int kGroups    = kHeadDim / kGroupSize;
inline constexpr int kCodeBytes = kHeadDim / 2;
inline constexpr int kCodeMin   = -7;
inline constexpr int kCodeMax   = 7;

inline std::uint16_t float_to_half_rn(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const std::uint32_t exp  = (u >> 23) & 0xFFu;
    const std::uint32_t mant = u & 0x7FFFFFu;
    if (exp == 0xFFu) {
        return static_cast<std::uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    if (exp == 0u) {
        return static_cast<std::uint16_t>(sign);
    }
    const int e = static_cast<int>(exp) - 127;
    if (e > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00u);
    }
    if (e >= -14) {
        std::uint32_t half_mant = mant >> 13;
        const std::uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
            ++half_mant;
            if (half_mant == 0x400u) {
                half_mant = 0;
                if (e + 1 > 15) {
                    return static_cast<std::uint16_t>(sign | 0x7C00u);
                }
                return static_cast<std::uint16_t>(
                    sign | (static_cast<std::uint32_t>(e + 16) << 10));
            }
        }
        return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(e + 15) << 10) |
                                          half_mant);
    }
    if (e >= -24) {
        const std::uint32_t m     = mant | 0x800000u;
        const int shift           = -e - 1;
        std::uint32_t res         = m >> shift;
        const std::uint32_t mask  = (1u << shift) - 1u;
        const std::uint32_t rem   = m & mask;
        const std::uint32_t halfb = 1u << (shift - 1);
        if (rem > halfb || (rem == halfb && (res & 1u))) { ++res; }
        if (res >= 0x400u) {
            return static_cast<std::uint16_t>(sign | 0x0400u);
        }
        return static_cast<std::uint16_t>(sign | res);
    }
    return static_cast<std::uint16_t>(sign);
}

inline float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    const std::uint32_t exp  = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    std::uint32_t f;
    if (exp == 0u) {
        if (mant == 0u) {
            f = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            std::uint32_t m;
            std::memcpy(&m, &v, sizeof(m));
            f = sign | m;
        }
    } else if (exp == 31u) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        float v = std::ldexp(static_cast<float>(1024u + mant),
                             static_cast<int>(exp) - 25);
        std::uint32_t m;
        std::memcpy(&m, &v, sizeof(m));
        f = sign | m;
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

inline int quantize_code(float x, float inv_scale) {
    if (inv_scale == 0.0f) { return 0; }
    const float q = std::nearbyint(x * inv_scale);
    if (q < static_cast<float>(kCodeMin)) { return kCodeMin; }
    if (q > static_cast<float>(kCodeMax)) { return kCodeMax; }
    return static_cast<int>(q);
}

inline std::uint8_t pack_pair(int lo, int hi) {
    return static_cast<std::uint8_t>(((static_cast<unsigned>(hi) & 0xFu) << 4) |
                                     (static_cast<unsigned>(lo) & 0xFu));
}

inline int nibble_lo(std::uint8_t byte) {
    return static_cast<int>(byte & 0xFu) - ((byte & 0x08u) ? 16 : 0);
}

inline int nibble_hi(std::uint8_t byte) {
    return static_cast<int>(byte >> 4) - ((byte & 0x80u) ? 16 : 0);
}

struct QuantizedGroup {
    std::uint16_t scale_half = 0;
    std::uint8_t packed[kGroupSize / 2];
};

inline QuantizedGroup quantize_group(const float* vals) {
    QuantizedGroup out;
    float absmax = 0.0f;
    for (int d = 0; d < kGroupSize; ++d) {
        const float a = std::fabs(vals[d]);
        if (a > absmax) { absmax = a; }
    }
    out.scale_half = float_to_half_rn(absmax > 0.0f ? absmax / 7.0f : 0.0f);
    const float scale     = half_to_float(out.scale_half);
    const float inv_scale = scale > 0.0f ? 1.0f / scale : 0.0f;
    for (int d = 0; d < kGroupSize; d += 2) {
        const int lo = quantize_code(vals[d], inv_scale);
        const int hi = quantize_code(vals[d + 1], inv_scale);
        out.packed[d / 2] = pack_pair(lo, hi);
    }
    return out;
}

inline void dequantize_group(const QuantizedGroup& g, float* vals) {
    const float scale = half_to_float(g.scale_half);
    for (int d = 0; d < kGroupSize; d += 2) {
        vals[d]     = static_cast<float>(nibble_lo(g.packed[d / 2])) * scale;
        vals[d + 1] = static_cast<float>(nibble_hi(g.packed[d / 2])) * scale;
    }
}

}
