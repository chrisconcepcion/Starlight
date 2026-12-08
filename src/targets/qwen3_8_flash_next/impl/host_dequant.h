#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace starlight::flash_next::hostq {

inline float half_to_float(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1u, e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    std::uint32_t u;
    if (e == 0) {
        if (m == 0) {
            u = sign << 31;
        } else {
            int sh = 0;
            std::uint32_t mm = m;
            while (!(mm & 0x400u)) {
                mm <<= 1;
                ++sh;
            }
            mm &= 0x3ffu;
            u = (sign << 31) | (std::uint32_t(127 - 15 - sh + 1) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        u = (sign << 31) | 0x7f800000u | (m << 13);
    } else {
        u = (sign << 31) | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

constexpr int kQ4K = 12, kIq4nl = 20;
constexpr int kQ4KBlock = 256, kQ4KBytes = 144;
constexpr int kIq4nlBlock = 32, kIq4nlBytes = 18;

inline bool block_geometry(int type_id, int& block_elems, int& block_bytes) {
    if (type_id == kQ4K) {
        block_elems = kQ4KBlock;
        block_bytes = kQ4KBytes;
        return true;
    }
    if (type_id == kIq4nl) {
        block_elems = kIq4nlBlock;
        block_bytes = kIq4nlBytes;
        return true;
    }
    return false;
}

inline void dequant_q4k_block(const std::uint8_t* b, float* y) {
    std::uint16_t dh, mh;
    std::memcpy(&dh, b, 2);
    std::memcpy(&mh, b + 2, 2);
    const float d = half_to_float(dh), mn = half_to_float(mh);
    const std::uint8_t* sc = b + 4;
    const std::uint8_t* q = b + 16;
    auto scale_min = [&](int j, std::uint8_t& s, std::uint8_t& m) {
        if (j < 4) {
            s = sc[j] & 63;
            m = sc[j + 4] & 63;
        } else {
            s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
            m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
        }
    };
    int is = 0;
    for (int j = 0; j < kQ4KBlock; j += 64) {
        std::uint8_t s1, m1, s2, m2;
        scale_min(is + 0, s1, m1);
        scale_min(is + 1, s2, m2);
        const float d1 = d * s1, mm1 = mn * m1, d2 = d * s2, mm2 = mn * m2;
        for (int l = 0; l < 32; ++l) *y++ = d1 * float(q[l] & 0xF) - mm1;
        for (int l = 0; l < 32; ++l) *y++ = d2 * float(q[l] >> 4) - mm2;
        q += 32;
        is += 2;
    }
}

inline void dequant_iq4nl_block(const std::uint8_t* b, float* y) {
    static const std::int8_t kv[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    std::uint16_t dh;
    std::memcpy(&dh, b, 2);
    const float d = half_to_float(dh);
    for (int j = 0; j < 16; ++j) {
        y[j] = d * float(kv[b[2 + j] & 0xF]);
        y[j + 16] = d * float(kv[b[2 + j] >> 4]);
    }
}

inline void dequant_block(int type_id, const std::uint8_t* b, float* y) {
    if (type_id == kQ4K) dequant_q4k_block(b, y);
    else dequant_iq4nl_block(b, y);
}

#if !defined(STARLIGHT_FN_DENSE_DECODE)
inline float e4m3_to_float(std::uint8_t c) {
    const int e = (c >> 3) & 15, m = c & 7;
    float v;
    if (e == 0) v = static_cast<float>(m) * 0.001953125f;
    else if (e == 15 && m == 7) v = __builtin_nanf("");
    else v = (1.f + static_cast<float>(m) * 0.125f) * __builtin_ldexpf(1.f, e - 7);
    return (c & 0x80) ? -v : v;
}
inline std::uint16_t float_to_bf16_rn(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}
inline void mxfp8_to_bf16(const std::uint8_t* q, const std::uint8_t* sc, int n_in, int n_out, std::uint16_t* out) {
    float tab[256];
    for (int c = 0; c < 256; ++c) tab[c] = e4m3_to_float(static_cast<std::uint8_t>(c));
    for (int r = 0; r < n_out; ++r) {
        const std::uint8_t* qr = q + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_in);
        const std::uint8_t* sr = sc + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_in / 32);
        std::uint16_t* o = out + static_cast<std::size_t>(r) * static_cast<std::size_t>(n_in);
        for (int b = 0; b < n_in / 32; ++b) {
            const float scale = __builtin_ldexpf(1.f, static_cast<int>(sr[b]) - 127);
            for (int j = 0; j < 32; ++j) o[b * 32 + j] = float_to_bf16_rn(tab[qr[b * 32 + j]] * scale);
        }
    }
}
#endif


}
