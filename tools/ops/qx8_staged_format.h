#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/linear/q3/q3_rowsplit_storage.h"

namespace starlight::tools::qx8 {

inline std::uint16_t qx8_f32_to_f16_exact(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t frac = x & 0x7fffffu;
    const int e = static_cast<int>((x >> 23) & 0xffu) - 127;
    if (((x >> 23) & 0xffu) == 0xffu)
        return static_cast<std::uint16_t>(sign | 0x7c00u | (frac ? 0x0200u : 0));
    auto rn_even = [](std::uint32_t v, std::uint32_t shift) {
        const std::uint32_t mant = v >> shift;
        const std::uint32_t rem = v & ((1u << shift) - 1u);
        const std::uint32_t half = 1u << (shift - 1);
        std::uint32_t r = mant;
        if (rem > half || (rem == half && (mant & 1u))) ++r;
        return r;
    };
    if (e > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (e >= -14) {
        std::uint32_t m = rn_even(frac | 0x800000u, 13);
        std::uint32_t he = static_cast<std::uint32_t>(e + 15);
        if (m == 0x800u) { m = 0x400u; ++he; }
        return static_cast<std::uint16_t>(sign | (he << 10) | (m & 0x3ffu));
    }
    if (e < -25) return static_cast<std::uint16_t>(sign);
    const std::uint32_t shift = static_cast<std::uint32_t>(-e - 14) + 13;
    std::uint32_t mant = rn_even(frac | 0x800000u, shift);
    if (mant == 0x400u) return static_cast<std::uint16_t>(sign | 0x0400u);
    return static_cast<std::uint16_t>(sign | mant);
}

inline float e4m3fn_to_f32(std::uint8_t b) {
    const int sign = (b >> 7) & 1;
    const int e    = (b >> 3) & 0xf;
    const int m    = b & 7;
    float v;
    if (e == 0) {
        v = (m == 0) ? 0.0f : std::ldexp(static_cast<float>(m), -9);
    } else if (e == 15 && m == 7) {
        v = std::numeric_limits<float>::quiet_NaN();
    } else {
        v = std::ldexp(static_cast<float>(8 | m), e - 10);
    }
    return sign ? -v : v;
}

struct E4m3EncodeOut {
    std::uint8_t bits;
    bool saturating = false;
    bool nan_in     = false;
};

inline E4m3EncodeOut f32_to_e4m3fn_satfinite(float f) {
    E4m3EncodeOut o{};
    std::uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 24) & 0x80u;
    const int e = static_cast<int>((x >> 23) & 0xffu) - 127;
    const std::uint32_t frac = x & 0x7fffffu;
    if (((x >> 23) & 0xffu) == 0xffu) {
        o.nan_in = true;
        o.bits = static_cast<std::uint8_t>(sign | 0x7fu);
        return o;
    }
    auto rn3 = [](std::uint32_t mant13, std::uint32_t shift) {
        const std::uint32_t mant = mant13 >> shift;
        const std::uint32_t rem = mant13 & ((1u << shift) - 1u);
        const std::uint32_t half = 1u << (shift - 1);
        std::uint32_t r = mant;
        if (rem > half || (rem == half && (mant & 1u))) ++r;
        return r;
    };
    if (e > 8) { o.saturating = true; o.bits = static_cast<std::uint8_t>(sign | 0x7eu); return o; }
    if (e >= -6) {
        std::uint32_t m = rn3(frac | 0x800000u, 20);
        std::uint32_t he = static_cast<std::uint32_t>(e + 7);
        if (m == 0x10u) { m = 0x8u; ++he; }
        if (he > 15u || (he == 15u && m > 14u)) {
            o.saturating = true;
            o.bits = static_cast<std::uint8_t>(sign | 0x7eu);
            return o;
        }
        o.bits = static_cast<std::uint8_t>(sign | (he << 3) | (m & 7u));
        return o;
    }
    if (e < -11) { o.bits = static_cast<std::uint8_t>(sign); return o; }
    const std::uint32_t shift = static_cast<std::uint32_t>(14 - e);
    std::uint32_t mant = rn3(frac | 0x800000u, shift);
    if (mant >= 0x8u) { o.bits = static_cast<std::uint8_t>(sign | 0x08u); return o; }
    o.bits = static_cast<std::uint8_t>(sign | mant);
    return o;
}

inline int e4m3_selftest() {
    int bad = 0;
    for (int b = 0; b < 256; ++b) {
        const std::uint8_t bits = static_cast<std::uint8_t>(b);
        const float v = e4m3fn_to_f32(bits);
        const E4m3EncodeOut re = f32_to_e4m3fn_satfinite(v);
        const bool nan = (bits & 0x7fu) == 0x7fu;
        if (nan ? !re.nan_in : re.bits != bits) ++bad;
    }
    auto enc1 = [](float f) { return f32_to_e4m3fn_satfinite(f).bits; };
    bad += (enc1(448.0f) != 0x7e);
    bad += (enc1(464.0f) != 0x7e);
    bad += (f32_to_e4m3fn_satfinite(464.0f).saturating != false);
    bad += (enc1(1.0e30f) != 0x7e);
    bad += (f32_to_e4m3fn_satfinite(1.0e30f).saturating != true);
    bad += (enc1(0.001953125f) != 0x01);
    bad += (enc1(0.015625f) != 0x08);
    bad += (enc1(1.0625f) != 0x38);
    bad += (enc1(1.1875f) != 0x3a);
    bad += (enc1(1.0f) != 0x38);
    bad += (enc1(-0.0f) != 0x80);
    bad += (enc1(256.0f) != 0x78);
    return bad;
}

inline float kMinScaleV2() { return 5.9604644775390625e-8f; }

struct Xf8sBlockOut {
    std::uint8_t e0[32];
    std::uint8_t e1[32];
    std::uint8_t scale_byte;
    bool zero_class = false;
};

inline Xf8sBlockOut xf8s_quantize_block32(const float* x) {
    Xf8sBlockOut o{};
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    int p;
    if (amax == 0.0f) {
        p = -127;
        o.zero_class = true;
    } else {
        int e448;
        std::frexp(amax / 448.0f, &e448);
        p = e448;
        if (std::ldexp(amax / 448.0f, -e448) == 0.5f) p = e448 - 1;
    }
    const float s = std::ldexp(1.0f, p);
    o.scale_byte = static_cast<std::uint8_t>(p + 127);
    for (int i = 0; i < 32; ++i) {
        const float u = x[i] / s;
        const E4m3EncodeOut e0 = f32_to_e4m3fn_satfinite(u);
        if (e0.saturating) {  }
        const float r = u - e4m3fn_to_f32(e0.bits);
        const E4m3EncodeOut e1 = f32_to_e4m3fn_satfinite(16.0f * r);
        o.e0[i] = e0.bits;
        o.e1[i] = e1.bits;
    }
    return o;
}

struct Xq8hlGroupOut {
    std::uint8_t qh[16];
    std::uint8_t ql[16];
    std::uint16_t d_f16, dl_f16;
    bool underflow_clamped = false;
};

inline Xq8hlGroupOut xq8hl_quantize_group16(const float* x) {
    Xq8hlGroupOut o{};
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(x[i]));
    float d = amax / 127.0f;
    if (d < kMinScaleV2()) { d = kMinScaleV2(); o.underflow_clamped = true; }
    o.d_f16 = qx8_f32_to_f16_exact(d);
    const float df = starlight::ops::detail::f16_to_f32_host(o.d_f16);
    float rl_amax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        int q = static_cast<int>(std::lrintf(x[i] / df));
        q = std::max(-127, std::min(127, q));
        o.qh[i] = static_cast<std::uint8_t>(q);
        const float rl = x[i] - df * static_cast<float>(q);
        rl_amax = std::max(rl_amax, std::fabs(rl));
    }
    float dl = rl_amax / 127.0f;
    if (dl < kMinScaleV2()) { dl = kMinScaleV2(); o.underflow_clamped = true; }
    o.dl_f16 = qx8_f32_to_f16_exact(dl);
    const float dlf = starlight::ops::detail::f16_to_f32_host(o.dl_f16);
    for (int i = 0; i < 16; ++i) {
        const float rl = x[i] - df * static_cast<float>(static_cast<std::int8_t>(o.qh[i]));
        int q = static_cast<int>(std::lrintf(rl / dlf));
        q = std::max(-127, std::min(127, q));
        o.ql[i] = static_cast<std::uint8_t>(q);
    }
    return o;
}

enum MapGrammar { MAP_TWOS, MAP_BIAS, MAP_IDENTITY };
struct CarrierBandRow {
    const char* family;
    int code_bits;
    int alphabet;
    int i8_min, i8_max;
    int bias;
    MapGrammar grammar;
    const char* bit_of_truth;
};
constexpr CarrierBandRow kCarrierBands[4] = {
    {"q3", 3, 8, -4, 3, 4, MAP_TWOS, "q3_rowsplit_storage.h q3_decode_one (host-includable)"},
    {"q4", 4, 16, -8, 7, 8, MAP_BIAS, "q4_rowsplit_storage.cuh:35 decode_pair"},
    {"q5", 5, 32, -16, 15, 16, MAP_BIAS, "q5_rowsplit_storage.cuh decode_pair(codes, high, scales, ...)"},
    {"w8", 8, 256, -128, 127, 0, MAP_IDENTITY, "w8_rowsplit_storage.cuh (identity)"},
};

constexpr char kMagic[8] = {'N', 'Q', 'X', '8', 'S', 'T', 'G', '\0'};
constexpr std::uint16_t kFormatVersion = 1;
constexpr std::uint16_t kHeaderBytes   = 64;
constexpr std::uint32_t kKindStagedX = 1;
constexpr std::uint32_t kKindStagedW = 2;
constexpr std::uint32_t kKindStagedXE4M3TwoTerm = 3;
constexpr std::uint32_t kKindStagedXQ8HiLo = 4;
constexpr std::uint32_t kSourceLawSeed  = 1;
constexpr std::uint32_t kSourceCapture  = 2;
constexpr std::uint32_t kSourceArtifact = 3;
constexpr std::uint32_t kFlagTokenMajorKContiguous = 0x1u;
constexpr std::uint32_t kFlagUnderflowClampPresent = 0x2u;
constexpr float kMinScale = 5.9604644775390625e-8f;

inline void put_u16(std::uint8_t* p, std::uint16_t v) {
    p[0] = static_cast<std::uint8_t>(v);
    p[1] = static_cast<std::uint8_t>(v >> 8);
}
inline void put_u32(std::uint8_t* p, std::uint32_t v) {
    for (int i = 0; i < 4; ++i) p[i] = static_cast<std::uint8_t>(v >> (8 * i));
}
inline std::uint16_t get_u16(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) | static_cast<std::uint16_t>(p[1]) << 8;
}
inline std::uint32_t get_u32(const std::uint8_t* p) {
    std::uint32_t v = 0;
    for (int i = 0; i < 4; ++i) v |= static_cast<std::uint32_t>(p[i]) << (8 * i);
    return v;
}

struct StagedHeader {
    std::uint32_t kind = 0, rows = 0, cols = 0, groups_per_row = 0, entry_bytes = 0;
    std::uint32_t source_kind = 0, seed = 0, tier_tag = 0, flags = 0;
    char source_label[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};

inline void encode_header(const StagedHeader& h, std::uint8_t out[kHeaderBytes]) {
    std::memset(out, 0, kHeaderBytes);
    std::memcpy(out, kMagic, 8);
    put_u16(out + 0x08, kFormatVersion);
    put_u16(out + 0x0A, kHeaderBytes);
    put_u32(out + 0x0C, h.kind);
    put_u32(out + 0x10, h.rows);
    put_u32(out + 0x14, h.cols);
    put_u32(out + 0x18, h.groups_per_row);
    put_u32(out + 0x1C, h.entry_bytes);
    put_u32(out + 0x20, h.source_kind);
    put_u32(out + 0x24, h.seed);
    put_u32(out + 0x28, h.tier_tag);
    put_u32(out + 0x2C, h.flags);
    std::memcpy(out + 0x30, h.source_label, 8);
}

inline StagedHeader decode_header(const std::uint8_t* in) {
    StagedHeader h{};
    if (std::memcmp(in, kMagic, 8) != 0) throw std::runtime_error("staged file: bad magic");
    if (get_u16(in + 0x08) != kFormatVersion)
        throw std::runtime_error("staged file: unsupported format_version");
    if (get_u16(in + 0x0A) != kHeaderBytes)
        throw std::runtime_error("staged file: unexpected header_bytes");
    h.kind          = get_u32(in + 0x0C);
    h.rows          = get_u32(in + 0x10);
    h.cols          = get_u32(in + 0x14);
    h.groups_per_row = get_u32(in + 0x18);
    h.entry_bytes   = get_u32(in + 0x1C);
    h.source_kind   = get_u32(in + 0x20);
    h.seed          = get_u32(in + 0x24);
    h.tier_tag      = get_u32(in + 0x28);
    h.flags         = get_u32(in + 0x2C);
    std::memcpy(h.source_label, in + 0x30, 8);
    for (int i = 0; i < 8; ++i)
        if (in[0x38 + i] != 0) throw std::runtime_error("staged file: reserved bytes not zero");
    return h;
}

inline std::uint64_t fnv1a64(const std::uint8_t* p, std::size_t n) {
    std::uint64_t h = 1469598103934665603ull;
    for (std::size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    return h;
}

struct GroupQuantOut {
    std::uint8_t q[16];
    std::uint16_t scale_f16;
    bool underflow_clamped = false;
};

inline GroupQuantOut qx8_quantize_group16(const float* x) {
    GroupQuantOut o{};
    float amax = 0.0f;
    for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(x[i]));
    float s32 = amax / 127.0f;
    if (s32 < kMinScale) { s32 = kMinScale; o.underflow_clamped = true; }
    o.scale_f16 = qx8_f32_to_f16_exact(s32);
    const float sf = starlight::ops::detail::f16_to_f32_host(o.scale_f16);
    for (int i = 0; i < 16; ++i) {
        int q = static_cast<int>(std::lrintf(x[i] / sf));
        q = std::max(-127, std::min(127, q));
        o.q[i] = static_cast<std::uint8_t>(q);
    }
    return o;
}

inline std::int8_t q_as_int8(std::uint8_t b) { return static_cast<std::int8_t>(b); }

inline double roundtrip_bound(float s32, std::uint16_t s16_bits) {
    const float sf = starlight::ops::detail::f16_to_f32_host(s16_bits);
    return 0.5 * static_cast<double>(sf) + std::fabs(static_cast<double>(sf) - static_cast<double>(s32));
}

inline std::uint16_t f32_to_bf16_rn(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}
inline float bf16_to_f32(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
inline std::vector<float> make_bf16_activation(std::uint32_t seed, int k) {
    std::vector<float> v(static_cast<std::size_t>(k));
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(-0.01F, 0.01F);
    for (auto& x : v) x = d(g);
    for (auto& x : v) x = bf16_to_f32(f32_to_bf16_rn(x));
    return v;
}

}
