#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#if !defined(__CUDACC__) && !defined(__HIPCC__)
#define __host__
#define __device__
#define __forceinline__ inline
#endif

namespace starlight::ops::detail {

struct Q3RowSplitStorage {
    static constexpr int kGroupK             = 64;
    static constexpr int kCodeBytesPerGroup = 24;
    static constexpr int kScaleBytesPerGroup = 2;
};

__host__ __device__ __forceinline__ int q3_sign_extend3(int v) {
    return (v ^ 0x4) - 0x4;
}

__host__ __device__ __forceinline__ float q3_decode_one(const std::uint8_t* codes24, int i,
                                                         float scale) {
    const int pack   = i >> 3;
    const int within = i & 7;
    const int offset = pack * 3;
    const std::uint32_t u0 = codes24[offset];
    const std::uint32_t u1 = codes24[offset + 1];
    const std::uint32_t u2 = codes24[offset + 2];
    const std::uint32_t val24 = (u2 << 16) | (u1 << 8) | u0;
    const int q = static_cast<int>((val24 >> (within * 3)) & 0x7u);
    return static_cast<float>(q3_sign_extend3(q)) * scale;
}

__host__ __device__ __forceinline__ void q3_decode_pair_even(const std::uint8_t* codes24,
                                                             int lane, float scale,
                                                             float& w0, float& w1) {
    const int pack   = lane >> 2;
    const int within = (lane & 3) * 2;
    const int shift  = within * 3;
    const int byte0  = pack * 3 + (shift >> 3);
    const int bit    = shift & 7;
    std::uint32_t u  = codes24[byte0];
    if (bit + 6 > 8) { u |= static_cast<std::uint32_t>(codes24[byte0 + 1]) << 8; }
    const std::uint32_t pair = (u >> bit) & 0x3Fu;
    w0 = static_cast<float>(q3_sign_extend3(static_cast<int>(pair & 0x7u))) * scale;
    w1 = static_cast<float>(q3_sign_extend3(static_cast<int>(pair >> 3))) * scale;
}

}

#if !defined(__CUDACC__)
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace starlight::ops::detail {

inline std::uint16_t f32_to_f16_host(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    const std::uint32_t frac = x & 0x7fffffu;
    const int e              = static_cast<int>((x >> 23) & 0xffu) - 127;
    if (((x >> 23) & 0xffu) == 0xffu)
        return static_cast<std::uint16_t>(sign | 0x7c00u | (frac ? 0x0200u : 0));
    auto rn_even = [](std::uint32_t v, std::uint32_t shift) {
        const std::uint32_t mant = v >> shift;
        const std::uint32_t rem  = v & ((1u << shift) - 1u);
        const std::uint32_t half = 1u << (shift - 1);
        std::uint32_t r = mant;
        if (rem > half || (rem == half && (mant & 1u))) ++r;
        return r;
    };
    if (e > 15) return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (e >= -14) {
        std::uint32_t m  = rn_even(frac | 0x800000u, 13);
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

inline float f16_to_f32_host(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1u;
    const int e              = static_cast<int>((h >> 10) & 0x1fu);
    const std::uint32_t m    = h & 0x3ffu;
    float result;
    if (e == 0) {
        result = (m == 0) ? 0.0f : std::ldexp(static_cast<float>(m), -24);
    } else if (e == 31) {
        result = (m == 0) ? INFINITY : NAN;
    } else {
        result = std::ldexp(static_cast<float>(0x400u | m), e - 25);
    }
    if (sign) { result = -result; }
    return result;
}

inline void q3_quantize_group(const float* w, std::uint8_t* codes24_out,
                              std::uint16_t* scale_f16_out) {
    float max_abs = 0.0f;
    for (int i = 0; i < 64; ++i) { max_abs = std::max(max_abs, std::fabs(w[i])); }
    float scale = max_abs / 3.5f;
    if (scale == 0.0f) { scale = 1.0e-12f; }
    *scale_f16_out = f32_to_f16_host(scale);

    for (int pack = 0; pack < 8; ++pack) {
        int val24 = 0;
        for (int within = 0; within < 8; ++within) {
            int q = static_cast<int>(std::lround(static_cast<double>(w[pack * 8 + within]) /
                                                 static_cast<double>(scale)));
            q = std::max(-4, std::min(3, q));
            val24 |= (q & 0x7) << (within * 3);
        }
        codes24_out[pack * 3 + 0] = static_cast<std::uint8_t>(val24 & 0xffu);
        codes24_out[pack * 3 + 1] = static_cast<std::uint8_t>((val24 >> 8) & 0xffu);
        codes24_out[pack * 3 + 2] = static_cast<std::uint8_t>((val24 >> 16) & 0xffu);
    }
}

inline void q3_gemv_reference(const float* x, const std::uint8_t* codes,
                              const std::uint16_t* scales, double* out, int N, int K) {
    const int n_groups = K / 64;
    for (int n = 0; n < N; ++n) {
        const std::uint8_t* row_codes   = codes + static_cast<std::size_t>(n) * n_groups * 24;
        const std::uint16_t* row_scales = scales + static_cast<std::size_t>(n) * n_groups;
        double acc                      = 0.0;
        for (int g = 0; g < n_groups; ++g) {
            const float scale = f16_to_f32_host(row_scales[g]);
            const std::uint8_t* cg = row_codes + static_cast<std::size_t>(g) * 24;
            for (int i = 0; i < 64; ++i) {
                const float w   = q3_decode_one(cg, i, scale);
                const double xv = static_cast<double>(x[static_cast<std::size_t>(g) * 64 + i]);
                acc += static_cast<double>(w) * xv;
            }
        }
        out[n] = acc;
    }
}

}
#endif
