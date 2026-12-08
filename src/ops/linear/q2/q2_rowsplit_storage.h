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

struct Q2RowSplitStorage {
    static constexpr int kGroupK             = 64;
    static constexpr int kCodeBytesPerGroup = 16;
    static constexpr int kScaleBytesPerGroup = 2;
};

__host__ __device__ __forceinline__ float q2_decode_one(const std::uint8_t* codes16, int i,
                                                         float scale) {
    const int byte_idx = i >> 2;
    const int shift    = (i & 3) * 2;
    const std::uint8_t u0 = codes16[byte_idx];
    const int q = static_cast<int>((u0 >> shift) & 0x3u);
    return static_cast<float>((q ^ 0x2) - 0x2) * scale;
}

struct Q1RowSplitStorage {
    static constexpr int kGroupK              = 64;
    static constexpr int kCodeBytesPerGroup   = 8;
    static constexpr int kScaleBytesPerGroup  = 2;
};

__host__ __device__ __forceinline__ float q1_decode_one(const std::uint8_t* codes8, int i,
                                                         float scale) {
    const int bit = (codes8[i >> 3] >> (7 - (i & 7))) & 1;
    return static_cast<float>(2 * bit - 1) * scale;
}

}

#if !defined(__CUDACC__)
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace starlight::ops::detail {

inline std::uint16_t q2_f32_to_f16_host(float f) {
    std::uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const std::uint32_t sign = (x >> 16) & 0x8000u;
    int e                    = static_cast<int>((x >> 23) & 0xffu) - 127;
    std::uint32_t m          = x & 0x7fffffu;
    if (e < -14) {
        if (e < -24) { return static_cast<std::uint16_t>(sign); }
        m |= 0x800000u;
        int shift = 14 - e;
        std::uint32_t half = m >> shift;
        if ((m >> (shift - 1)) & 1u) { half += 1; }
        return static_cast<std::uint16_t>(sign | (half & 0x3ffu));
    }
    if (e > 15) { return static_cast<std::uint16_t>(sign | 0x7c00u); }
    std::uint32_t half = static_cast<std::uint32_t>(e + 15) << 10;
    half |= (m >> 13);
    if ((m >> 12) & 1u) { half += 1; }
    return static_cast<std::uint16_t>(sign | (half & 0x7fffu));
}

inline float q2_f16_to_f32_host(std::uint16_t h) {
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

inline void q2_quantize_group(const float* w, std::uint8_t* codes16_out,
                              std::uint16_t* scale_f16_out) {
    float max_abs = 0.0f;
    for (int i = 0; i < 64; ++i) { max_abs = std::max(max_abs, std::fabs(w[i])); }
    float scale = max_abs / 2.0f;
    if (scale == 0.0f) { scale = 1.0e-12f; }
    *scale_f16_out = q2_f32_to_f16_host(scale);

    for (int i = 0; i < 64; i += 4) {
        std::uint8_t byte = 0;
        for (int j = 0; j < 4; ++j) {
            const int lane = i + j;
            int q = static_cast<int>(
                std::lround(static_cast<double>(w[lane]) / static_cast<double>(scale)));
            q = std::max(-2, std::min(1, q));
            const int stored = q & 0x3;
            byte |= static_cast<std::uint8_t>((stored & 0x3) << (j * 2));
        }
        codes16_out[i >> 2] = byte;
    }
}

inline void q2_gemv_reference(const float* x, const std::uint8_t* codes,
                              const std::uint16_t* scales, double* out, int N, int K) {
    const int n_groups = K / 64;
    for (int n = 0; n < N; ++n) {
        const std::uint8_t* row_codes   = codes + static_cast<std::size_t>(n) * n_groups * 16;
        const std::uint16_t* row_scales = scales + static_cast<std::size_t>(n) * n_groups;
        double acc                      = 0.0;
        for (int g = 0; g < n_groups; ++g) {
            const float scale = q2_f16_to_f32_host(row_scales[g]);
            const std::uint8_t* cg = row_codes + static_cast<std::size_t>(g) * 16;
            for (int i = 0; i < 64; ++i) {
                const float w   = q2_decode_one(cg, i, scale);
                const double xv = static_cast<double>(x[static_cast<std::size_t>(g) * 64 + i]);
                acc += static_cast<double>(w) * xv;
            }
        }
        out[n] = acc;
    }
}

}
#endif
