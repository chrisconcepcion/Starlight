#pragma once
#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail::order_model {

inline std::uint16_t load_scale_le(const std::uint8_t* p) noexcept {
    return static_cast<std::uint16_t>(p[0]) | (static_cast<std::uint32_t>(p[1]) << 8);
}

template <typename RtFn>
inline double emulate_dot_a(const std::uint8_t* codes, const std::uint8_t* scales,
                            const float* x, std::int32_t kg, RtFn bf16_rt) {
    float acc = 0.0f;
    for (std::int32_t g = 0; g < kg; ++g) {
        const std::uint8_t* cg = codes + static_cast<std::size_t>(g) * 16;
        const float scale =
            starlight::ops::detail::q2_f16_to_f32_host(load_scale_le(scales + g * 2));
        for (std::int32_t i = 0; i < 64; ++i) {
            acc += bf16_rt(starlight::ops::detail::q2_decode_one(cg, i, scale)) * x[g * 64 + i];
        }
    }
    return static_cast<double>(acc);
}

template <typename RtFn>
inline double emulate_dot_b(const std::uint8_t* codes, const std::uint8_t* scales,
                            const float* x, std::int32_t kg, RtFn bf16_rt) {
    float acc = 0.0f;
    for (std::int32_t g = 0; g < kg; ++g) {
        const std::uint8_t* cg = codes + static_cast<std::size_t>(g) * 16;
        const float scale =
            starlight::ops::detail::q2_f16_to_f32_host(load_scale_le(scales + g * 2));
        for (std::int32_t s = 0; s < 4; ++s) {
            float t[8];
            for (std::int32_t j = 0; j < 8; ++j) {
                const int e0 = s * 16 + j, e1 = s * 16 + j + 8;
                const float w0 = bf16_rt(starlight::ops::detail::q2_decode_one(cg, e0, scale));
                const float w1 = bf16_rt(starlight::ops::detail::q2_decode_one(cg, e1, scale));
                t[j] = w0 * x[g * 64 + e0] + w1 * x[g * 64 + e1];
            }
            for (std::int32_t j = 0; j < 8; ++j) { acc += t[j]; }
        }
    }
    return static_cast<double>(acc);
}

}
