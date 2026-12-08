#pragma once

#include "ops/linear/q2/q2_mma_decode_atom.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"
#include "ops/linear/q3/q3_mma_decode_atom.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

namespace q3_mma_fence_detail {
inline std::uint16_t f32_to_bf16_rn_host(float f) {
    std::uint32_t u;
    __builtin_memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<std::uint16_t>((u >> 16) | 0x0040u);
    const std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(u >> 16);
}
inline float bf16_to_f32_host(std::uint16_t b) {
    std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
inline std::uint16_t load_u16_host(const std::uint8_t* p) {
    return static_cast<std::uint16_t>(p[0]) | static_cast<std::uint16_t>(p[1] << 8);
}
}

template <bool IS_Q3>
inline int mma_atom_equals_model(const std::uint8_t* group_codes, std::uint16_t scale_bits,
                                 int group_index, float* model_out ) {
    using namespace q3_mma_fence_detail;
    constexpr int kGroupK = 64;
    const float scale = IS_Q3 ? f16_to_f32_host(scale_bits) : q2_f16_to_f32_host(scale_bits);
    for (int i = 0; i < kGroupK; ++i) {
        const float w_exact = IS_Q3 ? q3_decode_one(group_codes, i, scale)
                                    : q2_decode_one(group_codes, i, scale);
        model_out[i] = bf16_to_f32_host(f32_to_bf16_rn_host(w_exact));
    }
    int bad = 0;
    for (int lane = 0; lane < 32; ++lane) {
        std::uint16_t ax, ay;
        if constexpr (IS_Q3) {
            const std::uint8_t* sp = reinterpret_cast<const std::uint8_t*>(&scale_bits);
            auto pr = Q3MmaDecodeAtom::decode_pair(group_codes, sp, group_index, lane);
            ax = pr.x;
            ay = pr.y;
        } else {
            auto pr = Q2MmaDecodeAtom::decode_pair_host(group_codes, scale_bits, group_index, lane);
            ax = pr.x;
            ay = pr.y;
        }
        const int i0 = lane * 2, i1 = lane * 2 + 1;
        if (bf16_to_f32_host(ax) != model_out[i0] || bf16_to_f32_host(ay) != model_out[i1])
            ++bad;
    }
    return bad;
}

template <bool IS_Q3>
inline int high_low_is_exact(std::uint16_t scale_bits) {
    using namespace q3_mma_fence_detail;
    const float scale = IS_Q3 ? f16_to_f32_host(scale_bits) : q2_f16_to_f32_host(scale_bits);
    int inexact = 0;
    for (int q = -8; q <= 7; ++q) {
        const float w = static_cast<float>(q) * scale;
        const float hi = bf16_to_f32_host(f32_to_bf16_rn_host(w));
        const float lo = bf16_to_f32_host(f32_to_bf16_rn_host(w - hi));
        if (hi + lo != w) ++inexact;
    }
    return inexact;
}

}
