#pragma once

#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

struct Q3RowSplitStorageV2 {
    static constexpr int kGroupK             = Q3RowSplitStorage::kGroupK;
    static constexpr int kCodeBytesPerGroup  = Q3RowSplitStorage::kCodeBytesPerGroup;
    static constexpr int kScaleBytesPerGroup = Q3RowSplitStorage::kScaleBytesPerGroup;
    static constexpr int kLowBytesPerGroup   = 16;
    static constexpr int kHighBytesPerGroup  = 8;
    static_assert(kLowBytesPerGroup + kHighBytesPerGroup == kCodeBytesPerGroup,
                  "v2 plane split must fill the v1 24B group exactly (size-neutrality law)");
};

__host__ __device__ __forceinline__ int q3_v2_decode_low(const std::uint8_t* codes24, int i) {
    const int l  = (codes24[i >> 2] >> ((i & 3) * 2)) & 0x3;
    const int hp = (codes24[16 + (i >> 3)] >> (i & 7)) & 0x1;
    return (l | (hp << 2)) - 4;
}

__host__ __device__ __forceinline__ float q3_v2_decode_one(const std::uint8_t* codes24, int i,
                                                           float scale) {
    return static_cast<float>(q3_v2_decode_low(codes24, i)) * scale;
}

struct Q3V2LaneLaw {
    static __host__ __device__ __forceinline__ int low_u32_offset(int lane) {
        return 4 * (lane >> 3);
    }
    static __host__ __device__ __forceinline__ int high_u32_offset(int lane) {
        return 16 + 4 * ((lane >> 4) & 1);
    }
    static __host__ __device__ __forceinline__ void decode_lane(std::uint32_t lo_word,
                                                                std::uint32_t hi_word, int lane,
                                                                int& q0, int& q1) {
        const int nlo = static_cast<int>((lo_word >> (4 * (lane & 7))) & 0xFu);
        const int nhi = static_cast<int>((hi_word >> (2 * (lane & 15))) & 0x3u);
        q0 = ((nlo & 3) | ((nhi & 1) << 2)) - 4;
        q1 = ((nlo >> 2) | ((nhi & 2) << 1)) - 4;
    }
};

}

#include <cstring>
#include <stdexcept>

namespace starlight::ops::detail {

inline void q3_layout2_convert_group(const std::uint8_t* v1_in, std::uint8_t* v2_out) {
    std::uint8_t low[16]  = {0};
    std::uint8_t high[8]  = {0};
    for (int i = 0; i < 64; ++i) {
        const int pack   = i >> 3;
        const int within = i & 7;
        const std::uint32_t u0 = v1_in[pack * 3 + 0];
        const std::uint32_t u1 = v1_in[pack * 3 + 1];
        const std::uint32_t u2 = v1_in[pack * 3 + 2];
        const std::uint32_t val24 = (u2 << 16) | (u1 << 8) | u0;
        const int c = static_cast<int>((val24 >> (within * 3)) & 0x7u);
        low[i >> 2]  |= static_cast<std::uint8_t>((c & 3) << ((i & 3) * 2));
        high[i >> 3] |= static_cast<std::uint8_t>(((c >> 2) ^ 1) << (i & 7));
    }
    memcpy(v2_out, low, 16);
    memcpy(v2_out + 16, high, 8);
}

inline void q3_layout2_unconvert_group(const std::uint8_t* v2_in, std::uint8_t* v1_out) {
    std::uint8_t out[24] = {0};
    for (int i = 0; i < 64; ++i) {
        const int l = (v2_in[i >> 2] >> ((i & 3) * 2)) & 0x3;
        const int h = 1 - static_cast<int>((v2_in[16 + (i >> 3)] >> (i & 7)) & 0x1);
        const int c = (h << 2) | l;
        const int shift    = (i & 7) * 3;
        const int byte_idx = (i >> 3) * 3 + (shift >> 3);
        const int bit      = shift & 7;
        for (int j = 0; j < 3; ++j) {
            const int v        = (c >> j) & 1;
            const int bitpos   = bit + j;
            out[byte_idx + (bitpos >> 3)] |=
                static_cast<std::uint8_t>(v << (bitpos & 7));
        }
    }
    memcpy(v1_out, out, 24);
}

inline void q3_layout2_convert_weights(const std::uint8_t* src, std::uint8_t* dst, int n, int k) {
    if ((reinterpret_cast<std::uintptr_t>(src) & 7u) != 0 ||
        (reinterpret_cast<std::uintptr_t>(dst) & 7u) != 0) {
        throw std::invalid_argument("q3 layout2 convert: code base must be 8B-aligned");
    }
    if (k % Q3RowSplitStorage::kGroupK != 0) {
        throw std::invalid_argument("q3 layout2 convert: k must be a whole 64-weight group count");
    }
    const std::size_t groups = static_cast<std::size_t>(n) * static_cast<std::size_t>(k / 64);
    for (std::size_t g = 0; g < groups; ++g) {
        q3_layout2_convert_group(src + g * 24, dst + g * 24);
    }
}

}
