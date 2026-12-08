#pragma once

#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace starlight::ops::detail {

#if defined(__CUDACC__)
using Q2MmaWeightPair = __nv_bfloat162;
#else
struct Q2MmaWeightPair {
    std::uint16_t x;
    std::uint16_t y;
};
#endif

struct Q2MmaDecodeAtom {
    static constexpr int kGroupK          = Q2RowSplitStorage::kGroupK;
    static constexpr int kCodesPerGroup   = Q2RowSplitStorage::kGroupK;
    static constexpr int kCodeBytesPerGroup = Q2RowSplitStorage::kCodeBytesPerGroup;
    static constexpr int kBytesPerPair    = 1;

    static __device__ __forceinline__ Q2MmaWeightPair decode_pair(
        const std::uint8_t* staged_codes, const std::uint8_t* scale_ptr,
        std::int64_t staged_group_index, int lane) {
#if defined(__CUDACC__)
        const float scale = __half2float(__ushort_as_half(
            *reinterpret_cast<const std::uint16_t*>(scale_ptr)));
        const std::int32_t byte_i = lane >> 1;
        const int sh0 = (lane & 1) * 4;
        const std::uint8_t b =
            staged_codes[staged_group_index * kCodeBytesPerGroup + byte_i];
        const int q0 = (((b >> sh0) & 0x3u) ^ 0x2) - 0x2;
        const int q1 = ((((b >> (sh0 + 2)) & 0x3u) ^ 0x2) - 0x2);
        return __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                     static_cast<float>(q1) * scale);
#else
        return Q2MmaWeightPair{0, 0};
#endif
    }

#if !defined(__CUDACC__)
    static inline std::uint16_t f32_to_bf16_rn_host(float f) {
        std::uint32_t x;
        std::memcpy(&x, &f, sizeof(x));
        if ((x & 0x7fffffffu) > 0x7f800000u) { return (std::uint16_t)((x >> 16) | 0x0040u); }
        const std::uint32_t lsb  = (x >> 16) & 1u;
        std::uint32_t rounded    = x + 0x7fffu + lsb;
        return (std::uint16_t)(rounded >> 16);
    }
    static inline Q2MmaWeightPair decode_pair_host(
        const std::uint8_t* staged_codes, std::uint16_t scale_u16,
        std::int64_t staged_group_index, int lane) {
        const float scale = q2_f16_to_f32_host(scale_u16);
        const std::int32_t byte_i = lane >> 1;
        const int sh0 = (lane & 1) * 4;
        const std::uint8_t b =
            staged_codes[staged_group_index * kCodeBytesPerGroup + byte_i];
        const int q0 = (((b >> sh0) & 0x3u) ^ 0x2) - 0x2;
        const int q1 = ((((b >> (sh0 + 2)) & 0x3u) ^ 0x2) - 0x2);
        return Q2MmaWeightPair{
            f32_to_bf16_rn_host(static_cast<float>(q0) * scale),
            f32_to_bf16_rn_host(static_cast<float>(q1) * scale)};
    }
#endif
};

}
