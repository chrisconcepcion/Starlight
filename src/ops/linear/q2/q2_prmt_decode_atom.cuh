#pragma once

#include "ops/linear/q2/q2_mma_decode_atom.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

namespace starlight::ops::detail {

struct Q2PrmtDecodeAtom {
    static constexpr int kGroupK            = Q2RowSplitStorage::kGroupK;
    static constexpr int kCodesPerGroup     = Q2RowSplitStorage::kGroupK;
    static constexpr int kCodeBytesPerGroup = Q2RowSplitStorage::kCodeBytesPerGroup;
    static constexpr int kBytesPerPair      = 1;

    static __device__ __forceinline__ Q2MmaWeightPair decode_pair(
        const std::uint8_t* staged_codes, const std::uint8_t* scale_ptr,
        std::int64_t staged_group_index, int lane) {
#if defined(__CUDACC__)
        const float scale = __half2float(__ushort_as_half(
            *reinterpret_cast<const std::uint16_t*>(scale_ptr)));
        const std::int32_t byte_in_group = lane >> 1;
        const std::int32_t win = byte_in_group >> 2;
        const std::uint32_t window = *reinterpret_cast<const std::uint32_t*>(
            staged_codes + staged_group_index * kCodeBytesPerGroup + win * 4);
        const std::uint32_t m = static_cast<std::uint32_t>(byte_in_group & 3);
        const std::uint32_t v = __byte_perm(window, 0u, m);
        const int r            = (lane & 1) * 4;
        const int q0 = static_cast<int>(v << (30 - r)) >> 30;
        const int q1 = static_cast<int>(v << (28 - r)) >> 30;
        return __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                     static_cast<float>(q1) * scale);
#else
        (void)staged_codes; (void)scale_ptr; (void)staged_group_index; (void)lane;
        return Q2MmaWeightPair{0, 0};
#endif
    }

#if !defined(__CUDACC__)
    static inline std::uint16_t f32_to_bf16_rn_host(float f) {
        std::uint32_t x;
        std::memcpy(&x, &f, sizeof(x));
        if ((x & 0x7fffffffu) > 0x7f800000u) { return (std::uint16_t)((x >> 16) | 0x0040u); }
        const std::uint32_t lsb = (x >> 16) & 1u;
        const std::uint32_t rounded = x + 0x7fffu + lsb;
        return static_cast<std::uint16_t>(rounded >> 16);
    }
    static inline Q2MmaWeightPair decode_pair_host(
        const std::uint8_t* staged_codes, std::uint16_t scale_u16,
        std::int64_t staged_group_index, int lane) {
        const float scale = q2_f16_to_f32_host(scale_u16);
        const std::int32_t byte_in_group = lane >> 1;
        const std::int32_t win = byte_in_group >> 2;
        std::uint32_t window;
        std::memcpy(&window, staged_codes + staged_group_index * kCodeBytesPerGroup + win * 4, 4);
        const std::uint32_t v = (window >> ((byte_in_group & 3) * 8)) & 0xffu;
        const int r = (lane & 1) * 4;
        const int q0 = static_cast<int>(v << (30 - r)) >> 30;
        const int q1 = static_cast<int>(v << (28 - r)) >> 30;
        return Q2MmaWeightPair{f32_to_bf16_rn_host(static_cast<float>(q0) * scale),
                               f32_to_bf16_rn_host(static_cast<float>(q1) * scale)};
    }
#endif
};

}
