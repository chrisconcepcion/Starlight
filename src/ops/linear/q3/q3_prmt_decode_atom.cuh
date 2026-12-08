#pragma once

#include "ops/linear/q3/q3_mma_decode_atom.cuh"

#include <cstdint>

namespace starlight::ops::detail {

struct Q3PrmtDecodeAtom {
    static __device__ __forceinline__ Q3MmaWeightPair decode_pair(
        const std::uint8_t* staged_codes, const std::uint8_t* scale_ptr,
        std::int64_t staged_group_index, int lane) {
        const int pack = lane >> 2;
        const int w    = lane & 3;
        const int w6   = w * 6;
        const int e    = pack * 3 + (w6 >> 3);
        const int m    = e & 3;
        const std::uint8_t* win =
            staged_codes + staged_group_index * Q3RowSplitStorage::kCodeBytesPerGroup +
            ((e >> 2) << 2);
        const std::uint32_t wlo =
            *reinterpret_cast<const std::uint32_t*>(win);
        const std::uint32_t whi =
            *reinterpret_cast<const std::uint32_t*>(win + 4);
        const std::uint32_t sel =
            static_cast<std::uint32_t>(m | ((m + 1) << 4));
        std::uint32_t v;
        asm("prmt.b32 %0, %1, %2, %3;" : "=r"(v) : "r"(wlo), "r"(whi), "r"(sel));
        const int r   = w6 & 7;
        const int q0  = static_cast<int>(v << (29 - r)) >> 29;
        const int q1  = static_cast<int>(v << (26 - r)) >> 29;
#if defined(__CUDACC__)
        const float scale =
            __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(scale_ptr)));
        return __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                     static_cast<float>(q1) * scale);
#else
        (void)scale_ptr;
        return Q3MmaWeightPair{static_cast<std::uint16_t>(q0), static_cast<std::uint16_t>(q1)};
#endif
    }

    static inline Q3MmaWeightPair decode_pair_host(const std::uint8_t* codes24,
                                                   std::uint16_t scale_bits,
                                                   std::int64_t staged_group_index, int lane) {
        const int pack = lane >> 2;
        const int w    = lane & 3;
        const int w6   = w * 6;
        const int e    = pack * 3 + (w6 >> 3);
        const std::uint8_t* base =
            codes24 + static_cast<std::size_t>(staged_group_index) *
                          Q3RowSplitStorage::kCodeBytesPerGroup;
        const std::uint32_t v = static_cast<std::uint32_t>(base[e]) |
                                (static_cast<std::uint32_t>(base[e + 1]) << 8);
        const int r  = w6 & 7;
        const int q0 = static_cast<int>(v << (29 - r)) >> 29;
        const int q1 = static_cast<int>(v << (26 - r)) >> 29;
        float scale;
        std::uint16_t bx, by;
#if defined(__CUDACC__)
        scale = __half2float(__ushort_as_half(scale_bits));
        bx = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(q0) * scale));
        by = __bfloat16_as_ushort(__float2bfloat16_rn(static_cast<float>(q1) * scale));
        Q3MmaWeightPair out;
        out.x = __ushort_as_bfloat16(bx);
        out.y = __ushort_as_bfloat16(by);
        return out;
#else
        scale = f16_to_f32_host(scale_bits);
        const auto to_bf16 = [](float f) {
            const std::uint32_t bits = *reinterpret_cast<std::uint32_t*>(&f);
            std::uint32_t rr = bits + 0x7FFFu + ((bits >> 16) & 1u);
            return static_cast<std::uint16_t>(rr >> 16);
        };
        bx = to_bf16(static_cast<float>(q0) * scale);
        by = to_bf16(static_cast<float>(q1) * scale);
#endif
        return Q3MmaWeightPair{bx, by};
    }
};

}
