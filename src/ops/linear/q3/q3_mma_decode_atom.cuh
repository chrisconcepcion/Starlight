#pragma once

#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace starlight::ops::detail {

#if defined(__CUDACC__)
using Q3MmaWeightPair = __nv_bfloat162;
#else
struct Q3MmaWeightPair {
    std::uint16_t x;
    std::uint16_t y;
};
#endif

struct Q3MmaDecodeAtom {
    static __device__ __forceinline__ Q3MmaWeightPair decode_pair(
        const std::uint8_t* staged_codes, const std::uint8_t* scale_ptr,
        std::int64_t staged_group_index, int lane) {
        const int pack   = lane >> 2;
        const int within = (lane & 3) * 2;
        const int offset =
            staged_group_index * Q3RowSplitStorage::kCodeBytesPerGroup + pack * 3;
        const std::uint32_t u0    = staged_codes[offset];
        const std::uint32_t u1    = staged_codes[offset + 1];
        const std::uint32_t val24 = (u0) | (u1 << 8) | (staged_codes[offset + 2] << 16);
        const int raw0 = static_cast<int>((val24 >> (within * 3)) & 0x7u);
        const int raw1 = static_cast<int>((val24 >> ((within + 1) * 3)) & 0x7u);
        const int q0   = q3_sign_extend3(raw0);
        const int q1   = q3_sign_extend3(raw1);
#if defined(__CUDACC__)
        const float scale =
            __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(scale_ptr)));
        return __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                     static_cast<float>(q1) * scale);
#else
        const float scale = f16_to_f32_host(*reinterpret_cast<const std::uint16_t*>(scale_ptr));
        const auto to_bf16   = [](float f) {
            const std::uint32_t bits = *reinterpret_cast<std::uint32_t*>(&f);
            std::uint32_t r = bits + 0x7FFFu + ((bits >> 16) & 1u);
            return static_cast<std::uint16_t>(r >> 16);
        };
        Q3MmaWeightPair h;
        h.x = to_bf16(static_cast<float>(q0) * scale);
        h.y = to_bf16(static_cast<float>(q1) * scale);
        return h;
#endif
    }
};

}
