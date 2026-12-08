#pragma once

#include "ops/linear/q3/q3_mma_decode_atom.cuh"
#include "ops/linear/q3/q3_rowsplit_storage_v2.h"

#include <cstdint>

#if defined(__CUDACC__)
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#endif

namespace starlight::ops::detail {

struct Q3MmaDecodeAtomV2 {
    static __device__ __forceinline__ Q3MmaWeightPair decode_pair(
        const std::uint8_t* staged_codes, const std::uint8_t* scale_ptr,
        std::int64_t staged_group_index, int lane) {
        const std::uint8_t* grp = staged_codes + staged_group_index * 24;
        std::uint32_t lo_word, hi_word;
#if defined(__CUDA_ARCH__)
        lo_word = *reinterpret_cast<const std::uint32_t*>(grp + Q3V2LaneLaw::low_u32_offset(lane));
        hi_word = *reinterpret_cast<const std::uint32_t*>(grp + Q3V2LaneLaw::high_u32_offset(lane));
#else
        memcpy(&lo_word, grp + Q3V2LaneLaw::low_u32_offset(lane), 4);
        memcpy(&hi_word, grp + Q3V2LaneLaw::high_u32_offset(lane), 4);
#endif
        int q0, q1;
        Q3V2LaneLaw::decode_lane(lo_word, hi_word, lane, q0, q1);
#if defined(__CUDACC__)
        const float scale =
            __half2float(__ushort_as_half(*reinterpret_cast<const std::uint16_t*>(scale_ptr)));
        return __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                     static_cast<float>(q1) * scale);
#else
        const float scale = f16_to_f32_host(*reinterpret_cast<const std::uint16_t*>(scale_ptr));
        const auto to_bf16 = [](float f) {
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
