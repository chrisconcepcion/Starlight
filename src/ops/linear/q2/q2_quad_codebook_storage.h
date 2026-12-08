#pragma once

#include <cstddef>
#include <cstdint>

#if !defined(__CUDACC__)
#define __host__
#define __device__
#define __forceinline__ inline
#endif

#include "ops/linear/q2/q2_quad_codebook_table.h"

namespace starlight::ops::detail {

struct Q2QuadCodebookStorage {
    static constexpr int kGroupK = 64;
    static constexpr int kQuadsPerGroup = 16;
    static constexpr int kQuadDim = 4;
    static constexpr int kCodeBytesPerGroup = 16;
    static constexpr int kScaleBytesPerGroup = 2;
    static constexpr int kEntries = 256;
};

__host__ __device__ __forceinline__ float q2_quad_decode_one(const std::uint8_t* codes16,
                                                              int i, float scale) {
    const int quad = i >> 2;
    const int slot  = i & 3;
    const int entry = codes16[quad];
    return kQ2QuadCodebook[entry][slot] * scale;
}

__host__ __device__ __inline__ void q2_quad_codebook_identity(float out[256][4]) {
    for (int e = 0; e < 256; ++e) {
        for (int s = 0; s < 4; ++s) {
            const int u = (e >> (2 * s)) & 0x3;
            out[e][s] = static_cast<float>((u ^ 0x2) - 0x2);
        }
    }
}

}
