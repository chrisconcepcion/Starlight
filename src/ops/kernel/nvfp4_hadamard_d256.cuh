#pragma once

#include "ops/common/warp.cuh"

#include <cstdint>

namespace starlight::ops {

template <int Columns>
__device__ __forceinline__ void nvfp4_hadamard_d32_columns_inplace(float (&values)[Columns],
                                                                   int lane) {
    constexpr unsigned FullMask = 0xffffffffu;
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
#pragma unroll
        for (int column = 0; column < Columns; ++column) {
            const float value = values[column];
            const float peer  = __shfl_xor_sync(FullMask, value, stride);
            values[column] =
                (lane & stride) == 0 ? __fadd_rn(value, peer) : __fsub_rn(peer, value);
        }
    }
}

__device__ __forceinline__ void nvfp4_hadamard_d256_inplace(float (&values)[8], int lane) {
    nvfp4_hadamard_d32_columns_inplace(values, lane);

#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const float low              = values[base + offset];
                const float high             = values[base + offset + span];
                values[base + offset]        = __fadd_rn(low, high);
                values[base + offset + span] = __fsub_rn(low, high);
            }
        }
    }
#pragma unroll
    for (float& value : values) { value = __fmul_rn(value, 0x1p-4f); }
}

}
