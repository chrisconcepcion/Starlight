#pragma once

#include "ops/common/memory.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace starlight::ops::detail {

struct Nvfp4IdentityEpilogue {
    __device__ __forceinline__ float apply(std::int32_t, std::int32_t, float value) const {
        return value;
    }
};

template <int ActiveTokens>
struct Nvfp4SplitOutputBf16 {
    __nv_bfloat16* hi;
    __nv_bfloat16* lo;
    std::int32_t rows;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float value) const {
        const std::int64_t off = static_cast<std::int64_t>(token) * rows + parent_row;
        const __nv_bfloat16 h = __float2bfloat16_rn(value);
        hi[off] = h;
        lo[off] = __float2bfloat16_rn(value - __bfloat162float(h));
    }

    __device__ __forceinline__ void store_vector(std::int32_t, std::int32_t, uint4) const {}

    __device__ __forceinline__ void store_row(std::int32_t parent_row,
                                              const float* projected) const {
#pragma unroll
        for (int token = 0; token < ActiveTokens; ++token) {
            store(parent_row, token, projected[token]);
        }
    }
};

struct Nvfp4ContiguousOutput {
    __nv_bfloat16* data;
    std::int32_t rows;

    __device__ __forceinline__ void store(std::int32_t parent_row, std::int32_t token,
                                          float value) const {
        data[static_cast<std::int64_t>(token) * rows + parent_row] = __float2bfloat16_rn(value);
    }

    __device__ __forceinline__ void store_vector(std::int32_t parent_row, std::int32_t token,
                                                 uint4 values) const {
        auto* destination = data + static_cast<std::int64_t>(token) * rows + parent_row;
        store_vec(destination, values);
    }
};

}
