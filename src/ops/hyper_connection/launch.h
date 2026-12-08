#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

inline constexpr std::int32_t kHyperDecodeTokens = 48;

struct HyperScratch {
    void* normalized = nullptr;
    void* low_rank   = nullptr;
};

void hyper_mix_launch(const void* hidden, const void* norm, const void* down, const void* up,
                      const void* inject, void* block_input, float* injection,
                      const HyperScratch& scratch, std::int32_t tokens, cudaStream_t stream);

void hyper_inject_launch(const void* block_output, const float* injection, void* hidden,
                         std::int32_t tokens, cudaStream_t stream);

void hyper_expand_launch(const void* x, void* hidden, std::int32_t tokens, cudaStream_t stream);

}
