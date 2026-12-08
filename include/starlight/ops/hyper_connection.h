#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::ops {

struct HyperConnectionWeights {
    Tensor norm;
    Weight input_mix_down;
    Weight input_mix_up;
};

[[nodiscard]] std::size_t hyper_connection_workspace_capacity_bytes(std::int32_t min_tokens,
                                                                    std::int32_t max_tokens);

void hyper_connection_prepare(const Tensor& hidden, const HyperConnectionWeights& weights,
                              const Weight& block_inject, Tensor& block_input, Tensor& injection,
                              WorkspaceArena& workspace, cudaStream_t stream);

void hyper_connection_mix(const Tensor& hidden, const HyperConnectionWeights& weights,
                          Tensor& block_input, WorkspaceArena& workspace, cudaStream_t stream);

void hyper_connection_inject(const Tensor& block_output, const Tensor& injection, Tensor& hidden,
                             cudaStream_t stream);

void hyper_connection_expand(const Tensor& x, Tensor& hidden, cudaStream_t stream);

}
