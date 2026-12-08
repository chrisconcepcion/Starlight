#pragma once

#include "core/tensor.h"
#include "core/arena.h"

#include <cuda_runtime.h>

namespace starlight::ops::detail {

void q3_gdn_input_independent_launch(const Tensor& x, const Weight& qk_weight,
                                     const Weight& value_z_weight, Tensor& qk, Tensor& value,
                                     Tensor& z, cudaStream_t stream,
                                     WorkspaceArena* workspace = nullptr);

void q3_gdn_input_simt_launch(const Tensor& x, const Weight& qk_weight,
                              const Weight& value_z_weight, Tensor& qkv, Tensor& z,
                              cudaStream_t stream, WorkspaceArena* workspace = nullptr);

constexpr bool q3_gdn_pair_family_nk(std::int32_t n, std::int32_t k) noexcept {
    return k == 5120 && (n == 4096 || n == 2048 || n == 12288 || n == 6144 || n == 3072);
}

}
