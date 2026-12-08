#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace starlight::ops::detail {

enum class Q3TmaArm {
    Builder,
    Pexp,
    Pexp2,
    Ctag,
    Sfb,
};

void launch_q3_w4a4_tma_swiglu(Q3TmaArm arm, const std::uint8_t* activation_codes,
                               const std::uint8_t* activation_scales,
                               const std::uint8_t* weight_codes, const std::uint8_t* weight_scales,
                               const std::uint8_t* weight_scales4, __nv_bfloat16* output,
                               std::int32_t tokens, std::int32_t rows_local, std::int32_t i_local,
                               cudaStream_t stream);

void launch_q3_w4a4_tma_swiglu_fast(const std::uint8_t* activation_codes,
                                    const std::uint8_t* activation_scales,
                                    const std::uint8_t* weight_codes, const std::uint8_t* weight_scales,
                                    __nv_bfloat16* output, std::int32_t tokens, std::int32_t rows_local,
                                    std::int32_t i_local, cudaStream_t stream);

}
