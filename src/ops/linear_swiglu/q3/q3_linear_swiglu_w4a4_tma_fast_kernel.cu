#include "ops/linear_swiglu/q3/q3_linear_swiglu_w4a4_tma_launch.h"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_w4a4_tma_launch_impl.cuh"

namespace starlight::ops::detail {

void launch_q3_w4a4_tma_swiglu_fast(const std::uint8_t* activation_codes,
                                    const std::uint8_t* activation_scales,
                                    const std::uint8_t* weight_codes, const std::uint8_t* weight_scales,
                                    __nv_bfloat16* output, std::int32_t tokens, std::int32_t rows_local,
                                    std::int32_t i_local, cudaStream_t stream) {
    q3tma_launch::launch_impl<Q3W4a4TmaSchedule<256, 3, 1, true, 1, false, true, 2>>(
        activation_codes, activation_scales, weight_codes, weight_scales, nullptr, output, tokens, rows_local,
        i_local, stream);
}

}
