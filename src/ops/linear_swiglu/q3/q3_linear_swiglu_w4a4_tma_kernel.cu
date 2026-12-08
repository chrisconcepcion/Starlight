#include "ops/linear_swiglu/q3/q3_linear_swiglu_w4a4_tma_launch.h"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_w4a4_tma_launch_impl.cuh"

namespace starlight::ops::detail {

using q3tma_launch::launch_impl;

void launch_q3_w4a4_tma_swiglu(Q3TmaArm arm, const std::uint8_t* activation_codes,
                               const std::uint8_t* activation_scales,
                               const std::uint8_t* weight_codes, const std::uint8_t* weight_scales,
                               const std::uint8_t* weight_scales4, __nv_bfloat16* output,
                               std::int32_t tokens, std::int32_t rows_local, std::int32_t i_local,
                               cudaStream_t stream) {
    switch (arm) {
    case Q3TmaArm::Builder:
        launch_impl<Q3W4a4TmaSchedule<256, 3, 1>>(activation_codes, activation_scales, weight_codes,
                                                   weight_scales, nullptr, output, tokens,
                                                   rows_local, i_local, stream);
        return;
    case Q3TmaArm::Pexp:
        launch_impl<Q3W4a4TmaSchedule<256, 3, 1, true>>(activation_codes, activation_scales,
                                                         weight_codes, weight_scales, nullptr,
                                                         output, tokens, rows_local, i_local, stream);
        return;
    case Q3TmaArm::Pexp2:
        launch_q3_w4a4_tma_swiglu_fast(activation_codes, activation_scales, weight_codes, weight_scales,
                                       output, tokens, rows_local, i_local, stream);
        return;
    case Q3TmaArm::Ctag:
        launch_impl<Q3W4a4TmaSchedule<256, 3, 1, true, 3>>(activation_codes, activation_scales,
                                                            weight_codes, weight_scales, nullptr,
                                                            output, tokens, rows_local, i_local,
                                                            stream);
        return;
    case Q3TmaArm::Sfb:
        launch_impl<Q3W4a4TmaSchedule<256, 3, 1, true, 1, true>>(
            activation_codes, activation_scales, weight_codes, weight_scales, weight_scales4, output,
            tokens, rows_local, i_local, stream);
        return;
    }
    throw std::logic_error("q3 linear_swiglu w4a4 TMA: unknown arm");
}

}
