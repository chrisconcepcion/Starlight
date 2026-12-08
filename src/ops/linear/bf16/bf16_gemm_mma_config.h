#pragma once

#include "ops/linear/bf16/bf16_gemm_mma.cuh"

namespace starlight::ops::detail {

template <class Geometry>
using Bf16MmaProductionSchedule =
    Bf16MmaSchedule<64, 128, 64, 32, 32, 2, 2, Cache::cg, Cache::cg,
                    Bf16MmaFragmentPipeline::PingPong, Bf16MmaRaster::TokenFast>;

}
