#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

namespace starlight::hip_backend::ops {

void q4g64_dequant_fp32(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    float* output,
    int n,
    int k,
    hipStream_t stream);

}
