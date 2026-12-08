#pragma once

#include "core/tensor.h"

#include <hip/hip_runtime.h>

namespace starlight::ops {

void rope(
    const Tensor& positions,
    int rotary_dim,
    float theta,
    Tensor& q,
    Tensor& k,
    hipStream_t stream);

void rope(
    const Tensor& positions,
    int rotary_dim,
    float theta,
    Tensor& x,
    hipStream_t stream);

}
