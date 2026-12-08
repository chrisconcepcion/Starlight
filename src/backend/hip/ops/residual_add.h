#pragma once

#include "core/tensor.h"

#include <hip/hip_runtime.h>

namespace starlight::ops {

void residual_add(
    const Tensor& y,
    Tensor& x,
    hipStream_t stream);

}
