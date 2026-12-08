#pragma once

#include "core/tensor.h"

#include <hip/hip_runtime.h>

namespace starlight::ops {

void linear(
    const Tensor& x,
    const Weight& w,
    Tensor& out,
    hipStream_t stream);

namespace detail {
void mxfp4_act_quant_reset();
}

}
