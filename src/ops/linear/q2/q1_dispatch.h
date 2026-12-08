#pragma once
#include "starlight/ops/linear.h"

#include <cuda_runtime.h>

namespace starlight::ops::detail {
void q1_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                 cudaStream_t stream);
}
