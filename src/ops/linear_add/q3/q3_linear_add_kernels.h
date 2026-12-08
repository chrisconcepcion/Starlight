#pragma once

#include "core/tensor.h"
#include "starlight/ops/linear.h"

#include <cuda_runtime.h>

namespace starlight::ops::detail {

void q3_linear_add_gemv_residual_launch(const Tensor& x, const Weight& w, Tensor& residual_out,
                                        cudaStream_t stream);

void q3_linear_add_gemm_simt_residual_launch(const Tensor& x, const Weight& w,
                                             Tensor& residual_out, cudaStream_t stream);

void q3_dispatch(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
                cudaStream_t stream);

}
