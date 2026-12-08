#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace starlight::ops::detail {

bool mtp_input_affine_armed();

const Tensor& mtp_input_affine_apply(const Tensor& hidden, Tensor& scratch,
                                     cudaStream_t stream);

}
