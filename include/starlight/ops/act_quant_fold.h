#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


namespace starlight::ops {

void rmsnorm_fp8_fold(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                      Tensor& out, GpuStream stream);

}
