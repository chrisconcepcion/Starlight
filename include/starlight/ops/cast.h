#pragma once

#include "core/gpu_runtime.h"

#include "core/tensor.h"

namespace starlight::ops {

void cast_fp32_to_bf16(const Tensor& source, Tensor& destination, GpuStream stream);

}
