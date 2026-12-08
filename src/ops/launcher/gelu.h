#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
#include "starlight/ops/gelu.h"
namespace starlight::ops::detail {

void gelu_launch(Tensor& x, GeluMode mode, GpuStream stream);

}
