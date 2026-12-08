#pragma once

#include "core/gpu_runtime.h"

#include "core/tensor.h"

namespace starlight::ops {

void l2norm(const Tensor& x, float eps, Tensor& out, GpuStream stream);

}
