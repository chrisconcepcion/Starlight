#pragma once

#include "core/gpu_runtime.h"

#include "core/tensor.h"

namespace starlight::ops {

enum class GeluMode {
    Exact,
    Tanh,
};

void gelu(Tensor& x, GeluMode mode, GpuStream stream);

}
