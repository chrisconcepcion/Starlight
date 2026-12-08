#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


namespace starlight::ops {

void embedding(const Tensor& ids, const Weight& table, Tensor& out, GpuStream stream);

}
