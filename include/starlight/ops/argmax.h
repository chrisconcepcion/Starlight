#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"

#include <cstdint>


namespace starlight::ops {

void argmax(const Tensor& logits, Tensor& out, std::int32_t valid_rows, GpuStream stream);

}
