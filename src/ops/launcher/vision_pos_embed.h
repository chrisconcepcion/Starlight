#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void vision_pos_embed_add_launch(const Tensor& table, const Tensor& indices, const Tensor& weights,
                                 Tensor& x, GpuStream stream);

}
