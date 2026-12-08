#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void scatter_launch(const Tensor& src, const Tensor& indices, Tensor& dst, GpuStream stream);
void scatter_bf16_batch_launch(const Tensor& source, const Tensor& lanes,
                               const Tensor& valid_columns, Tensor& destination,
                               GpuStream stream);
}
