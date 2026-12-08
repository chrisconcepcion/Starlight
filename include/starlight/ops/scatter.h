#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


namespace starlight::ops {

void scatter(const Tensor& src, const Tensor& indices, Tensor& dst, GpuStream stream);

void scatter_bf16_batch(const Tensor& source, const Tensor& lanes, const Tensor& valid_columns,
                        Tensor& destination, GpuStream stream);

void extract_bf16_columns(const Tensor& source, std::int32_t source_column, Tensor& destination,
                          GpuStream stream);

}
