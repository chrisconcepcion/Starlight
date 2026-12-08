#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
#include "starlight/ops/sampling.h"

#include <cstdint>
namespace starlight::ops::detail {

void sample_batch_launch(const Tensor& logits, Tensor& out, std::int32_t token_domain,
                         const SamplingConfig* configs, const Tensor& logical_positions,
                         std::int32_t purpose, DeviceSpan workspace, GpuStream stream);

[[nodiscard]] std::size_t sampling_workspace_exact_bytes(std::int32_t token_domain,
                                                         std::int32_t columns);

}
