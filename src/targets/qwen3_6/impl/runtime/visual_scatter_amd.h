#pragma once

#include "core/arena.h"
#include "core/gpu_runtime.h"
#include "core/tensor.h"
#include <starlight/targets/qwen3_6/mtp_alignment.h>


#include <cstdint>
#include <span>

namespace starlight::targets::qwen3_6::detail {

void scatter_shifted_visual_embeddings(Tensor& input_embeddings, const Tensor& visual_embeddings,
                                       const qwen3_6::MtpVisualOverlap& overlap,
                                       Tensor& destination_indices, GpuStream stream);

}
