#pragma once

#include "core/gpu_runtime.h"

#include "core/arena.h"
#include "core/tensor.h"

namespace starlight::ops {

[[nodiscard]] std::size_t vision_attention_workspace_capacity_bytes(std::int32_t min_patches,
                                                                    std::int32_t max_patches,
                                                                    std::int32_t min_segments,
                                                                    std::int32_t max_segments);

void vision_attention(const Tensor& q, const Tensor& k, const Tensor& v, const Tensor& cu_seqlens,
                      WorkspaceArena& workspace, Tensor& out, GpuStream stream);

void vision_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                      std::int32_t segment_length, Tensor& out, GpuStream stream);

}
