#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#define STARLIGHT_DFLASH2_TOPK_CALLER_WORKSPACE 1

namespace starlight::ops::dflash2 {

inline constexpr int kTopK = 16;

void launch_top_candidates(const __nv_bfloat16* logits, std::int32_t* cand_ids,
                           __nv_bfloat16* unary, int V, int C, cudaStream_t stream,
                           void* workspace = nullptr, std::size_t workspace_bytes = 0);

[[nodiscard]] std::size_t top_candidates_workspace_capacity_bytes(int V, int C);

[[nodiscard]] const char* top_candidates_route(const void* logits, int V);

}
