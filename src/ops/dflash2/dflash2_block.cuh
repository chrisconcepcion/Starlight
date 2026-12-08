#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace starlight::ops::dflash2 {

inline constexpr int kConvSides = 2;

void launch_conv(const __nv_bfloat16* x, const __nv_bfloat16* base,
                 const __nv_bfloat16* proj_out, __nv_bfloat16* out,
                 int C, int T, int n_groups, int kernel,
                 int group_size, int side, int block_size, cudaStream_t stream,
                 const __nv_bfloat16* residual = nullptr);

void launch_edge_scores(const __nv_bfloat16* next_rows, const __nv_bfloat16* prev_rows,
                        const __nv_bfloat16* gate, const __nv_bfloat16* unary,
                        __nv_bfloat16* scores,
                        int top_k, int n_pred, int R, cudaStream_t stream);

[[nodiscard]] const char* edge_scores_route(const void* next_rows, const void* prev_rows, const void* gate,
                                            int top_k, int n_pred, int R);

void launch_repeat_single_pred(__nv_bfloat16* scores, size_t scores_capacity,
                               int top_k, cudaStream_t stream);


void launch_block_input_assemble(const __nv_bfloat16* anchor_emb, const __nv_bfloat16* mask_emb,
                                 __nv_bfloat16* out, int C,
                                 int lanes, int block_size, cudaStream_t stream);


void launch_block_kv_append(const __nv_bfloat16* k_src, const __nv_bfloat16* v_src,
                            __nv_bfloat16* pool_k, __nv_bfloat16* pool_v,
                            const std::int32_t* positions, const std::int32_t* counts, int T,
                            int lanes, cudaStream_t stream);

}
