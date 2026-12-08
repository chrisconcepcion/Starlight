#pragma once

#include "starlight/ops/kvarn_workspace.h"

namespace starlight::ops {

void kvarn_scatter_tile_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                               KvarnLayerWorkspace& workspace, int t0, int count,
                               cudaStream_t stream);

void kvarn_store_scales_launch(Tensor scales, const float* src_device, int layer, int head,
                               int page, cudaStream_t stream);

void kvarn_load_scales_launch(Tensor scales, float* dst_device, int layer, int head, int page,
                              cudaStream_t stream);

void kvarn_quantize_head_k(const void* k_tile_head, std::uint8_t* q, float* s_col, float* zp,
                           float* s_row, cudaStream_t stream, int bits = 4);

void kvarn_dequant_head_k(const std::uint8_t* q, const float* s_col, const float* zp,
                          const float* s_row, void* k_tile_head, cudaStream_t stream, int bits = 4);

void kvarn_quantize_head_v(const void* v_tile_head, std::uint8_t* q, float* s_row, float* zp,
                           float* s_col, cudaStream_t stream, int bits = 2);
void kvarn_quantize_heads_launch(const void* k_tile, std::uint8_t* k_dst, float* scales,
                                 int heads, int kb_bytes, int bits, cudaStream_t stream,
                                 bool is_mtp = false);
void kvarn_quantize_vheads_launch(const void* v_tile, std::uint8_t* v_dst, float* scales,
                                  int heads, int vb_bytes, int bits, cudaStream_t stream,
                                  bool is_mtp = false);

void kvarn_dequant_head_v(const std::uint8_t* q, const float* s_row, const float* zp,
                          const float* s_col, void* v_tile_head, cudaStream_t stream, int bits = 2);

void kvarn_stage_tile_to_page_launch(const KvarnLayerWorkspace& workspace, KvarnStagedLayer& staged,
                                     int logical_page, int token_count, cudaStream_t stream);

}
