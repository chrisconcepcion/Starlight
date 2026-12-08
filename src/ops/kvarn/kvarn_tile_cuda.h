#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>

namespace starlight::ops::kvarn {

inline constexpr int kKvarnTileD = 256;
inline constexpr int kKvarnTileG = 64;

void quantize_k_tile_gpu(const void* in_k_bf16, std::uint8_t* q_packed, float* s_col,
                         float* zp, float* s_row, cudaStream_t stream, int bits = 4);
void quantize_k_tile_gpu_batch(const void* in_k_bf16, std::uint8_t* q_packed, float* s_col,
                               float* zp, float* s_row, int ntiles, cudaStream_t stream,
                               int bits = 4);
void dequantize_k_tile_gpu(const std::uint8_t* q_packed, const float* s_col, const float* zp,
                           const float* s_row, void* out_k_bf16, cudaStream_t stream,
                           int bits = 4);

struct KvarnQuantTile {
    const void* in;
    std::uint8_t* q;
    float* s_col;
    float* zp;
    float* s_row;
};
void quantize_k_tiles_gpu(const KvarnQuantTile* tiles, int count, cudaStream_t stream,
                          int bits = 4);
void quantize_v_tiles_gpu(const KvarnQuantTile* tiles, int count, cudaStream_t stream,
                          int bits = 2);

void quantize_v_tile_gpu(const void* in_v_bf16, std::uint8_t* q_packed, float* s_row,
                         float* zp, float* s_col, cudaStream_t stream, int bits = 2);
void quantize_v_tile_gpu_batch(const void* in_v_bf16, std::uint8_t* q_packed, float* s_row,
                               float* zp, float* s_col, int ntiles, cudaStream_t stream,
                               int bits = 2);
void dequantize_v_tile_gpu(const std::uint8_t* q_packed, const float* s_row, const float* zp,
                           const float* s_col, void* out_v_bf16, cudaStream_t stream,
                           int bits = 2);

}
