#pragma once

#include "backend/hip/ops/q4_dot4_tags.h"

#include <cstdint>
#include <cstddef>
#include <hip/hip_runtime.h>

namespace starlight::hip_backend::ops {


void q4_dot4_gemv_batch_h(const std::uint8_t* qdata, const std::uint16_t* scales,
                          const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                          hipStream_t stream, int apply_h);

void q4_dot4_gemv_stream_h(const std::uint8_t* qdata, const std::uint16_t* scales,
                           const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                           hipStream_t stream, int apply_h);

void q4_dot4_gemv_nibble_h(const std::uint8_t* qdata, const std::uint16_t* scales,
                           const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                           hipStream_t stream, int apply_h, int nt = 0);

void q4_dot4_gemv_fdot2_h(const std::uint8_t* qdata, const std::uint16_t* scales,
                          const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                          hipStream_t stream, int apply_h = 1);

void q4_dot4_engine_route(const std::uint8_t* qdata, const std::uint16_t* scales,
                          const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                          hipStream_t stream,
                          void (*incumbent)(const std::uint8_t*, const std::uint16_t*,
                                            const void*, void*, int, int, int, hipStream_t));

int q4_dot4_mode();
std::uint16_t* q4_dot4_dense_scratch(std::int64_t elems, hipStream_t stream);
std::uint16_t* q4_dot4_last_scratch();
void q4_dot4_gemv_batch(const std::uint8_t* qdata, const std::uint16_t* scales,
                        const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                        hipStream_t stream);
void hadamard_rotate_bf16_engine(const void* x_bf16, void* y_bf16, int k, int tokens,
                                 hipStream_t stream);

void scatter_attn_launch(const std::uint16_t* dense, void* q, void* k, void* gate, void* v,
                         int tokens, int rows, hipStream_t stream);
void scatter_gdn_launch(const std::uint16_t* dense, void* qkv, void* z,
                        int tokens, int rows, hipStream_t stream);
void scatter_residual_launch(const std::uint16_t* dense, void* residual,
                             std::int64_t total, hipStream_t stream);

}
