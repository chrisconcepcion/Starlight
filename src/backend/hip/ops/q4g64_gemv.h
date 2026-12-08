#pragma once

#include "core/tensor.h"

#include <hip/hip_runtime.h>

namespace starlight::hip_backend::ops {

void q4g64_gemv(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* out_bf16,
    int n,
    int k,
    hipStream_t stream);

 void q4g64_gemv_batch(
     const std::uint8_t* qdata,
     const std::uint16_t* scales,
     const void* x_bf16,
     void* out_bf16,
     int n,
     int k,
     int t,
     hipStream_t stream);

int q4g64_gemv_batch_max_tokens(
    const std::uint8_t* qdata,
    const void* x_bf16,
    int n,
    int k);

bool q4_drafter_v1_scope_active();
struct Q4DrafterV1Scope {
    Q4DrafterV1Scope();
    ~Q4DrafterV1Scope();
};

bool wmma_split_eligible(const std::uint8_t* qdata, const void* x, int n, int k);

void q4g64_gemv_batch_attn_split(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* q_bf16,
    void* k_bf16,
    void* gate_bf16,
    void* v_bf16,
    int k,
    int t,
    hipStream_t stream);

void q4g64_gemv_batch_gdn_split(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* qkv_bf16,
    void* z_bf16,
    int k,
    int t,
    hipStream_t stream);

void q4g64_gemv_batch_residual_add(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* residual_out_bf16,
    int n,
    int k,
    int t,
    hipStream_t stream);

}
