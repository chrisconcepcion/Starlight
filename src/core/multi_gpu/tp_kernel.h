#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "ops/linear/q4/q4_xf8s_planes.h"

#include <cuda_runtime.h>

namespace starlight::multi_gpu {

void tp_gemv(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream,
             WorkspaceArena* workspace = nullptr,
             ops::detail::Xf8sPlanes* round_planes = nullptr);

void tp_axpy_bf16(Tensor& dst, const Tensor& src, cudaStream_t stream);

void tp_local_argmax(const Tensor& logits, int rank_offset, Tensor& out_vals, Tensor& out_tokens,
                     cudaStream_t stream);

void tp_unpack_qkv_strided(const Tensor& qkv, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                           int q_loc, int kv_loc, int T, cudaStream_t stream);

void tp_pack_split_2(const Tensor& a, const Tensor& b, Tensor& dst, int A, int B, int T,
                     cudaStream_t stream);

void tp_unpack_split_2(const Tensor& src, Tensor& a, Tensor& b, int A, int B, int T,
                       cudaStream_t stream);

void tp_unpack_gdn_qkvz(const Tensor& qkv, Tensor& qkv_conv, Tensor& z, int qkv_rows, int z_rows,
                        int T, cudaStream_t stream);

void tp_unpack_gbeta_strided(const Tensor& g_full, const Tensor& beta_full, Tensor& g_dst,
                             Tensor& beta_dst, int g_offset, int v_loc, int H_full, int T,
                             cudaStream_t stream);

}
