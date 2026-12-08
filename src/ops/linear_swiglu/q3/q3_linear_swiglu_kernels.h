#pragma once

#include "core/arena.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

#include "core/arena.h"

namespace starlight::ops::detail {

void q3_linear_swiglu_gemv_pair_launch(const Tensor& x, const Weight& w, Tensor& out,
                                       cudaStream_t stream);

void q3_linear_swiglu_small_t_launch(const Tensor& x, const Weight& w, Tensor& out,
                                     cudaStream_t stream);
void q3_linear_swiglu_small_t_legacy_launch(const Tensor& x, const Weight& w, Tensor& out,
                                            cudaStream_t stream);

struct Q3SwiGluMmaVariant {
    int rows;
    int stages;
};
bool q3_swiglu_small_t_mma_switch_on() noexcept;
Q3SwiGluMmaVariant q3_swiglu_small_t_mma_serve_variant(int intermediate, int t) noexcept;
bool try_q3_swiglu_small_t_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q3_swiglu_small_t_mma_variant(const Tensor& x, const Weight& w, Tensor& out,
                                          cudaStream_t stream, int rows_per_cta, int stages);

bool q3_small_t_atom_magic_switch_on() noexcept;

void q3_linear_swiglu_f8mma_launch(const Tensor& x, const Weight& w, Tensor& out,
                                   WorkspaceArena& ws, cudaStream_t stream);

void q3_linear_swiglu_w4a4_tma_launch(const Tensor& x, const Weight& w, Tensor& out,
                                      WorkspaceArena& ws, cudaStream_t stream);

void q3_linear_swiglu_w4a4_tma_pexp_launch(const Tensor& x, const Weight& w, Tensor& out,
                                           WorkspaceArena& ws, cudaStream_t stream);

void q3_linear_swiglu_w4a4_tma_pexp2_launch(const Tensor& x, const Weight& w, Tensor& out,
                                            WorkspaceArena& ws, cudaStream_t stream);

void q3_linear_swiglu_w4a4_tma_ctag_launch(const Tensor& x, const Weight& w, Tensor& out,
                                           WorkspaceArena& ws, cudaStream_t stream);

void q3_linear_swiglu_w4a4_tma_sfb_launch(const Tensor& x, const Weight& w, Tensor& out,
                                          WorkspaceArena& ws, cudaStream_t stream);

void q3_linear_swiglu_mma_split_half_pair_r32_c128_launch(const Tensor& x, const Weight& w,
                                                          Tensor& out, cudaStream_t stream);

}
