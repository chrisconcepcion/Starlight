#pragma once

#include "core/tensor.h"
#include "core/arena.h"
#include "ops/linear/q4/q4_xf8s_planes.h"

#include <cuda_runtime.h>

namespace starlight::ops::detail {

using Q5Launch = void (*)(const Tensor&, const Weight&, Tensor&, cudaStream_t);

void launch_q5_gemv_r16_s2_x(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q5_simt_r8_c4(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q5_simt_r8_c5(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q5_simt_r8_c8(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

void launch_q5_verify_f8mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                            WorkspaceArena* workspace, Xf8sPlanes* round_planes = nullptr);
void launch_q5_simt_split2_exact(const Tensor& x, const Weight& w, Tensor& out,
                                 cudaStream_t stream);
void launch_q5_simt_split4_exact(const Tensor& x, const Weight& w, Tensor& out,
                                 cudaStream_t stream);
void launch_q5_mma_r64_c64(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q5_mma_r64_c128(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

bool q5_decode_mma_switch_on() noexcept;
void launch_q5_small_t_serve(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);
void launch_q5_small_t_variant(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                               int rows_per_cta, int stages);
struct Q5SmallTVariant {
    int rows;
    int stages;
};
Q5SmallTVariant q5_small_t_serve_variant(int n) noexcept;

}
