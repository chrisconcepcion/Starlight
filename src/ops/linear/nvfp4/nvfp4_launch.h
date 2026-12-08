#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
namespace starlight::ops::detail {

void launch_nvfp4_decode(const Tensor& x, const Weight& weight, Tensor& out, GpuStream stream);
void launch_nvfp4_small_t(const Tensor& x, const Weight& weight, Tensor& out, GpuStream stream);

void launch_nvfp4_decode_split(const Tensor& x, const Weight& weight, Tensor& out_hi,
                               Tensor& out_lo, cudaStream_t stream);
void launch_nvfp4_small_t_split(const Tensor& x, const Weight& weight, Tensor& out_hi,
                                Tensor& out_lo, cudaStream_t stream);

bool nvfp4_small_t_mma_switch_on() noexcept;
struct Nvfp4SmallTMmaVariant {
    int rows;
    int stages;
};
Nvfp4SmallTMmaVariant nvfp4_small_t_mma_serve_variant(int n, int t) noexcept;
bool nvfp4_small_t_mma_would_admit(const Tensor& x, const Weight& weight, const Tensor& out) noexcept;
bool try_nvfp4_small_t_mma(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream);
bool try_nvfp4_small_t_mma_split(const Tensor& x, const Weight& weight, Tensor& out_hi,
                                 Tensor& out_lo, cudaStream_t stream);
void launch_nvfp4_small_t_mma_variant(const Tensor& x, const Weight& weight, Tensor& out,
                                      cudaStream_t stream, int rows_per_cta, int stages);
void launch_nvfp4_small_t_mma_split_variant(const Tensor& x, const Weight& weight, Tensor& out_hi,
                                            Tensor& out_lo, cudaStream_t stream, int rows_per_cta,
                                            int stages);

}
