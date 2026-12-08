#pragma once

#include "core/tensor.h"

#include <cuda_runtime.h>

namespace starlight::ops::detail {

struct Q3LinearSmallTVariant {
    int rows;
    int stages;
};

struct Q3LinearSmallTAdmission {
    bool ok;
    const char* why;
    bool sliced = false;
};

constexpr int kQ3LinearSmallTSlicedMaxT = 4096;
constexpr long long kQ3LinearSmallTSlicedMaxWeightElems = 4096LL * 5120;

bool q3_linear_small_t_mma_switch_on() noexcept;

bool q3_linear_small_t_over_prefill_switch_on() noexcept;

Q3LinearSmallTAdmission q3_linear_small_t_mma_admits(const Tensor& x, const Weight& w, const Tensor& out) noexcept;

Q3LinearSmallTVariant q3_linear_small_t_mma_serve_variant(int n, int k, int t) noexcept;

void launch_q3_linear_small_t_mma_variant(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                                          int rows_per_cta, int stages);

void launch_q3_linear_small_t_mma_sliced(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                                         int rows_per_cta, int stages);

bool try_q3_linear_small_t_mma(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream,
                               bool allow_sliced = true);

}
