#pragma once

#include "core/tensor.h"
#include "ops/linear/q3/q3_mma_catalog.h"

#include <cuda_runtime.h>

#include <cstdint>

namespace starlight::ops::detail {

const char* q3_mma_prefill_schedule_name() noexcept;

void launch_q3_mma_prefill_r64c16(const Tensor& x, const Weight& w, Tensor& out,
                                  cudaStream_t stream);

bool q3_mma_c128_verify_switch_on() noexcept;
void launch_q3_mma_prefill_c128verify(const Tensor& x, const Weight& w, Tensor& out,
                                      cudaStream_t stream);

bool q3_prefill_wave_switch_on() noexcept;
bool q3_prefill_wave_arm_active(const Weight& w) noexcept;

bool q3_mma_c16pair_switch_on() noexcept;
void launch_q3_mma_pair_c16(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

bool q3_mma_prefill_wide_switch_on() noexcept;
void launch_q3_mma_prefill_wide(const Tensor& x, const Weight& w, Tensor& out,
                                cudaStream_t stream);

void launch_q3_mma_pair_c16_addresidual(const Tensor& x, const Weight& w, Tensor& residual_out,
                                        cudaStream_t stream);

bool q3_mma_pair_narrow_switch_on() noexcept;
void launch_q3_mma_pair_narrow(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

bool q3_mma_pair_ksplit_switch_on() noexcept;
void launch_q3_mma_pair_ksplit(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream);

bool q3_wide_ksplit_switch_on() noexcept;

int q3_pair_cross_split_factor(const Weight& w, std::int32_t tokens) noexcept;

bool q3_wide_ksc8_switch_on() noexcept;

bool q3_wide_tma_switch_on() noexcept;

int q3_wide_ksplit_factor(const Weight& w) noexcept;

bool q3_wide_ksplit_route_active(const Weight& w, std::int32_t tokens) noexcept;

bool q3_mma_cg_stage_switch_on() noexcept;

bool q3_mma_prmt_stage_switch_on() noexcept;

}
