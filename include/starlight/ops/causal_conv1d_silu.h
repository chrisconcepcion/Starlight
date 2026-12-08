#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


namespace starlight::ops {

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, Tensor& conv_state, Tensor& out,
                        GpuStream stream);

void causal_conv1d_silu_split3(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                               Tensor& conv_state_out, Tensor& out_q, Tensor& out_k, Tensor& out_v,
                               GpuStream stream);
void causal_conv1d_silu_snapshot_split3(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                        const Tensor& valid_columns,
                                        const Tensor& initial_state_slots,
                                        const Tensor& snapshot_base_slots, Tensor& out_q,
                                        Tensor& out_k, Tensor& out_v, GpuStream stream);

void causal_conv1d_silu(const Tensor& x, const Tensor& weight, const Tensor& conv_state_in,
                        Tensor& conv_state_out, Tensor& out, GpuStream stream);

void causal_conv1d_silu_snapshot(const Tensor& x, const Tensor& weight, Tensor& conv_states,
                                 const Tensor& valid_columns, const Tensor& initial_state_slots,
                                 const Tensor& snapshot_base_slots, Tensor& out,
                                 GpuStream stream);

}
