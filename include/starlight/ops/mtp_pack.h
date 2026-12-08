#pragma once

#include "core/tensor.h"
#include "core/gpu_runtime.h"


namespace starlight::ops {

void mtp_pack_fc_input(const Tensor& embedding_norm, const Tensor& hidden_norm, Tensor& out,
                       GpuStream stream);

void mtp_split_attn_in(const Tensor& attn_in, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                       GpuStream stream);

}
