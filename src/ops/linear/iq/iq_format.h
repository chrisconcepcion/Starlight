#pragma once

#include "core/gpu_runtime.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

[[nodiscard]] constexpr bool is_iq_qtype(QType qtype) noexcept {
    return qtype == QType::IQ4_XS || qtype == QType::IQ3_S || qtype == QType::IQ3_XXS;
}

void validate_iq_weight(const Weight& weight, const char* operation);

[[nodiscard]] std::uint32_t iq_block_bytes(QType qtype);

void iq_prewarm();

void iq_set_gemm_min_tokens(int tokens);
void iq_set_gemm_tile_tokens(int tokens);
void iq_set_wide_slabs(int slabs);

void iq_set_fp8_prefill(int mode, int min_tokens);

void iq_linear_dispatch(const Tensor& x, const Weight& w, Tensor& out, GpuStream stream);

void iq_linear_add_dispatch(const Tensor& x, const Weight& w, Tensor& residual, GpuStream stream);

void iq_attn_input_dispatch(const Tensor& x, const Weight& w, Tensor& q, Tensor& gate, Tensor& k,
                            Tensor& v, GpuStream stream);

void iq_gdn_input_dispatch(const Tensor& x, const Weight& w, Tensor& qkv, Tensor& z,
                           GpuStream stream);

void iq_linear_swiglu_dispatch(const Tensor& x, const Weight& w, Tensor& out, GpuStream stream);

}
