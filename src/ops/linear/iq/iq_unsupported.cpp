#include "ops/linear/iq/iq_format.h"

#include <stdexcept>
#include <string>

namespace starlight::ops::detail {
namespace {

[[noreturn]] void refuse(const char* what) {
    throw std::runtime_error(std::string("IQ4_XS / IQ3_S / IQ3_XXS weights are not supported on this backend (") + what +
                             "): use the HIP (RX 9070 XT) build, or an artifact without ggml-block weights");
}

}

void iq_prewarm() { refuse("bind"); }

void iq_set_gemm_min_tokens(int) {}
void iq_set_gemm_tile_tokens(int) {}
void iq_set_fp8_prefill(int, int) {}

void iq_linear_dispatch(const Tensor&, const Weight&, Tensor&, GpuStream) { refuse("linear"); }

void iq_linear_add_dispatch(const Tensor&, const Weight&, Tensor&, GpuStream) { refuse("linear_add"); }

void iq_attn_input_dispatch(const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&, GpuStream) {
    refuse("attn_input");
}

void iq_gdn_input_dispatch(const Tensor&, const Weight&, Tensor&, Tensor&, GpuStream) { refuse("gdn_input"); }

void iq_linear_swiglu_dispatch(const Tensor&, const Weight&, Tensor&, GpuStream) { refuse("linear_swiglu"); }

}
