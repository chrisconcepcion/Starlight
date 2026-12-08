#include "ops/attn_input_proj/bf16/bf16_attn_input_plan.h"

#include <stdexcept>

namespace starlight::ops::detail {

void bf16_attn_input_dispatch(const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&,
                              GpuStream) {
    throw std::runtime_error(
        "HIP BF16 fused attention input is unsupported for this build profile");
}

}
