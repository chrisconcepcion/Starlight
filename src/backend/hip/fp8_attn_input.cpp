#include "ops/attn_input_proj/fp8/fp8_attn_input_plan.h"

#include "ops/linear/fp8/fp8_config.h"

#include <stdexcept>

namespace starlight::ops::detail {

std::size_t fp8_attn_input_workspace_capacity_bytes(LinearPolicy policy, std::int32_t min_tokens,
                                                    std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("HIP FP8 attention input workspace: invalid token interval");
    }
    if (policy == LinearPolicy::A16Only) { return 0; }
    if (policy != LinearPolicy::AllowA8) {
        throw std::invalid_argument("HIP FP8 attention input workspace: unsupported policy");
    }
    return max_tokens >= 11
               ? fp8_a8_workspace_capacity_bytes(max_tokens, Fp8AttnInputGeometry::kInputRows)
               : 0;
}

void fp8_attn_input_decode_launch(const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&,
                                  Tensor&, GpuStream) {
    throw std::runtime_error("HIP FP8 attention input decode is not implemented");
}

void fp8_attn_input_small_t_launch(const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&,
                                   Tensor&, GpuStream) {
    throw std::runtime_error("HIP FP8 attention input small-T is not implemented");
}

void fp8_attn_input_a8_launch(const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&,
                              Fp8A8Workspace, GpuStream) {
    throw std::runtime_error("HIP FP8 attention input A8 is not implemented");
}

void fp8_attn_input_dispatch(const Tensor&, const Weight&, Tensor&, Tensor&, Tensor&, Tensor&,
                             LinearPolicy, WorkspaceArena*, GpuStream) {
    throw std::runtime_error("HIP FP8 attention input dispatch is not implemented");
}

}
