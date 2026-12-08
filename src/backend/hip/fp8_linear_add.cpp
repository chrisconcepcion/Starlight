#include "ops/linear/fp8/fp8_config.h"
#include "ops/linear_add/fp8/fp8_linear_add_plan.h"

#include <stdexcept>

namespace starlight::ops::detail {

std::size_t fp8_linear_add_workspace_capacity_bytes(std::int32_t output_rows,
                                                    std::int32_t input_rows, LinearPolicy policy,
                                                    std::int32_t min_tokens,
                                                    std::int32_t max_tokens) {
    const bool supported = (output_rows == Fp8Residual6144Geometry::kOutputRows &&
                            input_rows == Fp8Residual6144Geometry::kInputRows) ||
                           (output_rows == Fp8Residual17408Geometry::kOutputRows &&
                            input_rows == Fp8Residual17408Geometry::kInputRows);
    if (!supported || min_tokens <= 0 || max_tokens < min_tokens ||
        (policy != LinearPolicy::A16Only && policy != LinearPolicy::AllowA8)) {
        throw std::invalid_argument("HIP FP8 linear_add workspace: unsupported profile");
    }
    return 0;
}

void fp8_linear_add_dispatch(const Tensor&, const Weight&, Tensor&, LinearPolicy, WorkspaceArena&,
                             GpuStream) {
    throw std::runtime_error("HIP FP8 linear_add is unsupported for this build profile");
}

}
