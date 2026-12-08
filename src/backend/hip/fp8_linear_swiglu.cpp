#include "ops/linear_swiglu/fp8/fp8_linear_swiglu_plan.h"

#include <stdexcept>

namespace starlight::ops::detail {

std::size_t fp8_linear_swiglu_workspace_capacity_bytes(LinearPolicy, std::int32_t,
                                                       std::int32_t) {
    return 0;
}

void fp8_linear_swiglu_decode_launch(const Tensor&, const Weight&, Tensor&, GpuStream) {
    throw std::runtime_error("HIP FP8 LinearSwiGLU decode is not implemented");
}

void fp8_linear_swiglu_small_t_launch(const Tensor&, const Weight&, Tensor&, GpuStream) {
    throw std::runtime_error("HIP FP8 LinearSwiGLU small-T is not implemented");
}

void fp8_linear_swiglu_a8_launch(const Tensor&, const Weight&, Tensor&, WorkspaceArena&,
                                 GpuStream) {
    throw std::runtime_error("HIP FP8 LinearSwiGLU A8 is not implemented");
}

void fp8_linear_swiglu_dispatch(const Tensor&, const Weight&, Tensor&, LinearPolicy,
                                WorkspaceArena&, GpuStream) {
    throw std::runtime_error("HIP FP8 LinearSwiGLU dispatch is not implemented");
}

}
