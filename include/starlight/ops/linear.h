#pragma once

#include "core/arena.h"
#include "core/gpu_runtime.h"
#include "core/tensor.h"


#include <cstddef>
#include <cstdint>

namespace starlight::ops {

enum class LinearPolicy : std::uint8_t {
    A16Only,
    AllowA8,
    AllowA4,
};

[[nodiscard]] std::size_t linear_workspace_capacity_bytes(QType qtype, std::int32_t output_rows,
                                                          std::int32_t input_rows,
                                                          LinearPolicy policy,
                                                          std::int32_t min_tokens,
                                                          std::int32_t max_tokens);

void linear(const Tensor& x, const Weight& w, Tensor& out, LinearPolicy policy,
            WorkspaceArena& workspace, GpuStream stream);

void linear(const Tensor& x, const Weight& w, Tensor& out, GpuStream stream);

#if defined(STARLIGHT_WITH_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
void linear_prefill_a8(const Tensor& x, const Weight& w, Tensor& out, GpuStream stream);
#else
inline void linear_prefill_a8(const Tensor& x, const Weight& w, Tensor& out, GpuStream stream) {
    linear(x, w, out, stream);
}
#endif

namespace detail {
#if defined(STARLIGHT_WITH_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
void mxfp4_act_quant_reset();
#else
inline void mxfp4_act_quant_reset() {}
#endif
}

}
