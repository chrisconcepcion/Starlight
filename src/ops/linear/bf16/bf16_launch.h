#pragma once
#include "core/gpu_runtime.h"

#include "core/tensor.h"
#include <cstdint>

namespace starlight::ops::detail {

inline constexpr std::int32_t kBf16SmallTMinTokens         = 2;
inline constexpr std::int32_t kBf16SmallTMaxTokens         = 32;
inline constexpr std::int32_t kBf16LinearSmallTDispatchEnd = 27;

using Bf16Launch = void (*)(const Tensor&, const Weight&, Tensor&, GpuStream);

void launch_bf16_decode(const Tensor& x, const Weight& weight, Tensor& out, GpuStream stream);
void launch_bf16_small_t(const Tensor& x, const Weight& weight, Tensor& out, GpuStream stream);
void launch_bf16_mma(const Tensor& x, const Weight& weight, Tensor& out, GpuStream stream);

}
