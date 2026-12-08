#pragma once

#include "core/gpu_runtime.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>

namespace starlight::ops {

enum class PrefetchSite : int { GdnOut = 0, GqaOut = 1, GqaMlp = 2 };

#if defined(STARLIGHT_USE_HIP)
bool weight_prefetch(const Weight& weight, std::int32_t tokens, GpuStream stream,
                     std::size_t max_bytes = 0);
bool weight_prefetch(const Weight& weight, std::int32_t tokens, GpuStream stream, PrefetchSite site);
#else
inline bool weight_prefetch(const Weight&, std::int32_t, GpuStream, std::size_t = 0) { return false; }
inline bool weight_prefetch(const Weight&, std::int32_t, GpuStream, PrefetchSite) { return false; }
#endif

}
