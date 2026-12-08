#pragma once
#include <cuda_bf16.h>
#include <cstdint>

namespace starlight::ops {
struct ConvSplit3 {
    __nv_bfloat16* dst[3]{};
    std::int32_t bound[2]{};
    std::int32_t pitch[3]{};
    std::int32_t C{};
    __host__ __device__ constexpr bool active() const { return dst[0] != nullptr; }
};
}
