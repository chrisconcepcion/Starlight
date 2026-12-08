#pragma once

#include "core/tensor.h"

#include <cstdint>

namespace starlight::ops::detail {

struct Nvfp4WeightGeometry {
    std::uint64_t code_plane_bytes;
    std::uint64_t scale_plane_offset;
    std::uint64_t scale_plane_bytes;
    std::uint64_t required_payload_bytes;
    int per32_plane = 0;
};

Nvfp4WeightGeometry validate_nvfp4_weight(const Weight& weight, const char* operation);

}
