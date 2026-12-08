#include "ops/linear/nvfp4/nvfp4_format.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace starlight::ops::detail {
namespace {

bool aligned_to(const void* pointer, std::uintptr_t alignment) {
    return pointer != nullptr && (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
}

std::uint64_t checked_mul(std::uint64_t left, std::uint64_t right, const char* operation) {
    if (left != 0 && right > std::numeric_limits<std::uint64_t>::max() / left) {
        throw std::overflow_error(std::string(operation) + ": NVFP4 geometry overflows");
    }
    return left * right;
}

std::uint64_t checked_add(std::uint64_t left, std::uint64_t right, const char* operation) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
        throw std::overflow_error(std::string(operation) + ": NVFP4 geometry overflows");
    }
    return left + right;
}

std::uint64_t align_up(std::uint64_t value, std::uint64_t alignment, const char* operation) {
    return checked_mul(checked_add(value, alignment - 1, operation) / alignment, alignment,
                       operation);
}

}

Nvfp4WeightGeometry validate_nvfp4_weight(const Weight& weight, const char* operation) {
    if (weight.n <= 0 || weight.k <= 0 || (weight.n % 128) != 0 || (weight.k % 64) != 0) {
        throw std::invalid_argument(std::string(operation) + ": NVFP4 requires N%128=0 and K%64=0");
    }

    const std::uint64_t elements = checked_mul(static_cast<std::uint64_t>(weight.n),
                                               static_cast<std::uint64_t>(weight.k), operation);
    Nvfp4WeightGeometry geometry{};
    geometry.code_plane_bytes   = elements / 2;
    geometry.scale_plane_offset = align_up(geometry.code_plane_bytes, 256, operation);
    const std::uint64_t required_v1 =
        checked_add(checked_add(geometry.scale_plane_offset, elements / 16, operation),
                    sizeof(float), operation);
    const bool per32_payload = weight.payload_bytes < required_v1;
    geometry.scale_plane_bytes  = per32_payload ? elements / 32 : elements / 16;
    geometry.required_payload_bytes =
        checked_add(checked_add(geometry.scale_plane_offset, geometry.scale_plane_bytes, operation),
                    sizeof(float), operation);
    geometry.per32_plane = per32_payload ? 1 : 0;

    if (weight.qtype != QType::NVFP4 || weight.layout != QuantLayout::BlockScaleK16M128x4 ||
        weight.scale_dtype != DType::FP8_E4M3FN || weight.group_size != 16 || weight.group != 16 ||
        weight.ndim != 2 || weight.shape[0] != weight.n || weight.shape[1] != weight.k ||
        weight.padded_shape[0] != weight.n || weight.padded_shape[1] != weight.k ||
        weight.payload == nullptr || weight.qdata == nullptr || weight.scales == nullptr ||
        weight.qhigh != nullptr || weight.high_plane_bytes != 0 ||
        weight.payload_bytes < geometry.required_payload_bytes ||
        !std::isfinite(weight.weight_scale_divisor) || weight.weight_scale_divisor <= 0.0F ||
        !std::isfinite(weight.input_scale_divisor) || weight.input_scale_divisor <= 0.0F ||
        !aligned_to(weight.qdata, 16) || !aligned_to(weight.scales, 16)) {
        throw std::invalid_argument(std::string(operation) + ": invalid NVFP4 weight");
    }

    const auto* payload = static_cast<const std::byte*>(weight.payload);
    if (weight.qdata != payload || weight.scales != payload + geometry.scale_plane_offset) {
        const std::uint64_t code_row = static_cast<std::uint64_t>(weight.k) / 2;
        const std::uint64_t qoff =
            static_cast<std::uint64_t>(static_cast<const std::byte*>(weight.qdata) - payload);
        const std::uint64_t soff =
            static_cast<std::uint64_t>(static_cast<const std::byte*>(weight.scales) - payload);
        const std::uint64_t mblock = 128ULL * static_cast<std::uint64_t>(weight.k) /
                                     (per32_payload ? 32ULL : 16ULL);
        const bool view_ok =
            (qoff % code_row == 0) && ((qoff / code_row) % 128 == 0) &&
            (soff >= geometry.scale_plane_offset) &&
            ((soff - geometry.scale_plane_offset) % mblock == 0) &&
            (qoff + static_cast<std::uint64_t>(weight.n) * code_row <=
             weight.payload_bytes) &&
            (soff + static_cast<std::uint64_t>(weight.n) *
                        static_cast<std::uint64_t>(weight.k) /
                        (per32_payload ? 32ULL : 16ULL) <=
             weight.payload_bytes);
        if (!view_ok) {
            throw std::invalid_argument(std::string(operation) +
                                        ": invalid NVFP4 plane geometry");
        }
        return geometry;
    }
    return geometry;
}

}
