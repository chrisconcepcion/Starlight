#pragma once
#include <array>
#include <cstddef>
#include <cstdint>

namespace starlight::targets::qwen3_6::detail {

inline constexpr std::size_t kPrefillInputSlots      = 3;
inline constexpr std::size_t kPrefillInputRopeSlot   = 2;
inline constexpr std::size_t kPrefillInputMaxRopeAxes = 3;

[[nodiscard]] inline constexpr std::size_t prefill_input_stride_ints(std::size_t chunk) noexcept {
    return chunk + 1;
}

[[nodiscard]] inline constexpr std::size_t prefill_input_slot_offset_ints(std::size_t slot,
                                                                          std::size_t chunk) noexcept {
    return slot * prefill_input_stride_ints(chunk);
}

[[nodiscard]] inline constexpr std::size_t prefill_input_slot_capacity_ints(std::size_t slot,
                                                                            std::size_t chunk) noexcept {
    return (slot == kPrefillInputRopeSlot ? kPrefillInputMaxRopeAxes : 1) * prefill_input_stride_ints(chunk);
}

[[nodiscard]] inline constexpr std::size_t prefill_input_total_ints(std::size_t chunk) noexcept {
    return prefill_input_slot_offset_ints(kPrefillInputRopeSlot, chunk) +
           prefill_input_slot_capacity_ints(kPrefillInputRopeSlot, chunk);
}

[[nodiscard]] inline constexpr std::array<std::int32_t, 2> prefill_rope_positions_ne(std::int32_t tokens,
                                                                                    std::int32_t axes) noexcept {
    return {tokens, axes};
}

}
