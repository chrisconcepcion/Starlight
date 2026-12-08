#pragma once

#include <cstdint>

#include "cpu_trellis_states.hpp"

namespace starlight::flash_next::trellis::detail::tq_detail {

inline constexpr uint32_t kCompA[2] = {89226354u, 0x9E3779B1u};
inline constexpr uint32_t kCompB[2] = {64248484u, 0x7F4A7C15u};
inline constexpr uint32_t kCompMask = 0x8FFF8FFFu, kCompXor = 0x3B603B60u;

inline uint32_t comp_word(uint32_t s, int i) { return ((s * kCompA[i] + kCompB[i]) & kCompMask) ^ kCompXor; }

inline void comp_state4(uint32_t s, int16_t out[4]) {
    const uint32_t r0 = comp_word(s & 0x7fffu, 0), r1 = comp_word(s & 0x7fffu, 1);
    const uint16_t h[4] = {(uint16_t) (r0 & 0xffffu), (uint16_t) (r0 >> 16), (uint16_t) (r1 & 0xffffu), (uint16_t) (r1 >> 16)};
    for (int j = 0; j < 4; ++j) out[j] = (int16_t) (tq_half_to_float(h[j]) * 8192.0f);
}

}
