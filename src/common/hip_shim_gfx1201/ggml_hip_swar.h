#pragma once
#include <cstdint>

namespace hip_compat {

constexpr uint32_t kHi = 0x80808080u;
constexpr uint32_t kLo = 0x7f7f7f7fu;

constexpr uint32_t vsub4(uint32_t a, uint32_t b) {
    return ((a | kHi) - (b & kLo)) ^ ((a ^ ~b) & kHi);
}

constexpr uint32_t vcmpne4(uint32_t a, uint32_t b) {
    const uint32_t t = a ^ b;
    const uint32_t nz = (((t & kLo) + kLo) | t) & kHi;
    return (nz >> 7) * 0xffu;
}

constexpr uint32_t vsubss4(uint32_t a, uint32_t b) {
    uint32_t r = 0;
    for (int i = 0; i < 4; ++i) {
        const int d = static_cast<int8_t>((a >> (8 * i)) & 0xffu) - static_cast<int8_t>((b >> (8 * i)) & 0xffu);
        const int s = d > 127 ? 127 : (d < -128 ? -128 : d);
        r |= (static_cast<uint32_t>(s) & 0xffu) << (8 * i);
    }
    return r;
}

template <typename AccT = int32_t>
constexpr int32_t dp4a_ref(uint32_t a, uint32_t b, int32_t c) {
    AccT acc = c;
    for (int i = 0; i < 4; ++i)
        acc += static_cast<int32_t>(static_cast<int8_t>((a >> (8 * i)) & 0xffu)) *
               static_cast<int32_t>(static_cast<int8_t>((b >> (8 * i)) & 0xffu));
    return acc;
}

template <typename AccT = uint32_t>
constexpr uint32_t dp4a_ref_u(uint32_t a, uint32_t b, uint32_t c) {
    AccT acc = c;
    for (int i = 0; i < 4; ++i) acc += ((a >> (8 * i)) & 0xffu) * ((b >> (8 * i)) & 0xffu);
    return acc;
}

}
