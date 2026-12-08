#pragma once

#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define BF16_HD __host__ __device__
#else
#define BF16_HD
#endif

namespace slgguf::kernels {

BF16_HD inline uint16_t bf16_from_f32(float f) {
    uint32_t i;
    std::memcpy(&i, &f, 4);
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t) (i >> 16);
}

BF16_HD inline float f32_from_bf16(uint16_t h) {
    const uint32_t i = (uint32_t) h << 16;
    float f;
    std::memcpy(&f, &i, 4);
    return f;
}

}
