#pragma once
#ifndef STARLIGHT_Q2_PAIR_CODEBOOK_TABLE_E4M3_H
#define STARLIGHT_Q2_PAIR_CODEBOOK_TABLE_E4M3_H

#include <cstdint>

namespace starlight::ops::detail {

inline constexpr float kQ2PairCodebookE4M3[16][2] = {
    {-0.5f, -0.125f},
    {-1.375f, -0.5625f},
    {+1.5f, +0.5625f},
    {+0.125f, +0.75f},
    {+0.28125f, -0.25f},
    {+0.21875f, -0.875f},
    {+0.625f, +0.25f},
    {-0.46875f, -0.6875f},
    {+0.6875f, +1.375f},
    {-0.625f, -1.5f},
    {-1.625f, +0.5f},
    {+1.125f, -0.46875f},
    {+0.875f, -1.5f},
    {-0.75f, +0.5625f},
    {-0.5625f, +1.5f},
    {-0.1171875f, +0.25f}
};


inline constexpr std::uint8_t kQ2PairCodebookE4M3Bytes[16][2] = {
    {0xB0, 0xA0},
    {0xBB, 0xB1},
    {0x3C, 0x31},
    {0x20, 0x34},
    {0x29, 0xA8},
    {0x26, 0xB6},
    {0x32, 0x28},
    {0xAF, 0xB3},
    {0x33, 0x3B},
    {0xB2, 0xBC},
    {0xBD, 0x30},
    {0x39, 0xAF},
    {0x36, 0xBC},
    {0xB4, 0x31},
    {0xB1, 0x3C},
    {0x9F, 0x28},
};


#if defined(__CUDACC__)
static __constant__ float kQ2PairCodebookE4M3Dev[32] = {
    -0.500000, -0.125000, -1.375000, -0.562500, 1.500000, 0.562500, 0.125000, 0.750000, 0.281250, -0.250000, 0.218750, -0.875000, 0.625000, 0.250000, -0.468750, -0.687500, 0.687500, 1.375000, -0.625000, -1.500000, -1.625000, 0.500000, 1.125000, -0.468750, 0.875000, -1.500000, -0.750000, 0.562500, -0.562500, 1.500000, -0.117188, 0.250000
};
static __constant__ std::uint8_t kQ2PairCodebookE4M3BytesDev[32] = {
    0xB0, 0xA0, 0xBB, 0xB1, 0x3C, 0x31, 0x20, 0x34, 0x29, 0xA8, 0x26, 0xB6, 0x32, 0x28, 0xAF, 0xB3, 0x33, 0x3B, 0xB2, 0xBC, 0xBD, 0x30, 0x39, 0xAF, 0x36, 0xBC, 0xB4, 0x31, 0xB1, 0x3C, 0x9F, 0x28
};
#endif

}

#endif
