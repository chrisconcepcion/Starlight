#pragma once

#include <cstring>
#include "ops/linear/q2/q2_pair_codebook_table_e4m3.h"
#include "ops/linear/q2/q2_quad_codebook_table.h"
#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cstdint>
#include <cstdlib>

namespace starlight::ops::detail {

inline bool q2_pair_codebook_env_on() {
    const char* v = std::getenv("STARLIGHT_Q2_PAIR_CODEBOOK");
    return v != nullptr && v[0] == '1';
}

inline bool q1_sign_gemv_env_on() {
    static const bool on = [] {
        const char* e = std::getenv("STARLIGHT_Q1_KERNEL");
        return e && e[0] == '1';
    }();
    return on;
}

inline bool q2_quad_codebook_env_on() {
    const char* v = std::getenv("STARLIGHT_Q2_QUAD_CODEBOOK");
    return v == nullptr || v[0] != '0';
}

__device__ __forceinline__ void q2_cbook_stage_table(float (*s_table)[2]) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 32) { s_table[tid >> 1][tid & 1] = kQ2PairCodebookE4M3Dev[tid]; }
}

__device__ __forceinline__ void q2_quad_stage_table(float (*s_table)[4]) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int i = tid; i < 1024; i += static_cast<int>(blockDim.x)) {
        const int e = i >> 2, s = i & 3;
        s_table[e][s] = reinterpret_cast<const float*>(kQ2QuadCodebookDev)[i];
    }
}

__device__ __forceinline__ std::uint32_t q2_cbook_byte_to_e4m3(std::uint8_t byte,
                                                                const std::uint8_t* lut) {
    const int lo = (byte & 0xFu) * 2;
    const int hi = (byte >> 4) * 2;
    return static_cast<std::uint32_t>(lut[lo + 0]) |
           static_cast<std::uint32_t>(lut[lo + 1]) << 8 |
           static_cast<std::uint32_t>(lut[hi + 0]) << 16 |
           static_cast<std::uint32_t>(lut[hi + 1]) << 24;
}

}
