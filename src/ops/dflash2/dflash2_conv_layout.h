#pragma once

#include <cstddef>
#include <cstdint>

namespace starlight::ops::dflash2 {

[[nodiscard]] inline std::size_t dflash2_conv_base_container_index(int c, int k, int s, int C,
                                                                   int K) {
    return static_cast<std::size_t>(k + s * K) * C + c;
}
[[nodiscard]] inline std::size_t dflash2_conv_base_kernel_index(int c, int k, int s, int K,
                                                                int S) {
    return static_cast<std::size_t>(c) * K * S + k * S + s;
}

inline void dflash2_transpose_conv_base(const std::uint16_t* src, std::uint16_t* dst, int C,
                                        int K, int S) {
    for (int c = 0; c < C; ++c) {
        for (int k = 0; k < K; ++k) {
            for (int s = 0; s < S; ++s) {
                dst[dflash2_conv_base_kernel_index(c, k, s, K, S)] =
                    src[dflash2_conv_base_container_index(c, k, s, C, K)];
            }
        }
    }
}

}
