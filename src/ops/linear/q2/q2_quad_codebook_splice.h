#pragma once

#pragma push_macro("__host__")
#pragma push_macro("__device__")
#pragma push_macro("__forceinline__")
#undef __host__
#undef __device__
#undef __forceinline__
#include "ops/linear/q2/q2_rowsplit_storage.h"
#pragma pop_macro("__forceinline__")
#pragma pop_macro("__device__")
#pragma pop_macro("__host__")

#include "ops/linear/q2/q2_quad_codebook_storage.h"

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

inline void q2_quad_codebook_build_remap(std::uint8_t remap[256],
                                         const float book[256][4]) {
    for (int raw = 0; raw < 256; ++raw) {
        float q[4];
        for (int s = 0; s < 4; ++s) {
            const int u = (raw >> (2 * s)) & 0x3;
            q[s] = static_cast<float>((u ^ 0x2) - 0x2);
        }
        int best = 0;
        double best_d = 0.0;
        for (int e = 0; e < 256; ++e) {
            double d = 0.0;
            for (int s = 0; s < 4; ++s) {
                const double diff = static_cast<double>(q[s]) - static_cast<double>(book[e][s]);
                d += diff * diff;
            }
            if (e == 0 || d < best_d) {
                best_d = d;
                best = e;
            }
        }
        remap[raw] = static_cast<std::uint8_t>(best);
    }
}

inline std::size_t q2_quad_codebook_splice_table(std::uint8_t* codes,
                                                 const std::uint16_t* scales,
                                                 std::int64_t rows, std::int64_t padded_groups,
                                                 const std::uint8_t remap[256]) {
    (void)scales;
    if (codes == nullptr || rows <= 0 || padded_groups <= 0 || remap == nullptr) {
        return 0;
    }
    const std::int64_t groups = rows * padded_groups;
    for (std::int64_t g = 0; g < groups; ++g) {
        std::uint8_t* cg = codes + static_cast<std::size_t>(g) * 16;
        for (int b = 0; b < 16; ++b) {
            cg[b] = remap[cg[b]];
        }
    }
    return static_cast<std::size_t>(groups);
}

inline std::size_t q2_quad_codebook_splice(std::uint8_t* codes, const std::uint16_t* scales,
                                           std::int64_t rows, std::int64_t padded_groups) {
    std::uint8_t remap[256];
    q2_quad_codebook_build_remap(remap, kQ2QuadCodebook);
    return q2_quad_codebook_splice_table(codes, scales, rows, padded_groups, remap);
}

}
