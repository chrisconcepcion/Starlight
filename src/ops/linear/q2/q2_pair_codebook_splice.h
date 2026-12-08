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

#if !__has_include("ops/linear/q2/q2_pair_codebook_table_e4m3.h")
#error "q2_pair_codebook_splice.h: the generated table header ops/linear/q2/" \
       "q2_pair_codebook_table_e4m3.h is missing (fit output; regenerate via " \
       "tools/q2_pair_codebook_encode_e4m3.py) -- refusing to compile a splice " \
       "whose default table does not exist"
#endif
#include "ops/linear/q2/q2_pair_codebook_table_e4m3.h"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail {

inline std::size_t q2_pair_codebook_splice_table(std::uint8_t* codes, const std::uint16_t* scales,
                                                 std::int64_t rows, std::int64_t padded_groups,
                                                 const float table[16][2]) {
    if (codes == nullptr || scales == nullptr || rows <= 0 || padded_groups <= 0 ||
        table == nullptr) {
        return 0;
    }
    constexpr int kCodeBytes = Q2RowSplitStorage::kCodeBytesPerGroup;
    const std::int64_t groups = rows * padded_groups;
    for (std::int64_t g = 0; g < groups; ++g) {
        std::uint8_t* cg = codes + static_cast<std::size_t>(g) * kCodeBytes;
        const float scale_raw = q2_f16_to_f32_host(scales[g]);
        const double s = (scale_raw != 0.0f && std::isfinite(scale_raw)) ? static_cast<double>(scale_raw)
                                                                         : 1.0;
        for (int b = 0; b < kCodeBytes; ++b) {
            const std::uint8_t byte = cg[b];
            std::uint8_t out = 0;
            for (int half = 0; half < 2; ++half) {
                const int pair_idx = 2 * b + half;
                const int shift    = (pair_idx & 1) * 4;
                const int u0 = (byte >> shift) & 0x3;
                const int u1 = (byte >> (shift + 2)) & 0x3;
                const int q0 = (u0 ^ 0x2) - 0x2;
                const int q1 = (u1 ^ 0x2) - 0x2;
                const double val0 = static_cast<double>(q0) * s;
                const double val1 = static_cast<double>(q1) * s;
                const double e0v = static_cast<double>(table[0][0]) * s;
                const double e1v = static_cast<double>(table[0][1]) * s;
                int best             = 0;
                double best_d        = (val0 - e0v) * (val0 - e0v) + (val1 - e1v) * (val1 - e1v);
                for (int e = 1; e < 16; ++e) {
                    const double f0 = static_cast<double>(table[e][0]) * s;
                    const double f1 = static_cast<double>(table[e][1]) * s;
                    const double d  = (val0 - f0) * (val0 - f0) + (val1 - f1) * (val1 - f1);
                    if (d < best_d) {
                        best_d = d;
                        best   = e;
                    }
                }
                out |= static_cast<std::uint8_t>(best << shift);
            }
            cg[b] = out;
        }
    }
    return static_cast<std::size_t>(groups);
}

inline std::size_t q2_pair_codebook_splice(std::uint8_t* codes, const std::uint16_t* scales,
                                           std::int64_t rows, std::int64_t padded_groups) {
    return q2_pair_codebook_splice_table(codes, scales, rows, padded_groups, kQ2PairCodebookE4M3);
}

}
