#pragma once

#include <cstddef>
#include <cstdint>

#if !defined(__CUDACC__)
#define __host__
#define __device__
#define __forceinline__ inline
#endif

namespace starlight::ops::detail {

struct Q2CodebookStorage {
    static constexpr int kGroupK = 64;
    static constexpr int kPairsPerGroup = 32;
    static constexpr int kCodeBytesPerGroup = 16;
    static constexpr int kScaleBytesPerGroup = 2;
    static constexpr int kCodebookEntries = 16;
    static constexpr int kEntryValues = 2;
};

struct Q2Codebook {
    float v[Q2CodebookStorage::kCodebookEntries][Q2CodebookStorage::kEntryValues];
};

__host__ __device__ __forceinline__ float q2_codebook_decode_one(const std::uint8_t* codes16,
                                                                  int i, const Q2Codebook& cb,
                                                                  float scale) {
    const int pair_idx = i >> 1;
    const int slot     = i & 1;
    const int byte_idx = pair_idx >> 1;
    const int entry    = (pair_idx & 1) ? ((codes16[byte_idx] >> 4) & 0xF)
                                        : (codes16[byte_idx] & 0xF);
    return cb.v[entry][slot] * scale;
}

__host__ __device__ __inline__ Q2Codebook q2_codebook_identity() {
    Q2Codebook cb{};
    for (int e = 0; e < Q2CodebookStorage::kCodebookEntries; ++e) {
        const int code_a = (e & 0x3);
        const int code_b = ((e >> 2) & 0x3);
        cb.v[e][0] = static_cast<float>((code_a ^ 0x2) - 0x2);
        cb.v[e][1] = static_cast<float>((code_b ^ 0x2) - 0x2);
    }
    return cb;
}

}
