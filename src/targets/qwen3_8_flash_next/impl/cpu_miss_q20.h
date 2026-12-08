#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
#define CPUMISS_Q20_AVX2 1
#define CPUMISS_Q20_TARGET __attribute__((target("avx2,fma,f16c")))
#else
#define CPUMISS_Q20_AVX2 0
#define CPUMISS_Q20_TARGET
#endif

namespace starlight::flash_next::cpumiss::q20 {

constexpr int kWeightsPerBlock = 64;
constexpr std::size_t kBlockBytes = 18;
constexpr int kQ80PerBlock = 2;
constexpr std::size_t kQ80Bytes = 34;

inline bool cpu_ok() {
#if CPUMISS_Q20_AVX2
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") && __builtin_cpu_supports("f16c");
#else
    return false;
#endif
}

#if CPUMISS_Q20_AVX2

CPUMISS_Q20_TARGET inline void prepare_block(const std::uint8_t* q80, std::int8_t* at, std::int16_t* ps, float* d1) {
    std::uint16_t h;
    std::memcpy(&h, q80, 2);
    *d1 = _cvtsh_ss(h);
    const std::int8_t* qs = reinterpret_cast<const std::int8_t*>(q80 + 2);
    alignas(32) std::int8_t t[32];
    for (int g = 0; g < 4; ++g)
        for (int b = 0; b < 8; ++b) t[g * 8 + b] = qs[4 * b + g];
    const __m256i y = _mm256_load_si256(reinterpret_cast<const __m256i*>(t));
    _mm256_store_si256(reinterpret_cast<__m256i*>(at), y);
    _mm256_store_si256(reinterpret_cast<__m256i*>(ps), _mm256_maddubs_epi16(_mm256_set1_epi8(1), y));
}

CPUMISS_Q20_TARGET inline void prepare_block_unpermuted(const std::uint8_t* q80, std::int8_t* at, std::int16_t* ps, float* d1) {
    std::uint16_t h;
    std::memcpy(&h, q80, 2);
    *d1 = _cvtsh_ss(h);
    std::memcpy(at, q80 + 2, 32);
    _mm256_store_si256(reinterpret_cast<__m256i*>(ps), _mm256_maddubs_epi16(_mm256_set1_epi8(1), _mm256_load_si256(reinterpret_cast<const __m256i*>(at))));
}

CPUMISS_Q20_TARGET inline float dot_row(const std::uint8_t* row, int nblk64, const std::int8_t* at, const std::int16_t* ps, const float* d1) {
    const __m256i shifts = _mm256_set_epi64x(6, 4, 2, 0);
    const __m256i three = _mm256_set1_epi8(3);
    const __m256i one16 = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < nblk64; ++i) {
        const std::uint8_t* b = row + std::size_t(i) * kBlockBytes;
        std::uint16_t h;
        std::memcpy(&h, b, 2);
        const float d0 = _cvtsh_ss(h);
        for (int k = 0; k < kQ80PerBlock; ++k) {
            long long q;
            std::memcpy(&q, b + 2 + 8 * k, 8);
            const __m256i v = _mm256_and_si256(_mm256_srlv_epi64(_mm256_set1_epi64x(q), shifts), three);
            const int kk = kQ80PerBlock * i + k;
            const __m256i y = _mm256_load_si256(reinterpret_cast<const __m256i*>(at + 32 * kk));
            const __m256i p = _mm256_sub_epi16(_mm256_maddubs_epi16(v, y), _mm256_load_si256(reinterpret_cast<const __m256i*>(ps + 16 * kk)));
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(p, one16)), _mm256_set1_ps(d0 * d1[kk]), acc);
        }
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

#else

inline void prepare_block(const std::uint8_t*, std::int8_t*, std::int16_t*, float*) {}
inline void prepare_block_unpermuted(const std::uint8_t*, std::int8_t*, std::int16_t*, float*) {}
inline float dot_row(const std::uint8_t*, int, const std::int8_t*, const std::int16_t*, const float*) { return 0.f; }

#endif

}
