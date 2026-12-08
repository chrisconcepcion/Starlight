#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#  define STARLIGHT_TAG_INLINE __host__ __device__ inline
#elif defined(__HIP__)
#  define STARLIGHT_TAG_INLINE __host__ __device__ inline
#else
#  define STARLIGHT_TAG_INLINE inline
#endif

STARLIGHT_TAG_INLINE std::uint32_t sampling_tag_mask(std::uint32_t raw) {
    const std::uint32_t h = raw ^ (raw >> 15) ^ (raw >> 23);
    return (h & 0x007FFFFFu) | 0x3F800000u;
}

STARLIGHT_TAG_INLINE std::uint32_t sampling_tag_of(std::uint32_t epoch, std::uint32_t val_bits,
                                                std::uint32_t tok_bits, std::uint32_t sumexp_bits) {
    return sampling_tag_mask(epoch ^ val_bits ^ tok_bits ^ sumexp_bits);
}

#undef STARLIGHT_TAG_INLINE
