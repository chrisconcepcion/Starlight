#pragma once

#include <cstdint>

#if defined(__CUDACC__) || defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
#  define STARLIGHT_STATUS_INLINE __host__ __device__ inline
#elif defined(__HIP__)
#  define STARLIGHT_STATUS_INLINE __host__ __device__ inline
#else
#  define STARLIGHT_STATUS_INLINE inline
#endif

STARLIGHT_STATUS_INLINE void starlight_status_set_bits(volatile std::uint32_t* status,
                                                 std::uint32_t bits) {
    *status = static_cast<std::uint32_t>(*status) | bits;
}

#undef STARLIGHT_STATUS_INLINE
