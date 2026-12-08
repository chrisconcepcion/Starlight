#pragma once
#include <cstdint>
#include <hip/hip_runtime.h>
#include "ggml_hip_swar.h"

#if defined(__GFX11__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__)
#include "wmma_gfx12_compat.h"
#endif

__host__ __device__ __forceinline__ int __dp4a(int a, int b, int c) {
#if !defined(STARLIGHT_FN_DP4A_REF) && defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#elif defined(STARLIGHT_FN_DP4A_REF)
    return hip_compat::dp4a_ref<volatile int32_t>(static_cast<uint32_t>(a), static_cast<uint32_t>(b), c);
#else
    return hip_compat::dp4a_ref(static_cast<uint32_t>(a), static_cast<uint32_t>(b), c);
#endif
}
__host__ __device__ __forceinline__ unsigned int __dp4a(unsigned int a, unsigned int b, unsigned int c) {
#if !defined(STARLIGHT_FN_DP4A_REF) && defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
    return __builtin_amdgcn_udot4(a, b, c, false);
#elif defined(STARLIGHT_FN_DP4A_REF)
    return hip_compat::dp4a_ref_u<volatile uint32_t>(a, b, c);
#else
    return hip_compat::dp4a_ref_u(a, b, c);
#endif
}

__host__ __device__ __forceinline__ unsigned int __vsub4(unsigned int a, unsigned int b)   { return hip_compat::vsub4(a, b); }
__host__ __device__ __forceinline__ unsigned int __vsubss4(unsigned int a, unsigned int b) { return hip_compat::vsubss4(a, b); }
__host__ __device__ __forceinline__ unsigned int __vcmpne4(unsigned int a, unsigned int b) { return hip_compat::vcmpne4(a, b); }

__device__ __forceinline__ void __nanosleep(unsigned int ) { __builtin_amdgcn_s_sleep(1); }
__device__ __forceinline__ size_t __cvta_generic_to_shared(const void* p) {
    return static_cast<size_t>(static_cast<uint32_t>(reinterpret_cast<uintptr_t>(
        (const __attribute__((address_space(3))) void*) p)));
}

#ifndef HIP_COMPAT_WALLCLOCK_KHZ
#define HIP_COMPAT_WALLCLOCK_KHZ 100000ull
#endif
namespace hip_compat {
__device__ __forceinline__ unsigned long long globaltimer_ns() {
    return static_cast<unsigned long long>(wall_clock64()) * 1000000ull / HIP_COMPAT_WALLCLOCK_KHZ;
}
__device__ __forceinline__ void prefetch_l2(const void* p) { __builtin_prefetch(p, 0, 3); }
}

namespace hip_compat {
template <class T> __device__ __forceinline__ T ld_agent(const T* p) {
    static_assert(sizeof(T) == 4 || sizeof(T) == 8 || sizeof(T) == 16, "ld_agent: 4/8/16-byte types only");
    if constexpr (sizeof(T) == 4) {
        const unsigned v = __hip_atomic_load(reinterpret_cast<const unsigned*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        T r; __builtin_memcpy(&r, &v, 4); return r;
    } else if constexpr (sizeof(T) == 8) {
        const unsigned long long v = __hip_atomic_load(reinterpret_cast<const unsigned long long*>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        T r; __builtin_memcpy(&r, &v, 8); return r;
    } else {
        const unsigned long long* q = reinterpret_cast<const unsigned long long*>(p);
        unsigned long long v[2];
        v[0] = __hip_atomic_load(q + 0, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        v[1] = __hip_atomic_load(q + 1, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        T r; __builtin_memcpy(&r, v, 16); return r;
    }
}
}
template <class T> __device__ __forceinline__ T __ldcs(const T* p) { return *p; }
template <class T> __device__ __forceinline__ T __ldcg(const T* p) { return hip_compat::ld_agent(p); }
template <class T> __device__ __forceinline__ T __ldcv(const T* p) { return hip_compat::ld_agent(p); }

#if !defined(STARLIGHT_NO_DPP_SHFL)
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__))
#define STARLIGHT_SHFL_GFX12 1
#endif
namespace hip_compat {
template <int M>
__device__ __forceinline__ int xor_move(int x) {
    static_assert(M == 1 || M == 2 || M == 4 || M == 8 || M == 16, "xor_move: wave32 lane masks 1/2/4/8/16");
#ifdef STARLIGHT_SHFL_GFX12
    if constexpr (M == 1) return __builtin_amdgcn_update_dpp(x, x, 0xB1, 0xF, 0xF, false);
    else if constexpr (M == 2) return __builtin_amdgcn_update_dpp(x, x, 0x4E, 0xF, 0xF, false);
    else if constexpr (M == 4) return __builtin_amdgcn_update_dpp(x, x, 0x164, 0xF, 0xF, false);
    else if constexpr (M == 8) return __builtin_amdgcn_update_dpp(x, x, 0x168, 0xF, 0xF, false);
    else return __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false);
#else
    return x;
#endif
}
template <class T>
__device__ __forceinline__ T shfl_xor32(T v, int lm, int width) {
    static_assert(sizeof(T) == 4, "shfl_xor32: 4-byte types");
#ifdef STARLIGHT_SHFL_GFX12
    if (__builtin_constant_p(lm) && __builtin_constant_p(width) && width == 32) {
        const int x = __builtin_bit_cast(int, v);
        switch (lm) {
            case 1: return __builtin_bit_cast(T, xor_move<1>(x));
            case 2: return __builtin_bit_cast(T, xor_move<2>(x));
            case 4: return __builtin_bit_cast(T, xor_move<4>(x));
            case 8: return __builtin_bit_cast(T, xor_move<8>(x));
            case 16: return __builtin_bit_cast(T, xor_move<16>(x));
            default: break;
        }
    }
#endif
    const T got = __shfl_xor(v, lm, width);
    const int lane = static_cast<int>(threadIdx.x) & (warpSize - 1);
    const int base = lane / width * width;
    const int src = lane ^ lm;
    const bool in_group = (lm < width) && (src >= base) && (src < base + width);
    return in_group ? got : v;
}
}
__device__ __forceinline__ float __shfl_xor_sync(unsigned mask, float v, int lm, int width) { (void)mask; return hip_compat::shfl_xor32(v, lm, width); }
__device__ __forceinline__ int __shfl_xor_sync(unsigned mask, int v, int lm, int width) { (void)mask; return hip_compat::shfl_xor32(v, lm, width); }
__device__ __forceinline__ unsigned __shfl_xor_sync(unsigned mask, unsigned v, int lm, int width) { (void)mask; return hip_compat::shfl_xor32(v, lm, width); }
__device__ __forceinline__ float __shfl_xor_sync(unsigned mask, float v, int lm) { (void)mask; return hip_compat::shfl_xor32(v, lm, 32); }
__device__ __forceinline__ int __shfl_xor_sync(unsigned mask, int v, int lm) { (void)mask; return hip_compat::shfl_xor32(v, lm, 32); }
__device__ __forceinline__ unsigned __shfl_xor_sync(unsigned mask, unsigned v, int lm) { (void)mask; return hip_compat::shfl_xor32(v, lm, 32); }
#endif

#ifndef cudaOccupancyMaxActiveBlocksPerMultiprocessor
#define cudaOccupancyMaxActiveBlocksPerMultiprocessor hipOccupancyMaxActiveBlocksPerMultiprocessor
#endif
#ifndef cudaFuncAttributes
#define cudaFuncAttributes hipFuncAttributes
#endif
#ifdef cudaFuncGetAttributes
#undef cudaFuncGetAttributes
#endif
inline hipError_t cudaFuncGetAttributes(hipFuncAttributes* a, const void* f) {
    const hipError_t e = hipFuncGetAttributes(a, f);
    if (e == hipSuccess) { a->ptxVersion = 0; a->binaryVersion = 0; }
    return e;
}
template <class T> inline hipError_t cudaFuncGetAttributes(hipFuncAttributes* a, T* f) {
    return cudaFuncGetAttributes(a, reinterpret_cast<const void*>(f));
}

#ifndef cudaDevAttrComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#endif
#ifndef cudaDevAttrCooperativeLaunch
#define cudaDevAttrCooperativeLaunch hipDeviceAttributeCooperativeLaunch
#endif
#ifndef cudaLaunchCooperativeKernel
#define cudaLaunchCooperativeKernel hipLaunchCooperativeKernel
#endif
#ifndef cudaMemcpy2D
#define cudaMemcpy2D hipMemcpy2D
#endif
