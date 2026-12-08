#pragma once

#include "ops/common/memory.cuh"
#include <cuda_bf16.h>

namespace starlight::ops {

#if defined(__HIP__)
#    define STARLIGHT_LDM_ADDR(p) (static_cast<unsigned long long>(reinterpret_cast<std::uintptr_t>(static_cast<const void*>(p))))
#else
#    define STARLIGHT_LDM_ADDR(p) smem_addr(p)
#endif

#if defined(__HIP__)
using ldm_addr_t = unsigned long long;
__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, ldm_addr_t addr) {
    const unsigned m    = 0xffffffffu;
    const unsigned lane = (unsigned)(threadIdx.x & 31u);
    const unsigned g    = lane >> 2, t = lane & 3u;
    auto elem = [&](unsigned j, unsigned row, unsigned col) -> unsigned {
        const ldm_addr_t a = __shfl_sync(m, addr, (int)(8 * j + row));
        return *reinterpret_cast<const unsigned short*>(
            reinterpret_cast<const unsigned char*>(static_cast<std::uintptr_t>(a)) + 2 * col);
    };
    r0 = elem(0, g, 2 * t) | (elem(0, g, 2 * t + 1) << 16);
    r1 = elem(1, g, 2 * t) | (elem(1, g, 2 * t + 1) << 16);
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            ldm_addr_t addr) {
    const unsigned m    = 0xffffffffu;
    const unsigned lane = (unsigned)(threadIdx.x & 31u);
    const unsigned g    = lane >> 2, t = lane & 3u;
    auto elem = [&](unsigned j, unsigned row, unsigned col) -> unsigned {
        const ldm_addr_t a = __shfl_sync(m, addr, (int)(8 * j + row));
        return *reinterpret_cast<const unsigned short*>(
            reinterpret_cast<const unsigned char*>(static_cast<std::uintptr_t>(a)) + 2 * col);
    };
    r0 = elem(0, g, 2 * t) | (elem(0, g, 2 * t + 1) << 16);
    r1 = elem(1, g, 2 * t) | (elem(1, g, 2 * t + 1) << 16);
    r2 = elem(2, g, 2 * t) | (elem(2, g, 2 * t + 1) << 16);
    r3 = elem(3, g, 2 * t) | (elem(3, g, 2 * t + 1) << 16);
}

__device__ __forceinline__ void ldmatrix_x2_t(unsigned& r0, unsigned& r1, ldm_addr_t addr) {
    const unsigned m    = 0xffffffffu;
    const unsigned lane = (unsigned)(threadIdx.x & 31u);
    const unsigned g    = lane >> 2, t = lane & 3u;
    auto elem = [&](unsigned j, unsigned row, unsigned col) -> unsigned {
        const ldm_addr_t a = __shfl_sync(m, addr, (int)(8 * j + row));
        return *reinterpret_cast<const unsigned short*>(
            reinterpret_cast<const unsigned char*>(static_cast<std::uintptr_t>(a)) + 2 * col);
    };
    r0 = elem(0, 2 * t, g) | (elem(0, 2 * t + 1, g) << 16);
    r1 = elem(1, 2 * t, g) | (elem(1, 2 * t + 1, g) << 16);
}

__device__ void ldmatrix_x2(unsigned&, unsigned&, unsigned) = delete;
__device__ void ldmatrix_x4(unsigned&, unsigned&, unsigned&, unsigned&, unsigned) = delete;
__device__ void ldmatrix_x2_t(unsigned&, unsigned&, unsigned) = delete;
__device__ void ldmatrix_x4_t(unsigned&, unsigned&, unsigned&, unsigned&, unsigned) = delete;
__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2,
                                              unsigned& r3, ldm_addr_t addr) {
    const unsigned m    = 0xffffffffu;
    const unsigned lane = (unsigned)(threadIdx.x & 31u);
    const unsigned g    = lane >> 2, t = lane & 3u;
    auto elem = [&](unsigned j, unsigned row, unsigned col) -> unsigned {
        const ldm_addr_t a = __shfl_sync(m, addr, (int)(8 * j + row));
        return *reinterpret_cast<const unsigned short*>(
            reinterpret_cast<const unsigned char*>(static_cast<std::uintptr_t>(a)) + 2 * col);
    };
    r0 = elem(0, 2 * t, g) | (elem(0, 2 * t + 1, g) << 16);
    r1 = elem(1, 2 * t, g) | (elem(1, 2 * t + 1, g) << 16);
    r2 = elem(2, 2 * t, g) | (elem(2, 2 * t + 1, g) << 16);
    r3 = elem(3, 2 * t, g) | (elem(3, 2 * t + 1, g) << 16);
}
#else
using ldm_addr_t = unsigned;
__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_t(unsigned& r0, unsigned& r1, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_t(unsigned& r0, unsigned& r1, unsigned& r2,
                                              unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}
#endif

#if !defined(__HIP__)
__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                         unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                        unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                        unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_s8(int& c0, int& c1, int& c2, int& c3, unsigned a0, unsigned a1,
                                       unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_fp8_e4m3(float& c0, float& c1, float& c2, float& c3,
                                             unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.kind::f8f6f4.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_tf32_bits(float& c0, float& c1, float& c2, float& c3,
                                              unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_tf32(float& c0, float& c1, float& c2, float& c3, float a0,
                                         float a1, float a2, float a3, float b0, float b1) {
    mma_tf32_bits(c0, c1, c2, c3, __float_as_uint(a0), __float_as_uint(a1), __float_as_uint(a2),
                  __float_as_uint(a3), __float_as_uint(b0), __float_as_uint(b1));
}

#if !defined(__HIP__)
__device__ __forceinline__ void mma_nvfp4_e4m3(float& c0, float& c1, float& c2, float& c3,
                                               unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                               unsigned b0, unsigned b1, unsigned sfa,
                                               unsigned sfb) {
    constexpr unsigned short kScaleBlockId  = 0;
    constexpr unsigned short kScaleThreadId = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X."
                 "m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, "
                 "{%4,%5,%6,%7}, "
                 "{%8,%9}, "
                 "{%0,%1,%2,%3}, "
                 "{%10}, "
                 "{%11,%12}, "
                 "{%13}, "
                 "{%14,%15};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa),
                   "h"(kScaleBlockId), "h"(kScaleThreadId), "r"(sfb), "h"(kScaleBlockId),
                   "h"(kScaleThreadId));
}
#endif
#endif

#if defined(__HIP__)
namespace frag {
__device__ __forceinline__ float bf16_lo(unsigned r) {
    __hip_bfloat162 h;
    __builtin_memcpy(&h, &r, 4);
    return __bfloat162float(h.x);
}
__device__ __forceinline__ float bf16_hi(unsigned r) {
    __hip_bfloat162 h;
    __builtin_memcpy(&h, &r, 4);
    return __bfloat162float(h.y);
}
}

__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3,
                                         unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    const unsigned m = 0xffffffffu;
    const unsigned lane = (unsigned)(threadIdx.x & 31u);
    const unsigned g    = lane >> 2;
    const unsigned t    = lane & 3u;

#if defined(__GFX11__) || defined(__GFX12__)
    typedef short s16x2 __attribute__((ext_vector_type(2)));
#pragma unroll
    for (unsigned tt = 0; tt < 4; ++tt) {
        const unsigned src = (g << 2) + tt;
        const unsigned r0 = __shfl_sync(m, a0, (int)src), r1 = __shfl_sync(m, a1, (int)src);
        const unsigned r2 = __shfl_sync(m, a2, (int)src), r3 = __shfl_sync(m, a3, (int)src);

        const unsigned s0 = ((t << 1) << 2) + tt;
        const unsigned s1 = (((t << 1) + 1) << 2) + tt;
        const unsigned p0 = __shfl_sync(m, b0, (int)s0), q0 = __shfl_sync(m, b1, (int)s0);
        const unsigned p1 = __shfl_sync(m, b0, (int)s1), q1 = __shfl_sync(m, b1, (int)s1);

        const s16x2 vr0 = __builtin_bit_cast(s16x2, r0);
        const s16x2 vr1 = __builtin_bit_cast(s16x2, r1);
        const s16x2 vr2 = __builtin_bit_cast(s16x2, r2);
        const s16x2 vr3 = __builtin_bit_cast(s16x2, r3);

        const s16x2 vp0 = __builtin_bit_cast(s16x2, p0);
        const s16x2 vq0 = __builtin_bit_cast(s16x2, q0);
        const s16x2 vp1 = __builtin_bit_cast(s16x2, p1);
        const s16x2 vq1 = __builtin_bit_cast(s16x2, q1);

        c0 = __builtin_amdgcn_fdot2_f32_bf16(vr0, vp0, c0, false);
        c0 = __builtin_amdgcn_fdot2_f32_bf16(vr2, vq0, c0, false);
        c1 = __builtin_amdgcn_fdot2_f32_bf16(vr0, vp1, c1, false);
        c1 = __builtin_amdgcn_fdot2_f32_bf16(vr2, vq1, c1, false);
        c2 = __builtin_amdgcn_fdot2_f32_bf16(vr1, vp0, c2, false);
        c2 = __builtin_amdgcn_fdot2_f32_bf16(vr3, vq0, c2, false);
        c3 = __builtin_amdgcn_fdot2_f32_bf16(vr1, vp1, c3, false);
        c3 = __builtin_amdgcn_fdot2_f32_bf16(vr3, vq1, c3, false);
    }
#else
    float ar0[16], ar8[16];
#pragma unroll
    for (unsigned tt = 0; tt < 4; ++tt) {
        const unsigned src = (g << 2) + tt;
        const unsigned r0 = __shfl_sync(m, a0, (int)src), r1 = __shfl_sync(m, a1, (int)src);
        const unsigned r2 = __shfl_sync(m, a2, (int)src), r3 = __shfl_sync(m, a3, (int)src);
        ar0[2 * tt] = frag::bf16_lo(r0);      ar0[2 * tt + 1] = frag::bf16_hi(r0);
        ar0[2 * tt + 8] = frag::bf16_lo(r2);  ar0[2 * tt + 9] = frag::bf16_hi(r2);
        ar8[2 * tt] = frag::bf16_lo(r1);      ar8[2 * tt + 1] = frag::bf16_hi(r1);
        ar8[2 * tt + 8] = frag::bf16_lo(r3);  ar8[2 * tt + 9] = frag::bf16_hi(r3);
    }

    float bc0[16], bc1[16];
#pragma unroll
    for (unsigned tt = 0; tt < 4; ++tt) {
        const unsigned s0 = ((t << 1) << 2) + tt;
        const unsigned s1 = (((t << 1) + 1) << 2) + tt;
        const unsigned p0 = __shfl_sync(m, b0, (int)s0), q0 = __shfl_sync(m, b1, (int)s0);
        const unsigned p1 = __shfl_sync(m, b0, (int)s1), q1 = __shfl_sync(m, b1, (int)s1);
        bc0[2 * tt] = frag::bf16_lo(p0);      bc0[2 * tt + 1] = frag::bf16_hi(p0);
        bc0[2 * tt + 8] = frag::bf16_lo(q0);  bc0[2 * tt + 9] = frag::bf16_hi(q0);
        bc1[2 * tt] = frag::bf16_lo(p1);      bc1[2 * tt + 1] = frag::bf16_hi(p1);
        bc1[2 * tt + 8] = frag::bf16_lo(q1);  bc1[2 * tt + 9] = frag::bf16_hi(q1);
    }

#pragma unroll
    for (int k = 0; k < 16; ++k) {
        c0 += ar0[k] * bc0[k];
        c1 += ar0[k] * bc1[k];
        c2 += ar8[k] * bc0[k];
        c3 += ar8[k] * bc1[k];
    }
#endif
}

__device__ __forceinline__ void mma_tf32_bits(float& c0, float& c1, float& c2, float& c3,
                                              unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    const unsigned m = 0xffffffffu;
    const unsigned lane = (unsigned)(threadIdx.x & 31u);
    const unsigned g    = lane >> 2;
    const unsigned t    = lane & 3u;

    float ar0[8], ar8[8];
#pragma unroll
    for (unsigned kk = 0; kk < 4; ++kk) {
        const unsigned src = (g << 2) + kk;
        ar0[kk]     = __uint_as_float(__shfl_sync(m, a0, (int)src));
        ar8[kk]     = __uint_as_float(__shfl_sync(m, a1, (int)src));
        ar0[kk + 4] = __uint_as_float(__shfl_sync(m, a2, (int)src));
        ar8[kk + 4] = __uint_as_float(__shfl_sync(m, a3, (int)src));
    }
    float bc0[8], bc1[8];
#pragma unroll
    for (unsigned kk = 0; kk < 4; ++kk) {
        const unsigned s0 = ((t << 1) << 2) + kk;
        const unsigned s1 = (((t << 1) + 1) << 2) + kk;
        bc0[kk]     = __uint_as_float(__shfl_sync(m, b0, (int)s0));
        bc0[kk + 4] = __uint_as_float(__shfl_sync(m, b1, (int)s0));
        bc1[kk]     = __uint_as_float(__shfl_sync(m, b0, (int)s1));
        bc1[kk + 4] = __uint_as_float(__shfl_sync(m, b1, (int)s1));
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        c0 += ar0[k] * bc0[k];
        c1 += ar0[k] * bc1[k];
        c2 += ar8[k] * bc0[k];
        c3 += ar8[k] * bc1[k];
    }
}

__device__ __forceinline__ void mma_tf32(float& c0, float& c1, float& c2, float& c3, float a0,
                                         float a1, float a2, float a3, float b0, float b1) {
    mma_tf32_bits(c0, c1, c2, c3, __float_as_uint(a0), __float_as_uint(a1), __float_as_uint(a2),
                  __float_as_uint(a3), __float_as_uint(b0), __float_as_uint(b1));
}
#endif

}
