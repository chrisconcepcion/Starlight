#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace starlight::flash_next {
namespace {

__device__ __forceinline__ unsigned warp_max_u(unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ unsigned warp_sum_u(unsigned v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ bool half_nonfinite(unsigned short h) { return (h & 0x7C00u) == 0x7C00u; }
__device__ __forceinline__ unsigned finite_mag(float f) {
    const unsigned a = __float_as_uint(f) & 0x7FFFFFFFu;
    return a < 0x7F800000u ? a : 0u;
}

__global__ void __launch_bounds__(256) bf16_to_f16_k(const uint4* __restrict__ in, uint4* __restrict__ out, size_t n8, unsigned* __restrict__ st) {
    unsigned bad = 0, mx = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = in[i];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
        unsigned o[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float lo = __uint_as_float(w[k] << 16), hi = __uint_as_float(w[k] & 0xFFFF0000u);
            const __half2 h = __floats2half2_rn(lo, hi);
            o[k] = *reinterpret_cast<const unsigned*>(&h);
            bad += half_nonfinite(static_cast<unsigned short>(o[k])) + half_nonfinite(static_cast<unsigned short>(o[k] >> 16));
            mx = max(mx, max(finite_mag(lo), finite_mag(hi)));
        }
        out[i] = make_uint4(o[0], o[1], o[2], o[3]);
    }
    bad = warp_sum_u(bad);
    mx = warp_max_u(mx);
    if ((threadIdx.x & 31) == 0) {
        if (bad) atomicAdd(&st[0], bad);
        if (mx) atomicMax(&st[2], mx);
    }
}

__global__ void __launch_bounds__(256) f16_to_f32_k(const uint4* __restrict__ in, float4* __restrict__ out, size_t n8, unsigned* __restrict__ st) {
    unsigned bad = 0, mx = 0;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += (size_t) gridDim.x * blockDim.x) {
        const uint4 v = in[i];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
        float2 f[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            f[k] = __half22float2(*reinterpret_cast<const __half2*>(&w[k]));
            bad += half_nonfinite(static_cast<unsigned short>(w[k])) + half_nonfinite(static_cast<unsigned short>(w[k] >> 16));
            mx = max(mx, max(finite_mag(f[k].x), finite_mag(f[k].y)));
        }
        out[2 * i] = make_float4(f[0].x, f[0].y, f[1].x, f[1].y);
        out[2 * i + 1] = make_float4(f[2].x, f[2].y, f[3].x, f[3].y);
    }
    bad = warp_sum_u(bad);
    mx = warp_max_u(mx);
    if ((threadIdx.x & 31) == 0) {
        if (bad) atomicAdd(&st[0], bad);
        if (mx) atomicMax(&st[1], mx);
    }
}

void need_aligned(const void* p, const char* what) {
    if (reinterpret_cast<std::uintptr_t>(p) % 16 != 0) {
        std::fprintf(stderr, "flash_next: f16acc %s pointer %p is not 16-byte aligned\n", what, p);
        std::abort();
    }
}
unsigned grid_for(std::size_t n8) { return static_cast<unsigned>(n8 < 256 * 2048 ? (n8 + 255) / 256 : 2048); }
}

void f16acc_x_to_f16(const std::uint16_t* in, void* out, std::size_t n, unsigned int* st, void* stream) {
    if (n % 8 != 0) std::abort();
    need_aligned(in, "X");
    need_aligned(out, "X16");
    const std::size_t n8 = n / 8;
    bf16_to_f16_k<<<grid_for(n8), 256, 0, static_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const uint4*>(in), reinterpret_cast<uint4*>(out), n8, st);
}

void f16acc_y_to_f32(const void* in, float* out, std::size_t n, unsigned int* st, void* stream) {
    if (n % 8 != 0) std::abort();
    need_aligned(in, "Y16");
    need_aligned(out, "Y");
    const std::size_t n8 = n / 8;
    f16_to_f32_k<<<grid_for(n8), 256, 0, static_cast<cudaStream_t>(stream)>>>(reinterpret_cast<const uint4*>(in), reinterpret_cast<float4*>(out), n8, st);
}

}
