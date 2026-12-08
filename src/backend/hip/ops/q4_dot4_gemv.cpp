#include "backend/hip/ops/q4g64_gemv.h"
#include "backend/hip/ops/q4_f16_cvt.h"
#include "core/device.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <mutex>
#include <map>
#include <limits>
#include <stdexcept>
#include <vector>

namespace starlight::hip_backend::ops {

namespace {
constexpr int kQ4Group = 64;

__device__ __forceinline__ int dot4_i8(int a, int b, int c) {
    int r;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

__device__ __forceinline__ void unpack_word_u8(const std::uint32_t w, unsigned& dA, unsigned& dB) {
    const unsigned x = w ^ 0x88888888U;
    const unsigned lo = x & 0x0f0f0f0fU;
    const unsigned hi = (x >> 4) & 0x0f0f0f0fU;
    dA = (lo & 0xffU) | ((hi & 0xffU) << 8) | ((lo & 0xff00U) << 8) | ((hi & 0xff00U) << 16);
    dB = ((lo >> 16) & 0xffU) | (((hi >> 16) & 0xffU) << 8) | (((lo >> 24) & 0xffU) << 16) | (((hi >> 24) & 0xffU) << 24);
}

__device__ __forceinline__ std::uint32_t f32_bits_bf16(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return (bits >> 16) | 0x0040U;
    }
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}
}

__global__ void hadamard_quant_x_kernel(const std::uint16_t* __restrict__ x,
                                        std::int8_t* __restrict__ qa,
                                        std::uint16_t* __restrict__ sa,
                                        int* __restrict__ qsums,
                                        int k, int apply_h) {
    __shared__ float v[128];
    __shared__ float amax_sh[2];
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const std::int64_t base = static_cast<std::int64_t>(t) * k + blk * 128;

    {
        const std::uint32_t b = static_cast<std::uint32_t>(x[base + tid]) << 16;
        v[tid] = __uint_as_float(b);
    }
    if (apply_h) {
        for (int len = 1; len < 128; len <<= 1) {
        __syncthreads();
        const int base_i = (tid / (2 * len)) * (2 * len);
        const int off = tid % len;
        const float a = v[base_i + off];
        const float b = v[base_i + off + len];
        __syncthreads();
        v[base_i + off] = a + b;
        v[base_i + off + len] = a - b;
        }
    }
    __syncthreads();
    if (apply_h) v[tid] *= (1.0f / 11.3137085f);
    __syncthreads();

    const int g = tid >> 6;
    const int gi = tid & 63;
    float amax = fabsf(v[tid]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off));
    }
    __shared__ float wmax[4];
    if ((tid & 31) == 0) wmax[tid >> 5] = amax;
    __syncthreads();
    if (gi == 0) amax_sh[g] = fmaxf(wmax[g << 1], wmax[(g << 1) | 1]);
    __syncthreads();
    float sc = amax_sh[g] / 127.0f;
    if (sc <= 0.0f) sc = 1e-30f;
    {
        const __half h = __float2half_rn(sc);
        sc = __half2float(h);
        if (sc <= 0.0f) sc = 1e-30f;
    }
    int q = static_cast<int>(lrintf(v[tid] / sc));
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    qa[base + tid] = static_cast<std::int8_t>(q);
    int qsum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor(qsum, off);
    if ((tid & 31) == 0) {
        qsums[static_cast<std::int64_t>(t) * (k >> 6) * 2 + (blk * 2 + g) * 2 + ((tid >> 5) & 1)] = qsum;
    }
    if (gi == 0) {
        const __half h = __float2half_rn(sc);
        sa[static_cast<std::int64_t>(t) * (k >> 6) + blk * 2 + g] =
            *reinterpret_cast<const std::uint16_t*>(&h);
    }
}

__global__ void hadamard_quant_x_nibble_kernel(const std::uint16_t* __restrict__ x,
                                               std::uint8_t* __restrict__ qa,
                                               std::uint16_t* __restrict__ sa,
                                               int* __restrict__ qsums,
                                               int k, int apply_h) {
    __shared__ float v[128];
    __shared__ float amax_sh[2];
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const std::int64_t base = static_cast<std::int64_t>(t) * k + blk * 128;
    {
        const std::uint32_t b = static_cast<std::uint32_t>(x[base + tid]) << 16;
        v[tid] = __uint_as_float(b);
    }
    if (apply_h) {
        for (int len = 1; len < 128; len <<= 1) {
            __syncthreads();
            const int base_i = (tid / (2 * len)) * (2 * len);
            const int off = tid % len;
            const float a = v[base_i + off];
            const float b = v[base_i + off + len];
            __syncthreads();
            v[base_i + off] = a + b;
            v[base_i + off + len] = a - b;
        }
    }
    __syncthreads();
    if (apply_h) v[tid] *= (1.0f / 11.3137085f);
    __syncthreads();
    const int g = tid >> 6;
    const int gi = tid & 63;
    float amax = fabsf(v[tid]);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    __shared__ float wmax[4];
    if ((tid & 31) == 0) wmax[tid >> 5] = amax;
    __syncthreads();
    if (gi == 0) amax_sh[g] = fmaxf(wmax[g << 1], wmax[(g << 1) | 1]);
    __syncthreads();
    float sc = amax_sh[g] / 127.0f;
    if (sc <= 0.0f) sc = 1e-30f;
    { const __half h = __float2half_rn(sc); sc = __half2float(h); if (sc <= 0.0f) sc = 1e-30f; }
    int q = static_cast<int>(lrintf(v[tid] / sc));
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    const int k8 = gi >> 3, r = gi & 7;
    const int poff = (2 * k8 + (r & 1)) * 4 + (r >> 1);
    qa[base + g * 64 + poff] = static_cast<std::uint8_t>(q + 128);
    int qsum = q;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) qsum += __shfl_xor(qsum, off);
    if ((tid & 31) == 0) {
        qsums[static_cast<std::int64_t>(t) * (k >> 6) * 2 + (blk * 2 + g) * 2 + ((tid >> 5) & 1)] = qsum;
    }
    if (gi == 0) {
        const __half h = __float2half_rn(sc);
        sa[static_cast<std::int64_t>(t) * (k >> 6) + blk * 2 + g] =
            *reinterpret_cast<const std::uint16_t*>(&h);
    }
}

__global__ void hadamard_rotate_bf16_kernel(const std::uint16_t* __restrict__ x,
                                            std::uint16_t* __restrict__ y,
                                            int k) {
    __shared__ float v[128];
    const int blk = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const std::int64_t base = static_cast<std::int64_t>(t) * k + blk * 128;
    {
        const std::uint32_t b = static_cast<std::uint32_t>(x[base + tid]) << 16;
        v[tid] = __uint_as_float(b);
    }
    for (int len = 1; len < 128; len <<= 1) {
        __syncthreads();
        const int bi = (tid / (2 * len)) * (2 * len);
        const int off = tid % len;
        const float a = v[bi + off];
        const float b = v[bi + off + len];
        __syncthreads();
        v[bi + off] = a + b;
        v[bi + off + len] = a - b;
    }
    __syncthreads();
    v[tid] *= (1.0f / 11.3137085f);
    __syncthreads();
    const std::uint32_t bits = f32_bits_bf16(v[tid]);
    y[base + tid] = static_cast<std::uint16_t>(bits);
}

__global__ void hadamard_rotate_fp16_kernel(const std::uint16_t* __restrict__ x,
                                            std::uint16_t* __restrict__ y, int k) {
    __shared__ float v[128];
    const int blk = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const std::int64_t base = static_cast<std::int64_t>(t) * k + blk * 128;
    v[tid] = __uint_as_float(static_cast<std::uint32_t>(x[base + tid]) << 16);
    for (int len = 1; len < 128; len <<= 1) {
        __syncthreads();
        const int bi = (tid / (2 * len)) * (2 * len), off = tid % len;
        const float a = v[bi + off], b = v[bi + off + len];
        __syncthreads();
        v[bi + off] = a + b; v[bi + off + len] = a - b;
    }
    __syncthreads();
    v[tid] *= (1.0f / 11.3137085f);
    __syncthreads();
    const __half h = __float2half_rn(v[tid]);
    y[base + tid] = *reinterpret_cast<const std::uint16_t*>(&h);
}

__global__ void bf16_to_fp16_kernel(const std::uint16_t* __restrict__ x,
                                    std::uint16_t* __restrict__ y, std::int64_t n) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float v = __uint_as_float(static_cast<std::uint32_t>(x[i]) << 16);
        const __half h = __float2half_rn(v);
        y[i] = *reinterpret_cast<const std::uint16_t*>(&h);
    }
}

typedef _Float16 hv2 __attribute__((ext_vector_type(2)));
__device__ __forceinline__ float fdot2(std::uint32_t a, std::uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(hv2, a), __builtin_bit_cast(hv2, b), c, false);
}

__global__ void hadamard_rotate_fp16_nibble_kernel(const std::uint16_t* __restrict__ x,
                                                   std::uint16_t* __restrict__ y,
                                                   int k, int apply_h) {
    __shared__ float v[128];
    const int blk = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const std::int64_t base = static_cast<std::int64_t>(t) * k + blk * 128;
    v[tid] = __uint_as_float(static_cast<std::uint32_t>(x[base + tid]) << 16);
    if (apply_h) {
        for (int len = 1; len < 128; len <<= 1) {
            __syncthreads();
            const int bi = (tid / (2 * len)) * (2 * len), off = tid % len;
            const float a = v[bi + off], b = v[bi + off + len];
            __syncthreads();
            v[bi + off] = a + b; v[bi + off + len] = a - b;
        }
        __syncthreads();
        v[tid] *= (1.0f / 11.3137085f);
    }
    __syncthreads();
    const int g = tid >> 6, gi = tid & 63;
    const int k8 = gi >> 3, r = gi & 7;
    const int poff = (2 * k8 + (r & 1)) * 4 + (r >> 1);
    const __half h = __float2half_rn(v[tid]);
    y[base + g * 64 + poff] = *reinterpret_cast<const std::uint16_t*>(&h);
}

template <int kTokens>
__launch_bounds__(128, 4) __global__ void q4_fdot2_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const std::uint16_t* __restrict__ xh,
    std::uint16_t* __restrict__ out,
    int n, int k, int tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5, lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int row = row0 + (lane & 15), half = lane >> 4;
    const int groups = k / kQ4Group;
    const int kdw = k / 2;
    const std::uint32_t* xh_dw = reinterpret_cast<const std::uint32_t*>(xh);
    const std::uint8_t* row_q =
        qdata + static_cast<std::int64_t>(row) * groups * 32 + half * 16;
    const std::uint16_t* row_s = scales + static_cast<std::int64_t>(row) * groups;

    __shared__ __half tab[16];
    __shared__ std::uint32_t xlds[4][kTokens][32];
    if (tid < 16) tab[tid] = __float2half(static_cast<float>((tid ^ 8) - 8));

    float acc[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) acc[t] = 0.f;

    for (int g0 = 0; g0 < groups; g0 += 4) {
        for (int i = tid; i < 4 * kTokens * 32; i += 128) {
            const int gg = i / (kTokens * 32), rem = i % (kTokens * 32);
            const int t = rem / 32, d = rem % 32, g = g0 + gg;
            xlds[gg][t][d] = (g < groups)
                ? xh_dw[static_cast<std::int64_t>(g) * 32 + static_cast<std::int64_t>(t) * kdw + d]
                : 0u;
        }
        __syncthreads();
        const int g = g0 + wave;
        if (g < groups) {
            const std::uint32_t* wq = reinterpret_cast<const std::uint32_t*>(
                row_q + static_cast<std::int64_t>(g) * 32);
            const unsigned ww[4] = {wq[0], wq[1], wq[2], wq[3]};
            std::uint32_t wd[16];
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const unsigned x = ww[kk];
                const __half2 l01 = __halves2half2(tab[(x >> 0) & 0xf], tab[(x >> 8) & 0xf]);
                const __half2 l23 = __halves2half2(tab[(x >> 16) & 0xf], tab[(x >> 24) & 0xf]);
                const __half2 h01 = __halves2half2(tab[(x >> 4) & 0xf], tab[(x >> 12) & 0xf]);
                const __half2 h23 = __halves2half2(tab[(x >> 20) & 0xf], tab[(x >> 28) & 0xf]);
                wd[kk * 4 + 0] = *reinterpret_cast<const std::uint32_t*>(&l01);
                wd[kk * 4 + 1] = *reinterpret_cast<const std::uint32_t*>(&l23);
                wd[kk * 4 + 2] = *reinterpret_cast<const std::uint32_t*>(&h01);
                wd[kk * 4 + 3] = *reinterpret_cast<const std::uint32_t*>(&h23);
            }
            const float sw = __half2float(*reinterpret_cast<const __half*>(row_s + g));
#pragma unroll
            for (int t = 0; t < kTokens; ++t) {
                float a = 0.f;
#pragma unroll
                for (int j = 0; j < 16; ++j)
                    a = fdot2(wd[j], xlds[wave][t][half * 16 + j], a);
                acc[t] += sw * a;
            }
        }
        __syncthreads();
    }

    __shared__ float red[4][32 * kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) red[wave][lane * kTokens + t] = acc[t];
    __syncthreads();
    for (int e = tid; e < 16 * kTokens; e += 128) {
        const int t = e % kTokens, r = e / kTokens;
        float v = 0.f;
#pragma unroll
        for (int w_ = 0; w_ < 4; ++w_) v += red[w_][r * kTokens + t] + red[w_][(r + 16) * kTokens + t];
        if (t < tokens && t < kTokens) {
            const std::uint32_t b = f32_bits_bf16(v);
            out[static_cast<std::int64_t>(t) * n + row0 + r] = static_cast<std::uint16_t>(b);
        }
    }
}

template <int kTokens>
__launch_bounds__(128, 4) __global__ void q4_dot4_split_lds_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const std::int8_t* __restrict__ qa,
    const std::uint16_t* __restrict__ sa,
    const int* __restrict__ qsums,
    std::uint16_t* __restrict__ out,
    int n, int k, int tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int row = row0 + (lane & 15);
    const int half = lane >> 4;
    const int groups = k / kQ4Group;
    const int kdw = k / 4;
    const std::uint32_t* qa_dw = reinterpret_cast<const std::uint32_t*>(qa);
    const std::uint8_t* row_q =
        qdata + static_cast<std::int64_t>(row) * groups * 32 + half * 16;
    const std::uint16_t* row_s = scales + static_cast<std::int64_t>(row) * groups;

    __shared__ std::uint32_t xlds[4][kTokens][16];
    __shared__ int qslds[4][kTokens][2];
    __shared__ float salds[4][kTokens];

    float acc[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) acc[t] = 0.f;

    for (int g0 = 0; g0 < groups; g0 += 4) {
        for (int i = tid; i < 4 * kTokens * 16; i += 128) {
            const int gg = i / (kTokens * 16);
            const int rem = i % (kTokens * 16);
            const int t = rem / 16, d = rem % 16;
            const int g = g0 + gg;
            xlds[gg][t][d] = (g < groups)
                ? qa_dw[static_cast<std::int64_t>(g) * 16 + static_cast<std::int64_t>(t) * kdw + d]
                : 0u;
        }
        for (int i = tid; i < 4 * kTokens; i += 128) {
            const int gg = i / kTokens, t = i % kTokens;
            const int g = g0 + gg;
            if (g < groups) {
                qslds[gg][t][0] = qsums[static_cast<std::int64_t>(t) * (k >> 6) * 2 + g * 2 + 0];
                qslds[gg][t][1] = qsums[static_cast<std::int64_t>(t) * (k >> 6) * 2 + g * 2 + 1];
                salds[gg][t] = __half2float(*reinterpret_cast<const __half*>(
                    sa + static_cast<std::int64_t>(t) * (k >> 6) + g));
            } else { qslds[gg][t][0] = 0; qslds[gg][t][1] = 0; salds[gg][t] = 0.f; }
        }
        __syncthreads();
        const int g = g0 + wave;
        if (g < groups) {
            const std::uint32_t* wq = reinterpret_cast<const std::uint32_t*>(
                row_q + static_cast<std::int64_t>(g) * 32);
            const unsigned w0 = wq[0], w1 = wq[1], w2 = wq[2], w3 = wq[3];
            unsigned dA0, dB0, dA1, dB1, dA2, dB2, dA3, dB3;
            unpack_word_u8(w0, dA0, dB0);
            unpack_word_u8(w1, dA1, dB1);
            unpack_word_u8(w2, dA2, dB2);
            unpack_word_u8(w3, dA3, dB3);
            const float sw = __half2float(*reinterpret_cast<const __half*>(row_s + g));
            const unsigned ones = 0x01010101U;
            int wusum = dot4_i8(static_cast<int>(dA0), static_cast<int>(ones), 0);
            wusum = dot4_i8(static_cast<int>(dB0), static_cast<int>(ones), wusum);
            wusum = dot4_i8(static_cast<int>(dA1), static_cast<int>(ones), wusum);
            wusum = dot4_i8(static_cast<int>(dB1), static_cast<int>(ones), wusum);
            wusum = dot4_i8(static_cast<int>(dA2), static_cast<int>(ones), wusum);
            wusum = dot4_i8(static_cast<int>(dB2), static_cast<int>(ones), wusum);
            wusum = dot4_i8(static_cast<int>(dA3), static_cast<int>(ones), wusum);
            wusum = dot4_i8(static_cast<int>(dB3), static_cast<int>(ones), wusum);
#pragma unroll
            for (int t = 0; t < kTokens; ++t) {
                const std::uint32_t* xw = &xlds[wave][t][half * 8];
                const unsigned au0 = xw[0] ^ 0x80808080U, au1 = xw[1] ^ 0x80808080U;
                const unsigned au2 = xw[2] ^ 0x80808080U, au3 = xw[3] ^ 0x80808080U;
                const unsigned au4 = xw[4] ^ 0x80808080U, au5 = xw[5] ^ 0x80808080U;
                const unsigned au6 = xw[6] ^ 0x80808080U, au7 = xw[7] ^ 0x80808080U;
                int p = dot4_i8(static_cast<int>(dA0), static_cast<int>(au0), 0);
                p = dot4_i8(static_cast<int>(dB0), static_cast<int>(au1), p);
                p = dot4_i8(static_cast<int>(dA1), static_cast<int>(au2), p);
                p = dot4_i8(static_cast<int>(dB1), static_cast<int>(au3), p);
                p = dot4_i8(static_cast<int>(dA2), static_cast<int>(au4), p);
                p = dot4_i8(static_cast<int>(dB2), static_cast<int>(au5), p);
                p = dot4_i8(static_cast<int>(dA3), static_cast<int>(au6), p);
                p = dot4_i8(static_cast<int>(dB3), static_cast<int>(au7), p);
                const int qs = qslds[wave][t][half];
                const float s_at = salds[wave][t];
                const int p_true = p - 128 * (wusum - 256) - 8 * qs - 32768;
                acc[t] += sw * s_at * static_cast<float>(p_true);
            }
        }
        __syncthreads();
    }

    __shared__ float red[4][32 * kTokens];
    static_assert(kTokens <= 16, "shared fold sized for T<=16");
#pragma unroll
    for (int t = 0; t < kTokens; ++t) red[wave][lane * kTokens + t] = acc[t];
    __syncthreads();
    for (int e = tid; e < 16 * kTokens; e += 128) {
        const int t = e % kTokens;
        const int r = e / kTokens;
        float v = 0.f;
#pragma unroll
        for (int w_ = 0; w_ < 4; ++w_) {
            v += red[w_][r * kTokens + t] + red[w_][(r + 16) * kTokens + t];
        }
        if (t < tokens && t < kTokens) {
            const std::uint32_t b = f32_bits_bf16(v);
            out[static_cast<std::int64_t>(t) * n + row0 + r] = static_cast<std::uint16_t>(b);
        }
    }
}

template <int kTokens>
__launch_bounds__(128, 4) __global__ void q4_dot4_stream_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const std::int8_t* __restrict__ qa,
    const std::uint16_t* __restrict__ sa,
    const int* __restrict__ qsums,
    std::uint16_t* __restrict__ out,
    int n, int k, int tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int half = lane >> 4;
    const int groups = k / kQ4Group;
    const int kdw = k / 4;
    const int ntiles = n / 16;
    const std::uint32_t* qa_dw = reinterpret_cast<const std::uint32_t*>(qa);

    __shared__ std::uint32_t xlds[4][kTokens][16];
    __shared__ int qslds[4][kTokens][2];
    __shared__ float salds[4][kTokens];
    __shared__ float red[4][32 * kTokens];

    for (int tile = static_cast<int>(blockIdx.x); tile < ntiles; tile += static_cast<int>(gridDim.x)) {
        const int row0 = tile * 16;
        const int row = row0 + (lane & 15);
        const std::uint8_t* row_q =
            qdata + static_cast<std::int64_t>(row) * groups * 32 + half * 16;
        const std::uint16_t* row_s = scales + static_cast<std::int64_t>(row) * groups;
        float acc[kTokens];
#pragma unroll
        for (int t = 0; t < kTokens; ++t) acc[t] = 0.f;

        for (int g0 = 0; g0 < groups; g0 += 4) {
            for (int i = tid; i < 4 * kTokens * 16; i += 128) {
                const int gg = i / (kTokens * 16);
                const int rem = i % (kTokens * 16);
                const int t = rem / 16, d = rem % 16;
                const int g = g0 + gg;
                xlds[gg][t][d] = (g < groups)
                    ? qa_dw[static_cast<std::int64_t>(g) * 16 + static_cast<std::int64_t>(t) * kdw + d]
                    : 0u;
            }
            for (int i = tid; i < 4 * kTokens; i += 128) {
                const int gg = i / kTokens, t = i % kTokens;
                const int g = g0 + gg;
                if (g < groups) {
                    qslds[gg][t][0] = qsums[static_cast<std::int64_t>(t) * (k >> 6) * 2 + g * 2 + 0];
                    qslds[gg][t][1] = qsums[static_cast<std::int64_t>(t) * (k >> 6) * 2 + g * 2 + 1];
                    salds[gg][t] = __half2float(*reinterpret_cast<const __half*>(
                        sa + static_cast<std::int64_t>(t) * (k >> 6) + g));
                } else { qslds[gg][t][0] = 0; qslds[gg][t][1] = 0; salds[gg][t] = 0.f; }
            }
            __syncthreads();
            const int g = g0 + wave;
            if (g < groups) {
                typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
                const u32x4 wv = __builtin_nontemporal_load(
                    reinterpret_cast<const u32x4*>(row_q + static_cast<std::int64_t>(g) * 32));
                unsigned dA0, dB0, dA1, dB1, dA2, dB2, dA3, dB3;
                unpack_word_u8(wv[0], dA0, dB0);
                unpack_word_u8(wv[1], dA1, dB1);
                unpack_word_u8(wv[2], dA2, dB2);
                unpack_word_u8(wv[3], dA3, dB3);
                const float sw = __half2float(*reinterpret_cast<const __half*>(row_s + g));
                const unsigned ones = 0x01010101U;
                int wusum = dot4_i8(static_cast<int>(dA0), static_cast<int>(ones), 0);
                wusum = dot4_i8(static_cast<int>(dB0), static_cast<int>(ones), wusum);
                wusum = dot4_i8(static_cast<int>(dA1), static_cast<int>(ones), wusum);
                wusum = dot4_i8(static_cast<int>(dB1), static_cast<int>(ones), wusum);
                wusum = dot4_i8(static_cast<int>(dA2), static_cast<int>(ones), wusum);
                wusum = dot4_i8(static_cast<int>(dB2), static_cast<int>(ones), wusum);
                wusum = dot4_i8(static_cast<int>(dA3), static_cast<int>(ones), wusum);
                wusum = dot4_i8(static_cast<int>(dB3), static_cast<int>(ones), wusum);
#pragma unroll
                for (int t = 0; t < kTokens; ++t) {
                    const std::uint32_t* xw = &xlds[wave][t][half * 8];
                    const unsigned au0 = xw[0] ^ 0x80808080U, au1 = xw[1] ^ 0x80808080U;
                    const unsigned au2 = xw[2] ^ 0x80808080U, au3 = xw[3] ^ 0x80808080U;
                    const unsigned au4 = xw[4] ^ 0x80808080U, au5 = xw[5] ^ 0x80808080U;
                    const unsigned au6 = xw[6] ^ 0x80808080U, au7 = xw[7] ^ 0x80808080U;
                    int p = dot4_i8(static_cast<int>(dA0), static_cast<int>(au0), 0);
                    p = dot4_i8(static_cast<int>(dB0), static_cast<int>(au1), p);
                    p = dot4_i8(static_cast<int>(dA1), static_cast<int>(au2), p);
                    p = dot4_i8(static_cast<int>(dB1), static_cast<int>(au3), p);
                    p = dot4_i8(static_cast<int>(dA2), static_cast<int>(au4), p);
                    p = dot4_i8(static_cast<int>(dB2), static_cast<int>(au5), p);
                    p = dot4_i8(static_cast<int>(dA3), static_cast<int>(au6), p);
                    p = dot4_i8(static_cast<int>(dB3), static_cast<int>(au7), p);
                    const int qs = qslds[wave][t][half];
                    const float s_at = salds[wave][t];
                    const int p_true = p - 128 * (wusum - 256) - 8 * qs - 32768;
                    acc[t] += sw * s_at * static_cast<float>(p_true);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (int t = 0; t < kTokens; ++t) red[wave][lane * kTokens + t] = acc[t];
        __syncthreads();
        for (int e = tid; e < 16 * kTokens; e += 128) {
            const int t = e % kTokens;
            const int r = e / kTokens;
            float v = 0.f;
#pragma unroll
            for (int w_ = 0; w_ < 4; ++w_) {
                v += red[w_][r * kTokens + t] + red[w_][(r + 16) * kTokens + t];
            }
            if (t < tokens && t < kTokens) {
                const std::uint32_t b = f32_bits_bf16(v);
                out[static_cast<std::int64_t>(t) * n + row0 + r] = static_cast<std::uint16_t>(b);
            }
        }
        __syncthreads();
    }
}

template <int kTokens, bool kNT = false>
__launch_bounds__(128, 4) __global__ void q4_dot4_nibble_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const std::uint8_t* __restrict__ qa,
    const std::uint16_t* __restrict__ sa,
    const int* __restrict__ qsums,
    std::uint16_t* __restrict__ out,
    int n, int k, int tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int row = row0 + (lane & 15);
    const int half = lane >> 4;
    const int groups = k / kQ4Group;
    const int kdw = k / 4;
    const std::uint32_t* qa_dw = reinterpret_cast<const std::uint32_t*>(qa);
    const std::uint8_t* row_q =
        qdata + static_cast<std::int64_t>(row) * groups * 32 + half * 16;
    const std::uint16_t* row_s = scales + static_cast<std::int64_t>(row) * groups;

    __shared__ std::uint32_t xlds[4][kTokens][16];
    __shared__ int qslds[4][kTokens][2];
    __shared__ float salds[4][kTokens];

    float acc[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) acc[t] = 0.f;

    for (int g0 = 0; g0 < groups; g0 += 4) {
        for (int i = tid; i < 4 * kTokens * 16; i += 128) {
            const int gg = i / (kTokens * 16);
            const int rem = i % (kTokens * 16);
            const int t = rem / 16, d = rem % 16;
            const int g = g0 + gg;
            xlds[gg][t][d] = (g < groups)
                ? qa_dw[static_cast<std::int64_t>(g) * 16 + static_cast<std::int64_t>(t) * kdw + d]
                : 0u;
        }
        for (int i = tid; i < 4 * kTokens; i += 128) {
            const int gg = i / kTokens, t = i % kTokens;
            const int g = g0 + gg;
            if (g < groups) {
                qslds[gg][t][0] = qsums[static_cast<std::int64_t>(t) * (k >> 6) * 2 + g * 2 + 0];
                qslds[gg][t][1] = qsums[static_cast<std::int64_t>(t) * (k >> 6) * 2 + g * 2 + 1];
                salds[gg][t] = __half2float(*reinterpret_cast<const __half*>(
                    sa + static_cast<std::int64_t>(t) * (k >> 6) + g));
            } else { qslds[gg][t][0] = 0; qslds[gg][t][1] = 0; salds[gg][t] = 0.f; }
        }
        __syncthreads();
        const int g = g0 + wave;
        if (g < groups) {
            const std::uint32_t* wq = reinterpret_cast<const std::uint32_t*>(
                row_q + static_cast<std::int64_t>(g) * 32);
            unsigned ww[4];
            if (kNT) {
                typedef unsigned int u32x4 __attribute__((ext_vector_type(4)));
                const u32x4 wv = __builtin_nontemporal_load(
                    reinterpret_cast<const u32x4*>(row_q + static_cast<std::int64_t>(g) * 32));
                ww[0] = wv[0]; ww[1] = wv[1]; ww[2] = wv[2]; ww[3] = wv[3];
            } else {
                ww[0] = wq[0]; ww[1] = wq[1]; ww[2] = wq[2]; ww[3] = wq[3];
            }
            const float sw = __half2float(*reinterpret_cast<const __half*>(row_s + g));
            const unsigned ones = 0x01010101U;
            unsigned lo[4], hi[4];
            int wusum = 0;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const unsigned x = ww[kk] ^ 0x88888888U;
                lo[kk] = x & 0x0f0f0f0fU;
                hi[kk] = (x >> 4) & 0x0f0f0f0fU;
                wusum = dot4_i8(static_cast<int>(lo[kk]), static_cast<int>(ones), wusum);
                wusum = dot4_i8(static_cast<int>(hi[kk]), static_cast<int>(ones), wusum);
            }
#pragma unroll
            for (int t = 0; t < kTokens; ++t) {
                int p = 0;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ad = (half * 4 + kk) * 2;
                    p = dot4_i8(static_cast<int>(lo[kk]), static_cast<int>(xlds[wave][t][ad]), p);
                    p = dot4_i8(static_cast<int>(hi[kk]), static_cast<int>(xlds[wave][t][ad + 1]), p);
                }
                const int qs = qslds[wave][t][half];
                const float s_at = salds[wave][t];
                const int p_true = p - 128 * (wusum - 256) - 8 * qs - 32768;
                acc[t] += sw * s_at * static_cast<float>(p_true);
            }
        }
        __syncthreads();
    }

    __shared__ float red[4][32 * kTokens];
    static_assert(kTokens <= 16, "shared fold sized for T<=16");
#pragma unroll
    for (int t = 0; t < kTokens; ++t) red[wave][lane * kTokens + t] = acc[t];
    __syncthreads();
    for (int e = tid; e < 16 * kTokens; e += 128) {
        const int t = e % kTokens;
        const int r = e / kTokens;
        float v = 0.f;
#pragma unroll
        for (int w_ = 0; w_ < 4; ++w_) {
            v += red[w_][r * kTokens + t] + red[w_][(r + 16) * kTokens + t];
        }
        if (t < tokens && t < kTokens) {
            const std::uint32_t b = f32_bits_bf16(v);
            out[static_cast<std::int64_t>(t) * n + row0 + r] = static_cast<std::uint16_t>(b);
        }
    }
}

template <int kTokens>
__launch_bounds__(128, 4) __global__ void q4_dot4_split_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const std::int8_t* __restrict__ qa,
    const std::uint16_t* __restrict__ sa,
    const int* __restrict__ qsums,
    std::uint16_t* __restrict__ out,
    int n, int k, int tokens) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int row = row0 + (lane & 15);
    const int half = lane >> 4;

    const int groups = k / kQ4Group;
    const std::uint8_t* row_q =
        qdata + static_cast<std::int64_t>(row) * groups * 32 + half * 16;
    const std::uint16_t* row_s = scales + static_cast<std::int64_t>(row) * groups;

    float acc[kTokens];
#pragma unroll
    for (int t = 0; t < kTokens; ++t) acc[t] = 0.f;

    for (int g = wave; g < groups; g += 4) {
        const std::uint32_t* wq = reinterpret_cast<const std::uint32_t*>(
            row_q + static_cast<std::int64_t>(g) * 32);
        const unsigned w0 = wq[0], w1 = wq[1], w2 = wq[2], w3 = wq[3];
        unsigned dA0, dB0, dA1, dB1, dA2, dB2, dA3, dB3;
        unpack_word_u8(w0, dA0, dB0);
        unpack_word_u8(w1, dA1, dB1);
        unpack_word_u8(w2, dA2, dB2);
        unpack_word_u8(w3, dA3, dB3);
        const float sw = __half2float(*reinterpret_cast<const __half*>(row_s + g));
        const std::int8_t* xrow = qa + static_cast<std::int64_t>(g) * 64 + half * 32;

        const unsigned ones = 0x01010101U;
        int wusum = dot4_i8(static_cast<int>(dA0), static_cast<int>(ones), 0);
        wusum = dot4_i8(static_cast<int>(dB0), static_cast<int>(ones), wusum);
        wusum = dot4_i8(static_cast<int>(dA1), static_cast<int>(ones), wusum);
        wusum = dot4_i8(static_cast<int>(dB1), static_cast<int>(ones), wusum);
        wusum = dot4_i8(static_cast<int>(dA2), static_cast<int>(ones), wusum);
        wusum = dot4_i8(static_cast<int>(dB2), static_cast<int>(ones), wusum);
        wusum = dot4_i8(static_cast<int>(dA3), static_cast<int>(ones), wusum);
        wusum = dot4_i8(static_cast<int>(dB3), static_cast<int>(ones), wusum);
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
            const std::uint32_t* xw = reinterpret_cast<const std::uint32_t*>(
                xrow + static_cast<std::int64_t>(t) * k);
            const float s_at = __half2float(*reinterpret_cast<const __half*>(
                sa + static_cast<std::int64_t>(t) * (k >> 6) + g));
            const unsigned au0 = xw[0] ^ 0x80808080U, au1 = xw[1] ^ 0x80808080U;
            const unsigned au2 = xw[2] ^ 0x80808080U, au3 = xw[3] ^ 0x80808080U;
            const unsigned au4 = xw[4] ^ 0x80808080U, au5 = xw[5] ^ 0x80808080U;
            const unsigned au6 = xw[6] ^ 0x80808080U, au7 = xw[7] ^ 0x80808080U;
            int p = dot4_i8(static_cast<int>(dA0), static_cast<int>(au0), 0);
            p = dot4_i8(static_cast<int>(dB0), static_cast<int>(au1), p);
            p = dot4_i8(static_cast<int>(dA1), static_cast<int>(au2), p);
            p = dot4_i8(static_cast<int>(dB1), static_cast<int>(au3), p);
            p = dot4_i8(static_cast<int>(dA2), static_cast<int>(au4), p);
            p = dot4_i8(static_cast<int>(dB2), static_cast<int>(au5), p);
            p = dot4_i8(static_cast<int>(dA3), static_cast<int>(au6), p);
            p = dot4_i8(static_cast<int>(dB3), static_cast<int>(au7), p);
            const int qs = qsums[static_cast<std::int64_t>(t) * (k >> 6) * 2 + g * 2 + half];
            const int p_true = p - 128 * (wusum - 256) - 8 * qs - 32768;
            acc[t] += sw * s_at * static_cast<float>(p_true);
        }
    }

    __shared__ float red[4][32 * kTokens];
    static_assert(kTokens <= 16, "shared fold sized for T<=16");
#pragma unroll
    for (int t = 0; t < kTokens; ++t) red[wave][lane * kTokens + t] = acc[t];
    __syncthreads();
    for (int e = tid; e < 16 * kTokens; e += 128) {
        const int t = e % kTokens;
        const int r = e / kTokens;
        float v = 0.f;
#pragma unroll
        for (int w_ = 0; w_ < 4; ++w_) {
            v += red[w_][r * kTokens + t] + red[w_][(r + 16) * kTokens + t];
        }
        if (t < tokens && t < kTokens) {
            const std::uint32_t b = f32_bits_bf16(v);
            out[static_cast<std::int64_t>(t) * n + row0 + r] =
                static_cast<std::uint16_t>(b);
        }
    }
}

struct QaScratch {
    std::int8_t* qa;
    std::uint16_t* sa;
    int* qsums;
    std::int64_t bytes;
};

static QaScratch qa_scratch(std::int64_t need_qa, std::int64_t need_sa, std::int64_t need_qsums) {
    static std::int8_t* qa = nullptr;
    static std::uint16_t* sa = nullptr;
    static int* qsums = nullptr;
    static std::int64_t cap_qa = 0, cap_sa = 0, cap_qsums = 0;
    QaScratch s{nullptr, nullptr, nullptr, 0};
    if (need_qa > cap_qa) {
        if (qa) hipFree(qa);
        cap_qa = need_qa * 2 + (1 << 20);
        if (hipMalloc(&qa, cap_qa) != hipSuccess) { cap_qa = 0; return s; }
    }
    if (need_sa > cap_sa) {
        if (sa) hipFree(sa);
        cap_sa = need_sa * 2 + (1 << 16);
        if (hipMalloc(&sa, cap_sa) != hipSuccess) { cap_sa = 0; return s; }
    }
    if (need_qsums > cap_qsums) {
        if (qsums) hipFree(qsums);
        cap_qsums = need_qsums * 2 + (1 << 16);
        if (hipMalloc(&qsums, cap_qsums) != hipSuccess) { cap_qsums = 0; return s; }
    }
    s.qa = qa;
    s.sa = sa;
    s.qsums = qsums;
    return s;
}

void q4_dot4_gemv_batch_h(const std::uint8_t* qdata, const std::uint16_t* scales,
                          const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                          hipStream_t stream, int apply_h) {
    const std::int64_t elems = static_cast<std::int64_t>(tokens) * k;
    const std::int64_t ngroups = static_cast<std::int64_t>(tokens) * (k >> 6);
    const QaScratch s = qa_scratch(elems, ngroups * 2, ngroups * 2 * sizeof(int));
    STARLIGHT_HIP_CHECK(s.qa != nullptr ? hipSuccess : hipErrorOutOfMemory);
    hipLaunchKernelGGL(hadamard_quant_x_kernel,
                       dim3(static_cast<unsigned>(k / 128), static_cast<unsigned>(tokens)),
                       dim3(128), 0, stream,
                       reinterpret_cast<const std::uint16_t*>(x_bf16), s.qa, s.sa, s.qsums, k, apply_h);
    STARLIGHT_HIP_CHECK(hipGetLastError());

#define Q4_DOT4_CASE(TT) case TT: hipLaunchKernelGGL((q4_dot4_split_kernel<TT>), dim3(n / 16), dim3(128), 0, stream, \
                               qdata, scales, s.qa, s.sa, s.qsums, \
                               reinterpret_cast<std::uint16_t*>(out_bf16), n, k, tokens); break;
#define Q4_DOT4_LDS_CASE(TT) case TT: hipLaunchKernelGGL((q4_dot4_split_lds_kernel<TT>), dim3(n / 16), dim3(128), 0, stream, \
                               qdata, scales, s.qa, s.sa, s.qsums, \
                               reinterpret_cast<std::uint16_t*>(out_bf16), n, k, tokens); break;
    switch (tokens) {
    Q4_DOT4_CASE(1) Q4_DOT4_CASE(2) Q4_DOT4_CASE(3)
    Q4_DOT4_LDS_CASE(4) Q4_DOT4_LDS_CASE(5) Q4_DOT4_LDS_CASE(6) Q4_DOT4_LDS_CASE(7)
    Q4_DOT4_LDS_CASE(8) Q4_DOT4_LDS_CASE(9) Q4_DOT4_LDS_CASE(10) Q4_DOT4_LDS_CASE(11)
    Q4_DOT4_LDS_CASE(12) Q4_DOT4_LDS_CASE(13) Q4_DOT4_LDS_CASE(14) Q4_DOT4_LDS_CASE(15)
    Q4_DOT4_LDS_CASE(16)
    default: throw std::invalid_argument("q4_dot4_gemv_batch: tokens must be 1..16");
    }
#undef Q4_DOT4_CASE
#undef Q4_DOT4_LDS_CASE
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

void q4_dot4_gemv_batch(const std::uint8_t* qdata, const std::uint16_t* scales,
                        const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                        hipStream_t stream) {
    q4_dot4_gemv_batch_h(qdata, scales, x_bf16, out_bf16, n, k, tokens, stream, 1);
}

void q4_dot4_gemv_stream_h(const std::uint8_t* qdata, const std::uint16_t* scales,
                           const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                           hipStream_t stream, int apply_h) {
    const std::int64_t elems = static_cast<std::int64_t>(tokens) * k;
    const std::int64_t ngroups = static_cast<std::int64_t>(tokens) * (k >> 6);
    const QaScratch s = qa_scratch(elems, ngroups * 2, ngroups * 2 * sizeof(int));
    STARLIGHT_HIP_CHECK(s.qa != nullptr ? hipSuccess : hipErrorOutOfMemory);
    hipLaunchKernelGGL(hadamard_quant_x_kernel,
                       dim3(static_cast<unsigned>(k / 128), static_cast<unsigned>(tokens)),
                       dim3(128), 0, stream,
                       reinterpret_cast<const std::uint16_t*>(x_bf16), s.qa, s.sa, s.qsums, k, apply_h);
    STARLIGHT_HIP_CHECK(hipGetLastError());

    static const int grid = [] {
        int dev = 0; hipGetDevice(&dev);
        int ncu = 0; hipDeviceGetAttribute(&ncu, hipDeviceAttributeMultiprocessorCount, dev);
        int bpc = 0;
        hipOccupancyMaxActiveBlocksPerMultiprocessor(&bpc, q4_dot4_stream_kernel<16>, 128, 0);
        if (bpc < 1) bpc = 1;
        return ncu * bpc;
    }();
    const int ntiles = n / 16;
    const unsigned g = static_cast<unsigned>(grid < ntiles ? grid : ntiles);
#define Q4_DOT4_STREAM_CASE(TT) case TT: hipLaunchKernelGGL((q4_dot4_stream_kernel<TT>), dim3(g), dim3(128), 0, stream, \
                               qdata, scales, s.qa, s.sa, s.qsums, \
                               reinterpret_cast<std::uint16_t*>(out_bf16), n, k, tokens); break;
    switch (tokens) {
    Q4_DOT4_STREAM_CASE(1) Q4_DOT4_STREAM_CASE(2) Q4_DOT4_STREAM_CASE(3) Q4_DOT4_STREAM_CASE(4)
    Q4_DOT4_STREAM_CASE(5) Q4_DOT4_STREAM_CASE(6) Q4_DOT4_STREAM_CASE(7) Q4_DOT4_STREAM_CASE(8)
    Q4_DOT4_STREAM_CASE(9) Q4_DOT4_STREAM_CASE(10) Q4_DOT4_STREAM_CASE(11) Q4_DOT4_STREAM_CASE(12)
    Q4_DOT4_STREAM_CASE(13) Q4_DOT4_STREAM_CASE(14) Q4_DOT4_STREAM_CASE(15) Q4_DOT4_STREAM_CASE(16)
    default: throw std::invalid_argument("q4_dot4_gemv_stream: tokens must be 1..16");
    }
#undef Q4_DOT4_STREAM_CASE
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

void q4_dot4_gemv_nibble_h(const std::uint8_t* qdata, const std::uint16_t* scales,
                           const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                           hipStream_t stream, int apply_h, int nt) {
    const std::int64_t elems = static_cast<std::int64_t>(tokens) * k;
    const std::int64_t ngroups = static_cast<std::int64_t>(tokens) * (k >> 6);
    const QaScratch s = qa_scratch(elems, ngroups * 2, ngroups * 2 * sizeof(int));
    STARLIGHT_HIP_CHECK(s.qa != nullptr ? hipSuccess : hipErrorOutOfMemory);
    hipLaunchKernelGGL(hadamard_quant_x_nibble_kernel,
                       dim3(static_cast<unsigned>(k / 128), static_cast<unsigned>(tokens)),
                       dim3(128), 0, stream,
                       reinterpret_cast<const std::uint16_t*>(x_bf16),
                       reinterpret_cast<std::uint8_t*>(s.qa), s.sa, s.qsums, k, apply_h);
    STARLIGHT_HIP_CHECK(hipGetLastError());
#define Q4_DOT4_NIB_CASE(TT, NT) case TT: hipLaunchKernelGGL((q4_dot4_nibble_kernel<TT, NT>), dim3(n / 16), dim3(128), 0, stream, \
                               qdata, scales, reinterpret_cast<const std::uint8_t*>(s.qa), s.sa, s.qsums, \
                               reinterpret_cast<std::uint16_t*>(out_bf16), n, k, tokens); break;
    if (nt) {
        switch (tokens) {
        Q4_DOT4_NIB_CASE(1, true) Q4_DOT4_NIB_CASE(2, true) Q4_DOT4_NIB_CASE(3, true) Q4_DOT4_NIB_CASE(4, true)
        Q4_DOT4_NIB_CASE(5, true) Q4_DOT4_NIB_CASE(6, true) Q4_DOT4_NIB_CASE(7, true) Q4_DOT4_NIB_CASE(8, true)
        Q4_DOT4_NIB_CASE(9, true) Q4_DOT4_NIB_CASE(10, true) Q4_DOT4_NIB_CASE(11, true) Q4_DOT4_NIB_CASE(12, true)
        Q4_DOT4_NIB_CASE(13, true) Q4_DOT4_NIB_CASE(14, true) Q4_DOT4_NIB_CASE(15, true) Q4_DOT4_NIB_CASE(16, true)
        default: throw std::invalid_argument("q4_dot4_gemv_nibble: tokens must be 1..16");
        }
    } else {
        switch (tokens) {
        Q4_DOT4_NIB_CASE(1, false) Q4_DOT4_NIB_CASE(2, false) Q4_DOT4_NIB_CASE(3, false) Q4_DOT4_NIB_CASE(4, false)
        Q4_DOT4_NIB_CASE(5, false) Q4_DOT4_NIB_CASE(6, false) Q4_DOT4_NIB_CASE(7, false) Q4_DOT4_NIB_CASE(8, false)
        Q4_DOT4_NIB_CASE(9, false) Q4_DOT4_NIB_CASE(10, false) Q4_DOT4_NIB_CASE(11, false) Q4_DOT4_NIB_CASE(12, false)
        Q4_DOT4_NIB_CASE(13, false) Q4_DOT4_NIB_CASE(14, false) Q4_DOT4_NIB_CASE(15, false) Q4_DOT4_NIB_CASE(16, false)
        default: throw std::invalid_argument("q4_dot4_gemv_nibble: tokens must be 1..16");
        }
    }
#undef Q4_DOT4_NIB_CASE
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

std::uint16_t* q4_dot4_dense_scratch(std::int64_t elems, hipStream_t stream);

void q4_dot4_gemv_fdot2_h(const std::uint8_t* qdata, const std::uint16_t* scales,
                          const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                          hipStream_t stream, int apply_h) {
    auto* xh = reinterpret_cast<std::uint16_t*>(q4_dot4_dense_scratch(
        static_cast<std::int64_t>(tokens) * k * 2, stream));
    STARLIGHT_HIP_CHECK(xh != nullptr ? hipSuccess : hipErrorOutOfMemory);
    hipLaunchKernelGGL(hadamard_rotate_fp16_nibble_kernel,
                       dim3(static_cast<unsigned>(k / 128), static_cast<unsigned>(tokens)),
                       dim3(128), 0, stream,
                       reinterpret_cast<const std::uint16_t*>(x_bf16), xh, k, apply_h);
    STARLIGHT_HIP_CHECK(hipGetLastError());
#define Q4_FDOT2_CASE(TT) case TT: hipLaunchKernelGGL((q4_fdot2_kernel<TT>), dim3(n / 16), dim3(128), 0, stream, \
                               qdata, scales, xh, \
                               reinterpret_cast<std::uint16_t*>(out_bf16), n, k, tokens); break;
    switch (tokens) {
    Q4_FDOT2_CASE(1) Q4_FDOT2_CASE(2) Q4_FDOT2_CASE(3) Q4_FDOT2_CASE(4)
    Q4_FDOT2_CASE(5) Q4_FDOT2_CASE(6) Q4_FDOT2_CASE(7) Q4_FDOT2_CASE(8)
    Q4_FDOT2_CASE(9) Q4_FDOT2_CASE(10) Q4_FDOT2_CASE(11) Q4_FDOT2_CASE(12)
    Q4_FDOT2_CASE(13) Q4_FDOT2_CASE(14) Q4_FDOT2_CASE(15) Q4_FDOT2_CASE(16)
    default: throw std::invalid_argument("q4_dot4_gemv_fdot2: tokens must be 1..16");
    }
#undef Q4_FDOT2_CASE
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

int q4_dot4_mode();
std::uint16_t* q4_dot4_dense_scratch(std::int64_t elems, hipStream_t stream);
std::uint16_t* q4_dot4_last_scratch();
void hadamard_rotate_bf16_engine(const void* x_bf16, void* y_bf16, int k, int tokens,
                                 hipStream_t stream);

void q4_dot4_engine_route(const std::uint8_t* qdata, const std::uint16_t* scales,
                          const void* x_bf16, void* out_bf16, int n, int k, int tokens,
                          hipStream_t stream,
                          void (*incumbent)(const std::uint8_t*, const std::uint16_t*,
                                            const void*, void*, int, int, int, hipStream_t)) {
    static const int mode = [] {
        const char* v = std::getenv("STARLIGHT_HIP_Q4_DOT4");
        if (v != nullptr && v[0] == '2') return 2;
        if (v != nullptr && v[0] == '3') return 3;
        return 1;
    }();
    if (mode == 3 && tokens <= 4 && (n % 16) == 0 && (k % 128) == 0) {
        std::uint16_t* rot = q4_dot4_dense_scratch(static_cast<std::int64_t>(tokens) * k * 2, stream);
        if (rot == nullptr) { throw std::runtime_error("q4_dot4_engine_route: rotate scratch alloc failed"); }
        hadamard_rotate_bf16_engine(x_bf16, rot, k, tokens, stream);
        q4_dot4_gemv_nibble_h(qdata, scales, rot, out_bf16, n, k, tokens, stream, 0, 0);
        return;
    }
    if (mode == 1 && tokens <= 2 && (n % 16) == 0 && (k % 64) == 0) {
        q4_dot4_gemv_batch_h(qdata, scales, x_bf16, out_bf16, n, k, tokens, stream, 1);
        return;
    }
    std::uint16_t* rot = q4_dot4_dense_scratch(static_cast<std::int64_t>(tokens) * k * 2, stream);
    if (rot == nullptr) { throw std::runtime_error("q4_dot4_engine_route: rotate scratch alloc failed"); }
    hadamard_rotate_bf16_engine(x_bf16, rot, k, tokens, stream);
    incumbent(qdata, scales, rot, out_bf16, n, k, tokens, stream);
}

void hadamard_rotate_bf16_engine(const void* x_bf16, void* y_bf16, int k, int tokens,
                                 hipStream_t stream) {
    if (std::getenv("DOT4_MODE2_IDENT") != nullptr) {
        STARLIGHT_HIP_CHECK(hipMemcpyAsync(y_bf16, x_bf16,
                                           static_cast<std::int64_t>(tokens) * k * 2,
                                           hipMemcpyDeviceToDevice, stream));
        return;
    }
    hipLaunchKernelGGL(hadamard_rotate_bf16_kernel,
                       dim3(static_cast<unsigned>(k / 128), static_cast<unsigned>(tokens)),
                       dim3(128), 0, stream,
                       reinterpret_cast<const std::uint16_t*>(x_bf16),
                       reinterpret_cast<std::uint16_t*>(y_bf16), k);
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

namespace { std::uint16_t* g_last_dense = nullptr; }

std::uint16_t* q4_dot4_dense_scratch(std::int64_t bytes, hipStream_t stream) {
    static std::uint16_t* buf = nullptr;
    static std::int64_t cap = 0;
    if (bytes > cap) {
        if (buf) hipFree(buf);
        cap = bytes * 2 + (1 << 22);
        if (hipMalloc(&buf, cap) != hipSuccess) { cap = 0; buf = nullptr; }
    }
    (void)stream;
    g_last_dense = buf;
    return buf;
}

std::uint16_t* q4_dot4_last_scratch() { return g_last_dense; }

__global__ void scatter_attn_kernel(const std::uint16_t* __restrict__ dense,
                                    std::uint16_t* __restrict__ q,
                                    std::uint16_t* __restrict__ k,
                                    std::uint16_t* __restrict__ gate,
                                    std::uint16_t* __restrict__ v,
                                    int t_stride) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int rows = 14336;
    const std::int64_t total = static_cast<std::int64_t>(gridDim.y) * rows;
    if (i >= total) return;
    const int t = static_cast<int>(i / rows);
    const int r = static_cast<int>(i % rows);
    const std::uint16_t val = dense[i];
    if (r < 6144) q[static_cast<std::int64_t>(t) * 6144 + r] = val;
    else if (r < 7168) k[static_cast<std::int64_t>(t) * 1024 + r - 6144] = val;
    else if (r < 13312) gate[static_cast<std::int64_t>(t) * 6144 + r - 7168] = val;
    else v[static_cast<std::int64_t>(t) * 1024 + r - 13312] = val;
}

__global__ void scatter_gdn_kernel(const std::uint16_t* __restrict__ dense,
                                   std::uint16_t* __restrict__ qkv,
                                   std::uint16_t* __restrict__ z,
                                   int rows) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t total = static_cast<std::int64_t>(gridDim.y) * rows;
    if (i >= total) return;
    const int t = static_cast<int>(i / rows);
    const int r = static_cast<int>(i % rows);
    const std::uint16_t val = dense[i];
    if (r < 10240) qkv[static_cast<std::int64_t>(t) * 10240 + r] = val;
    else z[static_cast<std::int64_t>(t) * 6144 + r - 10240] = val;
}

__global__ void scatter_residual_kernel(const std::uint16_t* __restrict__ dense,
                                        std::uint16_t* __restrict__ residual,
                                        std::int64_t total) {
    const std::int64_t i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float a = __uint_as_float(static_cast<std::uint32_t>(residual[i]) << 16);
    const float b = __uint_as_float(static_cast<std::uint32_t>(dense[i]) << 16);
    const float s = a + b;
    const std::uint32_t bits = __float_as_uint(s);
    const std::uint32_t r = (bits & 0x7fffffffU) > 0x7f800000U
                                ? ((bits >> 16) | 0x0040U)
                                : ((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
    residual[i] = static_cast<std::uint16_t>(r);
}

void scatter_attn_launch(const std::uint16_t* dense, void* q, void* k, void* gate, void* v,
                         int tokens, int rows, hipStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(tokens) * rows;
    hipLaunchKernelGGL(scatter_attn_kernel,
                       dim3(static_cast<unsigned>((total + 255) / 256), static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, dense,
                       reinterpret_cast<std::uint16_t*>(q), reinterpret_cast<std::uint16_t*>(k),
                       reinterpret_cast<std::uint16_t*>(gate), reinterpret_cast<std::uint16_t*>(v), rows);
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

void scatter_gdn_launch(const std::uint16_t* dense, void* qkv, void* z,
                        int tokens, int rows, hipStream_t stream) {
    const std::int64_t total = static_cast<std::int64_t>(tokens) * rows;
    hipLaunchKernelGGL(scatter_gdn_kernel,
                       dim3(static_cast<unsigned>((total + 255) / 256), static_cast<unsigned>(tokens)),
                       dim3(256), 0, stream, dense,
                       reinterpret_cast<std::uint16_t*>(qkv), reinterpret_cast<std::uint16_t*>(z), rows);
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

void scatter_residual_launch(const std::uint16_t* dense, void* residual,
                             std::int64_t total, hipStream_t stream) {
    hipLaunchKernelGGL(scatter_residual_kernel,
                       dim3(static_cast<unsigned>((total + 255) / 256)), dim3(256), 0, stream,
                       dense, reinterpret_cast<std::uint16_t*>(residual), total);
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

}
