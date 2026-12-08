#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace starlight::ops::detail {
namespace q45_gemv {

constexpr int kWave   = 32;
constexpr int kNwarps = 8;
constexpr int kBlock  = kWave * kNwarps;
constexpr int kGroup  = 64;


__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
    }
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float2 bf16_pair_to_float2(std::uint32_t bits) {
    return make_float2(bf16_to_float(static_cast<std::uint16_t>(bits)),
                       bf16_to_float(static_cast<std::uint16_t>(bits >> 16)));
}

__device__ __forceinline__ __half2 half2_from_bits(std::uint32_t bits) {
    union Bits {
        std::uint32_t raw;
        __half2 value;
    } result{bits};
    return result.value;
}

__device__ __forceinline__ float wave_sum(float x) {
    for (int d = 16; d > 0; d >>= 1) { x += __shfl_down(x, d, kWave); }
    return x;
}

__device__ __forceinline__ std::uint32_t load_nt_u32(const std::uint32_t* p) {
    return __builtin_nontemporal_load(p);
}

__device__ __forceinline__ std::uint8_t load_nt_u8(const std::uint8_t* p) {
    return *p;
}

__device__ __forceinline__ float load_scale_nt(const std::uint8_t* scales, int group) {
    const std::uint16_t bits =
        *reinterpret_cast<const std::uint16_t*>(scales + group * 2);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ float fma8(float acc, float scale, const float w[8], const float xs[8]) {
    acc = fmaf(w[0] * scale, xs[0], acc);
    acc = fmaf(w[1] * scale, xs[1], acc);
    acc = fmaf(w[2] * scale, xs[2], acc);
    acc = fmaf(w[3] * scale, xs[3], acc);
    acc = fmaf(w[4] * scale, xs[4], acc);
    acc = fmaf(w[5] * scale, xs[5], acc);
    acc = fmaf(w[6] * scale, xs[6], acc);
    acc = fmaf(w[7] * scale, xs[7], acc);
    return acc;
}

__device__ __forceinline__ void decode_q4_eight(std::uint32_t packed, float w[8]) {
    const std::uint32_t word = packed ^ 0x88888888u;
    const __half2 bias       = __half2half2(__ushort_as_half(0x6408));
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const std::uint32_t bits = ((word >> (4 * pair)) & 0x000f000fu) | 0x64006400u;
        const float2 values      = __half22float2(__hsub2(half2_from_bits(bits), bias));
        w[pair]                  = values.x;
        w[pair + 4]              = values.y;
    }
}

__device__ __forceinline__ void decode_q5_eight(std::uint32_t packed, std::uint8_t high_bits,
                                               float w[8]) {
    const std::uint32_t high = static_cast<std::uint32_t>(high_bits) ^ 0xffu;
    const __half2 bias       = __half2half2(__ushort_as_half(0x6410));
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        std::uint32_t bits = ((packed >> (4 * pair)) & 0x000f000fu) | 0x64006400u;
        bits |= (((high >> pair) & 1u) << 4) | (((high >> (pair + 4)) & 1u) << 20);
        const float2 values = __half22float2(__hsub2(half2_from_bits(bits), bias));
        w[pair]             = values.x;
        w[pair + 4]         = values.y;
    }
}

__device__ __forceinline__ void load_x8(const std::uint16_t* x, float xs[8]) {
    const uint4 xv  = *reinterpret_cast<const uint4*>(x);
    const float2 x0 = bf16_pair_to_float2(xv.x);
    const float2 x1 = bf16_pair_to_float2(xv.y);
    const float2 x2 = bf16_pair_to_float2(xv.z);
    const float2 x3 = bf16_pair_to_float2(xv.w);
    xs[0]           = x0.x;
    xs[1]           = x0.y;
    xs[2]           = x1.x;
    xs[3]           = x1.y;
    xs[4]           = x2.x;
    xs[5]           = x2.y;
    xs[6]           = x3.x;
    xs[7]           = x3.y;
}

template <int K, bool Q5>
__device__ __forceinline__ float accumulate(const std::uint16_t* __restrict__ x,
                                            const std::uint8_t* __restrict__ row_codes,
                                            const std::uint8_t* __restrict__ row_high,
                                            const std::uint8_t* __restrict__ row_scales) {
    static_assert(K > 0 && (K % 8) == 0, "GEMV K must be a multiple of 8");
    constexpr int kChunks = K / 8;
    float acc             = 0.0f;
#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < kChunks; chunk += kBlock) {
        const int k0    = chunk * 8;
        const int group = k0 / kGroup;
        const int g_off = k0 - group * kGroup;
        const std::uint32_t packed =
            load_nt_u32(reinterpret_cast<const std::uint32_t*>(row_codes + group * 32 + (g_off >> 1)));
        const float scale = load_scale_nt(row_scales, group);
        float xs[8];
        load_x8(x + k0, xs);
        float w[8];
        if constexpr (Q5) {
            decode_q5_eight(packed, load_nt_u8(row_high + group * 8 + (g_off >> 3)), w);
        } else {
            decode_q4_eight(packed, w);
        }
        acc = fma8(acc, scale, w, xs);
    }
    return acc;
}

template <int K, bool StageX = false>
__device__ __forceinline__ void accumulate_q4_pair(const std::uint16_t* __restrict__ x,
                                                   const std::uint8_t* __restrict__ codes0,
                                                   const std::uint8_t* __restrict__ scales0,
                                                   const std::uint8_t* __restrict__ codes1,
                                                   const std::uint8_t* __restrict__ scales1,
                                                   float& acc0, float& acc1) {
    static_assert(K > 0 && (K % 8) == 0, "GEMV K must be a multiple of 8");
    constexpr int kChunks = K / 8;
    __shared__ __align__(16) std::uint16_t x_shared[StageX ? K : 1];
    const std::uint16_t* activation = x;
    if constexpr (StageX) {
        auto* dst       = reinterpret_cast<uint4*>(x_shared);
        const auto* src = reinterpret_cast<const uint4*>(x);
        for (int i = static_cast<int>(threadIdx.x); i < kChunks; i += kBlock) { dst[i] = src[i]; }
        __syncthreads();
        activation = x_shared;
    }
#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < kChunks; chunk += kBlock) {
        const int k0         = chunk * 8;
        const int group      = k0 / kGroup;
        const int g_off      = k0 - group * kGroup;
        const int packed_off = group * 32 + (g_off >> 1);
        const std::uint32_t packed0 =
            load_nt_u32(reinterpret_cast<const std::uint32_t*>(codes0 + packed_off));
        const std::uint32_t packed1 =
            load_nt_u32(reinterpret_cast<const std::uint32_t*>(codes1 + packed_off));
        const float scale0 = load_scale_nt(scales0, group);
        const float scale1 = load_scale_nt(scales1, group);
        float xs[8];
        load_x8(activation + k0, xs);
        float w0[8];
        float w1[8];
        decode_q4_eight(packed0, w0);
        decode_q4_eight(packed1, w1);
        acc0 = fma8(acc0, scale0, w0, xs);
        acc1 = fma8(acc1, scale1, w1, xs);
    }
}

__device__ __forceinline__ float reduce(float acc, float* warp_partial) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    acc            = wave_sum(acc);
    if (lane == 0) { warp_partial[warp] = acc; }
    __syncthreads();
    float v = 0.0f;
    if (warp == 0) {
        v = lane < kNwarps ? warp_partial[lane] : 0.0f;
        v += __shfl_down(v, 4, kWave);
        v += __shfl_down(v, 2, kWave);
        v += __shfl_down(v, 1, kWave);
    }
    return v;
}

__device__ __forceinline__ void reduce_pair(float acc0, float acc1, float* warp_partial0,
                                            float* warp_partial1, float& out0, float& out1) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    acc0           = wave_sum(acc0);
    acc1           = wave_sum(acc1);
    if (lane == 0) {
        warp_partial0[warp] = acc0;
        warp_partial1[warp] = acc1;
    }
    __syncthreads();
    out0 = 0.0f;
    out1 = 0.0f;
    if (warp == 0) {
        out0 = lane < kNwarps ? warp_partial0[lane] : 0.0f;
        out1 = lane < kNwarps ? warp_partial1[lane] : 0.0f;
        out0 += __shfl_down(out0, 4, kWave);
        out0 += __shfl_down(out0, 2, kWave);
        out0 += __shfl_down(out0, 1, kWave);
        out1 += __shfl_down(out1, 4, kWave);
        out1 += __shfl_down(out1, 2, kWave);
        out1 += __shfl_down(out1, 1, kWave);
    }
}

__device__ __forceinline__ void store_row(int row, float acc, int split, int out0_offset, bool residual,
                                          std::uint16_t* out0, std::uint16_t* out1) {
    if (residual) {
        out0[row] = float_to_bf16_rne(bf16_to_float(out0[row]) + acc);
        return;
    }
    const std::uint16_t y = float_to_bf16_rne(acc);
    if (row < split) {
        out0[out0_offset + row] = y;
    } else {
        out1[row - split] = y;
    }
}

template <int K, int N, bool Q5, int Split, int Out0Offset, bool Residual>
__launch_bounds__(kBlock, 2) __global__
    void kernel(const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
                const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
                std::uint16_t* __restrict__ out0, std::uint16_t* __restrict__ out1) {
    static_assert(N > 0 && Split > 0 && Split <= N, "split must cover [1, N]");
    static_assert(!Residual || (Split == N && Out0Offset == 0),
                  "residual GEMV is contiguous-only");
    constexpr int kGroups = K / kGroup;
    const int row         = static_cast<int>(blockIdx.x);
    if (row >= N) { return; }

    const auto* row_codes  = codes + static_cast<std::int64_t>(row) * kGroups * 32;
    const auto* row_high   = Q5 ? high + static_cast<std::int64_t>(row) * kGroups * 8 : nullptr;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * kGroups * 2;

    __shared__ float warp_partial[kNwarps];
    float acc = accumulate<K, Q5>(x, row_codes, row_high, row_scales);
    acc       = reduce(acc, warp_partial);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (warp != 0 || lane != 0) { return; }
    store_row(row, acc, Split, Out0Offset, Residual, out0, out1);
}

template <int K, int N, bool Q5, int Split, int Out0Offset, bool Residual>
inline void launch(const std::uint16_t* x, const std::uint8_t* codes, const std::uint8_t* high,
                   const std::uint8_t* scales, std::uint16_t* out0, std::uint16_t* out1,
                   hipStream_t stream) {
    hipLaunchKernelGGL((kernel<K, N, Q5, Split, Out0Offset, Residual>), dim3(N), dim3(kBlock), 0,
                       stream, x, codes, high, scales, out0, out1);
}

}
}
