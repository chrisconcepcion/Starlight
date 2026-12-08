#include "ops/linear_add/q5/q5_linear_add_plan.h"
#include "backend/hip/q45_g64_gemv_t1.cuh"
#include "backend/hip/ops/linear.h"
#include "backend/hip/ops/residual_add.h"
#include "core/device.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kRows       = 5120;
constexpr int kGroup      = 64;
constexpr int kWave       = 32;
constexpr int kGenericBlock = 256;

__device__ __forceinline__ void __syncwarp(unsigned  = 0xffffffffu) {
    __builtin_amdgcn_wave_barrier();
}

using Bf16x8 = short __attribute__((ext_vector_type(8)));
using F32x8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ float load_scale(const std::uint8_t* scales,
                                             std::int64_t group_index) {
    const std::uint16_t bits =
        static_cast<std::uint16_t>(scales[group_index * 2]) |
        static_cast<std::uint16_t>(static_cast<std::uint16_t>(scales[group_index * 2 + 1]) << 8);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ int sign_extend_q5(unsigned value) {
    return (value & 0x10U) ? static_cast<int>(value) - 32 : static_cast<int>(value);
}

__device__ __forceinline__ void decode_q5_pair(const std::uint8_t* low,
                                                const std::uint8_t* high, int pair,
                                                int& q0, int& q1) {
    const std::uint8_t packed    = low[pair];
    const std::uint8_t high_byte = high[pair >> 2];
    const int shift              = (pair & 3) * 2;
    q0 = sign_extend_q5(static_cast<unsigned>(packed & 0x0fU) |
                        (((static_cast<unsigned>(high_byte) >> shift) & 1U) << 4));
    q1 = sign_extend_q5(static_cast<unsigned>(packed >> 4) |
                        (((static_cast<unsigned>(high_byte) >> (shift + 1)) & 1U) << 4));
}

__device__ __forceinline__ Bf16x8 decode_q5_scaled_bf16x8(const std::uint8_t* low,
                                                          const std::uint8_t* high, int k0,
                                                          float scale) {
    Bf16x8 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q0;
        int q1;
        decode_q5_pair(low, high, (k0 >> 1) + i, q0, q1);
        out[i * 2]     = static_cast<short>(float_to_bf16_rne(static_cast<float>(q0) * scale));
        out[i * 2 + 1] = static_cast<short>(float_to_bf16_rne(static_cast<float>(q1) * scale));
    }
    return out;
}

__device__ __forceinline__ int decode_q5_scalar(const std::uint8_t* low,
                                                 const std::uint8_t* high, int lane) {
    const std::uint8_t packed = low[lane >> 1];
    const unsigned lo = (lane & 1) ? static_cast<unsigned>(packed >> 4)
                                   : static_cast<unsigned>(packed & 0x0fU);
    const unsigned hi = (static_cast<unsigned>(high[lane >> 3]) >> (lane & 7)) & 1U;
    return sign_extend_q5(lo | (hi << 4));
}

__device__ __forceinline__ float wave_sum(float value) {
    for (int delta = 16; delta > 0; delta >>= 1) { value += __shfl_down(value, delta, 32); }
    return value;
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

template <int K, bool StageX>
__launch_bounds__(512, 1) __global__ void q5_gemv_residual_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out) {
    constexpr int kRowsPerBlock = 16;
    constexpr int kGroups       = K / kGroup;
    constexpr int kTiles        = kGroups / 16;
    constexpr int kXVectors     = K / 8;

    __shared__ __align__(16) std::uint16_t x_shared[StageX ? K : 1];
    __shared__ __align__(16) uint4 nibble_shared[kRowsPerBlock][32];
    __shared__ __align__(16) uint4 high_shared[kRowsPerBlock][8];
    __shared__ __align__(16) uint4 scale_shared[kRowsPerBlock][2];

    if constexpr (StageX) {
        auto* dst       = reinterpret_cast<uint4*>(x_shared);
        const auto* src = reinterpret_cast<const uint4*>(x);
        for (int i = static_cast<int>(threadIdx.x); i < kXVectors; i += 512) { dst[i] = src[i]; }
        __syncthreads();
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kRowsPerBlock + wave;

    const auto* code_row = codes + static_cast<std::int64_t>(row) * kGroups * 32;
    const auto* high_row = high + static_cast<std::int64_t>(row) * kGroups * 8;
    const auto* scale_row = scales + static_cast<std::int64_t>(row) * kGroups * 2;
    const auto* activation = StageX ? x_shared : x;

    float acc = 0.0f;
#pragma unroll 1
    for (int tile = 0; tile < kTiles; ++tile) {
        nibble_shared[wave][lane] =
            reinterpret_cast<const uint4*>(code_row + static_cast<std::int64_t>(tile) * 512)[lane];
        if (lane < 8) {
            high_shared[wave][lane] =
                reinterpret_cast<const uint4*>(high_row + static_cast<std::int64_t>(tile) * 128)[lane];
        }
        if (lane < 2) {
            scale_shared[wave][lane] =
                reinterpret_cast<const uint4*>(scale_row + static_cast<std::int64_t>(tile) * 32)[lane];
        }
        __syncwarp();

        const auto* tile_codes = reinterpret_cast<const std::uint8_t*>(nibble_shared[wave]);
        const auto* tile_high  = reinterpret_cast<const std::uint8_t*>(high_shared[wave]);
        const auto* tile_scales = reinterpret_cast<const std::uint8_t*>(scale_shared[wave]);
#pragma unroll
        for (int group = 0; group < 16; ++group) {
            const auto* group_codes = tile_codes + group * 32;
            const auto* group_high  = tile_high + group * 8;
            const int q0 = decode_q5_scalar(group_codes, group_high, lane);
            const int q1 = decode_q5_scalar(group_codes, group_high, lane + 32);
            const float scale = load_scale(tile_scales, group);
            const int k0      = (tile * 16 + group) * kGroup + lane;
            acc = fmaf(static_cast<float>(q0) * scale, bf16_to_float(activation[k0]), acc);
            acc = fmaf(static_cast<float>(q1) * scale, bf16_to_float(activation[k0 + 32]), acc);
        }
        __syncwarp();
    }

    acc = wave_sum(acc);
    if (lane == 0) {
        out[row] = float_to_bf16_rne(bf16_to_float(out[row]) + acc);
    }
}

template <int K>
__launch_bounds__(q45_gemv::kBlock, 2) __global__ void q5_gemv_t4_residual_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out) {
    constexpr int kTokens = 4;
    constexpr int kGroups = K / kGroup;
    constexpr int kChunks = K / 8;
    const int row         = static_cast<int>(blockIdx.x);
    if (row >= kRows) { return; }

    const auto* row_codes  = codes + static_cast<std::int64_t>(row) * kGroups * 32;
    const auto* row_high   = high + static_cast<std::int64_t>(row) * kGroups * 8;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * kGroups * 2;
    float acc[kTokens]     = {};

#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < kChunks; chunk += q45_gemv::kBlock) {
        const int k0         = chunk * 8;
        const int group      = k0 / kGroup;
        const int g_off      = k0 - group * kGroup;
        const int packed_off = group * 32 + (g_off >> 1);
        const std::uint32_t packed =
            q45_gemv::load_nt_u32(reinterpret_cast<const std::uint32_t*>(row_codes + packed_off));
        const std::uint8_t high_bits = q45_gemv::load_nt_u8(row_high + group * 8 + (g_off >> 3));
        const float scale            = q45_gemv::load_scale_nt(row_scales, group);
        float w[8];
        q45_gemv::decode_q5_eight(packed, high_bits, w);
        float xs[kTokens][8];
#pragma unroll
        for (int token = 0; token < kTokens; ++token) {
            q45_gemv::load_x8(x + static_cast<std::int64_t>(token) * K + k0, xs[token]);
        }
#pragma unroll
        for (int token = 0; token < kTokens; ++token) {
            acc[token] = q45_gemv::fma8(acc[token], scale, w, xs[token]);
        }
    }

    __shared__ float warp_partial[kTokens][q45_gemv::kNwarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int token = 0; token < kTokens; ++token) {
        acc[token] = q45_gemv::wave_sum(acc[token]);
        if (lane == 0) { warp_partial[token][warp] = acc[token]; }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int token = 0; token < kTokens; ++token) {
            float sum = lane < q45_gemv::kNwarps ? warp_partial[token][lane] : 0.0f;
            sum += __shfl_down(sum, 4, kWave);
            sum += __shfl_down(sum, 2, kWave);
            sum += __shfl_down(sum, 1, kWave);
            if (lane == 0) {
                const std::int64_t index = static_cast<std::int64_t>(token) * kRows + row;
                out[index] =
                    q45_gemv::float_to_bf16_rne(q45_gemv::bf16_to_float(out[index]) + sum);
            }
        }
    }
}

template <int K, int Tokens>
__launch_bounds__(q45_gemv::kBlock, 2) __global__ void q5_gemv_tn_residual_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out) {
    static_assert(Tokens == 6 || Tokens == 8, "packed Q5 GEMV path covers T=6 and T=8");
    constexpr int kGroups = K / kGroup;
    constexpr int kChunks = K / 8;
    const int row         = static_cast<int>(blockIdx.x);
    if (row >= kRows) { return; }

    const auto* row_codes  = codes + static_cast<std::int64_t>(row) * kGroups * 32;
    const auto* row_high   = high + static_cast<std::int64_t>(row) * kGroups * 8;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * kGroups * 2;
    float acc[Tokens]      = {};

#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < kChunks; chunk += q45_gemv::kBlock) {
        const int k0         = chunk * 8;
        const int group      = k0 / kGroup;
        const int g_off      = k0 - group * kGroup;
        const int packed_off = group * 32 + (g_off >> 1);
        const std::uint32_t packed =
            q45_gemv::load_nt_u32(reinterpret_cast<const std::uint32_t*>(row_codes + packed_off));
        const std::uint8_t high_bits = q45_gemv::load_nt_u8(row_high + group * 8 + (g_off >> 3));
        const float scale            = q45_gemv::load_scale_nt(row_scales, group);
        float w[8];
        q45_gemv::decode_q5_eight(packed, high_bits, w);
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float xs[8];
            q45_gemv::load_x8(x + static_cast<std::int64_t>(token) * K + k0, xs);
            acc[token] = q45_gemv::fma8(acc[token], scale, w, xs);
        }
    }

    __shared__ float warp_partial[Tokens][q45_gemv::kNwarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        acc[token] = q45_gemv::wave_sum(acc[token]);
        if (lane == 0) { warp_partial[token][warp] = acc[token]; }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float sum = lane < q45_gemv::kNwarps ? warp_partial[token][lane] : 0.0f;
            sum += __shfl_down(sum, 4, kWave);
            sum += __shfl_down(sum, 2, kWave);
            sum += __shfl_down(sum, 1, kWave);
            if (lane == 0) {
                const std::int64_t index = static_cast<std::int64_t>(token) * kRows + row;
                out[index] =
                    q45_gemv::float_to_bf16_rne(q45_gemv::bf16_to_float(out[index]) + sum);
            }
        }
    }
}

template <int K, int MaxTokens>
__launch_bounds__(64, 4) __global__ void q5_split2_small_t_residual_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, int tokens) {
    constexpr int kSlabs = K / 1024;
    __shared__ float partial[2][MaxTokens];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int part = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x);
    const int groups = K / kGroup;
    const auto* code_row = codes + static_cast<std::int64_t>(row) * groups * 32;
    const auto* high_row = high + static_cast<std::int64_t>(row) * groups * 8;
    const auto* scale_row = scales + static_cast<std::int64_t>(row) * groups * 2;
    float acc[MaxTokens] = {};

#pragma unroll
    for (int slab = 0; slab < kSlabs; ++slab) {
#pragma unroll
        for (int local = 0; local < 2; ++local) {
            const int chunk = part * 2 + local;
            const auto* code_phase = code_row + static_cast<std::int64_t>(slab) * 512 +
                                     chunk * 128 + lane * 4;
            const auto* high_phase = high_row + static_cast<std::int64_t>(slab) * 128 +
                                     chunk * 32 + lane;
            const int group_in_slab = chunk * 4 + (lane >> 3);
            std::uint32_t scale_bits = 0;
            if ((lane & 7) == 0) {
                const auto* ptr = scale_row +
                                  (static_cast<std::int64_t>(slab) * 16 + group_in_slab) * 2;
                scale_bits = static_cast<std::uint32_t>(ptr[0]) |
                             (static_cast<std::uint32_t>(ptr[1]) << 8);
            }
            scale_bits = __shfl(scale_bits, lane & ~7, 32);

            const std::uint32_t packed = *reinterpret_cast<const std::uint32_t*>(code_phase);
            const std::uint32_t hc = static_cast<std::uint32_t>(*high_phase) ^ 0xffU;
            const float scale = __half2float(__ushort_as_half(scale_bits));
            const __half2 bias = __half2half2(__ushort_as_half(0x6410));
            float weights[8];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                std::uint32_t bits = ((packed >> (4 * pair)) & 0x000f000fU) | 0x64006400U;
                bits |= (((hc >> pair) & 1U) << 4) | (((hc >> (pair + 4)) & 1U) << 20);
                const float2 values = __half22float2(__hsub2(half2_from_bits(bits), bias));
                weights[pair] = values.x * scale;
                weights[pair + 4] = values.y * scale;
            }

            const std::int64_t x_offset = static_cast<std::int64_t>(slab) * 1024 +
                                          chunk * 256 + lane * 8;
            for (int token = 0; token < tokens; ++token) {
                const uint4 values = *reinterpret_cast<const uint4*>(
                    x + static_cast<std::int64_t>(token) * K + x_offset);
                const float2 x0 = bf16_pair_to_float2(values.x);
                const float2 x1 = bf16_pair_to_float2(values.y);
                const float2 x2 = bf16_pair_to_float2(values.z);
                const float2 x3 = bf16_pair_to_float2(values.w);
                acc[token] = fmaf(weights[0], x0.x, acc[token]);
                acc[token] = fmaf(weights[1], x0.y, acc[token]);
                acc[token] = fmaf(weights[2], x1.x, acc[token]);
                acc[token] = fmaf(weights[3], x1.y, acc[token]);
                acc[token] = fmaf(weights[4], x2.x, acc[token]);
                acc[token] = fmaf(weights[5], x2.y, acc[token]);
                acc[token] = fmaf(weights[6], x3.x, acc[token]);
                acc[token] = fmaf(weights[7], x3.y, acc[token]);
            }
        }
    }

    for (int token = 0; token < tokens; ++token) {
        const float sum = wave_sum(acc[token]);
        if (lane == 0) { partial[part][token] = sum; }
    }
    __syncthreads();
    if (part == 0 && lane < tokens) {
        const std::int64_t index = static_cast<std::int64_t>(lane) * kRows + row;
        out[index] = float_to_bf16_rne(bf16_to_float(out[index]) +
                                       partial[0][lane] + partial[1][lane]);
    }
}

template <int K, int BlockRows, int BlockCols>
__launch_bounds__((BlockRows / 16) * (BlockCols / 16) * 32, 2)
__global__ void q5_wmma_residual_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, int tokens) {
    constexpr int kBlockRows = BlockRows;
    constexpr int kBlockCols = BlockCols;
    constexpr int kBlockK    = 64;
    constexpr int kGroups    = K / kGroup;
    constexpr int kRowTiles  = kBlockRows / 16;
    constexpr int kColTiles  = kBlockCols / 16;
    constexpr int kThreads   = kRowTiles * kColTiles * 32;
    static_assert(kThreads <= 256);

    __shared__ __align__(16) std::uint8_t packed_low[kBlockRows * 32];
    __shared__ __align__(16) std::uint8_t packed_high[kBlockRows * 8];
    __shared__ __align__(16) std::uint16_t activation_shared[kBlockCols * kBlockK];
    __shared__ float scale_shared[kBlockRows];

    const int tid  = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row_wave = wave / kColTiles;
    const int col_wave = wave - row_wave * kColTiles;
    const int row0 = static_cast<int>(blockIdx.x) * kBlockRows;
    const int col0 = static_cast<int>(blockIdx.y) * kBlockCols;
    F32x8 accum = {};

    auto* low_vec = reinterpret_cast<uint4*>(packed_low);
    auto* high_vec = reinterpret_cast<uint2*>(packed_high);
    auto* act_vec = reinterpret_cast<uint4*>(activation_shared);

#pragma unroll 1
    for (int k_tile = 0; k_tile < kGroups; ++k_tile) {
        if (tid < kBlockRows) {
            scale_shared[tid] = load_scale(scales,
                static_cast<std::int64_t>(row0 + tid) * kGroups + k_tile);
        }
        for (int item = tid; item < kBlockCols * 8; item += kThreads) {
            const int local_col = item >> 3;
            const int vec       = item & 7;
            const int col       = col0 + local_col;
            act_vec[local_col * 8 + vec] = col < tokens
                ? reinterpret_cast<const uint4*>(
                      x + static_cast<std::int64_t>(col) * K + k_tile * kBlockK)[vec]
                : uint4{0, 0, 0, 0};
        }
        for (int item = tid; item < kBlockRows * 2; item += kThreads) {
            const int local_row = item >> 1;
            const int vec       = item & 1;
            const std::int64_t group_index =
                static_cast<std::int64_t>(row0 + local_row) * kGroups + k_tile;
            low_vec[local_row * 2 + vec] =
                reinterpret_cast<const uint4*>(codes + group_index * 32)[vec];
        }
        for (int local_row = tid; local_row < kBlockRows; local_row += kThreads) {
            const std::int64_t group_index =
                static_cast<std::int64_t>(row0 + local_row) * kGroups + k_tile;
            high_vec[local_row] = *reinterpret_cast<const uint2*>(high + group_index * 8);
        }
        __syncthreads();

        const int local_row = row_wave * 16 + (lane & 15);
        const int local_col = col_wave * 16 + (lane & 15);
        const float scale = scale_shared[local_row];
        const std::uint8_t* low_row = packed_low + local_row * 32;
        const std::uint8_t* high_row = packed_high + local_row * 8;
#pragma unroll
        for (int k_step = 0; k_step < kBlockK; k_step += 16) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            using s16x16 = short __attribute__((ext_vector_type(16)));
            const Bf16x8 a0 = decode_q5_scaled_bf16x8(low_row, high_row, k_step, scale);
            const Bf16x8 a1 = decode_q5_scaled_bf16x8(low_row, high_row, k_step + 8, scale);
            union { Bf16x8 v[2]; s16x16 r; } ua;
            ua.v[0] = a0; ua.v[1] = a1;
            const s16x16 b_vec = *reinterpret_cast<const s16x16*>(&activation_shared[local_col * kBlockK + k_step]);
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ua.r, b_vec, accum);
#else
            const int fragment_k = k_step + (lane >> 4) * 8;
            const Bf16x8 a = decode_q5_scaled_bf16x8(low_row, high_row, fragment_k, scale);
            Bf16x8 b;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                b[i] = static_cast<short>(
                    activation_shared[local_col * kBlockK + fragment_k + i]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, accum);
#endif
#endif
        }
        __syncthreads();
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    accum = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(accum, (lane >> 4) != 0);
#endif

    const int output_col = col0 + col_wave * 16 + (lane & 15);
    const int output_row = row0 + row_wave * 16 + (lane >> 4) * 8;
    if (output_col < tokens) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::int64_t index =
                static_cast<std::int64_t>(output_col) * kRows + output_row + i;
            out[index] = float_to_bf16_rne(bf16_to_float(out[index]) + accum[i]);
        }
    }
}

__global__ void q5_linear_add_generic_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, int k, int tokens) {
    constexpr int kWavesPerBlock = kGenericBlock / kWave;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int item = static_cast<int>(blockIdx.x) * kWavesPerBlock + wave;
    if (item >= kRows * tokens) { return; }

    const int token = item / kRows;
    const int row   = item - token * kRows;
    const int groups = k / kGroup;
    const auto* row_codes = codes + static_cast<std::int64_t>(row) * groups * 32;
    const auto* row_high  = high + static_cast<std::int64_t>(row) * groups * 8;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * groups * 2;
    const auto* token_x = x + static_cast<std::int64_t>(token) * k;

    float sum = 0.0f;
    for (int kk = lane; kk < k; kk += kWave) {
        const int group = kk / kGroup;
        const int group_lane = kk - group * kGroup;
        sum += bf16_to_float(token_x[kk]) *
               static_cast<float>(decode_q5_scalar(row_codes + group * 32,
                                                   row_high + group * 8, group_lane)) *
               load_scale(row_scales, group);
    }
    sum = wave_sum(sum);
    if (lane == 0) {
        const std::int64_t index = static_cast<std::int64_t>(token) * kRows + row;
        out[index] = float_to_bf16_rne(bf16_to_float(out[index]) + sum);
    }
}

template <int K>
void launch_for_k(const Tensor& x, const Weight& w, Tensor& residual_out, GpuStream stream) {
    const auto* xp     = static_cast<const std::uint16_t*>(x.data);
    const auto* codes  = static_cast<const std::uint8_t*>(w.qdata);
    const auto* high   = static_cast<const std::uint8_t*>(w.qhigh);
    const auto* scales = static_cast<const std::uint8_t*>(w.scales);
    auto* out          = static_cast<std::uint16_t*>(residual_out.data);
    const int tokens   = x.ne[1];

    if (tokens == 1) {
        q45_gemv::launch<K, kRows, true, kRows, 0, true>(xp, codes, high, scales, out,
                                                        static_cast<std::uint16_t*>(nullptr),
                                                        stream);
    } else if (tokens == 4) {
        hipLaunchKernelGGL((q5_gemv_t4_residual_kernel<K>), dim3(kRows), dim3(q45_gemv::kBlock), 0,
                           stream, xp, codes, high, scales, out);
    } else if (tokens == 6) {
        hipLaunchKernelGGL((q5_gemv_tn_residual_kernel<K, 6>), dim3(kRows), dim3(q45_gemv::kBlock),
                           0, stream, xp, codes, high, scales, out);
    } else if (tokens == 8) {
        hipLaunchKernelGGL((q5_gemv_tn_residual_kernel<K, 8>), dim3(kRows), dim3(q45_gemv::kBlock),
                           0, stream, xp, codes, high, scales, out);
    } else if ((K == 6144 && tokens <= 13) || (K == 17408 && tokens <= 16)) {
        hipLaunchKernelGGL((q5_split2_small_t_residual_kernel<K, 16>), dim3(kRows), dim3(64), 0,
                           stream, xp, codes, high, scales, out, tokens);
    } else if (tokens <= 32) {
        hipLaunchKernelGGL((q5_wmma_residual_kernel<K, 64, 16>),
                           dim3(kRows / 64, (tokens + 15) / 16), dim3(128), 0, stream,
                           xp, codes, high, scales, out, tokens);
    } else if (tokens <= 48) {
        hipLaunchKernelGGL((q5_wmma_residual_kernel<K, 64, 32>),
                           dim3(kRows / 64, (tokens + 31) / 32), dim3(256), 0, stream,
                           xp, codes, high, scales, out, tokens);
    } else if (tokens <= 128) {
        hipLaunchKernelGGL((q5_wmma_residual_kernel<K, 32, 64>),
                           dim3(kRows / 32, (tokens + 63) / 64), dim3(256), 0, stream,
                           xp, codes, high, scales, out, tokens);
    } else {
        hipLaunchKernelGGL((q5_wmma_residual_kernel<K, 16, 128>),
                           dim3(kRows / 16, (tokens + 127) / 128), dim3(256), 0, stream,
                           xp, codes, high, scales, out, tokens);
    }
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}

std::size_t q5_linear_add_capacity_workspace_bytes(std::int32_t rows, std::int32_t k,
                                                   std::int32_t padded_k, std::int32_t min_cols,
                                                   std::int32_t max_cols) {
    if (rows != kRows || (k != 6144 && k != 17408) || padded_k != k || min_cols <= 0 ||
        max_cols < min_cols) {
        throw std::invalid_argument("HIP q5 linear_add: unsupported profile");
    }
    if (max_cols > 1) {
        return static_cast<std::size_t>(rows) * static_cast<std::size_t>(max_cols) * sizeof(std::uint16_t);
    }
    return 0;
}

void q5_linear_add_dispatch(const Tensor& x, const Weight& w, Tensor& residual_out,
                            WorkspaceArena& ws, GpuStream stream) {
    if (x.ne[1] <= 0 || residual_out.ne[1] != x.ne[1]) {
        throw std::invalid_argument("HIP q5 linear_add token geometry mismatch");
    }
    if (x.dtype != DType::BF16 || residual_out.dtype != DType::BF16) {
        throw std::invalid_argument("HIP q5 linear_add requires BF16 x/out");
    }
    if (w.qtype != QType::Q5G64_F16S || w.layout != QuantLayout::RowSplit || w.group != 64 ||
        w.group_size != 64 || w.scale_dtype != DType::FP16) {
        throw std::invalid_argument("HIP q5 linear_add requires Q5G64_F16S RowSplit");
    }

    const int n = residual_out.ne[0];
    const int k = x.ne[0];
    if (n != kRows || (k != 6144 && k != 17408) || w.n != n || w.k != k ||
        w.padded_shape[1] != k || w.qdata == nullptr || w.qhigh == nullptr ||
        w.scales == nullptr) {
        throw std::invalid_argument("HIP q5 linear_add shape/storage mismatch");
    }

    const std::int64_t t = x.ne[1];
    const std::size_t needed_bytes = static_cast<std::size_t>(w.n) * static_cast<std::size_t>(t) * sizeof(std::uint16_t);
    if (t > 1 && (ws.capacity() - ws.used()) >= needed_bytes) {
        auto scope = ws.scope();
        Tensor delta = ws.alloc(DType::BF16, {w.n, static_cast<std::int32_t>(t)});
        starlight::ops::linear(x, w, delta, stream);
        starlight::ops::residual_add(delta, residual_out, stream);
        return;
    }

    if (k == 6144) {
        launch_for_k<6144>(x, w, residual_out, stream);
    } else {
        launch_for_k<17408>(x, w, residual_out, stream);
    }
}

}
