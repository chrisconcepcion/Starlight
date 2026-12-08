#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_plan.h"
#include "backend/hip/q4_g64_gemv_donor.h"
#include "backend/hip/q45_g64_gemv_t1.cuh"
#include "core/device.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int K = 5120;
constexpr int QK_ROWS = 4096;
constexpr int VALUE_ROWS = 6144;
constexpr int VALUE_Z_ROWS = 12288;
constexpr int QKV_ROWS = 10240;

constexpr int GROUP = 64;
constexpr int WAVE = 32;
constexpr int BLOCK = 256;

using Bf16x8 = short __attribute__((ext_vector_type(8)));
using F32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__
float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(
        static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t u = __float_as_uint(x);

    if ((u & 0x7fffffffU) > 0x7f800000U)
        return static_cast<std::uint16_t>(
            (u >> 16) | 0x0040U);

    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__
float load_scale(
    const std::uint8_t* scales,
    std::int64_t g)
{
    const std::uint16_t bits =
        static_cast<std::uint16_t>(scales[g * 2]) |
        static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(
                scales[g * 2 + 1]) << 8);

    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__
int decode_q4(
    const std::uint8_t* group,
    int i)
{
    const std::uint8_t b = group[i >> 1];

    const unsigned u =
        (i & 1)
            ? static_cast<unsigned>(b >> 4)
            : static_cast<unsigned>(b & 0x0fU);

    return (u & 8U)
        ? static_cast<int>(u) - 16
        : static_cast<int>(u);
}

__device__ __forceinline__
int decode_q5(
    const std::uint8_t* low,
    const std::uint8_t* high,
    int i)
{
    const std::uint8_t b = low[i >> 1];

    const unsigned lo =
        (i & 1)
            ? static_cast<unsigned>(b >> 4)
            : static_cast<unsigned>(b & 0x0fU);

    const unsigned hi =
        (static_cast<unsigned>(high[i >> 3]) >>
         (i & 7)) & 1U;

    const unsigned u = lo | (hi << 4);

    return (u & 0x10U)
        ? static_cast<int>(u) - 32
        : static_cast<int>(u);
}

__device__ __forceinline__
float wave_sum(float x) {
    for (int d = 16; d > 0; d >>= 1)
        x += __shfl_down(x, d, 32);
    return x;
}

__device__ __forceinline__
float2 bf16_pair_to_float2(std::uint32_t bits) {
    return make_float2(
        bf16_to_float(static_cast<std::uint16_t>(bits)),
        bf16_to_float(static_cast<std::uint16_t>(bits >> 16)));
}

__device__ __forceinline__
int sign_extend_q4(unsigned value) {
    return (value & 8U) ? static_cast<int>(value) - 16 : static_cast<int>(value);
}

__device__ __forceinline__
int sign_extend_q5(unsigned value) {
    return (value & 0x10U) ? static_cast<int>(value) - 32 : static_cast<int>(value);
}

__device__ __forceinline__
void decode_q4_pair(const std::uint8_t* low, int pair, int& q0, int& q1) {
    const std::uint8_t packed = low[pair];
    q0 = sign_extend_q4(static_cast<unsigned>(packed & 0x0fU));
    q1 = sign_extend_q4(static_cast<unsigned>(packed >> 4));
}

__device__ __forceinline__
void decode_q5_pair(const std::uint8_t* low, const std::uint8_t* high, int pair,
                    int& q0, int& q1) {
    const std::uint8_t packed = low[pair];
    const std::uint8_t high_byte = high[pair >> 2];
    const int shift = (pair & 3) * 2;
    q0 = sign_extend_q5(static_cast<unsigned>(packed & 0x0fU) |
                        (((static_cast<unsigned>(high_byte) >> shift) & 1U) << 4));
    q1 = sign_extend_q5(static_cast<unsigned>(packed >> 4) |
                        (((static_cast<unsigned>(high_byte) >> (shift + 1)) & 1U) << 4));
}

__device__ __forceinline__ Bf16x8 decode_q4_scaled_bf16x8(const std::uint8_t* low, int k0,
                                                          float scale) {
    Bf16x8 out;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int q0;
        int q1;
        decode_q4_pair(low, (k0 >> 1) + i, q0, q1);
        out[i * 2]     = static_cast<short>(float_to_bf16_rne(static_cast<float>(q0) * scale));
        out[i * 2 + 1] = static_cast<short>(float_to_bf16_rne(static_cast<float>(q1) * scale));
    }
    return out;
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

__launch_bounds__(q45_gemv::kBlock, 2) __global__ void q4_gdn_qk_t4_direct_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ qkv) {
    constexpr int kTokens = 4;
    constexpr int kChunks = K / 8;
    constexpr int kGroups = K / GROUP;
    const int row         = static_cast<int>(blockIdx.x);
    if (row >= QK_ROWS) { return; }

    const auto* row_codes  = codes + static_cast<std::int64_t>(row) * kGroups * 32;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * kGroups * 2;
    float acc[kTokens]     = {};
#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < kChunks; chunk += q45_gemv::kBlock) {
        const int k0    = chunk * 8;
        const int group = k0 / GROUP;
        const int g_off = k0 - group * GROUP;
        const std::uint32_t packed = q45_gemv::load_nt_u32(
            reinterpret_cast<const std::uint32_t*>(row_codes + group * 32 + (g_off >> 1)));
        const float scale = q45_gemv::load_scale_nt(row_scales, group);
        float w[8];
        q45_gemv::decode_q4_eight(packed, w);
#pragma unroll
        for (int token = 0; token < kTokens; ++token) {
            float xs[8];
            q45_gemv::load_x8(x + static_cast<std::int64_t>(token) * K + k0, xs);
            acc[token] = q45_gemv::fma8(acc[token], scale, w, xs);
        }
    }

    __shared__ float warp_partial[kTokens][q45_gemv::kNwarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int token = 0; token < kTokens; ++token) {
        float sum = q45_gemv::reduce(acc[token], warp_partial[token]);
        if (warp == 0 && lane == 0) {
            qkv[static_cast<std::int64_t>(token) * QKV_ROWS + row] = float_to_bf16_rne(sum);
        }
        __syncthreads();
    }
}

__launch_bounds__(128, 4) __global__ void q5_gdn_value_z_t4_split4_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ qkv,
    std::uint16_t* __restrict__ z) {
    constexpr int kTokens = 4;
    constexpr int kSlabs = K / 1024;
    constexpr int kGroups = K / GROUP;
    __shared__ float partial[4][kTokens];

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int chunk = static_cast<int>(threadIdx.x) >> 5;
    const int row = static_cast<int>(blockIdx.x);
    const auto* code_row = codes + static_cast<std::int64_t>(row) * kGroups * 32;
    const auto* high_row = high + static_cast<std::int64_t>(row) * kGroups * 8;
    const auto* scale_row = scales + static_cast<std::int64_t>(row) * kGroups * 2;
    float acc[kTokens] = {};

#pragma unroll
    for (int slab = 0; slab < kSlabs; ++slab) {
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
        const std::uint32_t high_bits = static_cast<std::uint32_t>(*high_phase);
        const float scale = __half2float(__ushort_as_half(scale_bits));
        float weights[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned low = (packed >> (4 * i)) & 0x0fU;
            const unsigned code = low | (((high_bits >> i) & 1U) << 4);
            weights[i] = static_cast<float>(sign_extend_q5(code)) * scale;
        }

        const std::int64_t x_offset = static_cast<std::int64_t>(slab) * 1024 +
                                      chunk * 256 + lane * 8;
#pragma unroll
        for (int token = 0; token < kTokens; ++token) {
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

#pragma unroll
    for (int token = 0; token < kTokens; ++token) {
        const float sum = wave_sum(acc[token]);
        if (lane == 0) { partial[chunk][token] = sum; }
    }
    __syncthreads();

    if (chunk == 0 && lane < kTokens) {
        const float sum = partial[0][lane] + partial[1][lane] +
                          partial[2][lane] + partial[3][lane];
        if (row < VALUE_ROWS) {
            qkv[static_cast<std::int64_t>(lane) * QKV_ROWS + QK_ROWS + row] =
                float_to_bf16_rne(sum);
        } else {
            z[static_cast<std::int64_t>(lane) * VALUE_ROWS + row - VALUE_ROWS] =
                float_to_bf16_rne(sum);
        }
    }
}

__launch_bounds__(256, 2) __global__ void q4_q5_gdn_grouped_wmma_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ q4_codes,
    const std::uint8_t* __restrict__ q4_scales,
    const std::uint8_t* __restrict__ q5_codes,
    const std::uint8_t* __restrict__ q5_high,
    const std::uint8_t* __restrict__ q5_scales,
    std::uint16_t* __restrict__ qkv,
    std::uint16_t* __restrict__ z,
    int tokens) {
    constexpr int kBlockRows = 64;
    constexpr int kBlockCols = 32;
    constexpr int kBlockK = 64;
    constexpr int kGroups = K / GROUP;
    constexpr int kQ4Tiles = QK_ROWS / kBlockRows;
    constexpr int kQ5ValueTiles = VALUE_ROWS / kBlockRows;

    __shared__ __align__(16) std::uint8_t packed_low[kBlockRows * 32];
    __shared__ __align__(16) std::uint8_t packed_high[kBlockRows * 8];
    __shared__ __align__(16) std::uint16_t activation_shared[kBlockCols * kBlockK];
    __shared__ float scale_shared[kBlockRows];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row_wave = wave & 3;
    const int col_wave = wave >> 2;
    const int tile = static_cast<int>(blockIdx.x);
    const int token0 = static_cast<int>(blockIdx.y) * kBlockCols;
    const bool is_q4 = tile < kQ4Tiles;
    const bool is_value = !is_q4 && tile < kQ4Tiles + kQ5ValueTiles;
    const int source_row0 = is_q4
        ? tile * kBlockRows
        : (is_value ? tile - kQ4Tiles : tile - kQ4Tiles - kQ5ValueTiles) * kBlockRows +
              (is_value ? 0 : VALUE_ROWS);
    const int output_row0 = is_q4
        ? source_row0
        : (is_value ? QK_ROWS + source_row0 : source_row0 - VALUE_ROWS);
    const auto* codes = is_q4 ? q4_codes : q5_codes;
    const auto* scales = is_q4 ? q4_scales : q5_scales;
    F32x8 accum = {};

    auto* low_vec = reinterpret_cast<uint4*>(packed_low);
    auto* high_vec = reinterpret_cast<uint2*>(packed_high);
    auto* act_vec = reinterpret_cast<uint4*>(activation_shared);

#pragma unroll 1
    for (int k_tile = 0; k_tile < kGroups; ++k_tile) {
        if (tid < kBlockRows) {
            scale_shared[tid] = load_scale(
                scales, static_cast<std::int64_t>(source_row0 + tid) * kGroups + k_tile);
        }
        for (int item = tid; item < kBlockCols * 8; item += 256) {
            const int col = item >> 3;
            const int vec = item & 7;
            const int token = token0 + col;
            act_vec[col * 8 + vec] = token < tokens
                ? reinterpret_cast<const uint4*>(
                      x + static_cast<std::int64_t>(token) * K + k_tile * kBlockK)[vec]
                : uint4{0, 0, 0, 0};
        }
        for (int item = tid; item < kBlockRows * 2; item += 256) {
            const int local_row = item >> 1;
            const int vec = item & 1;
            const std::int64_t group_index =
                static_cast<std::int64_t>(source_row0 + local_row) * kGroups + k_tile;
            low_vec[local_row * 2 + vec] =
                reinterpret_cast<const uint4*>(codes + group_index * 32)[vec];
        }
        if (!is_q4) {
            for (int local_row = tid; local_row < kBlockRows; local_row += 256) {
                const std::int64_t group_index =
                    static_cast<std::int64_t>(source_row0 + local_row) * kGroups + k_tile;
                high_vec[local_row] =
                    *reinterpret_cast<const uint2*>(q5_high + group_index * 8);
            }
        }
        __syncthreads();

        const int local_row = row_wave * 16 + (lane & 15);
        const int local_col = col_wave * 16 + (lane & 15);
        const float scale = scale_shared[local_row];
        const std::uint8_t* low_row = packed_low + local_row * 32;
        const std::uint8_t* high_row = packed_high + local_row * 8;
#pragma unroll
        for (int k_step = 0; k_step < kBlockK; k_step += 16) {
            const int fragment_k = k_step + (lane >> 4) * 8;
            const Bf16x8 a = is_q4
                ? decode_q4_scaled_bf16x8(low_row, fragment_k, scale)
                : decode_q5_scaled_bf16x8(low_row, high_row, fragment_k, scale);
            Bf16x8 b;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                b[i] = static_cast<short>(
                    activation_shared[local_col * kBlockK + fragment_k + i]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, accum);
#endif
        }
        __syncthreads();
    }

    const int output_col = token0 + col_wave * 16 + (lane & 15);
    const int output_row = output_row0 + row_wave * 16 + (lane >> 4) * 8;
    if (output_col < tokens) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (is_q4 || is_value) {
                qkv[static_cast<std::int64_t>(output_col) * QKV_ROWS + output_row + i] =
                    float_to_bf16_rne(accum[i]);
            } else {
                z[static_cast<std::int64_t>(output_col) * VALUE_ROWS + output_row + i] =
                    float_to_bf16_rne(accum[i]);
            }
        }
    }
}

template <bool Q5>
__launch_bounds__(256, 2) __global__ void gdn_input_small_t_direct_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ qkv,
    std::uint16_t* __restrict__ z,
    int rows,
    int tokens) {
    constexpr int kWavesPerBlock = BLOCK / WAVE;
    constexpr int kGroups = K / GROUP;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * kWavesPerBlock + wave;
    if (row >= rows) { return; }

    const auto* row_codes = codes + static_cast<std::int64_t>(row) * kGroups * 32;
    const auto* row_high = Q5 ? high + static_cast<std::int64_t>(row) * kGroups * 8 : nullptr;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * kGroups * 2;
    float acc[16] = {};

    for (int group = 0; group < kGroups; ++group) {
        const int k0 = group * GROUP + lane;
        const int k1 = k0 + 32;
        const float scale = load_scale(row_scales, group);
        const int w0 = Q5 ? decode_q5(row_codes + group * 32, row_high + group * 8, lane)
                          : decode_q4(row_codes + group * 32, lane);
        const int w1 = Q5 ? decode_q5(row_codes + group * 32, row_high + group * 8, lane + 32)
                          : decode_q4(row_codes + group * 32, lane + 32);
        for (int token = 0; token < tokens; ++token) {
            const auto* token_x = x + static_cast<std::int64_t>(token) * K;
            acc[token] = fmaf(static_cast<float>(w0) * scale,
                              bf16_to_float(token_x[k0]), acc[token]);
            acc[token] = fmaf(static_cast<float>(w1) * scale,
                              bf16_to_float(token_x[k1]), acc[token]);
        }
    }

    for (int token = 0; token < tokens; ++token) {
        const float sum = wave_sum(acc[token]);
        if (lane != 0) { continue; }
        const auto value = float_to_bf16_rne(sum);
        if constexpr (!Q5) {
            qkv[static_cast<std::int64_t>(token) * QKV_ROWS + row] = value;
        } else if (row < VALUE_ROWS) {
            qkv[static_cast<std::int64_t>(token) * QKV_ROWS + QK_ROWS + row] = value;
        } else {
            z[static_cast<std::int64_t>(token) * VALUE_ROWS + row - VALUE_ROWS] = value;
        }
    }
}

__global__
void q4_gdn_qk_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ qkv,
    int tokens)
{
    constexpr int waves_per_block = BLOCK / WAVE;
    constexpr int groups = K / GROUP;

    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;

    const int item =
        int(blockIdx.x) * waves_per_block + wave;

    if (item >= QK_ROWS * tokens)
        return;

    const int token = item / QK_ROWS;
    const int row   = item - token * QK_ROWS;
    const std::uint16_t* token_x = x + std::int64_t(token) * K;

    const auto* row_codes =
        codes + std::int64_t(row) * groups * 32;

    const auto* row_scales =
        scales + std::int64_t(row) * groups * 2;

    float sum = 0.0f;

    for (int k = lane; k < K; k += WAVE) {
        const int g = k / GROUP;
        const int gi = k - g * GROUP;

        const int q =
            decode_q4(
                row_codes + g * 32,
                gi);

        const float s =
            load_scale(row_scales, g);

        sum +=
            bf16_to_float(token_x[k]) *
            float(q) *
            s;
    }

    sum = wave_sum(sum);

    if (lane == 0)
        qkv[std::int64_t(token) * QKV_ROWS + row] = float_to_bf16_rne(sum);
}

__global__
void q5_gdn_value_z_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ qkv,
    std::uint16_t* __restrict__ z,
    int tokens)
{
    constexpr int waves_per_block = BLOCK / WAVE;
    constexpr int groups = K / GROUP;

    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;

    const int item =
        int(blockIdx.x) * waves_per_block + wave;

    if (item >= VALUE_Z_ROWS * tokens)
        return;

    const int token = item / VALUE_Z_ROWS;
    const int row   = item - token * VALUE_Z_ROWS;
    const std::uint16_t* token_x = x + std::int64_t(token) * K;

    const auto* row_codes =
        codes + std::int64_t(row) * groups * 32;

    const auto* row_high =
        high + std::int64_t(row) * groups * 8;

    const auto* row_scales =
        scales + std::int64_t(row) * groups * 2;

    float sum = 0.0f;

    for (int k = lane; k < K; k += WAVE) {
        const int g = k / GROUP;
        const int gi = k - g * GROUP;

        const int q =
            decode_q5(
                row_codes + g * 32,
                row_high + g * 8,
                gi);

        const float s =
            load_scale(row_scales, g);

        sum +=
            bf16_to_float(token_x[k]) *
            float(q) *
            s;
    }

    sum = wave_sum(sum);

    if (lane == 0) {
        const std::uint16_t y =
            float_to_bf16_rne(sum);

        if (row < VALUE_ROWS) {
            qkv[std::int64_t(token) * QKV_ROWS + QK_ROWS + row] = y;
        } else {
            z[std::int64_t(token) * VALUE_ROWS + row - VALUE_ROWS] = y;
        }
    }
}

constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 64;
constexpr int kLds = 72;
constexpr int kThreads = 256;

__device__ __forceinline__ std::uint32_t f32_to_bf16_rne_bits(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}

__device__ __forceinline__ float half_bits_to_float(std::uint32_t bits) {
    union {
        unsigned short u;
        __half h;
    } cvt;
    cvt.u = static_cast<unsigned short>(bits);
    return __half2float(cvt.h);
}



struct ARegsQ4 {
    uint4 c0;
    std::uint32_t scale;
    bool valid;
};

__device__ __forceinline__ ARegsQ4 load_a_q4_gdn(const std::uint8_t* __restrict__ qdata,
                                                 const std::uint16_t* __restrict__ scales,
                                                 int grow, int n, int groups_per_row, int kt, int half) {
    ARegsQ4 r;
    r.c0 = make_uint4(0, 0, 0, 0);
    r.scale = 0;
    r.valid = false;
    if (grow >= n) { return r; }
    const std::int64_t gi = static_cast<std::int64_t>(grow) * groups_per_row + kt;
    r.c0 = *reinterpret_cast<const uint4*>(qdata + gi * 32 + half * 16);
    r.scale = scales[gi];
    r.valid = true;
    return r;
}

__device__ __forceinline__ void decode_store_a_q4_gdn(const ARegsQ4& r, std::uint16_t* __restrict__ dst,
                                                      int valid_elems) {
    const float scale = r.valid ? half_bits_to_float(r.scale) : 0.0f;
    const std::uint32_t words[4] = {r.c0.x, r.c0.y, r.c0.z, r.c0.w};
    std::uint32_t packed[16];
#pragma unroll
    for (int pair = 0; pair < 16; ++pair) {
        std::uint32_t bits[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = pair * 2 + i;
            const std::uint32_t nib = (words[e >> 3] >> (4 * (e & 7))) & 0xfU;
            const int q = sign_extend_q4(nib);
            const float value = (r.valid && e < valid_elems) ? static_cast<float>(q) * scale : 0.0f;
            bits[i] = f32_to_bf16_rne_bits(value);
        }
        packed[pair] = bits[0] | (bits[1] << 16);
    }
    uint4* d = reinterpret_cast<uint4*>(dst);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        d[v] = make_uint4(packed[4 * v], packed[4 * v + 1], packed[4 * v + 2], packed[4 * v + 3]);
    }
}

__launch_bounds__(kThreads) __global__ void qgemm_gdn_qk_wmma_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ qkv,
    int n, int k, int tokens, int groups_per_row) {
    __shared__ __attribute__((aligned(16))) std::uint16_t As[kBM * kLds];
    __shared__ __attribute__((aligned(16))) std::uint16_t Bs[kBN * kLds];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_half = lane >> 4;
    const int wr = wave & 3;
    const int wt = wave >> 2;
    const int r0 = static_cast<int>(blockIdx.x) * kBM;
    const int t0 = static_cast<int>(blockIdx.y) * kBN;

    const int a_row = tid >> 1;
    const int a_half = tid & 1;
    const int grow = r0 + a_row;
    const int b_chunk = tid & 7;
    const int b_tok0 = tid >> 3;

    const int nt = (k + kBK - 1) / kBK;

    ARegsQ4 ar = load_a_q4_gdn(qdata, scales, grow, n, groups_per_row, 0, a_half);
    uint4 br[4];
    auto load_b = [&](int kt) {
        const int kk = kt * kBK + b_chunk * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = t0 + b_tok0 + 32 * i;
            br[i] = (tok < tokens && kk < k)
                        ? *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * k + kk)
                        : make_uint4(0, 0, 0, 0);
        }
    };
    load_b(0);

    F32x8 acc[2][4];
#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[f][j] = F32x8{}; }
    }

    for (int kt = 0; kt < nt; ++kt) {
        __syncthreads();
        {
            const int kbase = kt * kBK + a_half * 32;
            int valid = k - kbase;
            valid = valid < 0 ? 0 : (valid > 32 ? 32 : valid);
            decode_store_a_q4_gdn(ar, &As[a_row * kLds + a_half * 32], valid);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<uint4*>(&Bs[(b_tok0 + 32 * i) * kLds + b_chunk * 8]) = br[i];
            }
        }
        __syncthreads();
        if (kt + 1 < nt) {
            ar = load_a_q4_gdn(qdata, scales, grow, n, groups_per_row, kt + 1, a_half);
            load_b(kt + 1);
        }
#pragma unroll
        for (int ks = 0; ks < kBK / 16; ++ks) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            using s16x16 = short __attribute__((ext_vector_type(16)));
            s16x16 a[2];
            s16x16 b[4];
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                a[f] = *reinterpret_cast<const s16x16*>(
                    &As[(wr * 32 + f * 16 + lane16) * kLds + ks * 16]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                b[j] = *reinterpret_cast<const s16x16*>(
                    &Bs[(wt * 64 + j * 16 + lane16) * kLds + ks * 16]);
            }
#pragma unroll
            for (int f = 0; f < 2; ++f) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[f][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[f], b[j], acc[f][j]);
                }
            }
#else
            Bf16x8 a[2];
            Bf16x8 b[4];
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                a[f] = *reinterpret_cast<const Bf16x8*>(
                    &As[(wr * 32 + f * 16 + lane16) * kLds + ks * 16 + lane_half * 8]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                b[j] = *reinterpret_cast<const Bf16x8*>(
                    &Bs[(wt * 64 + j * 16 + lane16) * kLds + ks * 16 + lane_half * 8]);
            }
#pragma unroll
            for (int f = 0; f < 2; ++f) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#if defined(__HIP_DEVICE_COMPILE__)
                    acc[f][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[f], b[j], acc[f][j]);
#endif
                }
            }
#endif
        }
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[f][j] = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(acc[f][j], lane_half != 0);
        }
    }
#endif

#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tok = t0 + wt * 64 + j * 16 + lane16;
            const int row = r0 + wr * 32 + f * 16 + lane_half * 8;
            if (tok >= tokens || row >= n) { continue; }
            std::uint32_t bits[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float value = acc[f][j][i];
                bits[i] = ((__float_as_uint(value) & 0x7fffffffU) > 0x7f800000U)
                              ? ((__float_as_uint(value) >> 16) | 0x0040U)
                              : f32_to_bf16_rne_bits(value);
            }
            std::uint16_t* o = qkv + static_cast<std::int64_t>(tok) * QKV_ROWS + row;
            *reinterpret_cast<uint4*>(o) =
                make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                           bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
        }
    }
}

struct ARegsQ5 {
    uint4 c0;
    std::uint32_t h0;
    std::uint32_t scale;
    bool valid;
};

__device__ __forceinline__ ARegsQ5 load_a_q5_gdn(const std::uint8_t* __restrict__ qdata,
                                                 const std::uint8_t* __restrict__ qhigh,
                                                 const std::uint16_t* __restrict__ scales,
                                                 int grow, int n, int groups_per_row, int kt, int half) {
    ARegsQ5 r;
    r.c0 = make_uint4(0, 0, 0, 0);
    r.h0 = 0;
    r.scale = 0;
    r.valid = false;
    if (grow >= n) { return r; }
    const std::int64_t gi = static_cast<std::int64_t>(grow) * groups_per_row + kt;
    r.c0 = *reinterpret_cast<const uint4*>(qdata + gi * 32 + half * 16);
    r.h0 = *reinterpret_cast<const std::uint32_t*>(qhigh + gi * 8 + half * 4);
    r.scale = scales[gi];
    r.valid = true;
    return r;
}

__device__ __forceinline__ void decode_store_a_q5_gdn(const ARegsQ5& r, std::uint16_t* __restrict__ dst,
                                                      int valid_elems) {
    const float scale = r.valid ? half_bits_to_float(r.scale) : 0.0f;
    const std::uint32_t words[4] = {r.c0.x, r.c0.y, r.c0.z, r.c0.w};
    std::uint32_t packed[16];
#pragma unroll
    for (int pair = 0; pair < 16; ++pair) {
        std::uint32_t bits[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = pair * 2 + i;
            const std::uint32_t nib = (words[e >> 3] >> (4 * (e & 7))) & 0xfU;
            const std::uint32_t hb = (r.h0 >> e) & 1U;
            const int q = sign_extend_q5(nib | (hb << 4));
            const float value = (r.valid && e < valid_elems) ? static_cast<float>(q) * scale : 0.0f;
            bits[i] = f32_to_bf16_rne_bits(value);
        }
        packed[pair] = bits[0] | (bits[1] << 16);
    }
    uint4* d = reinterpret_cast<uint4*>(dst);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        d[v] = make_uint4(packed[4 * v], packed[4 * v + 1], packed[4 * v + 2], packed[4 * v + 3]);
    }
}

__launch_bounds__(kThreads) __global__ void qgemm_gdn_vz_wmma_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint8_t* __restrict__ qhigh,
    const std::uint16_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ qkv,
    std::uint16_t* __restrict__ z,
    int n, int k, int tokens, int groups_per_row) {
    __shared__ __attribute__((aligned(16))) std::uint16_t As[kBM * kLds];
    __shared__ __attribute__((aligned(16))) std::uint16_t Bs[kBN * kLds];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_half = lane >> 4;
    const int wr = wave & 3;
    const int wt = wave >> 2;
    const int r0 = static_cast<int>(blockIdx.x) * kBM;
    const int t0 = static_cast<int>(blockIdx.y) * kBN;

    const int a_row = tid >> 1;
    const int a_half = tid & 1;
    const int grow = r0 + a_row;
    const int b_chunk = tid & 7;
    const int b_tok0 = tid >> 3;

    const int nt = (k + kBK - 1) / kBK;

    ARegsQ5 ar = load_a_q5_gdn(qdata, qhigh, scales, grow, n, groups_per_row, 0, a_half);
    uint4 br[4];
    auto load_b = [&](int kt) {
        const int kk = kt * kBK + b_chunk * 8;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = t0 + b_tok0 + 32 * i;
            br[i] = (tok < tokens && kk < k)
                        ? *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * k + kk)
                        : make_uint4(0, 0, 0, 0);
        }
    };
    load_b(0);

    F32x8 acc[2][4];
#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { acc[f][j] = F32x8{}; }
    }

    for (int kt = 0; kt < nt; ++kt) {
        __syncthreads();
        {
            const int kbase = kt * kBK + a_half * 32;
            int valid = k - kbase;
            valid = valid < 0 ? 0 : (valid > 32 ? 32 : valid);
            decode_store_a_q5_gdn(ar, &As[a_row * kLds + a_half * 32], valid);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<uint4*>(&Bs[(b_tok0 + 32 * i) * kLds + b_chunk * 8]) = br[i];
            }
        }
        __syncthreads();
        if (kt + 1 < nt) {
            ar = load_a_q5_gdn(qdata, qhigh, scales, grow, n, groups_per_row, kt + 1, a_half);
            load_b(kt + 1);
        }
#pragma unroll
        for (int ks = 0; ks < kBK / 16; ++ks) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            using s16x16 = short __attribute__((ext_vector_type(16)));
            s16x16 a[2];
            s16x16 b[4];
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                a[f] = *reinterpret_cast<const s16x16*>(
                    &As[(wr * 32 + f * 16 + lane16) * kLds + ks * 16]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                b[j] = *reinterpret_cast<const s16x16*>(
                    &Bs[(wt * 64 + j * 16 + lane16) * kLds + ks * 16]);
            }
#pragma unroll
            for (int f = 0; f < 2; ++f) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[f][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[f], b[j], acc[f][j]);
                }
            }
#else
            Bf16x8 a[2];
            Bf16x8 b[4];
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                a[f] = *reinterpret_cast<const Bf16x8*>(
                    &As[(wr * 32 + f * 16 + lane16) * kLds + ks * 16 + lane_half * 8]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                b[j] = *reinterpret_cast<const Bf16x8*>(
                    &Bs[(wt * 64 + j * 16 + lane16) * kLds + ks * 16 + lane_half * 8]);
            }
#pragma unroll
            for (int f = 0; f < 2; ++f) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
#if defined(__HIP_DEVICE_COMPILE__)
                    acc[f][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[f], b[j], acc[f][j]);
#endif
                }
            }
#endif
        }
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[f][j] = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(acc[f][j], lane_half != 0);
        }
    }
#endif

#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tok = t0 + wt * 64 + j * 16 + lane16;
            const int row = r0 + wr * 32 + f * 16 + lane_half * 8;
            if (tok >= tokens || row >= n) { continue; }
            std::uint32_t bits[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float value = acc[f][j][i];
                bits[i] = ((__float_as_uint(value) & 0x7fffffffU) > 0x7f800000U)
                              ? ((__float_as_uint(value) >> 16) | 0x0040U)
                              : f32_to_bf16_rne_bits(value);
            }
            std::uint16_t* o = (row < VALUE_ROWS)
                ? (qkv + static_cast<std::int64_t>(tok) * QKV_ROWS + (QK_ROWS + row))
                : (z + static_cast<std::int64_t>(tok) * VALUE_ROWS + (row - VALUE_ROWS));

            *reinterpret_cast<uint4*>(o) =
                make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                           bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
        }
    }
}

}

void q4_q5_gdn_input_dispatch(
    const Tensor& x,
    const Weight& qk_weight,
    const Weight& value_z_weight,
    Tensor& qkv,
    Tensor& z,
    GpuStream stream)
{
    if (x.dtype != DType::BF16 ||
        qkv.dtype != DType::BF16 ||
        z.dtype != DType::BF16 ||
        x.ne[0] != K ||
        x.ne[1] <= 0 ||
        qkv.ne[0] != QKV_ROWS ||
        qkv.ne[1] != x.ne[1] ||
        z.ne[0] != VALUE_ROWS ||
        z.ne[1] != x.ne[1]) {
        throw std::invalid_argument(
            "HIP Q4/Q5 GDN input requires Qwen27 geometry");
    }

    if (qk_weight.qtype != QType::Q4G64_F16S ||
        qk_weight.layout != QuantLayout::RowSplit ||
        qk_weight.group != 64 ||
        qk_weight.group_size != 64 ||
        qk_weight.scale_dtype != DType::FP16 ||
        qk_weight.n != QK_ROWS ||
        qk_weight.k != K ||
        qk_weight.padded_shape[1] != K ||
        qk_weight.qdata == nullptr ||
        qk_weight.scales == nullptr) {
        throw std::invalid_argument(
            "HIP GDN qk weight mismatch");
    }

    if (value_z_weight.qtype != QType::Q5G64_F16S ||
        value_z_weight.layout != QuantLayout::RowSplit ||
        value_z_weight.group != 64 ||
        value_z_weight.group_size != 64 ||
        value_z_weight.scale_dtype != DType::FP16 ||
        value_z_weight.n != VALUE_Z_ROWS ||
        value_z_weight.k != K ||
        value_z_weight.padded_shape[1] != K ||
        value_z_weight.qdata == nullptr ||
        value_z_weight.qhigh == nullptr ||
        value_z_weight.scales == nullptr) {
        throw std::invalid_argument(
            "HIP GDN value_z weight mismatch");
    }

    if (x.ne[1] == 4) {
        hipLaunchKernelGGL(
            q5_gdn_value_z_t4_split4_kernel,
            dim3(VALUE_Z_ROWS),
            dim3(128),
            0,
            stream,
            static_cast<const std::uint16_t*>(x.data),
            static_cast<const std::uint8_t*>(value_z_weight.qdata),
            static_cast<const std::uint8_t*>(value_z_weight.qhigh),
            static_cast<const std::uint8_t*>(value_z_weight.scales),
            static_cast<std::uint16_t*>(qkv.data),
            static_cast<std::uint16_t*>(z.data));
        STARLIGHT_GPU_CHECK(hipGetLastError());

        hipLaunchKernelGGL(
            q4_gdn_qk_t4_direct_kernel,
            dim3(QK_ROWS),
            dim3(q45_gemv::kBlock),
            0,
            stream,
            static_cast<const std::uint16_t*>(x.data),
            static_cast<const std::uint8_t*>(qk_weight.qdata),
            static_cast<const std::uint8_t*>(qk_weight.scales),
            static_cast<std::uint16_t*>(qkv.data));
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    if (x.ne[1] >= 64) {
        constexpr int groups = K / GROUP;
        const int tokens = static_cast<int>(x.ne[1]);
        const dim3 grid_qk(static_cast<unsigned>((QK_ROWS + kBM - 1) / kBM),
                           static_cast<unsigned>((tokens + kBN - 1) / kBN));
        hipLaunchKernelGGL(
            qgemm_gdn_qk_wmma_kernel,
            grid_qk, dim3(kThreads), 0, stream,
            static_cast<const std::uint8_t*>(qk_weight.qdata),
            reinterpret_cast<const std::uint16_t*>(qk_weight.scales),
            static_cast<const std::uint16_t*>(x.data),
            static_cast<std::uint16_t*>(qkv.data),
            QK_ROWS, K, tokens, groups);
        STARLIGHT_GPU_CHECK(hipGetLastError());

        const dim3 grid_vz(static_cast<unsigned>((VALUE_Z_ROWS + kBM - 1) / kBM),
                           static_cast<unsigned>((tokens + kBN - 1) / kBN));
        hipLaunchKernelGGL(
            qgemm_gdn_vz_wmma_kernel,
            grid_vz, dim3(kThreads), 0, stream,
            static_cast<const std::uint8_t*>(value_z_weight.qdata),
            static_cast<const std::uint8_t*>(value_z_weight.qhigh),
            reinterpret_cast<const std::uint16_t*>(value_z_weight.scales),
            static_cast<const std::uint16_t*>(x.data),
            static_cast<std::uint16_t*>(qkv.data),
            static_cast<std::uint16_t*>(z.data),
            VALUE_Z_ROWS, K, tokens, groups);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    if (x.ne[1] >= 17) {
        constexpr int kGroupedTiles = QK_ROWS / 64 + VALUE_Z_ROWS / 64;
        hipLaunchKernelGGL(
            q4_q5_gdn_grouped_wmma_kernel,
            dim3(kGroupedTiles, static_cast<unsigned>((x.ne[1] + 31) / 32)),
            dim3(256),
            0,
            stream,
            static_cast<const std::uint16_t*>(x.data),
            static_cast<const std::uint8_t*>(qk_weight.qdata),
            static_cast<const std::uint8_t*>(qk_weight.scales),
            static_cast<const std::uint8_t*>(value_z_weight.qdata),
            static_cast<const std::uint8_t*>(value_z_weight.qhigh),
            static_cast<const std::uint8_t*>(value_z_weight.scales),
            static_cast<std::uint16_t*>(qkv.data),
            static_cast<std::uint16_t*>(z.data),
            x.ne[1]);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    if (x.ne[1] > 1) {
        constexpr int kWavesPerBlock = BLOCK / WAVE;
        hipLaunchKernelGGL(
            (gdn_input_small_t_direct_kernel<false>),
            dim3((QK_ROWS + kWavesPerBlock - 1) / kWavesPerBlock),
            dim3(BLOCK), 0, stream,
            static_cast<const std::uint16_t*>(x.data),
            static_cast<const std::uint8_t*>(qk_weight.qdata),
            static_cast<const std::uint8_t*>(nullptr),
            static_cast<const std::uint8_t*>(qk_weight.scales),
            static_cast<std::uint16_t*>(qkv.data),
            static_cast<std::uint16_t*>(z.data), QK_ROWS, x.ne[1]);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        hipLaunchKernelGGL(
            (gdn_input_small_t_direct_kernel<true>),
            dim3((VALUE_Z_ROWS + kWavesPerBlock - 1) / kWavesPerBlock),
            dim3(BLOCK), 0, stream,
            static_cast<const std::uint16_t*>(x.data),
            static_cast<const std::uint8_t*>(value_z_weight.qdata),
            static_cast<const std::uint8_t*>(value_z_weight.qhigh),
            static_cast<const std::uint8_t*>(value_z_weight.scales),
            static_cast<std::uint16_t*>(qkv.data),
            static_cast<std::uint16_t*>(z.data), VALUE_Z_ROWS, x.ne[1]);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    q45_gemv::launch<K, QK_ROWS, false, QK_ROWS, 0, false>(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint8_t*>(qk_weight.qdata), static_cast<const std::uint8_t*>(nullptr),
        static_cast<const std::uint8_t*>(qk_weight.scales), static_cast<std::uint16_t*>(qkv.data),
        static_cast<std::uint16_t*>(nullptr), stream);
    STARLIGHT_GPU_CHECK(hipGetLastError());

    q45_gemv::launch<K, VALUE_Z_ROWS, true, VALUE_ROWS, QK_ROWS, false>(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint8_t*>(value_z_weight.qdata),
        static_cast<const std::uint8_t*>(value_z_weight.qhigh),
        static_cast<const std::uint8_t*>(value_z_weight.scales),
        static_cast<std::uint16_t*>(qkv.data), static_cast<std::uint16_t*>(z.data), stream);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

void q4_gdn_qk_t1_current_launch(const Tensor& x, const Weight& qk_weight, Tensor& qkv,
                                 GpuStream stream) {
    if (x.dtype != DType::BF16 || qkv.dtype != DType::BF16 || x.ne[0] != K || x.ne[1] != 1 ||
        qkv.ne[0] != QKV_ROWS || qkv.ne[1] != 1 || qk_weight.qtype != QType::Q4G64_F16S ||
        qk_weight.qdata == nullptr || qk_weight.scales == nullptr) {
        throw std::invalid_argument("q4_gdn_qk_t1_current requires Q4 GDN QK 4096x5120 T=1");
    }
    constexpr int waves_per_block = BLOCK / WAVE;
    const int qk_grid = (QK_ROWS + waves_per_block - 1) / waves_per_block;
    hipLaunchKernelGGL(q4_gdn_qk_kernel, dim3(qk_grid), dim3(BLOCK), 0, stream,
                       static_cast<const std::uint16_t*>(x.data),
                       static_cast<const std::uint8_t*>(qk_weight.qdata),
                       static_cast<const std::uint8_t*>(qk_weight.scales),
                       static_cast<std::uint16_t*>(qkv.data), 1);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

GemvKernelAttrs q4_gdn_qk_t1_current_attrs() {
    GemvKernelAttrs out;
    hipFuncAttributes attr{};
    const void* kernel = reinterpret_cast<const void*>(q4_gdn_qk_kernel);
    if (hipFuncGetAttributes(&attr, kernel) == hipSuccess) {
        out.registers             = attr.numRegs;
        out.local_memory_bytes    = static_cast<int>(attr.localSizeBytes);
        out.shared_bytes          = static_cast<int>(attr.sharedSizeBytes);
        out.max_threads_per_block = attr.maxThreadsPerBlock;
    }
    int occ = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernel, BLOCK, 0) == hipSuccess) {
        out.occupancy_blocks_per_cu = occ;
    }
    return out;
}

}
