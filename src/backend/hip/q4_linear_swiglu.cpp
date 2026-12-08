#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"
#include "backend/hip/q45_g64_gemv_t1.cuh"
#include "backend/hip/ops/linear.h"
#include "backend/hip/ops/q4_dot4_gemv.h"
#include "starlight/ops/silu_mul.h"
#include "core/device.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int K = 5120;
constexpr int OUT = 17408;
constexpr int N = OUT * 2;
constexpr int GROUP = 64;
constexpr int BLOCK = 256;
constexpr int WAVE = 32;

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
        static_cast<std::uint16_t>(scales[g*2]) |
        static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(scales[g*2+1]) << 8);

    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__
int q4_at(const std::uint8_t* row, int i) {
    const std::uint8_t b = row[i >> 1];
    const unsigned u =
        (i & 1) ? unsigned(b >> 4) : unsigned(b & 15);

    return (u & 8) ? int(u) - 16 : int(u);
}

__device__ __forceinline__
float wave_sum(float x) {
    for (int d = 16; d > 0; d >>= 1)
        x += __shfl_down(x, d, 32);
    return x;
}

__device__ __forceinline__
float silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ Bf16x8 decode_q4_bf16x8(const std::uint8_t* packed, int k0) {
    Bf16x8 out;
    const std::uint8_t* bytes = packed + (k0 >> 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b = bytes[i];
        const int q0 = (static_cast<int>(b & 0x0fU) ^ 8) - 8;
        const int q1 = (static_cast<int>(b >> 4) ^ 8) - 8;
        out[i * 2]     = static_cast<short>(float_to_bf16_rne(static_cast<float>(q0)));
        out[i * 2 + 1] = static_cast<short>(float_to_bf16_rne(static_cast<float>(q1)));
    }
    return out;
}

__launch_bounds__(q45_gemv::kBlock, 2) __global__ void q4_swiglu_t1_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::uint16_t* __restrict__ out) {
    constexpr int groups = K / GROUP;
    const int row        = static_cast<int>(blockIdx.x);
    if (row >= OUT) { return; }

    const auto* gate_codes  = codes + static_cast<std::int64_t>(row) * groups * 32;
    const auto* up_codes    = codes + static_cast<std::int64_t>(row + OUT) * groups * 32;
    const auto* gate_scales = scales + static_cast<std::int64_t>(row) * groups * 2;
    const auto* up_scales   = scales + static_cast<std::int64_t>(row + OUT) * groups * 2;

    float gate_acc = 0.0f;
    float up_acc   = 0.0f;
    q45_gemv::accumulate_q4_pair<K, true>(x, gate_codes, gate_scales, up_codes, up_scales, gate_acc,
                                          up_acc);

    __shared__ float gate_partial[q45_gemv::kNwarps];
    __shared__ float up_partial[q45_gemv::kNwarps];
    float gate_sum = 0.0f;
    float up_sum   = 0.0f;
    q45_gemv::reduce_pair(gate_acc, up_acc, gate_partial, up_partial, gate_sum, up_sum);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    if (warp == 0 && lane == 0) {
        out[row] = float_to_bf16_rne(silu(gate_sum) * up_sum);
    }
}

__launch_bounds__(q45_gemv::kBlock, 2) __global__ void q4_swiglu_t4_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::uint16_t* __restrict__ out) {
    constexpr int kTokens = 4;
    constexpr int groups  = K / GROUP;
    constexpr int kChunks = K / 8;
    const int row         = static_cast<int>(blockIdx.x);
    if (row >= OUT) { return; }

    const auto* gate_codes  = codes + static_cast<std::int64_t>(row) * groups * 32;
    const auto* up_codes    = codes + static_cast<std::int64_t>(row + OUT) * groups * 32;
    const auto* gate_scales = scales + static_cast<std::int64_t>(row) * groups * 2;
    const auto* up_scales   = scales + static_cast<std::int64_t>(row + OUT) * groups * 2;

    float gate_acc[kTokens] = {};
    float up_acc[kTokens]   = {};
#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < kChunks; chunk += q45_gemv::kBlock) {
        const int k0         = chunk * 8;
        const int group      = k0 / GROUP;
        const int g_off      = k0 - group * GROUP;
        const int packed_off = group * 32 + (g_off >> 1);
        const std::uint32_t packed0 =
            q45_gemv::load_nt_u32(reinterpret_cast<const std::uint32_t*>(gate_codes + packed_off));
        const std::uint32_t packed1 =
            q45_gemv::load_nt_u32(reinterpret_cast<const std::uint32_t*>(up_codes + packed_off));
        const float scale0 = q45_gemv::load_scale_nt(gate_scales, group);
        const float scale1 = q45_gemv::load_scale_nt(up_scales, group);
        float w0[8];
        float w1[8];
        q45_gemv::decode_q4_eight(packed0, w0);
        q45_gemv::decode_q4_eight(packed1, w1);
        float xs[kTokens][8];
#pragma unroll
        for (int token = 0; token < kTokens; ++token) {
            q45_gemv::load_x8(x + static_cast<std::int64_t>(token) * K + k0, xs[token]);
        }
#pragma unroll
        for (int token = 0; token < kTokens; ++token) {
            gate_acc[token] = q45_gemv::fma8(gate_acc[token], scale0, w0, xs[token]);
            up_acc[token]   = q45_gemv::fma8(up_acc[token], scale1, w1, xs[token]);
        }
    }

    __shared__ float gate_partial[kTokens][q45_gemv::kNwarps];
    __shared__ float up_partial[kTokens][q45_gemv::kNwarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int token = 0; token < kTokens; ++token) {
        gate_acc[token] = q45_gemv::wave_sum(gate_acc[token]);
        up_acc[token]   = q45_gemv::wave_sum(up_acc[token]);
        if (lane == 0) {
            gate_partial[token][warp] = gate_acc[token];
            up_partial[token][warp]   = up_acc[token];
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int token = 0; token < kTokens; ++token) {
            float gate_sum = lane < q45_gemv::kNwarps ? gate_partial[token][lane] : 0.0f;
            float up_sum   = lane < q45_gemv::kNwarps ? up_partial[token][lane] : 0.0f;
            gate_sum += __shfl_down(gate_sum, 4, WAVE);
            gate_sum += __shfl_down(gate_sum, 2, WAVE);
            gate_sum += __shfl_down(gate_sum, 1, WAVE);
            up_sum += __shfl_down(up_sum, 4, WAVE);
            up_sum += __shfl_down(up_sum, 2, WAVE);
            up_sum += __shfl_down(up_sum, 1, WAVE);
            if (lane == 0) {
                out[static_cast<std::int64_t>(token) * OUT + row] =
                    float_to_bf16_rne(silu(gate_sum) * up_sum);
            }
        }
    }
}

template <int Tokens>
__launch_bounds__(q45_gemv::kBlock, 2) __global__ void q4_swiglu_tn_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::uint16_t* __restrict__ out) {
    static_assert(Tokens == 6 || Tokens == 8, "packed Q4 SwiGLU path covers T=6 and T=8");
    constexpr int groups  = K / GROUP;
    constexpr int kChunks = K / 8;
    const int row         = static_cast<int>(blockIdx.x);
    if (row >= OUT) { return; }

    const auto* gate_codes  = codes + static_cast<std::int64_t>(row) * groups * 32;
    const auto* up_codes    = codes + static_cast<std::int64_t>(row + OUT) * groups * 32;
    const auto* gate_scales = scales + static_cast<std::int64_t>(row) * groups * 2;
    const auto* up_scales   = scales + static_cast<std::int64_t>(row + OUT) * groups * 2;

    float gate_acc[Tokens] = {};
    float up_acc[Tokens]   = {};
#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < kChunks; chunk += q45_gemv::kBlock) {
        const int k0         = chunk * 8;
        const int group      = k0 / GROUP;
        const int g_off      = k0 - group * GROUP;
        const int packed_off = group * 32 + (g_off >> 1);
        const std::uint32_t packed0 =
            q45_gemv::load_nt_u32(reinterpret_cast<const std::uint32_t*>(gate_codes + packed_off));
        const std::uint32_t packed1 =
            q45_gemv::load_nt_u32(reinterpret_cast<const std::uint32_t*>(up_codes + packed_off));
        const float scale0 = q45_gemv::load_scale_nt(gate_scales, group);
        const float scale1 = q45_gemv::load_scale_nt(up_scales, group);
        float w0[8];
        float w1[8];
        q45_gemv::decode_q4_eight(packed0, w0);
        q45_gemv::decode_q4_eight(packed1, w1);
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float xs[8];
            q45_gemv::load_x8(x + static_cast<std::int64_t>(token) * K + k0, xs);
            gate_acc[token] = q45_gemv::fma8(gate_acc[token], scale0, w0, xs);
            up_acc[token]   = q45_gemv::fma8(up_acc[token], scale1, w1, xs);
        }
    }

    __shared__ float gate_partial[Tokens][q45_gemv::kNwarps];
    __shared__ float up_partial[Tokens][q45_gemv::kNwarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        gate_acc[token] = q45_gemv::wave_sum(gate_acc[token]);
        up_acc[token]   = q45_gemv::wave_sum(up_acc[token]);
        if (lane == 0) {
            gate_partial[token][warp] = gate_acc[token];
            up_partial[token][warp]   = up_acc[token];
        }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float gate_sum = lane < q45_gemv::kNwarps ? gate_partial[token][lane] : 0.0f;
            float up_sum   = lane < q45_gemv::kNwarps ? up_partial[token][lane] : 0.0f;
            gate_sum += __shfl_down(gate_sum, 4, WAVE);
            gate_sum += __shfl_down(gate_sum, 2, WAVE);
            gate_sum += __shfl_down(gate_sum, 1, WAVE);
            up_sum += __shfl_down(up_sum, 4, WAVE);
            up_sum += __shfl_down(up_sum, 2, WAVE);
            up_sum += __shfl_down(up_sum, 1, WAVE);
            if (lane == 0) {
                out[static_cast<std::int64_t>(token) * OUT + row] =
                    float_to_bf16_rne(silu(gate_sum) * up_sum);
            }
        }
    }
}

template <int TILE_COLS>
__launch_bounds__(256, 2) __global__ void q4_swiglu_small_t_wmma_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out,
    int tokens)
{
    constexpr int kWarps = 8;
    constexpr int kTileK = 64;
    constexpr int kColumnTiles = TILE_COLS / 16;
    constexpr int kRowGroups = kWarps / kColumnTiles;
    constexpr int kLogicalRows = kRowGroups * 8;
    constexpr int kWeightRows = kLogicalRows * 2;
    constexpr int kQuantGroups = K / GROUP;
    constexpr int kActiveWarps = kRowGroups * kColumnTiles;
    static_assert(TILE_COLS == 16 || TILE_COLS == 32 || TILE_COLS == 48 || TILE_COLS == 128);

    __shared__ __align__(16) std::uint8_t packed_codes[kWeightRows * 32];
    __shared__ __align__(16) std::uint16_t activations[TILE_COLS * kTileK];
    __shared__ float group_scales[kWeightRows];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const bool active = wave < kActiveWarps;
    const int row_group = active ? wave % kRowGroups : 0;
    const int column_tile = active ? wave / kRowGroups : 0;
    const int output_row0 = static_cast<int>(blockIdx.x) * kLogicalRows;
    const int token0 = static_cast<int>(blockIdx.y) * TILE_COLS;
    F32x8 accum = {};

    auto* packed_vec = reinterpret_cast<uint4*>(packed_codes);
    auto* act_vec = reinterpret_cast<uint4*>(activations);

#pragma unroll 1
    for (int quant_group = 0; quant_group < kQuantGroups; ++quant_group) {
        const int k0 = quant_group * kTileK;

        for (int item = tid; item < TILE_COLS * 8; item += BLOCK) {
            const int col = item >> 3;
            const int vec = item & 7;
            const int token = token0 + col;
            act_vec[col * 8 + vec] = token < tokens
                ? reinterpret_cast<const uint4*>(
                      x + static_cast<std::int64_t>(token) * K + k0)[vec]
                : uint4{0, 0, 0, 0};
        }

        for (int item = tid; item < kWeightRows * 2; item += BLOCK) {
            const int local_row = item >> 1;
            const int vec = item & 1;
            const int local_group = local_row / 16;
            const int row_in_group = local_row - local_group * 16;
            const int weight_row = output_row0 + local_group * 8 + (row_in_group & 7) +
                                   (row_in_group >= 8 ? OUT : 0);
            const std::int64_t quant_index =
                static_cast<std::int64_t>(weight_row) * kQuantGroups + quant_group;
            packed_vec[local_row * 2 + vec] =
                reinterpret_cast<const uint4*>(codes + quant_index * 32)[vec];
        }
        for (int local_row = tid; local_row < kWeightRows; local_row += BLOCK) {
            const int local_group = local_row / 16;
            const int row_in_group = local_row - local_group * 16;
            const int weight_row = output_row0 + local_group * 8 + (row_in_group & 7) +
                                   (row_in_group >= 8 ? OUT : 0);
            group_scales[local_row] = load_scale(
                scales,
                static_cast<std::int64_t>(weight_row) * kQuantGroups + quant_group);
        }
        __syncthreads();

        F32x8 group_acc = {};
        if (active) {
            const int a_row = row_group * 16 + (lane & 15);
            const int b_row = column_tile * 16 + (lane & 15);
            const std::uint8_t* packed_row = packed_codes + a_row * 32;
#pragma unroll
            for (int k_step = 0; k_step < kTileK; k_step += 16) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                using s16x16 = short __attribute__((ext_vector_type(16)));
                const Bf16x8 a0 = decode_q4_bf16x8(packed_row, k_step);
                const Bf16x8 a1 = decode_q4_bf16x8(packed_row, k_step + 8);
                union { Bf16x8 v[2]; s16x16 r; } ua;
                ua.v[0] = a0; ua.v[1] = a1;
                const s16x16 b_vec = *reinterpret_cast<const s16x16*>(&activations[b_row * kTileK + k_step]);
                group_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ua.r, b_vec, group_acc);
#else
                const int fragment_k = k_step + (lane >> 4) * 8;
                const Bf16x8 a = decode_q4_bf16x8(packed_row, fragment_k);
                Bf16x8 b;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    b[i] = static_cast<short>(
                        activations[b_row * kTileK + fragment_k + i]);
                }
#if defined(__HIP_DEVICE_COMPILE__)
                group_acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    a, b, group_acc);
#endif
#endif
            }
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            group_acc = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(group_acc, (lane >> 4) != 0);
#endif
        }

        const int result_row0 = (lane >> 4) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (active) {
                accum[i] = fmaf(
                    group_acc[i],
                    group_scales[row_group * 16 + result_row0 + i],
                    accum[i]);
            }
        }
        __syncthreads();
    }

    const int token = token0 + column_tile * 16 + (lane & 15);
    F32x8 up_acc;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        up_acc[i] = __shfl(accum[i], (lane & 15) + 16, WAVE);
    }
    if (active && lane < 16 && token < tokens) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[static_cast<std::int64_t>(token) * OUT + output_row0 + row_group * 8 + i] =
                float_to_bf16_rne(silu(accum[i]) * up_acc[i]);
        }
    }
}

__global__
void q4_swiglu_t_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out,
    std::int32_t tokens)
{
    constexpr int waves_per_block = BLOCK / WAVE;
    constexpr int groups = K / GROUP;

    const int wave = int(threadIdx.x) >> 5;
    const int lane = int(threadIdx.x) & 31;
    const int row = int(blockIdx.x) * waves_per_block + wave;
    const int token = int(blockIdx.y);

    if (row >= OUT || token >= tokens)
        return;

    const int gate_row = row;
    const int up_row = row + OUT;
    const std::uint8_t* gate_codes =
        codes + std::int64_t(gate_row) * groups * 32;
    const std::uint8_t* up_codes =
        codes + std::int64_t(up_row) * groups * 32;
    const std::uint8_t* gate_scales =
        scales + std::int64_t(gate_row) * groups * 2;
    const std::uint8_t* up_scales =
        scales + std::int64_t(up_row) * groups * 2;
    const std::uint16_t* x_col = x + std::int64_t(token) * K;

    float gate_acc = 0.0f;
    float up_acc = 0.0f;
    for (int g = 0; g < groups; ++g) {
        const int i0 = g * GROUP + lane * 2;
        const int i1 = i0 + 1;
        const float gs = load_scale(gate_scales, g);
        const float us = load_scale(up_scales, g);
        const int gq0 = q4_at(gate_codes + g * 32, lane * 2);
        const int gq1 = q4_at(gate_codes + g * 32, lane * 2 + 1);
        const int uq0 = q4_at(up_codes + g * 32, lane * 2);
        const int uq1 = q4_at(up_codes + g * 32, lane * 2 + 1);
        const float x0 = bf16_to_float(x_col[i0]);
        const float x1 = bf16_to_float(x_col[i1]);
        gate_acc = fmaf(float(gq0) * gs, x0, gate_acc);
        gate_acc = fmaf(float(gq1) * gs, x1, gate_acc);
        up_acc = fmaf(float(uq0) * us, x0, up_acc);
        up_acc = fmaf(float(uq1) * us, x1, up_acc);
    }

    gate_acc = wave_sum(gate_acc);
    up_acc = wave_sum(up_acc);
    if (lane == 0) {
        out[std::int64_t(token) * OUT + row] =
            float_to_bf16_rne(silu(gate_acc) * up_acc);
    }
}

}

std::size_t q4_linear_swiglu_capacity_workspace_bytes(
    std::int32_t gate_up_rows,
    std::int32_t output_rows,
    std::int32_t k,
    std::int32_t padded_k,
    std::int32_t min_cols,
    std::int32_t max_cols)
{
    if (gate_up_rows != N ||
        output_rows != OUT ||
        k != K ||
        padded_k != K ||
        min_cols <= 0 ||
        max_cols < min_cols) {
        throw std::invalid_argument(
            "HIP q4 linear_swiglu: unsupported profile");
    }

    if (max_cols > 16) {
        return static_cast<std::size_t>(gate_up_rows) * static_cast<std::size_t>(max_cols) * sizeof(std::uint16_t);
    }

    return 0;
}

void q4_linear_swiglu_dispatch(
    const Tensor& x,
    const Weight& w,
    Tensor& out,
    WorkspaceArena& ws,
    GpuStream stream)
{
    if (x.ne[0] != K ||
        x.ne[1] <= 0 ||
        out.ne[0] != OUT ||
        out.ne[1] != x.ne[1] ||
        x.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument(
            "HIP q4 linear_swiglu requires [5120,T] -> [17408,T] BF16");
    }

    if (w.qtype != QType::Q4G64_F16S ||
        w.layout != QuantLayout::RowSplit ||
        w.group != 64 ||
        w.group_size != 64 ||
        w.scale_dtype != DType::FP16 ||
        w.n != N ||
        w.k != K ||
        w.padded_shape[1] != K ||
        w.qdata == nullptr ||
        w.scales == nullptr) {
        throw std::invalid_argument(
            "HIP q4 linear_swiglu requires Q4G64_F16S RowSplit [34816,5120]");
    }

    const std::int64_t t = x.ne[1];
    const std::size_t needed_bytes =
        static_cast<std::size_t>(w.n) * static_cast<std::size_t>(t) * sizeof(std::uint16_t);
    if (t > 1 && (ws.capacity() - ws.used()) >= needed_bytes) {
        auto scope = ws.scope();
        Tensor gate_up = ws.alloc(DType::BF16, {w.n, static_cast<std::int32_t>(t)});
        starlight::ops::linear(x, w, gate_up, stream);
        starlight::ops::silu_mul(gate_up.slice(0, 0, OUT),
                                 gate_up.slice(0, OUT, OUT),
                                 out, stream);
        return;
    }

    const void* x_ptr = x.data;
    if (hip_backend::ops::q4_dot4_mode(w.qdata) != 0) {
        auto* scratch = hip_backend::ops::q4_dot4_dense_scratch(
            static_cast<std::int64_t>(t) * K * sizeof(std::uint16_t), stream);
        STARLIGHT_GPU_CHECK(scratch != nullptr ? hipSuccess : hipErrorOutOfMemory);
        hip_backend::ops::hadamard_rotate_bf16_engine(x.data, scratch, K, static_cast<int>(t), stream);
        x_ptr = scratch;
    }

    if (x.ne[1] == 1) {
        hipLaunchKernelGGL(
            q4_swiglu_t1_kernel,
            dim3(OUT),
            dim3(q45_gemv::kBlock),
            0,
            stream,
            static_cast<const std::uint16_t*>(x_ptr),
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            static_cast<std::uint16_t*>(out.data));
    } else if (x.ne[1] <= 16) {
        hipLaunchKernelGGL(
            (q4_swiglu_small_t_wmma_kernel<16>),
            dim3(OUT / 64),
            dim3(BLOCK),
            0,
            stream,
            static_cast<const std::uint16_t*>(x_ptr),
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            static_cast<std::uint16_t*>(out.data),
            x.ne[1]);
    } else if (x.ne[1] <= 32) {
        hipLaunchKernelGGL(
            (q4_swiglu_small_t_wmma_kernel<32>),
            dim3(OUT / 32),
            dim3(BLOCK),
            0,
            stream,
            static_cast<const std::uint16_t*>(x_ptr),
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            static_cast<std::uint16_t*>(out.data),
            static_cast<std::int32_t>(x.ne[1]));
    } else if (x.ne[1] <= 48) {
        hipLaunchKernelGGL(
            (q4_swiglu_small_t_wmma_kernel<48>),
            dim3(OUT / 16, 1),
            dim3(BLOCK),
            0,
            stream,
            static_cast<const std::uint16_t*>(x_ptr),
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            static_cast<std::uint16_t*>(out.data),
            static_cast<std::int32_t>(x.ne[1]));
    } else {
        hipLaunchKernelGGL(
            (q4_swiglu_small_t_wmma_kernel<128>),
            dim3(OUT / 8, static_cast<unsigned>((x.ne[1] + 127) / 128)),
            dim3(BLOCK),
            0,
            stream,
            static_cast<const std::uint16_t*>(x_ptr),
            static_cast<const std::uint8_t*>(w.qdata),
            static_cast<const std::uint8_t*>(w.scales),
            static_cast<std::uint16_t*>(out.data),
            static_cast<std::int32_t>(x.ne[1]));
    }

    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
