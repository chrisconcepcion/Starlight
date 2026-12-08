#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.h"
#include "backend/hip/q45_g64_gemv_t1.cuh"

#include "core/device.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kGroup = 64;
constexpr int kBlock = 256;
constexpr int kInputRows = 5120;
constexpr int kParentRows = 7168;
constexpr int kQueryRows = 6144;
constexpr int kKvRows = 1024;
using Bf16x8 = short __attribute__((ext_vector_type(8)));
using F32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__
float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__
std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);

    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>(
            (bits >> 16) | 0x0040U);
    }

    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__
float load_fp16_scale(
    const std::uint8_t* scales,
    std::int64_t group_index)
{
    const std::uint16_t bits =
        static_cast<std::uint16_t>(
            scales[group_index * 2]) |
        static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(
                scales[group_index * 2 + 1]) << 8);

    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__
int decode_q4(
    const std::uint8_t* low,
    int lane)
{
    const std::uint8_t b = low[lane >> 1];

    const unsigned u =
        (lane & 1)
            ? static_cast<unsigned>(b >> 4)
            : static_cast<unsigned>(b & 0x0fU);

    return (u & 0x08U)
        ? static_cast<int>(u) - 16
        : static_cast<int>(u);
}

__device__ __forceinline__
int decode_q5(
    const std::uint8_t* low,
    const std::uint8_t* high,
    int lane)
{
    const std::uint8_t b = low[lane >> 1];

    const unsigned lo =
        (lane & 1)
            ? static_cast<unsigned>(b >> 4)
            : static_cast<unsigned>(b & 0x0fU);

    const unsigned hi =
        (static_cast<unsigned>(high[lane >> 3]) >>
         (lane & 7)) & 1U;

    const unsigned u = lo | (hi << 4);

    return (u & 0x10U)
        ? static_cast<int>(u) - 32
        : static_cast<int>(u);
}

__device__ __forceinline__
float wave_reduce_sum(float value) {
    for (int delta = 16; delta > 0; delta >>= 1) {
        value += __shfl_down(value, delta, 32);
    }
    return value;
}

__device__ __forceinline__ void decode_q4_pair(const std::uint8_t* low, int pair,
                                                int& q0, int& q1) {
    const std::uint8_t packed = low[pair];
    const int lo = static_cast<int>(packed & 0x0fU);
    const int hi = static_cast<int>(packed >> 4);
    q0 = (lo ^ 8) - 8;
    q1 = (hi ^ 8) - 8;
}

__device__ __forceinline__ void decode_q5_pair(const std::uint8_t* low,
                                                const std::uint8_t* high, int pair,
                                                int& q0, int& q1) {
    const std::uint8_t packed = low[pair];
    const std::uint8_t high_byte = high[pair >> 2];
    const int shift = (pair & 3) * 2;
    const unsigned u0 = static_cast<unsigned>(packed & 0x0fU) |
                        (((static_cast<unsigned>(high_byte) >> shift) & 1U) << 4);
    const unsigned u1 = static_cast<unsigned>(packed >> 4) |
                        (((static_cast<unsigned>(high_byte) >> (shift + 1)) & 1U) << 4);
    q0 = (u0 & 0x10U) ? static_cast<int>(u0) - 32 : static_cast<int>(u0);
    q1 = (u1 & 0x10U) ? static_cast<int>(u1) - 32 : static_cast<int>(u1);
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

template <bool Q5>
__launch_bounds__(256, 2) __global__ void attn_input_small_t_direct_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ first,
    std::uint16_t* __restrict__ second,
    int tokens) {
    constexpr int kWaves = kBlock / 32;
    constexpr int kGroups = kInputRows / kGroup;
    const int wave = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * kWaves + wave;
    if (row >= kParentRows) { return; }

    const auto* row_codes = codes + static_cast<std::int64_t>(row) * kGroups * 32;
    const auto* row_high = Q5 ? high + static_cast<std::int64_t>(row) * kGroups * 8 : nullptr;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * kGroups * 2;
    float acc[16] = {};
    for (int group = 0; group < kGroups; ++group) {
        const int k0 = group * kGroup + lane;
        const int k1 = k0 + 32;
        const float scale = load_fp16_scale(row_scales, group);
        const int w0 = Q5 ? decode_q5(row_codes + group * 32, row_high + group * 8, lane)
                          : decode_q4(row_codes + group * 32, lane);
        const int w1 = Q5 ? decode_q5(row_codes + group * 32, row_high + group * 8, lane + 32)
                          : decode_q4(row_codes + group * 32, lane + 32);
        for (int token = 0; token < tokens; ++token) {
            const auto* token_x = x + static_cast<std::int64_t>(token) * kInputRows;
            acc[token] = fmaf(static_cast<float>(w0) * scale,
                              bf16_to_float(token_x[k0]), acc[token]);
            acc[token] = fmaf(static_cast<float>(w1) * scale,
                              bf16_to_float(token_x[k1]), acc[token]);
        }
    }
    for (int token = 0; token < tokens; ++token) {
        const float sum = wave_reduce_sum(acc[token]);
        if (lane != 0) { continue; }
        if (row < kQueryRows) {
            first[static_cast<std::int64_t>(token) * kQueryRows + row] =
                float_to_bf16_rne(sum);
        } else {
            second[static_cast<std::int64_t>(token) * kKvRows + row - kQueryRows] =
                float_to_bf16_rne(sum);
        }
    }
}

template <bool Q5>
__launch_bounds__(256, 2) __global__ void attn_input_grouped_wmma_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ first,
    std::uint16_t* __restrict__ second,
    int tokens) {
    constexpr int kBlockRows = 64;
    constexpr int kBlockCols = 32;
    constexpr int kBlockK = 64;
    constexpr int kGroups = kInputRows / kGroup;
    __shared__ __align__(16) std::uint8_t packed_low[kBlockRows * 32];
    __shared__ __align__(16) std::uint8_t packed_high[kBlockRows * 8];
    __shared__ __align__(16) std::uint16_t activations[kBlockCols * kBlockK];
    __shared__ float group_scales[kBlockRows];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row_wave = wave & 3;
    const int col_wave = wave >> 2;
    const int row0 = static_cast<int>(blockIdx.x) * kBlockRows;
    const int col0 = static_cast<int>(blockIdx.y) * kBlockCols;
    F32x8 accum = {};

    auto* low_vec = reinterpret_cast<uint4*>(packed_low);
    auto* high_vec = reinterpret_cast<uint2*>(packed_high);
    auto* act_vec = reinterpret_cast<uint4*>(activations);

    for (int group = 0; group < kGroups; ++group) {
        if (tid < kBlockRows) {
            group_scales[tid] = load_fp16_scale(
                scales, static_cast<std::int64_t>(row0 + tid) * kGroups + group);
        }
        for (int item = tid; item < kBlockCols * 8; item += kBlock) {
            const int col = item >> 3;
            const int vec = item & 7;
            const int token = col0 + col;
            act_vec[col * 8 + vec] = token < tokens
                ? reinterpret_cast<const uint4*>(
                      x + static_cast<std::int64_t>(token) * kInputRows + group * kBlockK)[vec]
                : uint4{0, 0, 0, 0};
        }
        for (int item = tid; item < kBlockRows * 2; item += kBlock) {
            const int local_row = item >> 1;
            const int vec = item & 1;
            const std::int64_t index =
                static_cast<std::int64_t>(row0 + local_row) * kGroups + group;
            low_vec[local_row * 2 + vec] =
                reinterpret_cast<const uint4*>(codes + index * 32)[vec];
        }
        if constexpr (Q5) {
            for (int local_row = tid; local_row < kBlockRows; local_row += kBlock) {
                const std::int64_t index =
                    static_cast<std::int64_t>(row0 + local_row) * kGroups + group;
                high_vec[local_row] = *reinterpret_cast<const uint2*>(high + index * 8);
            }
        }
        __syncthreads();

        const int local_row = row_wave * 16 + (lane & 15);
        const int local_col = col_wave * 16 + (lane & 15);
        const float scale = group_scales[local_row];
        const std::uint8_t* low_row = packed_low + local_row * 32;
        const std::uint8_t* high_row = packed_high + local_row * 8;
        for (int k_step = 0; k_step < kBlockK; k_step += 16) {
            const int fragment_k = k_step + (lane >> 4) * 8;
            const Bf16x8 a = Q5
                ? decode_q5_scaled_bf16x8(low_row, high_row, fragment_k, scale)
                : decode_q4_scaled_bf16x8(low_row, fragment_k, scale);
            Bf16x8 b;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                b[i] = static_cast<short>(activations[local_col * kBlockK + fragment_k + i]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, accum);
#endif
        }
        __syncthreads();
    }

    const int token = col0 + col_wave * 16 + (lane & 15);
    const int row = row0 + row_wave * 16 + (lane >> 4) * 8;
    if (token < tokens) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int output_row = row + i;
            if (output_row < kQueryRows) {
                first[static_cast<std::int64_t>(token) * kQueryRows + output_row] =
                    float_to_bf16_rne(accum[i]);
            } else {
                second[static_cast<std::int64_t>(token) * kKvRows + output_row - kQueryRows] =
                    float_to_bf16_rne(accum[i]);
            }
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

struct ARegs {
    uint4 c0;
    std::uint32_t h0;
    std::uint32_t scale;
    bool valid;
};

template <bool Q5>
__device__ __forceinline__ ARegs load_a(const std::uint8_t* __restrict__ qdata,
                                        const std::uint8_t* __restrict__ qhigh,
                                        const std::uint16_t* __restrict__ scales, int grow, int n,
                                        int groups_per_row, int kt, int half) {
    ARegs r;
    r.c0 = make_uint4(0, 0, 0, 0);
    r.h0 = 0;
    r.scale = 0;
    r.valid = false;
    if (grow >= n) { return r; }
    const std::int64_t gi = static_cast<std::int64_t>(grow) * groups_per_row + kt;
    r.c0 = *reinterpret_cast<const uint4*>(qdata + gi * 32 + half * 16);
    if constexpr (Q5) {
        r.h0 = *reinterpret_cast<const std::uint32_t*>(qhigh + gi * 8 + half * 4);
    }
    r.scale = scales[gi];
    r.valid = true;
    return r;
}

template <bool Q5>
__device__ __forceinline__ void decode_store_a(const ARegs& r, std::uint16_t* __restrict__ dst,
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
            int q;
            if constexpr (!Q5) {
                q = (static_cast<int>(nib) ^ 8) - 8;
            } else {
                const std::uint32_t hb = (r.h0 >> e) & 1U;
                q = (static_cast<int>(nib | (hb << 4)) ^ 16) - 16;
            }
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

template <bool Q5>
__launch_bounds__(kThreads) __global__ void qgemm_split_wmma_kernel(
    const std::uint8_t* __restrict__ qdata, const std::uint8_t* __restrict__ qhigh,
    const std::uint16_t* __restrict__ scales, const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ first, std::uint16_t* __restrict__ second,
    int split_row, int n, int k, int tokens, int groups_per_row) {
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

    ARegs ar = load_a<Q5>(qdata, qhigh, scales, grow, n, groups_per_row, 0, a_half);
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
            decode_store_a<Q5>(ar, &As[a_row * kLds + a_half * 32], valid);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<uint4*>(&Bs[(b_tok0 + 32 * i) * kLds + b_chunk * 8]) = br[i];
            }
        }
        __syncthreads();
        if (kt + 1 < nt) {
            ar = load_a<Q5>(qdata, qhigh, scales, grow, n, groups_per_row, kt + 1, a_half);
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

    const int second_stride = n - split_row;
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
            std::uint16_t* o = (row < split_row)
                ? (first + static_cast<std::int64_t>(tok) * split_row + row)
                : (second + static_cast<std::int64_t>(tok) * second_stride + (row - split_row));

            *reinterpret_cast<uint4*>(o) =
                make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                           bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
        }
    }
}

}

void q4_q5_attn_input_dispatch(
    const Tensor& x,
    const Weight& query_key_weight,
    const Weight& gate_value_weight,
    Tensor& q,
    Tensor& gate,
    Tensor& k,
    Tensor& v,
    GpuStream stream)
{
    if (query_key_weight.qtype != QType::Q4G64_F16S ||
        gate_value_weight.qtype != QType::Q5G64_F16S) {
        throw std::invalid_argument(
            "HIP Q4/Q5 attention input requires Q4 query_key "
            "and Q5 gate_value");
    }

    if (x.dtype != DType::BF16 ||
        q.dtype != DType::BF16 ||
        gate.dtype != DType::BF16 ||
        k.dtype != DType::BF16 ||
        v.dtype != DType::BF16) {
        throw std::invalid_argument(
            "HIP Q4/Q5 attention input requires BF16 tensors");
    }

    const int K = x.ne[0];
    const int T = x.ne[1];

    const int q_rows = q.ne[0];
    const int kv_rows = k.ne[0];

    if (K != 5120 ||
        q_rows != 6144 ||
        gate.ne[0] != q_rows ||
        kv_rows != 1024 ||
        v.ne[0] != kv_rows ||
        query_key_weight.n != q_rows + kv_rows ||
        gate_value_weight.n != q_rows + kv_rows ||
        query_key_weight.k != K ||
        gate_value_weight.k != K ||
        query_key_weight.group != 64 ||
        gate_value_weight.group != 64 ||
        query_key_weight.padded_shape[1] != K ||
        gate_value_weight.padded_shape[1] != K) {
        throw std::invalid_argument(
            "HIP Q4/Q5 attention input shape mismatch");
    }

    if (T <= 0) {
        return;
    }

    if (T > 1 && T <= 16) {
        constexpr int waves_per_block = kBlock / 32;
        const int grid = (kParentRows + waves_per_block - 1) / waves_per_block;
        hipLaunchKernelGGL((attn_input_small_t_direct_kernel<false>), dim3(grid), dim3(kBlock),
                           0, stream, static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(query_key_weight.qdata), nullptr,
                           static_cast<const std::uint8_t*>(query_key_weight.scales),
                           static_cast<std::uint16_t*>(q.data),
                           static_cast<std::uint16_t*>(k.data), T);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        hipLaunchKernelGGL((attn_input_small_t_direct_kernel<true>), dim3(grid), dim3(kBlock),
                           0, stream, static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(gate_value_weight.qdata),
                           static_cast<const std::uint8_t*>(gate_value_weight.qhigh),
                           static_cast<const std::uint8_t*>(gate_value_weight.scales),
                           static_cast<std::uint16_t*>(gate.data),
                           static_cast<std::uint16_t*>(v.data), T);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    if (T >= 64) {
        constexpr int groups = kInputRows / kGroup;
        const dim3 grid(static_cast<unsigned>((kParentRows + kBM - 1) / kBM),
                        static_cast<unsigned>((T + kBN - 1) / kBN));
        hipLaunchKernelGGL((qgemm_split_wmma_kernel<false>), grid, dim3(kThreads), 0,
                           stream,
                           static_cast<const std::uint8_t*>(query_key_weight.qdata), nullptr,
                           reinterpret_cast<const std::uint16_t*>(query_key_weight.scales),
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<std::uint16_t*>(q.data),
                           static_cast<std::uint16_t*>(k.data),
                           kQueryRows, kParentRows, kInputRows, T, groups);
        STARLIGHT_GPU_CHECK(hipGetLastError());

        hipLaunchKernelGGL((qgemm_split_wmma_kernel<true>), grid, dim3(kThreads), 0,
                           stream,
                           static_cast<const std::uint8_t*>(gate_value_weight.qdata),
                           static_cast<const std::uint8_t*>(gate_value_weight.qhigh),
                           reinterpret_cast<const std::uint16_t*>(gate_value_weight.scales),
                           static_cast<const std::uint16_t*>(x.data),
                           static_cast<std::uint16_t*>(gate.data),
                           static_cast<std::uint16_t*>(v.data),
                           kQueryRows, kParentRows, kInputRows, T, groups);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    if (T > 16) {
        const dim3 grid(kParentRows / 64, static_cast<unsigned>((T + 31) / 32));
        hipLaunchKernelGGL((attn_input_grouped_wmma_kernel<false>), grid, dim3(kBlock), 0,
                           stream, static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(query_key_weight.qdata), nullptr,
                           static_cast<const std::uint8_t*>(query_key_weight.scales),
                           static_cast<std::uint16_t*>(q.data),
                           static_cast<std::uint16_t*>(k.data), T);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        hipLaunchKernelGGL((attn_input_grouped_wmma_kernel<true>), grid, dim3(kBlock), 0,
                           stream, static_cast<const std::uint16_t*>(x.data),
                           static_cast<const std::uint8_t*>(gate_value_weight.qdata),
                           static_cast<const std::uint8_t*>(gate_value_weight.qhigh),
                           static_cast<const std::uint8_t*>(gate_value_weight.scales),
                           static_cast<std::uint16_t*>(gate.data),
                           static_cast<std::uint16_t*>(v.data), T);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }

    q45_gemv::launch<kInputRows, kParentRows, false, kQueryRows, 0, false>(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint8_t*>(query_key_weight.qdata),
        static_cast<const std::uint8_t*>(nullptr),
        static_cast<const std::uint8_t*>(query_key_weight.scales),
        static_cast<std::uint16_t*>(q.data), static_cast<std::uint16_t*>(k.data), stream);
    STARLIGHT_GPU_CHECK(hipGetLastError());

    q45_gemv::launch<kInputRows, kParentRows, true, kQueryRows, 0, false>(
        static_cast<const std::uint16_t*>(x.data),
        static_cast<const std::uint8_t*>(gate_value_weight.qdata),
        static_cast<const std::uint8_t*>(gate_value_weight.qhigh),
        static_cast<const std::uint8_t*>(gate_value_weight.scales),
        static_cast<std::uint16_t*>(gate.data), static_cast<std::uint16_t*>(v.data), stream);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

}
