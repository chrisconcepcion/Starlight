#include "backend/hip/ops/q4g64_gemv.h"
#include "backend/hip/ops/q4_f16_cvt.h"
#include "backend/hip/ops/q4_dot4_gemv.h"
#include "backend/hip/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>

namespace starlight::hip_backend::ops {
namespace {

constexpr int kGroup = 64;
constexpr int kBytesPerGroup = 32;
constexpr int kWave = 32;
constexpr int kBlock = 256;

__device__ __forceinline__
int decode_q4(
    std::uint8_t packed,
    int high) {

    const std::uint32_t nibble =
        high
            ? (packed >> 4)
            : (packed & 0x0f);

    return (nibble & 0x08u)
        ? static_cast<int>(nibble) - 16
        : static_cast<int>(nibble);
}

__device__ __forceinline__
float wave_sum(float value) {
#pragma unroll
    for (int offset = 16;
         offset > 0;
         offset >>= 1) {
        value += __shfl_down(
            value,
            offset,
            kWave);
    }

    return value;
}

__global__
void q4g64_gemv_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ out,
    int n,
    int k) {

    constexpr int waves_per_block =
        kBlock / kWave;

    const int lane =
        static_cast<int>(threadIdx.x) &
        (kWave - 1);

    const int wave =
        static_cast<int>(threadIdx.x) /
        kWave;

    const int row =
        static_cast<int>(blockIdx.x) *
            waves_per_block +
        wave;

    if (row >= n)
        return;

    const int groups =
        k / kGroup;

    const int bytes_per_row =
        groups *
        kBytesPerGroup;

    float sum = 0.0f;

    for (int g = 0;
         g < groups;
         ++g) {

        const std::int64_t scale_index =
            static_cast<std::int64_t>(row) *
                groups +
            g;

        const __half scale_h =
            *reinterpret_cast<const __half*>(
                scales + scale_index);

        const float scale =
            __half2float(scale_h);

        const int col0 =
            g * kGroup +
            lane;

        const int col1 =
            col0 + kWave;

        const std::int64_t byte_base =
            static_cast<std::int64_t>(row) *
                bytes_per_row +
            static_cast<std::int64_t>(g) *
                kBytesPerGroup;

        const int within0 = lane;
        const int within1 = lane + kWave;

        const std::uint8_t packed0 =
            qdata[
                byte_base +
                (within0 >> 1)];

        const std::uint8_t packed1 =
            qdata[
                byte_base +
                (within1 >> 1)];

        const int q0 =
            decode_q4(
                packed0,
                within0 & 1);

        const int q1 =
            decode_q4(
                packed1,
                within1 & 1);

        const float x0 =
            static_cast<float>(
                x[col0]);

        const float x1 =
            static_cast<float>(
                x[col1]);

        sum +=
            static_cast<float>(q0) *
                scale *
                x0 +
            static_cast<float>(q1) *
                scale *
                x1;
    }

    sum = wave_sum(sum);

    if (lane == 0) {
        out[row] =
            hip_bfloat16(sum);
    }
}

using Bf16x8 = short __attribute__((ext_vector_type(8)));
using F32x8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__
std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ Bf16x8 decode_q4_scaled_bf16x8(const std::uint8_t* packed, int k0, float scale) {
    Bf16x8 out;
    const std::uint8_t* bytes = packed + (k0 >> 1);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned b = bytes[i];
        const int q0 = (static_cast<int>(b & 0x0fU) ^ 8) - 8;
        const int q1 = (static_cast<int>(b >> 4) ^ 8) - 8;
        out[i * 2]     = static_cast<short>(float_to_bf16_rne(static_cast<float>(q0) * scale));
        out[i * 2 + 1] = static_cast<short>(float_to_bf16_rne(static_cast<float>(q1) * scale));
    }
    return out;
}

template <int kTokens>
__global__ void q4g64_gemv_batch_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ out,
    int n,
    int k) {
    constexpr int kWaves = kBlock / kWave;
    const int row = static_cast<int>(blockIdx.x);
    if (row >= n) { return; }
    const int wave = static_cast<int>(threadIdx.x) / kWave;

    const int groups = k / kGroup;
    const int bytes_per_row = groups * kBytesPerGroup;
    const std::uint8_t* row_q =
        qdata + static_cast<std::int64_t>(row) * bytes_per_row;
    const std::uint16_t* row_s =
        scales + static_cast<std::int64_t>(row) * groups;

    float acc[kTokens] = {};
    const int chunks = k / 8;
    for (int chunk = static_cast<int>(threadIdx.x); chunk < chunks; chunk += kBlock) {
        const int k0 = chunk * 8;
        const __half scale_h =
            *reinterpret_cast<const __half*>(row_s + k0 / kGroup);
        const float scale = __half2float(scale_h);
        const std::uint32_t packed =
            *reinterpret_cast<const std::uint32_t*>(row_q + k0 / 2);
        float wv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::uint8_t b =
                static_cast<std::uint8_t>((packed >> (8 * (i >> 1))) & 0xffu);
            wv[i] = static_cast<float>(decode_q4(b, i & 1)) * scale;
        }
#pragma unroll
        for (int t = 0; t < kTokens; ++t) {
            const hip_bfloat16* xt =
                x + static_cast<std::int64_t>(t) * k + k0;
            float xs[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                xs[i] = static_cast<float>(xt[i]);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[t] = fmaf(wv[i], xs[i], acc[t]);
            }
        }
    }

    __shared__ float warp_partial[8][kWaves];
    const int wl = static_cast<int>(threadIdx.x) & 31;
    const int ww = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int t = 0; t < kTokens; ++t) {
        const float v = wave_sum(acc[t]);
        if (wl == 0) { warp_partial[t][ww] = v; }
        __syncthreads();
        if (ww == 0 && wl == 0) {
            float total = 0.0f;
            for (int w = 0; w < kWaves; ++w) { total += warp_partial[t][w]; }
            out[static_cast<std::int64_t>(t) * n + row] = hip_bfloat16(total);
        }
        __syncthreads();
    }
}

template <int kTokens>
__launch_bounds__(128, 2)
__global__ void q4g64_wmma_batch_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ out,
    int n,
    int k) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;

    const int block_row0 = static_cast<int>(blockIdx.x) * 64;
    const int wave_row0 = block_row0 + wave * 16;
    if (wave_row0 >= n) { return; }

    const int groups = k / kGroup;
    const int bytes_per_row = groups * kBytesPerGroup;
    const int a_row = wave_row0 + (lane & 15);
    const bool valid_a_row = a_row < n;

    const std::uint8_t* row_q = valid_a_row
        ? qdata + static_cast<std::int64_t>(a_row) * bytes_per_row
        : nullptr;
    const std::uint16_t* row_s = valid_a_row
        ? scales + static_cast<std::int64_t>(a_row) * groups
        : nullptr;

    F32x8 accum = {};

    for (int g = 0; g < groups; ++g) {
        const int k_base = g * kGroup;
        const float scale = valid_a_row
            ? __half2float(*reinterpret_cast<const __half*>(row_s + g))
            : 0.0f;

#pragma unroll
        for (int k_step = 0; k_step < kGroup; k_step += 16) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            using s16x16 = short __attribute__((ext_vector_type(16)));
            const Bf16x8 a0 = valid_a_row
                ? decode_q4_scaled_bf16x8(row_q, k_base + k_step, scale)
                : Bf16x8{};
            const Bf16x8 a1 = valid_a_row
                ? decode_q4_scaled_bf16x8(row_q, k_base + k_step + 8, scale)
                : Bf16x8{};
            union { Bf16x8 v[2]; s16x16 r; } ua;
            ua.v[0] = a0; ua.v[1] = a1;

            s16x16 b_vec = {};
            const int tok = lane & 15;
            if (tok < kTokens) {
                b_vec = *reinterpret_cast<const s16x16*>(x + static_cast<std::int64_t>(tok) * k + k_base + k_step);
            }
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ua.r, b_vec, accum);
#else
            const int fragment_k = k_base + k_step + (lane >> 4) * 8;
            const Bf16x8 a = valid_a_row
                ? decode_q4_scaled_bf16x8(row_q, fragment_k, scale)
                : Bf16x8{};

            Bf16x8 b = {};
            const int tok = lane & 15;
            if (tok < kTokens) {
                const hip_bfloat16* xt = x + static_cast<std::int64_t>(tok) * k + fragment_k;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    b[i] = static_cast<short>(*reinterpret_cast<const std::uint16_t*>(&xt[i]));
                }
            }
#if defined(__HIP_DEVICE_COMPILE__)
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, accum);
#endif
#endif
        }
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    accum = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(accum, (lane >> 4) != 0);
#endif

    const int tok = lane & 15;
    const int out_row = wave_row0 + (lane >> 4) * 8;
    if (tok < kTokens) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = out_row + i;
            if (r < n) {
                const std::uint16_t bf = float_to_bf16_rne(accum[i]);
                out[static_cast<std::int64_t>(tok) * n + r] =
                    *reinterpret_cast<const hip_bfloat16*>(&bf);
            }
        }
    }
}


__device__ __forceinline__ std::uint16_t f32_to_bf16_rne_finite(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

__device__ __forceinline__ Bf16x8 decode_q4_word_scaled_bf16x8(std::uint32_t w, float scale) {
    Bf16x8 out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int q = static_cast<int>((w >> (4 * i)) & 0xfU);
        out[i] = static_cast<short>(
            f32_to_bf16_rne_finite(static_cast<float>((q ^ 8) - 8) * scale));
    }
    return out;
}

struct Q4ExactLut { unsigned words[4]; unsigned sign; bool finite; };

__device__ __forceinline__ Q4ExactLut make_q4_exact_lut(float scale) {
    const unsigned bits = __float_as_uint(scale);
    const unsigned magnitude = bits & 0x7fffffffU;
    const float a = __uint_as_float(magnitude);
    const unsigned s1 = f32_to_bf16_rne_finite(a);
    const unsigned s3 = f32_to_bf16_rne_finite(3.0f * a);
    const unsigned s5 = f32_to_bf16_rne_finite(5.0f * a);
    const unsigned s7 = f32_to_bf16_rne_finite(7.0f * a);
    const unsigned step = magnitude == 0 ? 0U : 0x80U;
    Q4ExactLut lut{{(s1 + 3 * step) | (s1 << 16),
                    (s1 + step) | (s3 << 16),
                    (s1 + 2 * step) | (s5 << 16),
                    (s3 + step) | (s7 << 16)},
                   (bits >> 31) * 0x80808080U,
                   magnitude < 0x7f800000U};
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned lo0 = __builtin_amdgcn_perm(lut.words[1], lut.words[0], 0x06040200U);
    const unsigned lo1 = __builtin_amdgcn_perm(lut.words[3], lut.words[2], 0x06040200U);
    const unsigned hi0 = __builtin_amdgcn_perm(lut.words[1], lut.words[0], 0x07050301U);
    const unsigned hi1 = __builtin_amdgcn_perm(lut.words[3], lut.words[2], 0x07050301U);
    lut.words[0] = lo0; lut.words[1] = lo1;
    lut.words[2] = hi0; lut.words[3] = hi1;
#endif
    return lut;
}

__device__ __forceinline__ Bf16x8 decode_q4_exact_lut(
    unsigned word, float scale, const Q4ExactLut& lut) {
    if (!lut.finite) return decode_q4_word_scaled_bf16x8(word, scale);
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned signs = (word & 0x88888888U) >> 3;
    const unsigned absolute = (word ^ (signs * 15U)) + signs;
    const unsigned zeros = ~(((word & 0x77777777U) + 0x77777777U) | word) & 0x88888888U;
    const unsigned indices = (absolute & 0x77777777U) | zeros | (zeros >> 1);
    const unsigned even = indices & 0x0f0f0f0fU;
    const unsigned odd = (indices >> 4) & 0x0f0f0f0fU;
    const unsigned se = (word & 0x08080808U) << 4;
    const unsigned so = word & 0x80808080U;
    const unsigned c0 = __builtin_amdgcn_perm(odd, even, 0x05010400U);
    const unsigned c1 = __builtin_amdgcn_perm(odd, even, 0x07030602U);
    const unsigned sign0 = __builtin_amdgcn_perm(so, se, 0x05010400U) ^ lut.sign;
    const unsigned sign1 = __builtin_amdgcn_perm(so, se, 0x07030602U) ^ lut.sign;
    const unsigned lo0 = __builtin_amdgcn_perm(lut.words[1], lut.words[0], c0);
    const unsigned lo1 = __builtin_amdgcn_perm(lut.words[1], lut.words[0], c1);
    const unsigned hi0 = __builtin_amdgcn_perm(lut.words[3], lut.words[2], c0) ^ sign0;
    const unsigned hi1 = __builtin_amdgcn_perm(lut.words[3], lut.words[2], c1) ^ sign1;
    using U32x4 = unsigned __attribute__((ext_vector_type(4)));
    const U32x4 result{__builtin_amdgcn_perm(hi0, lo0, 0x05010400U),
                       __builtin_amdgcn_perm(hi0, lo0, 0x07030602U),
                       __builtin_amdgcn_perm(hi1, lo1, 0x05010400U),
                       __builtin_amdgcn_perm(hi1, lo1, 0x07030602U)};
    return __builtin_bit_cast(Bf16x8, result);
#else
    return decode_q4_word_scaled_bf16x8(word, scale);
#endif
}

struct Q4StandardEpilogue {
    hip_bfloat16* out;
    int n;
    __device__ __forceinline__ void apply(int r, int t, float v) const {
        const std::uint16_t bf = float_to_bf16_rne(v);
        out[static_cast<std::int64_t>(t) * n + r] =
            *reinterpret_cast<const hip_bfloat16*>(&bf);
    }
};

struct Q4AttnInputEpilogue {
    hip_bfloat16* q;
    hip_bfloat16* k;
    hip_bfloat16* gate;
    hip_bfloat16* v;
    __device__ __forceinline__ void apply(int r, int t, float val) const {
        constexpr int kQueryRows  = 6144;
        constexpr int kKeyRows    = 1024;
        constexpr int kGateRows   = 6144;
        constexpr int kKeyBegin   = kQueryRows;
        constexpr int kGateBegin  = kKeyBegin + kKeyRows;
        constexpr int kValueBegin = kGateBegin + kGateRows;

        const std::uint16_t bf = float_to_bf16_rne(val);
        const auto out_val = *reinterpret_cast<const hip_bfloat16*>(&bf);
        if (r < kKeyBegin) {
            q[static_cast<std::int64_t>(t) * kQueryRows + r] = out_val;
        } else if (r < kGateBegin) {
            k[static_cast<std::int64_t>(t) * kKeyRows + r - kKeyBegin] = out_val;
        } else if (r < kValueBegin) {
            gate[static_cast<std::int64_t>(t) * kGateRows + r - kGateBegin] = out_val;
        } else {
            v[static_cast<std::int64_t>(t) * 1024 + r - kValueBegin] = out_val;
        }
    }
};

struct Q4GdnInputEpilogue {
    hip_bfloat16* qkv;
    hip_bfloat16* z;
    __device__ __forceinline__ void apply(int r, int t, float val) const {
        constexpr int kQkvRows = 10240;
        constexpr int kZRows   = 6144;
        const std::uint16_t bf = float_to_bf16_rne(val);
        const auto out_val = *reinterpret_cast<const hip_bfloat16*>(&bf);
        if (r < kQkvRows) {
            qkv[static_cast<std::int64_t>(t) * kQkvRows + r] = out_val;
        } else {
            z[static_cast<std::int64_t>(t) * kZRows + r - kQkvRows] = out_val;
        }
    }
};

struct Q4ResidualAddEpilogue {
    hip_bfloat16* residual;
    int n;
    __device__ __forceinline__ void apply(int r, int t, float val) const {
        const std::uint16_t bf = float_to_bf16_rne(val);
        const float val_bf = static_cast<float>(*reinterpret_cast<const hip_bfloat16*>(&bf));
        const std::int64_t idx = static_cast<std::int64_t>(t) * n + r;
        const float res = static_cast<float>(residual[idx]);
        residual[idx] = hip_bfloat16(res + val_bf);
    }
};

template <int kTokens, int kSplit, bool kOwnHalf = false, bool kLut = false,
          bool kContig = false, int kRing = 0, bool kXHalf = false,
          bool kF16Ops = false,
          typename Epilogue = Q4StandardEpilogue>
__launch_bounds__(kSplit * 32, 4)
__global__ void q4g64_wmma_split_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const hip_bfloat16* __restrict__ x,
    Epilogue epilogue,
    int n,
    int k) {
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int a_row = row0 + (lane & 15);
    const int half = lane >> 4;
    const int tok = lane & 15;

    const int groups = k / kGroup;
    const std::uint8_t* row_q =
        qdata + static_cast<std::int64_t>(a_row) * groups * kBytesPerGroup + half * 16;
    const std::uint16_t* row_s = scales + static_cast<std::int64_t>(a_row) * groups;
    const hip_bfloat16* xt =
        x + static_cast<std::int64_t>(tok < kTokens ? tok : 0) * k + half * 32;
    const bool tok_ok = tok < kTokens;

    F32x8 accum = {};

    auto process_group = [&](int g, const uint4& wq, float scale) {
        const uint4* xp = reinterpret_cast<const uint4*>(xt + g * kGroup);
        uint4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3];
        if (!tok_ok) { xv0 = xv1 = xv2 = xv3 = make_uint4(0, 0, 0, 0); }

        const std::uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
        const uint4 xs[4] = {xv0, xv1, xv2, xv3};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
        const bool is_hi = (half != 0);
        Q4ExactLut lut{};
        if constexpr (kLut) lut = make_q4_exact_lut(scale);
        unsigned w_lo[4], w_hi[4];
        if constexpr (!kOwnHalf) {
            ::starlight::gfx11::widen_operand<4>(words, w_lo, w_hi, is_hi);
        }
        const hip_bfloat16* xg = x + static_cast<std::int64_t>(tok < kTokens ? tok : 0) * k + g * kGroup;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            union { Bf16x8 v[2]; ::starlight::gfx11::s16x16 r; } ua, ub;
            if constexpr (kOwnHalf && kF16Ops) {
                using H2 = __half2;
                const __half2 s2 = __float2half2_rn(scale);
                const __half2 m2 = __float2half2_rn(1032.0f);
                unsigned fp[4];
#pragma unroll
                for (int pr = 0; pr < 4; ++pr) {
                    const unsigned w = words[s] ^ 0x88888888U;
                    const unsigned lo_n = (w >> (8 * pr)) & 0xfU;
                    const unsigned hi_n = (w >> (8 * pr + 4)) & 0xfU;
                    const H2 h = __builtin_bit_cast(
                        H2, (0x64006400U | lo_n | (hi_n << 16)));
                    const H2 q = __hsub2(h, m2);
                    const H2 qs = __hmul2(q, s2);
                    fp[pr] = __builtin_bit_cast(unsigned, qs);
                }
                unsigned lo4[4], hi4[4];
                ::starlight::gfx11::widen_operand<4>(fp, lo4, hi4, is_hi);
                __builtin_memcpy(&ua.v[0], lo4, sizeof(lo4));
                __builtin_memcpy(&ua.v[1], hi4, sizeof(hi4));
            } else if constexpr (kOwnHalf) {
                const Bf16x8 a = kLut ? decode_q4_exact_lut(words[s], scale, lut)
                                      : decode_q4_word_scaled_bf16x8(words[s], scale);
                const auto packed = __builtin_bit_cast(::starlight::gfx11::u32x4, a);
                const unsigned own[4] = {packed[0], packed[1], packed[2], packed[3]};
                unsigned lo[4], hi[4];
                ::starlight::gfx11::widen_operand<4>(own, lo, hi, is_hi);
                __builtin_memcpy(&ua.v[0], lo, sizeof(lo));
                __builtin_memcpy(&ua.v[1], hi, sizeof(hi));
            } else {
                ua.v[0] = decode_q4_word_scaled_bf16x8(w_lo[s], scale);
                ua.v[1] = decode_q4_word_scaled_bf16x8(w_hi[s], scale);
            }
            if constexpr (kXHalf) {
                Bf16x8 own = *reinterpret_cast<const Bf16x8*>(
                    xg + half * 32 + s * 8);
                unsigned own_w[4], oth_w[4];
                __builtin_memcpy(own_w, &own, sizeof(own_w));
                oth_w[0] = __shfl_sync(0xffffffffull, own_w[0], lane ^ 16);
                oth_w[1] = __shfl_sync(0xffffffffull, own_w[1], lane ^ 16);
                oth_w[2] = __shfl_sync(0xffffffffull, own_w[2], lane ^ 16);
                oth_w[3] = __shfl_sync(0xffffffffull, own_w[3], lane ^ 16);
                if (!tok_ok) {
                    __builtin_memset(own_w, 0, sizeof(own_w));
                    __builtin_memset(oth_w, 0, sizeof(oth_w));
                }
                if (half == 0) {
                    __builtin_memcpy(&ub.v[0], own_w, 16);
                    __builtin_memcpy(&ub.v[1], oth_w, 16);
                } else {
                    __builtin_memcpy(&ub.v[0], oth_w, 16);
                    __builtin_memcpy(&ub.v[1], own_w, 16);
                }
            } else if (tok_ok) {
                ub.v[0] = *reinterpret_cast<const Bf16x8*>(xg + s * 8);
                ub.v[1] = *reinterpret_cast<const Bf16x8*>(xg + 32 + s * 8);
            } else {
                ub.v[0] = Bf16x8{};
                ub.v[1] = Bf16x8{};
            }
            if constexpr (kF16Ops) {
                using h16x16 = _Float16 __attribute__((ext_vector_type(16)));
                accum = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                    __builtin_bit_cast(h16x16, ua.r), __builtin_bit_cast(h16x16, ub.r), accum);
            } else {
                accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ua.r, ub.r, accum);
            }
        }
#else
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const Bf16x8 a = decode_q4_word_scaled_bf16x8(words[s], scale);
            Bf16x8 b;
            __builtin_memcpy(&b, &xs[s], sizeof(b));
#if defined(__HIP_DEVICE_COMPILE__)
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, accum);
#endif
        }
#endif
    };

    if constexpr (kContig) {
        const int per_wave = (groups + kSplit - 1) / kSplit;
        const int g_lo = wave * per_wave;
        const int g_hi = g_lo + per_wave < groups ? g_lo + per_wave : groups;
        for (int g0 = g_lo; g0 < g_hi; g0 += 4) {
            const uint4* burst = reinterpret_cast<const uint4*>(
                row_q - half * 16 + static_cast<std::int64_t>(g0) * kBytesPerGroup);
            uint4 bq[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) bq[j] = burst[j];
            const uint2 s2 = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const std::uint8_t*>(row_s) + static_cast<std::int64_t>(g0) * 2);
            const std::uint32_t s4v[4] = {s2.x & 0xffffU, s2.x >> 16,
                                          s2.y & 0xffffU, s2.y >> 16};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if (g0 + j < g_hi) {
                    const uint4 wq = bq[2 * j + half];
                    const float scale =
                        __half2float(*reinterpret_cast<const __half*>(&s4v[j]));
                    process_group(g0 + j, wq, scale);
                }
            }
        }
    } else
    if constexpr (kRing > 0) {
        for (int g0 = wave; g0 < groups; g0 += kSplit * kRing) {
            uint4 wq[kRing] = {};
            float sc[kRing] = {};
#pragma unroll
            for (int j = 0; j < kRing; ++j) {
                const int g = g0 + j * kSplit;
                if (g < groups) {
                    wq[j] = *reinterpret_cast<const uint4*>(
                        row_q + static_cast<std::int64_t>(g) * kBytesPerGroup);
                    sc[j] = __half2float(
                        *reinterpret_cast<const __half*>(row_s + g));
                }
            }
#pragma unroll
            for (int j = 0; j < kRing; ++j) {
                const int g = g0 + j * kSplit;
                if (g < groups) process_group(g, wq[j], sc[j]);
            }
        }
    } else
    for (int g = wave; g < groups; g += kSplit) {
        const uint4 wq = *reinterpret_cast<const uint4*>(
            row_q + static_cast<std::int64_t>(g) * kBytesPerGroup);
        const float scale =
            __half2float(*reinterpret_cast<const __half*>(row_s + g));
        process_group(g, wq, scale);
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    accum = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(accum, half != 0);
#endif

    __shared__ float red[kSplit][32 * 8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { red[wave][lane * 8 + i] = accum[i]; }
    __syncthreads();
    for (int e = tid; e < 256; e += kSplit * 32) {
        const int el = e >> 3;
        const int i = e & 7;
        float v = 0.0f;
#pragma unroll
        for (int w = 0; w < kSplit; ++w) { v += red[w][e]; }
        const int t = el & 15;
        const int r = row0 + (el >> 4) * 8 + i;
        if (t < kTokens) {
            epilogue.apply(r, t, v);
        }
    }
}

template <int kTokens, typename Epilogue>
void launch_wmma_split_epilogue(const std::uint8_t* qdata, const std::uint16_t* scales,
                                const hip_bfloat16* x, Epilogue epilogue, int n, int k,
                                hipStream_t stream) {
    static const int kSplit_env = [] {
        const char* v = std::getenv("STARLIGHT_HIP_Q4_SPLIT");
        return (v != nullptr && std::atoi(v) > 0 && std::atoi(v) <= 8) ? std::atoi(v) : 0;
    }();
    if (kSplit_env == 8) {
        launch_wmma_split_epilogue_split<kTokens, 8, Epilogue>(qdata, scales, x, epilogue, n, k, stream);
        return;
    }
    launch_wmma_split_epilogue_split<kTokens, 4, Epilogue>(qdata, scales, x, epilogue, n, k, stream);
}

template <int kTokens, int kSplit, typename Epilogue>
void launch_wmma_split_epilogue_split(const std::uint8_t* qdata, const std::uint16_t* scales,
                                      const hip_bfloat16* x, Epilogue epilogue, int n, int k,
                                      hipStream_t stream) {
#if defined(STARLIGHT_GFX1100)
    static const bool f16ops_env = [] {
        const char* v = std::getenv("STARLIGHT_HIP_Q4_F16OPS");
        return v == nullptr || v[0] != '0';
    }();
    if (f16ops_env) {
        const std::int64_t elems = static_cast<std::int64_t>(kTokens) * k;
        std::uint16_t* scratch = q4_f16_scratch(elems * 2, stream);
        const unsigned cvt_blocks =
            static_cast<unsigned>((elems + 2047) / 2048);
        hipLaunchKernelGGL((::starlight::hip_backend::ops::q4_cvt_bf16_f16_kernel), dim3(cvt_blocks), dim3(256), 0,
                           stream, reinterpret_cast<const std::uint16_t*>(x),
                           scratch, elems);
        STARLIGHT_HIP_CHECK(hipGetLastError());
        if (std::getenv("Q4_F16_DUMP_SCRATCH")) {
            STARLIGHT_HIP_CHECK(hipStreamSynchronize(stream));
            std::FILE* f = std::fopen("/tmp/q4_f16_scratch.bin", "wb");
            std::vector<std::uint16_t> host(std::min<std::int64_t>(elems, 64));
            STARLIGHT_HIP_CHECK(hipMemcpy(host.data(), scratch, host.size() * 2,
                                          hipMemcpyDeviceToHost));
            std::fwrite(host.data(), 2, host.size(), f);
            std::fclose(f);
        }
        hipLaunchKernelGGL((q4g64_wmma_split_kernel<kTokens, kSplit, true, false, false, 0, false, true, Epilogue>), dim3(n / 16),
                           dim3(kSplit * 32), 0, stream, qdata, scales,
                           reinterpret_cast<const hip_bfloat16*>(scratch), epilogue, n, k);
        STARLIGHT_HIP_CHECK(hipGetLastError());
        return;
    }
    static const int ring_env = [] {
        const char* v = std::getenv("STARLIGHT_HIP_Q4_RING");
        return (v != nullptr && (std::atoi(v) == 2 || std::atoi(v) == 4))
                   ? std::atoi(v) : 0;
    }();
    static const bool xhalf_env = [] {
        const char* v = std::getenv("STARLIGHT_HIP_Q4_XHALF");
        return v != nullptr && v[0] == '1';
    }();
    if (ring_env > 0 || xhalf_env) {
        if (ring_env == 4 && xhalf_env) {
            hipLaunchKernelGGL((q4g64_wmma_split_kernel<kTokens, kSplit, true, false, false, 4, true, false, Epilogue>), dim3(n / 16),
                               dim3(kSplit * 32), 0, stream, qdata, scales, x, epilogue, n, k);
        } else if (ring_env == 4) {
            hipLaunchKernelGGL((q4g64_wmma_split_kernel<kTokens, kSplit, true, false, false, 4, false, false, Epilogue>), dim3(n / 16),
                               dim3(kSplit * 32), 0, stream, qdata, scales, x, epilogue, n, k);
        } else if (ring_env == 2 && xhalf_env) {
            hipLaunchKernelGGL((q4g64_wmma_split_kernel<kTokens, kSplit, true, false, false, 2, true, false, Epilogue>), dim3(n / 16),
                               dim3(kSplit * 32), 0, stream, qdata, scales, x, epilogue, n, k);
        } else if (ring_env == 2) {
            hipLaunchKernelGGL((q4g64_wmma_split_kernel<kTokens, kSplit, true, false, false, 2, false, false, Epilogue>), dim3(n / 16),
                               dim3(kSplit * 32), 0, stream, qdata, scales, x, epilogue, n, k);
        } else {
            hipLaunchKernelGGL((q4g64_wmma_split_kernel<kTokens, kSplit, true, false, false, 0, true, false, Epilogue>), dim3(n / 16),
                               dim3(kSplit * 32), 0, stream, qdata, scales, x, epilogue, n, k);
        }
        return;
    }
    static const bool own_half = [] {
        const char* v = std::getenv("STARLIGHT_GFX11_Q4_OWN_HALF");
        return v == nullptr || v[0] != '0';
    }();
    static const bool use_lut = [] {
        const char* v = std::getenv("STARLIGHT_GFX11_Q4_LUT");
        return v != nullptr && v[0] == '1';
    }();
    if (use_lut) {
        hipLaunchKernelGGL((q4g64_wmma_split_kernel<kTokens, kSplit, true, true, false, 0, false, false, Epilogue>), dim3(n / 16),
                           dim3(kSplit * 32), 0, stream, qdata, scales, x, epilogue, n, k);
        return;
    }
    if (own_half) {
        hipLaunchKernelGGL((q4g64_wmma_split_kernel<kTokens, kSplit, true, false, false, 0, false, false, Epilogue>), dim3(n / 16),
                           dim3(kSplit * 32), 0, stream, qdata, scales, x, epilogue, n, k);
        return;
    }
#endif
    static const bool split_cb = [] {
        const char* v = std::getenv("STARLIGHT_HIP_Q4_SPLIT_CB");
        return v != nullptr && v[0] == '1';
    }();
    if (split_cb) {
        hipLaunchKernelGGL((q4g64_wmma_split_kernel<kTokens, kSplit, false, false, true, 0, false, false, Epilogue>), dim3(n / 16),
                           dim3(kSplit * 32), 0, stream, qdata, scales, x, epilogue, n, k);
        return;
    }
    hipLaunchKernelGGL((q4g64_wmma_split_kernel<kTokens, kSplit, false, false, false, 0, false, false, Epilogue>), dim3(n / 16),
                       dim3(kSplit * 32), 0, stream, qdata, scales, x, epilogue, n, k);
}

template <int kTokens>
void launch_wmma_split(const std::uint8_t* qdata, const std::uint16_t* scales,
                       const hip_bfloat16* x, hip_bfloat16* out, int n, int k,
                       hipStream_t stream) {
    launch_wmma_split_epilogue<kTokens>(qdata, scales, x, Q4StandardEpilogue{out, n}, n, k, stream);
}

}

bool wmma_split_eligible(const std::uint8_t* qdata, const void* x, int n, int k) {
    static const bool use_v1 = [] {
        const char* v = std::getenv("STARLIGHT_Q4_WMMA_V1");
        return v != nullptr && v[0] == '1';
    }();
    if (q4_drafter_v1_scope_active()) {
        static const bool drafter_v1 = [] {
            const char* v = std::getenv("STARLIGHT_Q4_WMMA_V1_DRAFTER");
            return v != nullptr && v[0] == '1';
        }();
        return !drafter_v1 && (n % 16) == 0 && (k % 64) == 0 &&
               (reinterpret_cast<std::uintptr_t>(qdata) % 16) == 0 &&
               (reinterpret_cast<std::uintptr_t>(x) % 16) == 0;
    }
    return !use_v1 && (n % 16) == 0 && (k % 64) == 0 && (reinterpret_cast<std::uintptr_t>(qdata) % 16) == 0 &&
           (reinterpret_cast<std::uintptr_t>(x) % 16) == 0;
}

int q4g64_gemv_batch_max_tokens(const std::uint8_t* qdata, const void* x_bf16, int n, int k) {
    static const int cap = [] {
        const char* v = std::getenv("STARLIGHT_Q4_BATCH_MAX_T");
        return (v != nullptr && v[0] == '8' && v[1] == '\0') ? 8 : 16;
    }();
    return wmma_split_eligible(qdata, x_bf16, n, k) ? cap : 8;
}

void q4g64_gemv(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* out_bf16,
    int n,
    int k,
    hipStream_t stream) {

    if (qdata == nullptr ||
        scales == nullptr ||
        x_bf16 == nullptr ||
        out_bf16 == nullptr) {
        throw std::invalid_argument(
            "q4g64_gemv: null pointer");
    }

    if (n <= 0 ||
        k <= 0 ||
        (k % kGroup) != 0) {
        throw std::invalid_argument(
            "q4g64_gemv: invalid geometry");
    }

    constexpr int waves_per_block =
        kBlock / kWave;

    const int grid =
        (n + waves_per_block - 1) /
        waves_per_block;

    hipLaunchKernelGGL(
        q4g64_gemv_kernel,
        dim3(grid),
        dim3(kBlock),
        0,
        stream,
        qdata,
        scales,
        static_cast<const hip_bfloat16*>(
            x_bf16),
        static_cast<hip_bfloat16*>(
            out_bf16),
        n,
        k);

    STARLIGHT_HIP_CHECK(
        hipGetLastError());
}

void q4g64_gemv_batch(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* out_bf16,
    int n,
    int k,
    int t,
    hipStream_t stream) {
    if (qdata == nullptr || scales == nullptr || x_bf16 == nullptr || out_bf16 == nullptr) {
        throw std::invalid_argument("q4g64_gemv_batch: null pointer");
    }
    if (n <= 0 || k <= 0 || (k % kGroup) != 0) {
        throw std::invalid_argument("q4g64_gemv_batch: invalid geometry");
    }
    const auto* x = static_cast<const hip_bfloat16*>(x_bf16);
    auto* out = static_cast<hip_bfloat16*>(out_bf16);
    if (starlight::hip_backend::ops::q4_dot4_mode(qdata) != 0 &&
        std::getenv("DOT4_NO_BATCH") == nullptr) {
        auto incumbent = [](const std::uint8_t* qd, const std::uint16_t* sc,
                            const void* xb, void* ob, int nn, int kk, int tt,
                            hipStream_t st) {
            switch (tt) {
            case 1: launch_wmma_split<1>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 2: launch_wmma_split<2>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 3: launch_wmma_split<3>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 4: launch_wmma_split<4>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 5: launch_wmma_split<5>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 6: launch_wmma_split<6>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 7: launch_wmma_split<7>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 8: launch_wmma_split<8>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 9: launch_wmma_split<9>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 10: launch_wmma_split<10>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 11: launch_wmma_split<11>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 12: launch_wmma_split<12>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 13: launch_wmma_split<13>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 14: launch_wmma_split<14>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 15: launch_wmma_split<15>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            case 16: launch_wmma_split<16>(qd, sc, reinterpret_cast<const hip_bfloat16*>(xb), reinterpret_cast<hip_bfloat16*>(ob), nn, kk, st); break;
            default: throw std::invalid_argument("dot4 incumbent: T must be 1..16");
            }
        };
        starlight::hip_backend::ops::q4_dot4_engine_route(qdata, scales, x_bf16, out_bf16, n, k, t, stream, incumbent);
        STARLIGHT_HIP_CHECK(hipGetLastError());
        return;
    }
    if (wmma_split_eligible(qdata, x, n, k)) {
        switch (t) {
        case 1: launch_wmma_split<1>(qdata, scales, x, out, n, k, stream); break;
        case 2: launch_wmma_split<2>(qdata, scales, x, out, n, k, stream); break;
        case 3: launch_wmma_split<3>(qdata, scales, x, out, n, k, stream); break;
        case 4: launch_wmma_split<4>(qdata, scales, x, out, n, k, stream); break;
        case 5: launch_wmma_split<5>(qdata, scales, x, out, n, k, stream); break;
        case 6: launch_wmma_split<6>(qdata, scales, x, out, n, k, stream); break;
        case 7: launch_wmma_split<7>(qdata, scales, x, out, n, k, stream); break;
        case 8: launch_wmma_split<8>(qdata, scales, x, out, n, k, stream); break;
        case 9: launch_wmma_split<9>(qdata, scales, x, out, n, k, stream); break;
        case 10: launch_wmma_split<10>(qdata, scales, x, out, n, k, stream); break;
        case 11: launch_wmma_split<11>(qdata, scales, x, out, n, k, stream); break;
        case 12: launch_wmma_split<12>(qdata, scales, x, out, n, k, stream); break;
        case 13: launch_wmma_split<13>(qdata, scales, x, out, n, k, stream); break;
        case 14: launch_wmma_split<14>(qdata, scales, x, out, n, k, stream); break;
        case 15: launch_wmma_split<15>(qdata, scales, x, out, n, k, stream); break;
        case 16: launch_wmma_split<16>(qdata, scales, x, out, n, k, stream); break;
        default: throw std::invalid_argument("q4g64_gemv_batch: T must be 1..16");
        }
        STARLIGHT_HIP_CHECK(hipGetLastError());
        return;
    }
    if (t > 8) {
        throw std::invalid_argument("q4g64_gemv_batch: T 9..16 needs the WMMA split path (N%16==0, K%64==0, 16-byte aligned planes/activations)");
    }
    if ((n % 64) == 0) {
        const int grid = n / 64;
        switch (t) {
        case 1:
            hipLaunchKernelGGL((q4g64_wmma_batch_kernel<1>), dim3(grid), dim3(128), 0, stream,
                               qdata, scales, x, out, n, k);
            break;
        case 2:
            hipLaunchKernelGGL((q4g64_wmma_batch_kernel<2>), dim3(grid), dim3(128), 0, stream,
                               qdata, scales, x, out, n, k);
            break;
        case 3:
            hipLaunchKernelGGL((q4g64_wmma_batch_kernel<3>), dim3(grid), dim3(128), 0, stream,
                               qdata, scales, x, out, n, k);
            break;
        case 4:
            hipLaunchKernelGGL((q4g64_wmma_batch_kernel<4>), dim3(grid), dim3(128), 0, stream,
                               qdata, scales, x, out, n, k);
            break;
        case 5:
            hipLaunchKernelGGL((q4g64_wmma_batch_kernel<5>), dim3(grid), dim3(128), 0, stream,
                               qdata, scales, x, out, n, k);
            break;
        case 6:
            hipLaunchKernelGGL((q4g64_wmma_batch_kernel<6>), dim3(grid), dim3(128), 0, stream,
                               qdata, scales, x, out, n, k);
            break;
        case 7:
            hipLaunchKernelGGL((q4g64_wmma_batch_kernel<7>), dim3(grid), dim3(128), 0, stream,
                               qdata, scales, x, out, n, k);
            break;
        case 8:
            hipLaunchKernelGGL((q4g64_wmma_batch_kernel<8>), dim3(grid), dim3(128), 0, stream,
                               qdata, scales, x, out, n, k);
            break;
        default: throw std::invalid_argument("q4g64_gemv_batch: T must be 1..8");
        }
        STARLIGHT_HIP_CHECK(hipGetLastError());
        return;
    }

    switch (t) {
    case 1: return q4g64_gemv(qdata, scales, x_bf16, out_bf16, n, k, stream);
    case 2:
        hipLaunchKernelGGL((q4g64_gemv_batch_kernel<2>), dim3(n), dim3(kBlock), 0, stream,
                           qdata, scales, x, out, n, k);
        break;
    case 3:
        hipLaunchKernelGGL((q4g64_gemv_batch_kernel<3>), dim3(n), dim3(kBlock), 0, stream,
                           qdata, scales, x, out, n, k);
        break;
    case 4:
        hipLaunchKernelGGL((q4g64_gemv_batch_kernel<4>), dim3(n), dim3(kBlock), 0, stream,
                           qdata, scales, x, out, n, k);
        break;
    case 5:
        hipLaunchKernelGGL((q4g64_gemv_batch_kernel<5>), dim3(n), dim3(kBlock), 0, stream,
                           qdata, scales, x, out, n, k);
        break;
    case 6:
        hipLaunchKernelGGL((q4g64_gemv_batch_kernel<6>), dim3(n), dim3(kBlock), 0, stream,
                           qdata, scales, x, out, n, k);
        break;
    case 7:
        hipLaunchKernelGGL((q4g64_gemv_batch_kernel<7>), dim3(n), dim3(kBlock), 0, stream,
                           qdata, scales, x, out, n, k);
        break;
    case 8:
        hipLaunchKernelGGL((q4g64_gemv_batch_kernel<8>), dim3(n), dim3(kBlock), 0, stream,
                           qdata, scales, x, out, n, k);
        break;
    default: throw std::invalid_argument("q4g64_gemv_batch: T must be 1..8");
    }
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

void q4g64_gemv_batch_attn_split(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* q_bf16,
    void* k_bf16,
    void* gate_bf16,
    void* v_bf16,
    int k,
    int t,
    hipStream_t stream) {
    if (qdata == nullptr || scales == nullptr || x_bf16 == nullptr ||
        q_bf16 == nullptr || k_bf16 == nullptr || gate_bf16 == nullptr || v_bf16 == nullptr) {
        throw std::invalid_argument("q4g64_gemv_batch_attn_split: null pointer");
    }
    constexpr int kRows = 14336;
    const auto* x = static_cast<const hip_bfloat16*>(x_bf16);
    {
        const int mode = (std::getenv("DOT4_NO_ATTN") == nullptr)
                             ? starlight::hip_backend::ops::q4_dot4_mode(qdata) : 0;
        if (mode == 2 || (mode == 1 && t > 2)) {
            auto* scratch = starlight::hip_backend::ops::q4_dot4_dense_scratch(
                static_cast<std::int64_t>(t) * k * sizeof(std::uint16_t), stream);
            STARLIGHT_HIP_CHECK(scratch != nullptr ? hipSuccess : hipErrorOutOfMemory);
            starlight::hip_backend::ops::hadamard_rotate_bf16_engine(x_bf16, scratch, k, t, stream);
            x = reinterpret_cast<const hip_bfloat16*>(scratch);
        } else if (mode == 1) {
            static const bool t2 = [] { std::fprintf(stderr, "[X058] attn dot4\n"); return true; }();
            (void)t2;
            auto* dense = starlight::hip_backend::ops::q4_dot4_dense_scratch(
                static_cast<std::int64_t>(t) * kRows * 2, stream);
            STARLIGHT_HIP_CHECK(dense != nullptr ? hipSuccess : hipErrorOutOfMemory);
            starlight::hip_backend::ops::q4_dot4_gemv_batch(
                qdata, scales, x_bf16, dense, kRows, k, t, stream);
            starlight::hip_backend::ops::scatter_attn_launch(
                dense, q_bf16, k_bf16, gate_bf16, v_bf16, t, kRows, stream);
            return;
        }
    }
    Q4AttnInputEpilogue ep{
        static_cast<hip_bfloat16*>(q_bf16),
        static_cast<hip_bfloat16*>(k_bf16),
        static_cast<hip_bfloat16*>(gate_bf16),
        static_cast<hip_bfloat16*>(v_bf16),
    };
    switch (t) {
    case 1: launch_wmma_split_epilogue<1>(qdata, scales, x, ep, kRows, k, stream); break;
    case 2: launch_wmma_split_epilogue<2>(qdata, scales, x, ep, kRows, k, stream); break;
    case 3: launch_wmma_split_epilogue<3>(qdata, scales, x, ep, kRows, k, stream); break;
    case 4: launch_wmma_split_epilogue<4>(qdata, scales, x, ep, kRows, k, stream); break;
    case 5: launch_wmma_split_epilogue<5>(qdata, scales, x, ep, kRows, k, stream); break;
    case 6: launch_wmma_split_epilogue<6>(qdata, scales, x, ep, kRows, k, stream); break;
    case 7: launch_wmma_split_epilogue<7>(qdata, scales, x, ep, kRows, k, stream); break;
    case 8: launch_wmma_split_epilogue<8>(qdata, scales, x, ep, kRows, k, stream); break;
    case 9: launch_wmma_split_epilogue<9>(qdata, scales, x, ep, kRows, k, stream); break;
    case 10: launch_wmma_split_epilogue<10>(qdata, scales, x, ep, kRows, k, stream); break;
    case 11: launch_wmma_split_epilogue<11>(qdata, scales, x, ep, kRows, k, stream); break;
    case 12: launch_wmma_split_epilogue<12>(qdata, scales, x, ep, kRows, k, stream); break;
    case 13: launch_wmma_split_epilogue<13>(qdata, scales, x, ep, kRows, k, stream); break;
    case 14: launch_wmma_split_epilogue<14>(qdata, scales, x, ep, kRows, k, stream); break;
    case 15: launch_wmma_split_epilogue<15>(qdata, scales, x, ep, kRows, k, stream); break;
    case 16: launch_wmma_split_epilogue<16>(qdata, scales, x, ep, kRows, k, stream); break;
    default:
        throw std::invalid_argument("q4g64_gemv_batch_attn_split: unsupported token count");
    }
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

void q4g64_gemv_batch_gdn_split(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* qkv_bf16,
    void* z_bf16,
    int k,
    int t,
    hipStream_t stream) {
    if (qdata == nullptr || scales == nullptr || x_bf16 == nullptr ||
        qkv_bf16 == nullptr || z_bf16 == nullptr) {
        throw std::invalid_argument("q4g64_gemv_batch_gdn_split: null pointer");
    }
    constexpr int kRows = 16384;
    const hip_bfloat16* x = static_cast<const hip_bfloat16*>(x_bf16);
    {
        const int mode = (std::getenv("DOT4_NO_GDN") == nullptr)
                             ? starlight::hip_backend::ops::q4_dot4_mode(qdata) : 0;
        constexpr int kRowsGdn = 16384;
        if (mode == 2 || (mode == 1 && t > 2)) {
            auto* scratch = starlight::hip_backend::ops::q4_dot4_dense_scratch(
                static_cast<std::int64_t>(t) * k * sizeof(std::uint16_t), stream);
            STARLIGHT_HIP_CHECK(scratch != nullptr ? hipSuccess : hipErrorOutOfMemory);
            starlight::hip_backend::ops::hadamard_rotate_bf16_engine(x_bf16, scratch, k, t, stream);
            x = reinterpret_cast<const hip_bfloat16*>(scratch);
        } else if (mode == 1) {
            auto* dense = starlight::hip_backend::ops::q4_dot4_dense_scratch(
                static_cast<std::int64_t>(t) * kRowsGdn * 2, stream);
            STARLIGHT_HIP_CHECK(dense != nullptr ? hipSuccess : hipErrorOutOfMemory);
            starlight::hip_backend::ops::q4_dot4_gemv_batch(
                qdata, scales, x_bf16, dense, kRowsGdn, k, t, stream);
            starlight::hip_backend::ops::scatter_gdn_launch(
                dense, qkv_bf16, z_bf16, t, kRowsGdn, stream);
            return;
        }
    }
    Q4GdnInputEpilogue ep{
        static_cast<hip_bfloat16*>(qkv_bf16),
        static_cast<hip_bfloat16*>(z_bf16),
    };
    switch (t) {
    case 1: launch_wmma_split_epilogue<1>(qdata, scales, x, ep, kRows, k, stream); break;
    case 2: launch_wmma_split_epilogue<2>(qdata, scales, x, ep, kRows, k, stream); break;
    case 3: launch_wmma_split_epilogue<3>(qdata, scales, x, ep, kRows, k, stream); break;
    case 4: launch_wmma_split_epilogue<4>(qdata, scales, x, ep, kRows, k, stream); break;
    case 5: launch_wmma_split_epilogue<5>(qdata, scales, x, ep, kRows, k, stream); break;
    case 6: launch_wmma_split_epilogue<6>(qdata, scales, x, ep, kRows, k, stream); break;
    case 7: launch_wmma_split_epilogue<7>(qdata, scales, x, ep, kRows, k, stream); break;
    case 8: launch_wmma_split_epilogue<8>(qdata, scales, x, ep, kRows, k, stream); break;
    case 9: launch_wmma_split_epilogue<9>(qdata, scales, x, ep, kRows, k, stream); break;
    case 10: launch_wmma_split_epilogue<10>(qdata, scales, x, ep, kRows, k, stream); break;
    case 11: launch_wmma_split_epilogue<11>(qdata, scales, x, ep, kRows, k, stream); break;
    case 12: launch_wmma_split_epilogue<12>(qdata, scales, x, ep, kRows, k, stream); break;
    case 13: launch_wmma_split_epilogue<13>(qdata, scales, x, ep, kRows, k, stream); break;
    case 14: launch_wmma_split_epilogue<14>(qdata, scales, x, ep, kRows, k, stream); break;
    case 15: launch_wmma_split_epilogue<15>(qdata, scales, x, ep, kRows, k, stream); break;
    case 16: launch_wmma_split_epilogue<16>(qdata, scales, x, ep, kRows, k, stream); break;
    default:
        throw std::invalid_argument("q4g64_gemv_batch_gdn_split: unsupported token count");
    }
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

void q4g64_gemv_batch_residual_add(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    const void* x_bf16,
    void* residual_out_bf16,
    int n,
    int k,
    int t,
    hipStream_t stream) {
    if (qdata == nullptr || scales == nullptr || x_bf16 == nullptr || residual_out_bf16 == nullptr) {
        throw std::invalid_argument("q4g64_gemv_batch_residual_add: null pointer");
    }
    const hip_bfloat16* x = static_cast<const hip_bfloat16*>(x_bf16);
    {
        const int mode = (std::getenv("DOT4_NO_RES") == nullptr)
                             ? starlight::hip_backend::ops::q4_dot4_mode(qdata) : 0;
        if (mode == 2 || (mode == 1 && t > 2)) {
            auto* scratch = starlight::hip_backend::ops::q4_dot4_dense_scratch(
                static_cast<std::int64_t>(t) * k * sizeof(std::uint16_t), stream);
            STARLIGHT_HIP_CHECK(scratch != nullptr ? hipSuccess : hipErrorOutOfMemory);
            starlight::hip_backend::ops::hadamard_rotate_bf16_engine(x_bf16, scratch, k, t, stream);
            x = reinterpret_cast<const hip_bfloat16*>(scratch);
        } else if (mode == 1) {
            auto* dense = starlight::hip_backend::ops::q4_dot4_dense_scratch(
                static_cast<std::int64_t>(t) * n * 2, stream);
            STARLIGHT_HIP_CHECK(dense != nullptr ? hipSuccess : hipErrorOutOfMemory);
            starlight::hip_backend::ops::q4_dot4_gemv_batch(
                qdata, scales, x_bf16, dense, n, k, t, stream);
            starlight::hip_backend::ops::scatter_residual_launch(
                dense, residual_out_bf16, static_cast<std::int64_t>(t) * n, stream);
            return;
        }
    }
    Q4ResidualAddEpilogue ep{static_cast<hip_bfloat16*>(residual_out_bf16), n};
    switch (t) {
    case 1: launch_wmma_split_epilogue<1>(qdata, scales, x, ep, n, k, stream); break;
    case 2: launch_wmma_split_epilogue<2>(qdata, scales, x, ep, n, k, stream); break;
    case 3: launch_wmma_split_epilogue<3>(qdata, scales, x, ep, n, k, stream); break;
    case 4: launch_wmma_split_epilogue<4>(qdata, scales, x, ep, n, k, stream); break;
    case 5: launch_wmma_split_epilogue<5>(qdata, scales, x, ep, n, k, stream); break;
    case 6: launch_wmma_split_epilogue<6>(qdata, scales, x, ep, n, k, stream); break;
    case 7: launch_wmma_split_epilogue<7>(qdata, scales, x, ep, n, k, stream); break;
    case 8: launch_wmma_split_epilogue<8>(qdata, scales, x, ep, n, k, stream); break;
    case 9: launch_wmma_split_epilogue<9>(qdata, scales, x, ep, n, k, stream); break;
    case 10: launch_wmma_split_epilogue<10>(qdata, scales, x, ep, n, k, stream); break;
    case 11: launch_wmma_split_epilogue<11>(qdata, scales, x, ep, n, k, stream); break;
    case 12: launch_wmma_split_epilogue<12>(qdata, scales, x, ep, n, k, stream); break;
    case 13: launch_wmma_split_epilogue<13>(qdata, scales, x, ep, n, k, stream); break;
    case 14: launch_wmma_split_epilogue<14>(qdata, scales, x, ep, n, k, stream); break;
    case 15: launch_wmma_split_epilogue<15>(qdata, scales, x, ep, n, k, stream); break;
    case 16: launch_wmma_split_epilogue<16>(qdata, scales, x, ep, n, k, stream); break;
    default:
        throw std::invalid_argument("q4g64_gemv_batch_residual_add: unsupported token count");
    }
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

namespace {
thread_local int t_q4_drafter_v1_scope = 0;
}

bool q4_drafter_v1_scope_active() { return t_q4_drafter_v1_scope > 0; }
Q4DrafterV1Scope::Q4DrafterV1Scope() { ++t_q4_drafter_v1_scope; }
Q4DrafterV1Scope::~Q4DrafterV1Scope() { --t_q4_drafter_v1_scope; }

}

