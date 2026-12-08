#include "backend/hip/ops/qlow_g64_gemv.h"
#include "backend/hip/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace starlight::hip_backend::ops {
namespace {

constexpr int kGroup = 64;

using Bf16x8 = short __attribute__((ext_vector_type(8)));
using F32x8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ std::uint16_t f32_to_bf16_rne_finite(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

template <int kBits>
__device__ __forceinline__ Bf16x8 decode_slot_scaled_bf16x8(std::uint32_t slot, float scale) {
    constexpr std::uint32_t kMask = (1u << kBits) - 1u;
    constexpr int kSign = 1 << (kBits - 1);
    Bf16x8 out;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = static_cast<int>((slot >> (kBits * i)) & kMask);
        out[i] = static_cast<short>(f32_to_bf16_rne_finite(static_cast<float>((c ^ kSign) - kSign) * scale));
    }
    return out;
}

template <int kBits, int kTokens, int kSplit, bool kOwnHalf = false>
__launch_bounds__(kSplit * 32, 4)
__global__ void qlow_wmma_split_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    const hip_bfloat16* __restrict__ x,
    hip_bfloat16* __restrict__ out,
    int n,
    int k) {
    constexpr int kGroupBytes = kBits * 8;
    constexpr int kHalfBytes = kGroupBytes / 2;
    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * 16;
    const int a_row = row0 + (lane & 15);
    const int half = lane >> 4;
    const int tok = lane & 15;

    const int groups = k / kGroup;
    const std::uint8_t* row_q =
        qdata + static_cast<std::int64_t>(a_row) * groups * kGroupBytes + half * kHalfBytes;
    const std::uint16_t* row_s = scales + static_cast<std::int64_t>(a_row) * groups;
    const hip_bfloat16* xt =
        x + static_cast<std::int64_t>(tok < kTokens ? tok : 0) * k + half * 32;
    const bool tok_ok = tok < kTokens;

    F32x8 accum = {};

    for (int g = wave; g < groups; g += kSplit) {
        const std::uint32_t* wp = reinterpret_cast<const std::uint32_t*>(row_q + static_cast<std::int64_t>(g) * kGroupBytes);
        std::uint32_t slots[4];
        if constexpr (kBits == 3) {
            const std::uint32_t w0 = wp[0], w1 = wp[1], w2 = wp[2];
            slots[0] = w0 & 0x00FFFFFFu;
            slots[1] = (w0 >> 24) | ((w1 & 0x0000FFFFu) << 8);
            slots[2] = (w1 >> 16) | ((w2 & 0x000000FFu) << 16);
            slots[3] = w2 >> 8;
        } else {
            const std::uint32_t w0 = wp[0], w1 = wp[1];
            slots[0] = w0 & 0xFFFFu;
            slots[1] = w0 >> 16;
            slots[2] = w1 & 0xFFFFu;
            slots[3] = w1 >> 16;
        }
        const float scale = __half2float(*reinterpret_cast<const __half*>(row_s + g));
        const uint4* xp = reinterpret_cast<const uint4*>(xt + g * kGroup);
        uint4 xv0 = xp[0], xv1 = xp[1], xv2 = xp[2], xv3 = xp[3];
        if (!tok_ok) { xv0 = xv1 = xv2 = xv3 = make_uint4(0, 0, 0, 0); }

        const uint4 xs[4] = {xv0, xv1, xv2, xv3};
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
        const bool is_hi = (half != 0);
        unsigned s_lo[4], s_hi[4];
        if constexpr (!kOwnHalf) {
            ::starlight::gfx11::widen_operand<4>(slots, s_lo, s_hi, is_hi);
        }
        const hip_bfloat16* xg = x + static_cast<std::int64_t>(tok < kTokens ? tok : 0) * k + g * kGroup;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            union { Bf16x8 v[2]; ::starlight::gfx11::s16x16 r; } ua, ub;
            if constexpr (kOwnHalf) {
                const Bf16x8 a = decode_slot_scaled_bf16x8<kBits>(slots[s], scale);
                const auto packed = __builtin_bit_cast(::starlight::gfx11::u32x4, a);
                const unsigned own[4] = {packed[0], packed[1], packed[2], packed[3]};
                unsigned lo[4], hi[4];
                ::starlight::gfx11::widen_operand<4>(own, lo, hi, is_hi);
                __builtin_memcpy(&ua.v[0], lo, sizeof(lo));
                __builtin_memcpy(&ua.v[1], hi, sizeof(hi));
            } else {
                ua.v[0] = decode_slot_scaled_bf16x8<kBits>(s_lo[s], scale);
                ua.v[1] = decode_slot_scaled_bf16x8<kBits>(s_hi[s], scale);
            }
            if (tok_ok) {
                ub.v[0] = *reinterpret_cast<const Bf16x8*>(xg + s * 8);
                ub.v[1] = *reinterpret_cast<const Bf16x8*>(xg + 32 + s * 8);
            } else {
                ub.v[0] = Bf16x8{};
                ub.v[1] = Bf16x8{};
            }
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(ua.r, ub.r, accum);
        }
#else
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const Bf16x8 a = decode_slot_scaled_bf16x8<kBits>(slots[s], scale);
            Bf16x8 b;
            __builtin_memcpy(&b, &xs[s], sizeof(b));
#if defined(__HIP_DEVICE_COMPILE__)
            accum = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, accum);
#endif
        }
#endif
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
            const std::uint16_t bf = float_to_bf16_rne(v);
            out[static_cast<std::int64_t>(t) * n + r] = *reinterpret_cast<const hip_bfloat16*>(&bf);
        }
    }
}

template <int kBits, int kTokens>
void launch_split(const std::uint8_t* qdata, const std::uint16_t* scales, const hip_bfloat16* x, hip_bfloat16* out, int n, int k,
                  hipStream_t stream) {
    constexpr int kSplit = 4;
#if defined(STARLIGHT_GFX1100)
    static const bool own_half = [] {
        const char* v = std::getenv("STARLIGHT_GFX11_QLOW_OWN_HALF");
        return v == nullptr || v[0] != '0';
    }();
    if (own_half) {
        hipLaunchKernelGGL((qlow_wmma_split_kernel<kBits, kTokens, kSplit, true>), dim3(n / 16), dim3(kSplit * 32), 0, stream, qdata, scales, x, out, n, k);
        return;
    }
#endif
    hipLaunchKernelGGL((qlow_wmma_split_kernel<kBits, kTokens, kSplit>), dim3(n / 16), dim3(kSplit * 32), 0, stream, qdata, scales, x, out, n, k);
}

template <int kBits>
void qlow_gemv_batch(const char* name, const std::uint8_t* qdata, const std::uint16_t* scales, const void* x_bf16, void* out_bf16, int n, int k,
                     int t, hipStream_t stream) {
    if (qdata == nullptr || scales == nullptr || x_bf16 == nullptr || out_bf16 == nullptr) {
        throw std::invalid_argument(std::string(name) + ": null pointer");
    }
    if (n <= 0 || k <= 0 || (k % kGroup) != 0) {
        throw std::invalid_argument(std::string(name) + ": invalid geometry (K must be a positive multiple of 64)");
    }
    if (t < 1 || t > kQlowG64MaxTokens) {
        throw std::invalid_argument(std::string(name) + ": T must be 1..16 (callers slice longer runs)");
    }
    if (!qlow_g64_eligible(kBits, qdata, scales, x_bf16, n, k)) {
        throw std::invalid_argument(std::string(name) + ": ineligible shape or alignment (needs N % 16 == 0, K % 64 == 0, 4-byte aligned code plane, "
                                                         "2-byte aligned scale plane, 16-byte aligned activations)");
    }
    const auto* x = static_cast<const hip_bfloat16*>(x_bf16);
    auto* out = static_cast<hip_bfloat16*>(out_bf16);
    switch (t) {
    case 1: launch_split<kBits, 1>(qdata, scales, x, out, n, k, stream); break;
    case 2: launch_split<kBits, 2>(qdata, scales, x, out, n, k, stream); break;
    case 3: launch_split<kBits, 3>(qdata, scales, x, out, n, k, stream); break;
    case 4: launch_split<kBits, 4>(qdata, scales, x, out, n, k, stream); break;
    case 5: launch_split<kBits, 5>(qdata, scales, x, out, n, k, stream); break;
    case 6: launch_split<kBits, 6>(qdata, scales, x, out, n, k, stream); break;
    case 7: launch_split<kBits, 7>(qdata, scales, x, out, n, k, stream); break;
    case 8: launch_split<kBits, 8>(qdata, scales, x, out, n, k, stream); break;
    case 9: launch_split<kBits, 9>(qdata, scales, x, out, n, k, stream); break;
    case 10: launch_split<kBits, 10>(qdata, scales, x, out, n, k, stream); break;
    case 11: launch_split<kBits, 11>(qdata, scales, x, out, n, k, stream); break;
    case 12: launch_split<kBits, 12>(qdata, scales, x, out, n, k, stream); break;
    case 13: launch_split<kBits, 13>(qdata, scales, x, out, n, k, stream); break;
    case 14: launch_split<kBits, 14>(qdata, scales, x, out, n, k, stream); break;
    case 15: launch_split<kBits, 15>(qdata, scales, x, out, n, k, stream); break;
    case 16: launch_split<kBits, 16>(qdata, scales, x, out, n, k, stream); break;
    default: throw std::invalid_argument(std::string(name) + ": unreachable T");
    }
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

}

bool qlow_g64_eligible(int bits, const void* qdata, const void* scales, const void* x_bf16, int n, int k) {
    if (bits != 3 && bits != 2) { return false; }
    return n > 0 && (n % 16) == 0 && k > 0 && (k % kGroup) == 0 && qdata != nullptr && scales != nullptr && x_bf16 != nullptr &&
           (reinterpret_cast<std::uintptr_t>(qdata) % 4) == 0 && (reinterpret_cast<std::uintptr_t>(scales) % 2) == 0 &&
           (reinterpret_cast<std::uintptr_t>(x_bf16) % 16) == 0;
}

void q3g64_gemv_batch(const std::uint8_t* qdata, const std::uint16_t* scales, const void* x_bf16, void* out_bf16, int n, int k, int t,
                      hipStream_t stream) {
    qlow_gemv_batch<3>("q3g64_gemv_batch", qdata, scales, x_bf16, out_bf16, n, k, t, stream);
}

void q2g64_gemv_batch(const std::uint8_t* qdata, const std::uint16_t* scales, const void* x_bf16, void* out_bf16, int n, int k, int t,
                      hipStream_t stream) {
    qlow_gemv_batch<2>("q2g64_gemv_batch", qdata, scales, x_bf16, out_bf16, n, k, t, stream);
}

}
