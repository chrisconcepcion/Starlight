#pragma once

#include "core/dtype.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include "ops/common/mma.cuh"
#include "cuda_runtime.h"

namespace starlight::ops {

inline constexpr int kGqaHeadDim = 128;

enum class KvVariant : std::uint8_t { BF16 = 0, I8 = 1, KVarN = 2 };

template <KvVariant TKV>
struct GqaDecodeTraits;

template <KvVariant TKV>
__device__ __forceinline__ void dequant_prologue_row(
    const std::uint8_t* codes, const float* scales ,
    __nv_bfloat16* out, int row) {
    if constexpr (TKV == KvVariant::BF16) {
        const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(codes);
        #pragma unroll
        for (int d = 0; d < kGqaHeadDim; ++d) out[d] = src[row * kGqaHeadDim + d];
    } else if constexpr (TKV == KvVariant::I8) {
        const std::int8_t* src = reinterpret_cast<const std::int8_t*>(codes);
        const float s = scales ? scales[row] : 1.0f;
        #pragma unroll
        for (int d = 0; d < kGqaHeadDim; ++d) {
            float v = static_cast<float>(src[row * kGqaHeadDim + d]) * s;
            out[d] = __float2bfloat16_rn(v);
        }
    } else {
        const std::uint8_t* src = codes;
        const float s = scales ? scales[row] : 1.0f;
        #pragma unroll
        for (int d = 0; d < kGqaHeadDim; ++d) {
            float v = (static_cast<float>(src[row * kGqaHeadDim + d] & 0x0f) - 7.0f) * s;
            out[d] = __float2bfloat16_rn(v);
        }
    }
}

template <KvVariant TKV, int GroupSize>
__global__ void gqa_decode_unified_kernel(
    const __nv_bfloat16* q, const std::uint8_t* k_codes, const std::uint8_t* v_codes,
    const float* k_scales, const float* v_scales, const std::int32_t* pos,
    __nv_bfloat16* out, float scale, int kv_len) {
    constexpr int D     = kGqaHeadDim;
    constexpr int Bc    = 32;
    constexpr int QKKs  = D / 16;
    constexpr int PVKs  = Bc / 16;
    constexpr unsigned FullMask = 0xffffffffu;

    __shared__ __nv_bfloat16 q_s[D];
    __shared__ __nv_bfloat16 k_s[Bc * D];
    __shared__ __nv_bfloat16 v_s[Bc * D];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int qrow = (threadIdx.x < D) ? threadIdx.x : 0;
    if (tid < D) {
        q_s[tid] = __ldg(q + tid);
    }
    for (int r = warp * 16 + (lane >> 4); r < Bc; r += 4) {
        dequant_prologue_row<TKV>(k_codes, k_scales, &k_s[r * D], r);
        dequant_prologue_row<TKV>(v_codes, v_scales, &v_s[r * D], r);
    }
    __syncthreads();

    const int anchor_row = warp * 16;
    if (warp == 0) {
        float acc[Bc];
        for (int s = 0; s < Bc; ++s) acc[s] = 0.0f;
        for (int d = 0; d < D; ++d) {
            if (lane < Bc) acc[lane] += static_cast<float>(q_s[d]) * static_cast<float>(k_s[lane * D + d]);
        }
        float mx = -CUDART_INF_F;
        for (int s = 0; s < Bc; ++s) mx = fmaxf(mx, acc[s]);
        float sum = 0.0f;
        for (int s = 0; s < Bc; ++s) sum += __expf((acc[s] - mx) * scale);
        int out_row = anchor_row;
        if (lane < D) out[out_row * D + lane] = 0.0f;
        for (int s = 0; s < Bc; ++s) {
            float p = __expf((acc[s] - mx) * scale) / sum;
            if (lane < D) out[out_row * D + lane] = __float2bfloat16_rn(
                static_cast<float>(out[out_row * D + lane]) + p * static_cast<float>(v_s[s * D + lane]));
        }
    }
}

}
