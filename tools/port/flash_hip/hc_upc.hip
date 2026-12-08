#include "hc_upc.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace starlight::flash_next::k {
namespace {

constexpr int kR = 320;
constexpr int kD = 2560;
constexpr int kHC = 4;
constexpr int kTC = 16;
constexpr int kWaves = 4;
constexpr int kRowsWg = 16 * kWaves;
constexpr int kLdsStride = kR + 8;

typedef short short8 __attribute__((ext_vector_type(8)));
typedef float float8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float8 wmma_bf16(short8 a, short8 b, float8 c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c); }

__global__ void __launch_bounds__(32 * kWaves) hc_upc_k(const uint16_t* __restrict__ x2, const uint16_t* __restrict__ wup, const float* __restrict__ x, const float* __restrict__ scale,
                                                         const float* __restrict__ inv, float* __restrict__ mixed, float* __restrict__ g_dbg, int T) {
    __shared__ __attribute__((aligned(16))) uint16_t sb[4 * kTC * kLdsStride];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int c0 = blockIdx.x * kTC;
    const int row0 = blockIdx.y * kRowsWg;

    for (int idx = tid; idx < 4 * kTC * (kR / 8); idx += 32 * kWaves) {
        const int j = idx / (kR / 8), v = idx - j * (kR / 8);
        const int s = j / kTC, cc = j - s * kTC;
        const uint4 w = *reinterpret_cast<const uint4*>(wup + static_cast<size_t>(s * kD + c0 + cc) * kR + v * 8);
        *reinterpret_cast<uint4*>(&sb[j * kLdsStride + v * 8]) = w;
    }
    __syncthreads();

    const int arow = row0 + wave * 16 + (lane & 15);
    const int ak = 8 * (lane >> 4);
    const uint16_t* ap = x2 + static_cast<size_t>(arow < T ? arow : 0) * kR + ak;
    const int brow = lane & 15;

    float8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = (float8){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
    for (int ks = 0; ks < kR / 16; ++ks) {
        const short8 a = *reinterpret_cast<const short8*>(ap + ks * 16);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const short8 b = *reinterpret_cast<const short8*>(&sb[(j * kTC + brow) * kLdsStride + ks * 16 + ak]);
            acc[j] = wmma_bf16(a, b, acc[j]);
        }
    }

    const int c = c0 + (lane & 15);
    float sc[4];
#pragma unroll
    for (int s = 0; s < 4; ++s) sc[s] = scale[static_cast<size_t>(s) * kD + c];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int t = row0 + wave * 16 + 8 * (lane >> 4) + i;
        if (t >= T) continue;
        float a = 0.f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float g = acc[s][i];
            if (g_dbg) g_dbg[static_cast<size_t>(t) * kHC * kD + static_cast<size_t>(s) * kD + c] = g;
            const float n = x[static_cast<size_t>(t) * kHC * kD + static_cast<size_t>(s) * kD + c] * inv[t * kHC + s] * sc[s];
            a += (1.f / (1.f + expf(-g))) * n;
        }
        mixed[static_cast<size_t>(t) * kD + c] = 0.25f * a;
    }
}

}

bool hc_upc_supported(int R, int D, int HC) { return R == kR && D == kD && HC == kHC; }

void hc_upc(const uint16_t* x2, const uint16_t* wup, const float* x, const float* scale, const float* inv, float* mixed, float* g_dbg, int T, hipStream_t s) {
    if (T <= 0) return;
    const dim3 grid(kD / kTC, (T + kRowsWg - 1) / kRowsWg);
    hc_upc_k<<<grid, 32 * kWaves, 0, s>>>(x2, wup, x, scale, inv, mixed, g_dbg, T);
}

}
