#include "backend/hip/ops/mxfp4_gemv.cuh"
#include "backend/hip/ops/mxfp4_fp8_gemm.cuh"
#include "core/device.h"

#include <hip/hip_runtime.h>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace starlight::ops::detail {

using Bf16x8 = short __attribute__((ext_vector_type(8)));

__device__ __constant__ static const std::uint8_t kE2M1AsE4M3[16] = {
    0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
    0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC};

__device__ __constant__ static const float kE2M1F[16] = {
    0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

__device__ __constant__ static const unsigned kMag[16][2] = {
    {0x3c383000u, 0x4c484440u}, {0x34302800u, 0x44403c38u},
    {0x2c282000u, 0x3c383430u}, {0x24201800u, 0x34302c28u},
    {0x1c181000u, 0x2c282420u}, {0x14100800u, 0x24201c18u},
    {0x0c080400u, 0x1c181410u}, {0x06040200u, 0x14100c08u},
    {0x03020100u, 0x0c080604u}, {0x01010000u, 0x06040302u},
    {0x01000000u, 0x03020101u}, {0x00000000u, 0x01010100u},
    {0x00000000u, 0x01000000u}, {0x00000000u, 0x00000000u},
    {0x00000000u, 0x00000000u}, {0x00000000u, 0x00000000u},
};

__device__ __forceinline__ std::uint8_t float_to_fp8_e4m3(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned pk = __builtin_amdgcn_cvt_pk_fp8_f32(x, 0.f, 0, false);
    return static_cast<std::uint8_t>(pk & 0xffu);
#else
    (void)x;
    return 0;
#endif
}

__device__ __forceinline__ unsigned pack_fp8_e4m3x4(float a, float b, float c, float d) {
#if defined(__HIP_DEVICE_COMPILE__)
    const unsigned lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    const unsigned hi = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, 0, false);
    return (lo & 0xffffu) | (hi << 16);
#else
    (void)a; (void)b; (void)c; (void)d;
    return 0;
#endif
}

__device__ __forceinline__ void pack_nvfp4_folded_16(
    unsigned long long packed, float wscale, std::uint8_t* __restrict__ out16)
{
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const std::uint8_t byte = static_cast<std::uint8_t>((packed >> (8 * b)) & 0xFF);
        const float lo = kE2M1F[byte & 0x0F] * wscale;
        const float hi = kE2M1F[byte >> 4] * wscale;
        const unsigned pk = __builtin_amdgcn_cvt_pk_fp8_f32(lo, hi, 0, false);
        out16[2 * b]     = static_cast<std::uint8_t>(pk & 0xffu);
        out16[2 * b + 1] = static_cast<std::uint8_t>((pk >> 8) & 0xffu);
    }
#else
    (void)packed;
    (void)wscale;
    for (int i = 0; i < 16; ++i) { out16[i] = 0; }
#endif
}

__device__ __forceinline__ void pack_nvfp4_kmag_16(
    unsigned long long packed, int d, std::uint8_t* __restrict__ out16)
{
#if defined(__HIP_DEVICE_COMPILE__)
    if (d < 0) { d = 0; }
    if (d > 15) { d = 15; }
    const unsigned t0 = kMag[d][0];
    const unsigned t1 = kMag[d][1];
    unsigned outw[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned w = static_cast<unsigned>(packed >> (32 * h));
        const unsigned ev = w & 0x0F0F0F0Fu;
        const unsigned od = (w >> 4) & 0x0F0F0F0Fu;
        const unsigned be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u) |
                            ((ev & 0x08080808u) << 4);
        const unsigned bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u) |
                            ((od & 0x08080808u) << 4);
        outw[2 * h]     = __builtin_amdgcn_perm(bo, be, 0x05010400u);
        outw[2 * h + 1] = __builtin_amdgcn_perm(bo, be, 0x07030602u);
    }
    *reinterpret_cast<unsigned*>(out16)      = outw[0];
    *reinterpret_cast<unsigned*>(out16 + 4)  = outw[1];
    *reinterpret_cast<unsigned*>(out16 + 8)  = outw[2];
    *reinterpret_cast<unsigned*>(out16 + 12) = outw[3];
#else
    (void)packed;
    (void)d;
    for (int i = 0; i < 16; ++i) { out16[i] = 0; }
#endif
}

__device__ __forceinline__ void nvfp4_scale_to_kmag(float wscale, int& d, float& residual)
{
    if (!(wscale > 0.f)) {
        d = 0;
        residual = 0.f;
        return;
    }
    d = static_cast<int>(-log2f(wscale) + 0.5f);
    if (d < 0) { d = 0; }
    if (d > 15) { d = 15; }
    residual = wscale * exp2f(static_cast<float>(d));
}

template <int Block>
__device__ __forceinline__ float mxfp4_fold_block_reduce_sum(float value) {
    constexpr int kWave = 32;
    constexpr int kWaves = Block / kWave;
    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const int wave = static_cast<int>(threadIdx.x) / kWave;
#pragma unroll
    for (int off = kWave / 2; off > 0; off >>= 1) {
        value += __shfl_down(value, off, kWave);
    }
    __shared__ float wave_sums[kWaves];
    if (lane == 0) { wave_sums[wave] = value; }
    __syncthreads();
    float total = 0.f;
    if (wave == 0) {
        total = (lane < kWaves) ? wave_sums[lane] : 0.f;
#pragma unroll
        for (int off = kWave / 2; off > 0; off >>= 1) {
            total += __shfl_down(total, off, kWave);
        }
    }
    return total;
}

template <int Block>
__device__ __forceinline__ float mxfp4_fold_block_reduce_max(float value) {
    constexpr int kWave = 32;
    constexpr int kWaves = Block / kWave;
    const int lane = static_cast<int>(threadIdx.x) & (kWave - 1);
    const int wave = static_cast<int>(threadIdx.x) / kWave;
#pragma unroll
    for (int off = kWave / 2; off > 0; off >>= 1) {
        value = fmaxf(value, __shfl_down(value, off, kWave));
    }
    __shared__ float wave_maxs[kWaves];
    if (lane == 0) { wave_maxs[wave] = value; }
    __syncthreads();
    float total = 0.f;
    if (wave == 0) {
        total = (lane < kWaves) ? wave_maxs[lane] : 0.f;
#pragma unroll
        for (int off = kWave / 2; off > 0; off >>= 1) {
            total = fmaxf(total, __shfl_down(total, off, kWave));
        }
    }
    return total;
}

__global__ void mxfp4_bf16_row_quant_fp8_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint8_t* __restrict__ a_fp8,
    float* __restrict__ a_scales,
    int tokens, int K)
{
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint16_t* row = x + static_cast<std::int64_t>(t) * K;
    float amax = 0.f;
    for (int k = tid; k < K; k += blockDim.x) {
        const float v = bf16_to_float(row[k]);
        const float av = v < 0.f ? -v : v;
        amax = av > amax ? av : amax;
    }
    __shared__ float smax[256];
    smax[tid] = amax;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            const float o = smax[tid + off];
            if (o > smax[tid]) { smax[tid] = o; }
        }
        __syncthreads();
    }
    const float scale = smax[0] > 0.f ? (smax[0] / 448.f) : 1.f;
    if (tid == 0) { a_scales[t] = scale; }
    const float inv = 1.f / scale;
    std::uint8_t* dst = a_fp8 + static_cast<std::int64_t>(t) * K;
    for (int k = tid; k < K; k += blockDim.x) {
        dst[k] = float_to_fp8_e4m3(bf16_to_float(row[k]) * inv);
    }
}


__global__ void mxfp4_bf16_row_quant_fp8_v8_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint8_t* __restrict__ a_fp8,
    float* __restrict__ a_scales,
    int tokens, int K)
{
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const int nvec = K / 8;
    const uint4* row = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
    float amax = 0.f;
    for (int c = tid; c < nvec; c += blockDim.x) {
        const uint4 v = row[c];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float lo = __uint_as_float(w[i] << 16);
            const float hi = __uint_as_float(w[i] & 0xffff0000u);
            const float alo = lo < 0.f ? -lo : lo;
            const float ahi = hi < 0.f ? -hi : hi;
            amax = alo > amax ? alo : amax;
            amax = ahi > amax ? ahi : amax;
        }
    }
    constexpr int kWave = 32;
#pragma unroll
    for (int off = kWave / 2; off > 0; off >>= 1) {
        const float o = __shfl_down(amax, off, kWave);
        amax = o > amax ? o : amax;
    }
    __shared__ float wave_max[8];
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    if (lane == 0) { wave_max[wave] = amax; }
    __syncthreads();
    float m = 0.f;
    const int nwaves = static_cast<int>(blockDim.x) / kWave;
    for (int w2 = 0; w2 < nwaves; ++w2) {
        const float o = wave_max[w2];
        m = o > m ? o : m;
    }
    const float scale = m > 0.f ? (m / 448.f) : 1.f;
    if (tid == 0) { a_scales[t] = scale; }
    const float inv = 1.f / scale;
    uint2* dst = reinterpret_cast<uint2*>(a_fp8 + static_cast<std::int64_t>(t) * K);
    for (int c = tid; c < nvec; c += blockDim.x) {
        const uint4 v = row[c];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
        uint2 o;
        o.x = pack_fp8_e4m3x4(__uint_as_float(w[0] << 16) * inv, __uint_as_float(w[0] & 0xffff0000u) * inv,
                              __uint_as_float(w[1] << 16) * inv, __uint_as_float(w[1] & 0xffff0000u) * inv);
        o.y = pack_fp8_e4m3x4(__uint_as_float(w[2] << 16) * inv, __uint_as_float(w[2] & 0xffff0000u) * inv,
                              __uint_as_float(w[3] << 16) * inv, __uint_as_float(w[3] & 0xffff0000u) * inv);
        dst[c] = o;
    }
}

void mxfp4_bf16_row_quant_fp8_launch(
    const std::uint16_t* x,
    std::uint8_t* a_fp8,
    float* a_scales,
    int tokens, int K,
    hipStream_t stream)
{
    static const bool scalar_only = [] {
        const char* e = std::getenv("STARLIGHT_HIP_ROWQUANT_SCALAR");
        return e != nullptr && e[0] == '1';
    }();
    if (!scalar_only && (K % 8) == 0 && (reinterpret_cast<std::uintptr_t>(x) % 16) == 0 &&
        (reinterpret_cast<std::uintptr_t>(a_fp8) % 8) == 0) {
        hipLaunchKernelGGL(
            mxfp4_bf16_row_quant_fp8_v8_kernel,
            dim3(tokens), dim3(256), 0, stream,
            x, a_fp8, a_scales, tokens, K);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }
    hipLaunchKernelGGL(
        mxfp4_bf16_row_quant_fp8_kernel,
        dim3(tokens), dim3(256), 0, stream,
        x, a_fp8, a_scales, tokens, K);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

__global__ void mxfp4_fp8_pack_a_fragments_kernel(
    const std::uint8_t* __restrict__ a_row, std::uint8_t* __restrict__ a_frag,
    int tokens, int K)
{
    const int mt = static_cast<int>(blockIdx.x);
    const int kt = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const int n_kt = K / 16;
    std::uint8_t* dst = a_frag + (static_cast<std::int64_t>(mt) * n_kt + kt) * 256 + lane * 8;
    const int row = mt * 16 + (lane & 15);
    const int k0 = kt * 16 + (lane >> 4) * 8;
    if (row < tokens) {
        const std::uint8_t* src = a_row + static_cast<std::int64_t>(row) * K + k0;
        *reinterpret_cast<int*>(dst) = *reinterpret_cast<const int*>(src);
        *reinterpret_cast<int*>(dst + 4) = *reinterpret_cast<const int*>(src + 4);
    } else {
        *reinterpret_cast<int*>(dst) = 0;
        *reinterpret_cast<int*>(dst + 4) = 0;
    }
}

void mxfp4_fp8_pack_a_fragments_launch(
    const std::uint8_t* a_row,
    std::uint8_t* a_frag,
    int tokens, int K,
    hipStream_t stream)
{
    const int mt = (tokens + 15) / 16;
    const int kt = K / 16;
    hipLaunchKernelGGL(
        mxfp4_fp8_pack_a_fragments_kernel,
        dim3(mt, kt), dim3(32), 0, stream,
        a_row, a_frag, tokens, K);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

template <int Mut>
__global__ void mxfp4_bf16_row_quant_fp8_frag_v8_kernel(
    const std::uint16_t* __restrict__ x,
    std::uint8_t* __restrict__ a_frag,
    float* __restrict__ a_scales,
    int tokens, int K)
{
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int nvec = K / 8;
    const int n_kt = K / 16;
    uint2* frag = reinterpret_cast<uint2*>(a_frag);
    const std::int64_t tile_slots = static_cast<std::int64_t>(t >> 4) * n_kt * 32;
    const int r16 = (Mut == 3) ? ((t & 15) ^ 1) : (t & 15);
    auto slot = [&](int c) -> std::int64_t {
        int kt = c >> 1;
        int half = c & 1;
        if constexpr (Mut == 1) { half ^= 1; }
        if constexpr (Mut == 2) { kt = (kt + 1 == n_kt) ? 0 : kt + 1; }
        return tile_slots + static_cast<std::int64_t>(kt) * 32 + half * 16 + r16;
    };
    if (t >= tokens) {
        for (int c = tid; c < nvec; c += static_cast<int>(blockDim.x)) {
            uint2 z;
            z.x = 0u;
            z.y = 0u;
            frag[slot(c)] = z;
        }
        return;
    }
    const uint4* row = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
    float amax = 0.f;
    for (int c = tid; c < nvec; c += static_cast<int>(blockDim.x)) {
        const uint4 v = row[c];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float lo = __uint_as_float(w[i] << 16);
            const float hi = __uint_as_float(w[i] & 0xffff0000u);
            const float alo = lo < 0.f ? -lo : lo;
            const float ahi = hi < 0.f ? -hi : hi;
            amax = alo > amax ? alo : amax;
            amax = ahi > amax ? ahi : amax;
        }
    }
    constexpr int kWave = 32;
#pragma unroll
    for (int off = kWave / 2; off > 0; off >>= 1) {
        const float o = __shfl_down(amax, off, kWave);
        amax = o > amax ? o : amax;
    }
    __shared__ float wave_max[8];
    const int lane = tid & (kWave - 1);
    const int wave = tid / kWave;
    if (lane == 0) { wave_max[wave] = amax; }
    __syncthreads();
    float m = 0.f;
    const int nwaves = static_cast<int>(blockDim.x) / kWave;
    for (int w2 = 0; w2 < nwaves; ++w2) {
        const float o = wave_max[w2];
        m = o > m ? o : m;
    }
    const float scale = m > 0.f ? (m / 448.f) : 1.f;
    if (Mut != 4 && tid == 0) { a_scales[t] = scale; }
    const float inv = 1.f / scale;
    for (int c = tid; c < nvec; c += static_cast<int>(blockDim.x)) {
        const uint4 v = row[c];
        const unsigned w[4] = {v.x, v.y, v.z, v.w};
        uint2 o;
        o.x = pack_fp8_e4m3x4(__uint_as_float(w[0] << 16) * inv, __uint_as_float(w[0] & 0xffff0000u) * inv,
                              __uint_as_float(w[1] << 16) * inv, __uint_as_float(w[1] & 0xffff0000u) * inv);
        o.y = pack_fp8_e4m3x4(__uint_as_float(w[2] << 16) * inv, __uint_as_float(w[2] & 0xffff0000u) * inv,
                              __uint_as_float(w[3] << 16) * inv, __uint_as_float(w[3] & 0xffff0000u) * inv);
        frag[slot(c)] = o;
    }
}

#ifdef STARLIGHT_W4A8_PIPE_MUTANTS
inline int w4a8_k31_mutant_env()
{
    const char* v = std::getenv("STARLIGHT_HIP_W4A8_K31_MUTANT");
    return (v == nullptr || v[0] == '\0') ? 0 : std::atoi(v);
}
#endif

void mxfp4_bf16_row_quant_fp8_frag_launch(
    const std::uint16_t* x,
    std::uint8_t* a_frag,
    float* a_scales,
    int tokens, int K,
    hipStream_t stream)
{
    const int rows = (tokens + 15) & ~15;
#define STARLIGHT_K31_QUANT_LAUNCH(MUT)                                                                 \
    hipLaunchKernelGGL((mxfp4_bf16_row_quant_fp8_frag_v8_kernel<MUT>), dim3(rows), dim3(256), 0,     \
                       stream, x, a_frag, a_scales, tokens, K)
#ifdef STARLIGHT_W4A8_PIPE_MUTANTS
    switch (w4a8_k31_mutant_env()) {
        case 1: STARLIGHT_K31_QUANT_LAUNCH(1); STARLIGHT_GPU_CHECK(hipGetLastError()); return;
        case 2: STARLIGHT_K31_QUANT_LAUNCH(2); STARLIGHT_GPU_CHECK(hipGetLastError()); return;
        case 3: STARLIGHT_K31_QUANT_LAUNCH(3); STARLIGHT_GPU_CHECK(hipGetLastError()); return;
        case 4: STARLIGHT_K31_QUANT_LAUNCH(4); STARLIGHT_GPU_CHECK(hipGetLastError()); return;
        default: break;
    }
#endif
    STARLIGHT_K31_QUANT_LAUNCH(0);
    STARLIGHT_GPU_CHECK(hipGetLastError());
#undef STARLIGHT_K31_QUANT_LAUNCH
}

__global__ void mxfp4_decode_partial_epilogue_kernel(
    float* __restrict__ partial, std::uint16_t* __restrict__ residual, int N, int tokens)
{
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int n_elem = N * tokens;
    if (idx >= n_elem) { return; }
    const float add = partial[idx];
    partial[idx] = 0.f;
    residual[idx] = float_to_bf16_rne(bf16_to_float(residual[idx]) + add);
}

void mxfp4_decode_partial_epilogue_launch(
    float* partial,
    std::uint16_t* residual,
    int N, int tokens,
    hipStream_t stream)
{
    const int n_elem = N * tokens;
    const int ep_threads = 256;
    const int ep_blocks = (n_elem + ep_threads - 1) / ep_threads;
    hipLaunchKernelGGL(
        mxfp4_decode_partial_epilogue_kernel,
        dim3(ep_blocks), dim3(ep_threads), 0, stream,
        partial, residual, N, tokens);
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

template <int BlockRows, int BlockCols, Mxfp4Fp8EpilogueKind Epilogue>
__launch_bounds__((BlockRows / 16) * (BlockCols / 16) * 32, 2)
__global__ void mxfp4_bf16_wmma_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out0,
    std::uint16_t* __restrict__ out1,
    std::uint16_t* __restrict__ out2,
    std::uint16_t* __restrict__ out3,
    int N, int K, int tokens, float inv_weight_divisor,
    int per32)
{
    constexpr int kBlockK = 64;
    constexpr int kPad = 8;
    constexpr int kXStride = kBlockK + kPad;
    constexpr int kWStride = kBlockK + kPad;
    constexpr int kRowTiles = BlockRows / 16;
    constexpr int kColTiles = BlockCols / 16;
    constexpr int kThreads = kRowTiles * kColTiles * 32;

    __shared__ std::uint16_t sX[BlockCols * kXStride];
    __shared__ std::uint16_t sW[BlockRows * kWStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int row_wave = wave / kColTiles;
    const int col_wave = wave - row_wave * kColTiles;
    const int n0 = static_cast<int>(blockIdx.x) * BlockRows;
    const int t0 = static_cast<int>(blockIdx.y) * BlockCols;
    const int k_scale_tiles = K / 64;

    F32x8 acc{};
#pragma unroll
    for (int e = 0; e < 8; ++e) { acc[e] = 0.f; }

    for (int k0 = 0; k0 < K; k0 += kBlockK) {
        for (int item = tid; item < BlockCols * (kBlockK / 8); item += kThreads) {
            const int col = item / (kBlockK / 8);
            const int vec = item - col * (kBlockK / 8);
            const int t = t0 + col;
            auto* dst = reinterpret_cast<U32x4*>(&sX[col * kXStride + vec * 8]);
            if (t < tokens) {
                *dst = *reinterpret_cast<const U32x4*>(
                    x + static_cast<std::int64_t>(t) * K + k0 + vec * 8);
            } else {
                *dst = U32x4{0, 0, 0, 0};
            }
        }
        for (int row = tid; row < BlockRows; row += kThreads) {
            const int n = n0 + row;
            if (n < N) {
                const std::int64_t code_base =
                    static_cast<std::int64_t>(n) * (K / 2) + (k0 / 2);
#pragma unroll
                for (int step = 0; step < kBlockK / 16; ++step) {
                    const int kk = step * 16;
                    const int group = (k0 + kk) / 16;
                    const float wscale =
                        decode_mxfp4_scale_at(scales, n, group, K, per32, inv_weight_divisor);
#pragma unroll
                    for (int i = 0; i < 16; i += 2) {
                        const std::uint8_t packed = codes[code_base + (kk + i) / 2];
                        sW[row * kWStride + kk + i] =
                            float_to_bf16_rne(kE2M1Table[packed & 0x0F] * wscale);
                        sW[row * kWStride + kk + i + 1] =
                            float_to_bf16_rne(kE2M1Table[packed >> 4] * wscale);
                    }
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < kBlockK; ++kk) { sW[row * kWStride + kk] = 0; }
            }
        }
        __syncthreads();

        const int local_r = row_wave * 16 + (lane & 15);
        const int local_c = col_wave * 16 + (lane & 15);
        const int kb8 = (lane >> 4) * 8;
#pragma unroll
        for (int step = 0; step < kBlockK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Bf16x8 a{};
            Bf16x8 b{};
            const auto* pw = reinterpret_cast<const short*>(&sW[local_r * kWStride + kk]);
            const auto* px = reinterpret_cast<const short*>(&sX[local_c * kXStride + kk]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                a[i] = pw[i];
                b[i] = px[i];
            }
#if defined(__HIP_DEVICE_COMPILE__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
#endif
        }
        __syncthreads();
    }

    const int out_t = t0 + col_wave * 16 + (lane & 15);
    const int out_n_base = n0 + row_wave * 16 + (lane >> 4) * 8;
    if (out_t < tokens) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_n = out_n_base + e;
            if (out_n >= N) { continue; }
            const float val = acc[e];
            if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AddResidual) {
                const std::int64_t idx = static_cast<std::int64_t>(out_t) * N + out_n;
                out0[idx] = float_to_bf16_rne(bf16_to_float(out0[idx]) + val);
            } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::Store) {
                out0[static_cast<std::int64_t>(out_t) * N + out_n] = float_to_bf16_rne(val);
            } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AttnInput) {
                constexpr int kQueryRows = 6144;
                constexpr int kKeyRows = 1024;
                constexpr int kGateRows = 6144;
                constexpr int kKeyBegin = kQueryRows;
                constexpr int kGateBegin = kKeyBegin + kKeyRows;
                constexpr int kValueBegin = kGateBegin + kGateRows;
                const std::uint16_t bv = float_to_bf16_rne(val);
                if (out_n < kKeyBegin) {
                    out0[static_cast<std::int64_t>(out_t) * kQueryRows + out_n] = bv;
                } else if (out_n < kGateBegin) {
                    out2[static_cast<std::int64_t>(out_t) * kKeyRows + (out_n - kKeyBegin)] = bv;
                } else if (out_n < kValueBegin) {
                    out1[static_cast<std::int64_t>(out_t) * kGateRows + (out_n - kGateBegin)] = bv;
                } else {
                    out3[static_cast<std::int64_t>(out_t) * 1024 + (out_n - kValueBegin)] = bv;
                }
            } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::GdnInput) {
                constexpr int kQkvRows = 10240;
                const std::uint16_t bv = float_to_bf16_rne(val);
                if (out_n < kQkvRows) {
                    out0[static_cast<std::int64_t>(out_t) * kQkvRows + out_n] = bv;
                } else {
                    out1[static_cast<std::int64_t>(out_t) * 6144 + (out_n - kQkvRows)] = bv;
                }
            }
        }
    }
}

template <Mxfp4Fp8EpilogueKind Epilogue>
static void launch_mxfp4_bf16_wmma(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T,
    std::uint16_t* out0, std::uint16_t* out1, std::uint16_t* out2, std::uint16_t* out3,
    hipStream_t stream, int per32)
{
    auto launch = [&](auto br, auto bc) {
        constexpr int BlockRows = decltype(br)::value;
        constexpr int BlockCols = decltype(bc)::value;
        constexpr int kThreads = (BlockRows / 16) * (BlockCols / 16) * 32;
        const dim3 grid((N + BlockRows - 1) / BlockRows, (T + BlockCols - 1) / BlockCols);
        hipLaunchKernelGGL(
            (mxfp4_bf16_wmma_kernel<BlockRows, BlockCols, Epilogue>),
            grid, dim3(kThreads), 0, stream,
            x, codes, scales, out0, out1, out2, out3, N, K, T, inv_weight_divisor,
            per32);
    };
    if (T <= 32) {
        launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 16>{});
    } else if (T <= 64) {
        launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{});
    } else if (T <= 256) {
        launch(std::integral_constant<int, 64>{}, std::integral_constant<int, 64>{});
    } else {
        launch(std::integral_constant<int, 32>{}, std::integral_constant<int, 128>{});
    }
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

template <int BlockRows>
__launch_bounds__((BlockRows / 16) * 32, 2)
__global__ void mxfp4_bf16_wmma_decode_splitk_kernel(
    const std::uint16_t* __restrict__ x,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    float* __restrict__ partial,
    int N, int K, int tokens, float inv_weight_divisor, int split_k,
    int per32)
{
    constexpr int kBlockK = 64;
    constexpr int kPad = 8;
    constexpr int kXStride = kBlockK + kPad;
    constexpr int kWStride = kBlockK + kPad;
    constexpr int kRowTiles = BlockRows / 16;
    constexpr int kThreads = kRowTiles * 32;
    constexpr int BlockCols = 16;

    __shared__ std::uint16_t sX[BlockCols * kXStride];
    __shared__ std::uint16_t sW[BlockRows * kWStride];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int row_wave = tid >> 5;
    const int n0 = static_cast<int>(blockIdx.x) * BlockRows;
    const int ks = static_cast<int>(blockIdx.y);
    const int k_scale_tiles = K / 64;
    const int slabs = (K + kBlockK - 1) / kBlockK;
    const int spb = (slabs + split_k - 1) / split_k;
    const int s_lo = ks * spb;
    const int s_hi = s_lo + spb < slabs ? s_lo + spb : slabs;

    F32x8 acc{};
#pragma unroll
    for (int e = 0; e < 8; ++e) { acc[e] = 0.f; }

    for (int slab = s_lo; slab < s_hi; ++slab) {
        const int k0 = slab * kBlockK;
        for (int col = tid; col < BlockCols; col += kThreads) {
            const int t = col;
            if (t < tokens) {
                const auto* src = x + static_cast<std::int64_t>(t) * K + k0;
                *reinterpret_cast<U32x4*>(&sX[col * kXStride]) =
                    *reinterpret_cast<const U32x4*>(src);
                *reinterpret_cast<U32x4*>(&sX[col * kXStride + 8]) =
                    *reinterpret_cast<const U32x4*>(src + 8);
            } else {
                *reinterpret_cast<U32x4*>(&sX[col * kXStride]) = U32x4{0, 0, 0, 0};
                *reinterpret_cast<U32x4*>(&sX[col * kXStride + 8]) = U32x4{0, 0, 0, 0};
            }
        }
        for (int row = tid; row < BlockRows; row += kThreads) {
            const int n = n0 + row;
            if (n < N) {
                const std::int64_t code_base =
                    static_cast<std::int64_t>(n) * (K / 2) + (k0 / 2);
#pragma unroll
                for (int step = 0; step < kBlockK / 16; ++step) {
                    const int kk = step * 16;
                    const int group = (k0 + kk) / 16;
                    const float wscale =
                        decode_mxfp4_scale_at(scales, n, group, K, per32, inv_weight_divisor);
#pragma unroll
                    for (int i = 0; i < 16; i += 2) {
                        const std::uint8_t packed = codes[code_base + (kk + i) / 2];
                        sW[row * kWStride + kk + i] =
                            float_to_bf16_rne(kE2M1Table[packed & 0x0F] * wscale);
                        sW[row * kWStride + kk + i + 1] =
                            float_to_bf16_rne(kE2M1Table[packed >> 4] * wscale);
                    }
                }
            } else {
#pragma unroll
                for (int kk = 0; kk < kBlockK; ++kk) { sW[row * kWStride + kk] = 0; }
            }
        }
        __syncthreads();

        const int local_r = row_wave * 16 + (lane & 15);
        const int local_t = lane & 15;
        const int kb8 = (lane >> 4) * 8;
#pragma unroll
        for (int step = 0; step < kBlockK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Bf16x8 a{};
            Bf16x8 b{};
            const auto* pw = reinterpret_cast<const short*>(&sW[local_r * kWStride + kk]);
            const auto* px = reinterpret_cast<const short*>(&sX[local_t * kXStride + kk]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                a[i] = pw[i];
                b[i] = px[i];
            }
#if defined(__HIP_DEVICE_COMPILE__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
#endif
        }
        __syncthreads();
    }

    const int out_t = lane & 15;
    const int out_n_base = n0 + row_wave * 16 + (lane >> 4) * 8;
    if (out_t < tokens) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int out_n = out_n_base + e;
            if (out_n < N) {
                atomicAdd(partial + static_cast<std::int64_t>(out_t) * N + out_n, acc[e]);
            }
        }
    }
}

static bool launch_mxfp4_bf16_wmma_decode_residual(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T, std::uint16_t* residual, hipStream_t stream,
    int per32)
{
    if (!mxfp4_w4a8_decode_wanted(T) || (K % 64) != 0 || (N % 16) != 0) { return false; }
    constexpr int BlockRows = 64;
    const int split_k = mxfp4_decode_split_k(N, T);
    const std::size_t bytes =
        static_cast<std::size_t>(T) * static_cast<std::size_t>(N) * sizeof(float);
    mxfp4_decode_ensure_scratch(bytes);
    auto* partial = mxfp4_decode_scratch().partial;

    const dim3 grid((N + BlockRows - 1) / BlockRows, split_k);
    constexpr int kThreads = (BlockRows / 16) * 32;
    hipLaunchKernelGGL(
        (mxfp4_bf16_wmma_decode_splitk_kernel<BlockRows>),
        grid, dim3(kThreads), 0, stream,
        x, codes, scales, partial, N, K, T, inv_weight_divisor, split_k, per32);
    STARLIGHT_GPU_CHECK(hipGetLastError());

    mxfp4_decode_partial_epilogue_launch(partial, residual, N, T, stream);
    return true;
}

template <Mxfp4Fp8EpilogueKind Epilogue>
__launch_bounds__(256, 2)
__global__ void mxfp4_fp8_wmma_rad_atiled_kernel(
    const std::uint8_t* __restrict__ a_frag,
    const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out0,
    std::uint16_t* __restrict__ out1,
    std::uint16_t* __restrict__ out2,
    std::uint16_t* __restrict__ out3,
    int N, int K, int tokens, float inv_weight_divisor,
    int per32)
{
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int PAD = 8;
    constexpr int WSTR = BK + PAD;
    constexpr int NTHREADS = 256;

    __shared__ std::uint8_t sW[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int k_scale_tiles = K / 64;
    const int n_kt = K / 16;
    const int mt_base = t0 / 16;

    F32x8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            const int r = tid >> 2;
            const int off = (tid & 3) * 8;
            const int live_n = N - n0;
            const int rc = live_n > 0 ? (r < live_n ? r : live_n - 1) : 0;
            const int n = n0 + rc;
            const std::int64_t packed_off =
                (static_cast<std::int64_t>(n) * K + k0) / 2 + off;
            const unsigned long long packed =
                *reinterpret_cast<const unsigned long long*>(codes + packed_off);
            const int g = off / 8;
            float wscale = 0.f;
            if (n < N) {
                wscale = decode_mxfp4_scale_at(scales, n, (k0 / 16) + g, K, per32,
                                           inv_weight_divisor);
            }
            std::uint8_t outb[16];
            pack_nvfp4_folded_16(packed, wscale, outb);
            *reinterpret_cast<U32x4*>(&sW[r * WSTR + off * 2]) =
                *reinterpret_cast<const U32x4*>(outb);
        }
        __syncthreads();

        const int kt_base = k0 / 16;
#pragma unroll
        for (int step = 0; step < BK / 16; ++step) {
            const int kt = kt_base + step;
            const int kk = step * 16 + kb8;
            Fp8x8 af[2];
            Fp8x8 wf[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int mt = mt_base + wm * 2 + i;
                const auto* p = reinterpret_cast<const int*>(
                    a_frag + (static_cast<std::int64_t>(mt) * n_kt + kt) * 256 + lane * 8);
                af[i][0] = p[0];
                af[i][1] = p[1];
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* p = &sW[(wn * 32 + j * 16 + col) * WSTR + kk];
                wf[j][0] = *reinterpret_cast<const int*>(p);
                wf[j][1] = *reinterpret_cast<const int*>(p + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        af[i], wf[j], acc[i][j]);
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 32 + i * 16 + kb8 + e;
                const int out_n = n0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_n >= N) { continue; }
                const float val = acc[i][j][e] * a_scales[out_t];
                if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AddResidual) {
                    const std::int64_t idx = static_cast<std::int64_t>(out_t) * N + out_n;
                    out0[idx] = float_to_bf16_rne(bf16_to_float(out0[idx]) + val);
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::Store) {
                    out0[static_cast<std::int64_t>(out_t) * N + out_n] = float_to_bf16_rne(val);
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AttnInput) {
                    constexpr int kQueryRows = 6144;
                    constexpr int kKeyRows = 1024;
                    constexpr int kGateRows = 6144;
                    constexpr int kKeyBegin = kQueryRows;
                    constexpr int kGateBegin = kKeyBegin + kKeyRows;
                    constexpr int kValueBegin = kGateBegin + kGateRows;
                    const std::uint16_t b = float_to_bf16_rne(val);
                    if (out_n < kKeyBegin) {
                        out0[static_cast<std::int64_t>(out_t) * kQueryRows + out_n] = b;
                    } else if (out_n < kGateBegin) {
                        out2[static_cast<std::int64_t>(out_t) * kKeyRows + (out_n - kKeyBegin)] = b;
                    } else if (out_n < kValueBegin) {
                        out1[static_cast<std::int64_t>(out_t) * kGateRows + (out_n - kGateBegin)] = b;
                    } else {
                        out3[static_cast<std::int64_t>(out_t) * 1024 + (out_n - kValueBegin)] = b;
                    }
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::GdnInput) {
                    constexpr int kQkvRows = 10240;
                    const std::uint16_t b = float_to_bf16_rne(val);
                    if (out_n < kQkvRows) {
                        out0[static_cast<std::int64_t>(out_t) * kQkvRows + out_n] = b;
                    } else {
                        out1[static_cast<std::int64_t>(out_t) * 6144 + (out_n - kQkvRows)] = b;
                    }
                }
            }
}

template <Mxfp4Fp8EpilogueKind Epilogue>
__launch_bounds__(256, 2)
__global__ void mxfp4_fp8_wmma_rad_kernel(
    const std::uint8_t* __restrict__ a_fp8,
    const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out0,
    std::uint16_t* __restrict__ out1,
    std::uint16_t* __restrict__ out2,
    std::uint16_t* __restrict__ out3,
    int N, int K, int tokens, float inv_weight_divisor,
    int per32)
{
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int PAD = 8;
    constexpr int ASTR = BK + PAD;
    constexpr int WSTR = BK + PAD;
    constexpr int NTHREADS = 256;

    __shared__ std::uint8_t sA[BM * ASTR];
    __shared__ std::uint8_t sW[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int k_scale_tiles = K / 64;

    F32x8 acc[2][2];
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            const int r = tid >> 1;
            const int off = (tid & 1) * 32;
            const int live_t = tokens - t0;
            const int rc = live_t > 0 ? (r < live_t ? r : live_t - 1) : 0;
            const int t = t0 + rc;
            const auto* src = a_fp8 + static_cast<std::int64_t>(t) * K + k0 + off;
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + off]) =
                *reinterpret_cast<const U32x4*>(src);
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + off + 16]) =
                *reinterpret_cast<const U32x4*>(src + 16);
        }
        {
            const int r = tid >> 2;
            const int off = (tid & 3) * 8;
            const int live_n = N - n0;
            const int rc = live_n > 0 ? (r < live_n ? r : live_n - 1) : 0;
            const int n = n0 + rc;
            const std::int64_t packed_off =
                (static_cast<std::int64_t>(n) * K + k0) / 2 + off;
            const unsigned long long packed =
                *reinterpret_cast<const unsigned long long*>(codes + packed_off);
            const int g = off / 8;
            float wscale = 0.f;
            if (n < N) {
                wscale = decode_mxfp4_scale_at(scales, n, (k0 / 16) + g, K, per32,
                                           inv_weight_divisor);
            }
            std::uint8_t out[16];
            pack_nvfp4_folded_16(packed, wscale, out);
            *reinterpret_cast<U32x4*>(&sW[r * WSTR + off * 2]) =
                *reinterpret_cast<const U32x4*>(out);
        }
        __syncthreads();

#pragma unroll
        for (int step = 0; step < BK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[2];
            Fp8x8 wf[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const std::uint8_t* p = &sA[(wm * 32 + i * 16 + col) * ASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(p);
                af[i][1] = *reinterpret_cast<const int*>(p + 4);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* p = &sW[(wn * 32 + j * 16 + col) * WSTR + kk];
                wf[j][0] = *reinterpret_cast<const int*>(p);
                wf[j][1] = *reinterpret_cast<const int*>(p + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 2; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        af[i], wf[j], acc[i][j]);
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 32 + i * 16 + kb8 + e;
                const int out_n = n0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_n >= N) { continue; }
                const float val = acc[i][j][e] * a_scales[out_t];
                if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AddResidual) {
                    const std::int64_t idx = static_cast<std::int64_t>(out_t) * N + out_n;
                    out0[idx] = float_to_bf16_rne(bf16_to_float(out0[idx]) + val);
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::Store) {
                    out0[static_cast<std::int64_t>(out_t) * N + out_n] = float_to_bf16_rne(val);
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AttnInput) {
                    constexpr int kQueryRows = 6144;
                    constexpr int kKeyRows = 1024;
                    constexpr int kGateRows = 6144;
                    constexpr int kKeyBegin = kQueryRows;
                    constexpr int kGateBegin = kKeyBegin + kKeyRows;
                    constexpr int kValueBegin = kGateBegin + kGateRows;
                    const std::uint16_t b = float_to_bf16_rne(val);
                    if (out_n < kKeyBegin) {
                        out0[static_cast<std::int64_t>(out_t) * kQueryRows + out_n] = b;
                    } else if (out_n < kGateBegin) {
                        out2[static_cast<std::int64_t>(out_t) * kKeyRows + (out_n - kKeyBegin)] = b;
                    } else if (out_n < kValueBegin) {
                        out1[static_cast<std::int64_t>(out_t) * kGateRows + (out_n - kGateBegin)] = b;
                    } else {
                        out3[static_cast<std::int64_t>(out_t) * 1024 + (out_n - kValueBegin)] = b;
                    }
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::GdnInput) {
                    constexpr int kQkvRows = 10240;
                    const std::uint16_t b = float_to_bf16_rne(val);
                    if (out_n < kQkvRows) {
                        out0[static_cast<std::int64_t>(out_t) * kQkvRows + out_n] = b;
                    } else {
                        out1[static_cast<std::int64_t>(out_t) * 6144 + (out_n - kQkvRows)] = b;
                    }
                }
            }
}

template <Mxfp4Fp8EpilogueKind Epilogue>
__launch_bounds__(256, 1)
__global__ void mxfp4_fp8_wmma_rad_bm256_kernel(
    const std::uint8_t* __restrict__ a_fp8,
    const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out0,
    std::uint16_t* __restrict__ out1,
    std::uint16_t* __restrict__ out2,
    std::uint16_t* __restrict__ out3,
    int N, int K, int tokens, float inv_weight_divisor,
    int per32)
{
    constexpr int BM = 256;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int PAD = 8;
    constexpr int ASTR = BK + PAD;
    constexpr int WSTR = BK + PAD;
    constexpr int NTHREADS = 256;

    __shared__ std::uint8_t sA[BM * ASTR];
    __shared__ std::uint8_t sW[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int k_scale_tiles = K / 64;

    F32x8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    for (int k0 = 0; k0 < K; k0 += BK) {
        {
            const int r = tid;
            const int live_t = tokens - t0;
            const int rc = live_t > 0 ? (r < live_t ? r : live_t - 1) : 0;
            const int t = t0 + rc;
            const auto* src = a_fp8 + static_cast<std::int64_t>(t) * K + k0;
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + 0]) =
                *reinterpret_cast<const U32x4*>(src + 0);
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + 16]) =
                *reinterpret_cast<const U32x4*>(src + 16);
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + 32]) =
                *reinterpret_cast<const U32x4*>(src + 32);
            *reinterpret_cast<U32x4*>(&sA[r * ASTR + 48]) =
                *reinterpret_cast<const U32x4*>(src + 48);
        }
        {
            const int r = tid >> 2;
            const int off = (tid & 3) * 8;
            const int live_n = N - n0;
            const int rc = live_n > 0 ? (r < live_n ? r : live_n - 1) : 0;
            const int n = n0 + rc;
            const std::int64_t packed_off =
                (static_cast<std::int64_t>(n) * K + k0) / 2 + off;
            const unsigned long long packed =
                *reinterpret_cast<const unsigned long long*>(codes + packed_off);
            const int g = off / 8;
            float wscale = 0.f;
            if (n < N) {
                wscale = decode_mxfp4_scale_at(scales, n, (k0 / 16) + g, K, per32,
                                           inv_weight_divisor);
            }
            std::uint8_t out[16];
            pack_nvfp4_folded_16(packed, wscale, out);
            *reinterpret_cast<U32x4*>(&sW[r * WSTR + off * 2]) =
                *reinterpret_cast<const U32x4*>(out);
        }
        __syncthreads();

#pragma unroll
        for (int step = 0; step < BK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[4];
            Fp8x8 wf[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint8_t* p = &sA[(wm * 64 + i * 16 + col) * ASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(p);
                af[i][1] = *reinterpret_cast<const int*>(p + 4);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* p = &sW[(wn * 32 + j * 16 + col) * WSTR + kk];
                wf[j][0] = *reinterpret_cast<const int*>(p);
                wf[j][1] = *reinterpret_cast<const int*>(p + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        af[i], wf[j], acc[i][j]);
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 64 + i * 16 + kb8 + e;
                const int out_n = n0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_n >= N) { continue; }
                const float val = acc[i][j][e] * a_scales[out_t];
                if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AddResidual) {
                    const std::int64_t idx = static_cast<std::int64_t>(out_t) * N + out_n;
                    out0[idx] = float_to_bf16_rne(bf16_to_float(out0[idx]) + val);
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::Store) {
                    out0[static_cast<std::int64_t>(out_t) * N + out_n] = float_to_bf16_rne(val);
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AttnInput) {
                    constexpr int kQueryRows = 6144;
                    constexpr int kKeyRows = 1024;
                    constexpr int kGateRows = 6144;
                    constexpr int kKeyBegin = kQueryRows;
                    constexpr int kGateBegin = kKeyBegin + kKeyRows;
                    constexpr int kValueBegin = kGateBegin + kGateRows;
                    const std::uint16_t b = float_to_bf16_rne(val);
                    if (out_n < kKeyBegin) {
                        out0[static_cast<std::int64_t>(out_t) * kQueryRows + out_n] = b;
                    } else if (out_n < kGateBegin) {
                        out2[static_cast<std::int64_t>(out_t) * kKeyRows + (out_n - kKeyBegin)] = b;
                    } else if (out_n < kValueBegin) {
                        out1[static_cast<std::int64_t>(out_t) * kGateRows + (out_n - kGateBegin)] = b;
                    } else {
                        out3[static_cast<std::int64_t>(out_t) * 1024 + (out_n - kValueBegin)] = b;
                    }
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::GdnInput) {
                    constexpr int kQkvRows = 10240;
                    const std::uint16_t b = float_to_bf16_rne(val);
                    if (out_n < kQkvRows) {
                        out0[static_cast<std::int64_t>(out_t) * kQkvRows + out_n] = b;
                    } else {
                        out1[static_cast<std::int64_t>(out_t) * 6144 + (out_n - kQkvRows)] = b;
                    }
                }
            }
}

inline std::atomic<int>& w4a8_pipe_dispatch_counter()
{
    static std::atomic<int> c{0};
    return c;
}
inline int w4a8_pipe_dispatch_count() { return w4a8_pipe_dispatch_counter().load(std::memory_order_relaxed); }

inline std::atomic<int>& w4a8_k31_dispatch_counter()
{
    static std::atomic<int> c{0};
    return c;
}
inline int w4a8_k31_dispatch_count() { return w4a8_k31_dispatch_counter().load(std::memory_order_relaxed); }

template <int Mut>
__device__ __forceinline__ void w4a8_pipe_lut8(float wscale, unsigned& t0, unsigned& t1)
{
#if defined(__HIP_DEVICE_COMPILE__)
    t0 = __builtin_amdgcn_cvt_pk_fp8_f32(0.f * wscale, 0.5f * wscale, 0u, false);
    t0 = __builtin_amdgcn_cvt_pk_fp8_f32(1.f * wscale, 1.5f * wscale, t0, true);
    t1 = __builtin_amdgcn_cvt_pk_fp8_f32(2.f * wscale, 3.f * wscale, 0u, false);
    t1 = __builtin_amdgcn_cvt_pk_fp8_f32(4.f * wscale, 6.f * wscale, t1, true);
#ifdef STARLIGHT_W4A8_PIPE_MUTANTS
    if constexpr (Mut == 1) { t0 += 0x00010000u; }
#endif
#else
    (void)wscale;
    t0 = 0;
    t1 = 0;
#endif
}

template <int Mut>
__device__ __forceinline__ U32x4 w4a8_pipe_dequant16(unsigned long long packed, float wscale)
{
    U32x4 r;
#if defined(__HIP_DEVICE_COMPILE__)
    const bool non_finite = (__float_as_uint(wscale) & 0x7f800000u) == 0x7f800000u;
    if (non_finite) {
        std::uint8_t tmp[16];
        pack_nvfp4_folded_16(packed, wscale, tmp);
        r = *reinterpret_cast<const U32x4*>(tmp);
        return r;
    }
    unsigned t0, t1;
    w4a8_pipe_lut8<Mut>(wscale, t0, t1);
    unsigned outw[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const unsigned w = static_cast<unsigned>(packed >> (32 * h));
        const unsigned ev = w & 0x0F0F0F0Fu;
        const unsigned od = (w >> 4) & 0x0F0F0F0Fu;
        unsigned be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u);
        unsigned bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u);
#ifdef STARLIGHT_W4A8_PIPE_MUTANTS
        if constexpr (Mut == 2) {
            be |= (ev & 0x08080808u) << 4;
            bo |= (od & 0x08080808u) << 4;
        } else
#endif
        {
            be ^= (ev & 0x08080808u) << 4;
            bo ^= (od & 0x08080808u) << 4;
        }
        unsigned lo = __builtin_amdgcn_perm(bo, be, 0x05010400u);
        unsigned hi = __builtin_amdgcn_perm(bo, be, 0x07030602u);
#ifdef STARLIGHT_W4A8_PIPE_MUTANTS
        if constexpr (Mut == 3) {
            const unsigned tmp = lo;
            lo = hi;
            hi = tmp;
        }
#endif
        outw[2 * h] = lo;
        outw[2 * h + 1] = hi;
    }
    r[0] = outw[0];
    r[1] = outw[1];
    r[2] = outw[2];
    r[3] = outw[3];
#else
    (void)packed;
    (void)wscale;
    r[0] = r[1] = r[2] = r[3] = 0;
#endif
    return r;
}

template <int Mut>
__device__ __forceinline__ float w4a8_pipe_scale_from_byte(unsigned b, int per32, float inv_weight_divisor)
{
    if (per32) {
        return __uint_as_float(b << 23);
    }
    const unsigned sign = (b >> 7) & 1u;
    const unsigned exp = (b >> 3) & 0xFu;
    const unsigned mant = b & 7u;
    const unsigned normal = (sign << 31) | ((exp + 120u) << 23) | (mant << 20);
    const unsigned sub = __float_as_uint(static_cast<float>(mant) * (1.0f / 512.0f)) | (sign << 31);
    unsigned bits = exp == 0u ? sub : normal;
#ifdef STARLIGHT_W4A8_PIPE_MUTANTS
    if constexpr (Mut != 4)
#endif
    {
        bits = (b & 0x7Fu) == 0x7Fu ? 0u : bits;
    }
    return __uint_as_float(bits) * inv_weight_divisor;
}

template <Mxfp4Fp8EpilogueKind Epilogue, int Mut = 0>
__launch_bounds__(256, 1)
__global__ void mxfp4_fp8_wmma_rad_bm256_pipe_kernel(
    const std::uint8_t* __restrict__ a_fp8,
    const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out0,
    std::uint16_t* __restrict__ out1,
    std::uint16_t* __restrict__ out2,
    std::uint16_t* __restrict__ out3,
    int N, int K, int tokens, float inv_weight_divisor,
    int per32)
{
    constexpr int BM = 256;
    constexpr int BN = 64;
    constexpr int BK = 64;
    constexpr int PAD = 16;
    constexpr int ASTR = BK + PAD;
    constexpr int WSTR = BK + PAD;

    __shared__ std::uint8_t sA[BM * ASTR];
    __shared__ std::uint8_t sW[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    F32x8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    const int live_t = tokens - t0;
    const int a_rc = live_t > 0 ? (tid < live_t ? tid : live_t - 1) : 0;
    const std::uint8_t* a_src = a_fp8 + static_cast<std::int64_t>(t0 + a_rc) * K;
    const int w_r = tid >> 2;
    const int w_off = (tid & 3) * 8;
    const int live_n = N - n0;
    const int w_rc = live_n > 0 ? (w_r < live_n ? w_r : live_n - 1) : 0;
    const int w_n = n0 + w_rc;
    const std::uint8_t* w_src = codes + (static_cast<std::int64_t>(w_n) * K) / 2 + w_off;
    const int w_g = tid & 3;

    U32x4 ar[4];
    unsigned long long wp = 0;
    unsigned sb = 0;

    auto load_tile = [&](int k0) {
#pragma unroll
        for (int p = 0; p < 4; ++p) { ar[p] = *reinterpret_cast<const U32x4*>(a_src + k0 + 16 * p); }
        wp = *reinterpret_cast<const unsigned long long*>(w_src + (k0 >> 1));
        const int group16 = (k0 >> 4) + w_g;
        const std::int64_t so = per32
            ? ue8m0_scale_offset(w_n, group16 >> 1, K / 128)
            : nvfp4_scale_offset(w_n, group16, K / 64);
        sb = static_cast<unsigned>(scales[so]);
    };

    auto stage_tile = [&]() {
#pragma unroll
        for (int p = 0; p < 4; ++p) { *reinterpret_cast<U32x4*>(&sA[tid * ASTR + 16 * p]) = ar[p]; }
        const float wscale = w4a8_pipe_scale_from_byte<Mut>(sb, per32, inv_weight_divisor);
        *reinterpret_cast<U32x4*>(&sW[w_r * WSTR + (tid & 3) * 16]) = w4a8_pipe_dequant16<Mut>(wp, wscale);
    };

    load_tile(0);
    for (int k0 = 0; k0 < K; k0 += BK) {
#ifdef STARLIGHT_W4A8_PIPE_MUTANTS
        if constexpr (Mut == 6) {
            if (k0 + BK >= K) { break; }
        }
#endif
        stage_tile();
        if (k0 + BK < K) {
            int next = k0 + BK;
#ifdef STARLIGHT_W4A8_PIPE_MUTANTS
            if constexpr (Mut == 5) { next = k0; }
#endif
            load_tile(next);
        }
        __syncthreads();

#pragma unroll
        for (int step = 0; step < BK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[4];
            Fp8x8 wf[2];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const std::uint8_t* p = &sA[(wm * 64 + i * 16 + col) * ASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(p);
                af[i][1] = *reinterpret_cast<const int*>(p + 4);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* p = &sW[(wn * 32 + j * 16 + col) * WSTR + kk];
                wf[j][0] = *reinterpret_cast<const int*>(p);
                wf[j][1] = *reinterpret_cast<const int*>(p + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                        af[i], wf[j], acc[i][j]);
#endif
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 64 + i * 16 + kb8 + e;
                const int out_n = n0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_n >= N) { continue; }
                const float val = acc[i][j][e] * a_scales[out_t];
                if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AddResidual) {
                    const std::int64_t idx = static_cast<std::int64_t>(out_t) * N + out_n;
                    out0[idx] = float_to_bf16_rne(bf16_to_float(out0[idx]) + val);
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::Store) {
                    out0[static_cast<std::int64_t>(out_t) * N + out_n] = float_to_bf16_rne(val);
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AttnInput) {
                    constexpr int kQueryRows = 6144;
                    constexpr int kKeyRows = 1024;
                    constexpr int kGateRows = 6144;
                    constexpr int kKeyBegin = kQueryRows;
                    constexpr int kGateBegin = kKeyBegin + kKeyRows;
                    constexpr int kValueBegin = kGateBegin + kGateRows;
                    const std::uint16_t b = float_to_bf16_rne(val);
                    if (out_n < kKeyBegin) {
                        out0[static_cast<std::int64_t>(out_t) * kQueryRows + out_n] = b;
                    } else if (out_n < kGateBegin) {
                        out2[static_cast<std::int64_t>(out_t) * kKeyRows + (out_n - kKeyBegin)] = b;
                    } else if (out_n < kValueBegin) {
                        out1[static_cast<std::int64_t>(out_t) * kGateRows + (out_n - kGateBegin)] = b;
                    } else {
                        out3[static_cast<std::int64_t>(out_t) * 1024 + (out_n - kValueBegin)] = b;
                    }
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::GdnInput) {
                    constexpr int kQkvRows = 10240;
                    const std::uint16_t b = float_to_bf16_rne(val);
                    if (out_n < kQkvRows) {
                        out0[static_cast<std::int64_t>(out_t) * kQkvRows + out_n] = b;
                    } else {
                        out1[static_cast<std::int64_t>(out_t) * 6144 + (out_n - kQkvRows)] = b;
                    }
                }
            }
}

#ifdef STARLIGHT_W4A8_PIPE_MUTANTS
inline int w4a8_pipe_mutant_env()
{
    const char* v = std::getenv("STARLIGHT_HIP_W4A8_PIPE_MUTANT");
    return (v == nullptr || v[0] == '\0') ? 0 : std::atoi(v);
}
#endif

template <Mxfp4Fp8EpilogueKind Epilogue>
void launch_mxfp4_fp8_bm256_pipe(
    const std::uint8_t* a_fp8, const float* a_scales, const std::uint8_t* codes, const std::uint8_t* scales,
    std::uint16_t* out0, std::uint16_t* out1, std::uint16_t* out2, std::uint16_t* out3,
    int N, int K, int T, float inv_weight_divisor, int per32, hipStream_t stream)
{
    constexpr int BM = 256;
    constexpr int BN = 64;
    const dim3 grid((N + BN - 1) / BN, (T + BM - 1) / BM);
    w4a8_pipe_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
#define STARLIGHT_W4A8_PIPE_LAUNCH(MUT)                                                                  \
    hipLaunchKernelGGL((mxfp4_fp8_wmma_rad_bm256_pipe_kernel<Epilogue, MUT>), grid, dim3(256), 0,     \
                       stream, a_fp8, a_scales, codes, scales, out0, out1, out2, out3, N, K, T,        \
                       inv_weight_divisor, per32)
#ifdef STARLIGHT_W4A8_PIPE_MUTANTS
    switch (w4a8_pipe_mutant_env()) {
        case 1: STARLIGHT_W4A8_PIPE_LAUNCH(1); return;
        case 2: STARLIGHT_W4A8_PIPE_LAUNCH(2); return;
        case 3: STARLIGHT_W4A8_PIPE_LAUNCH(3); return;
        case 4: STARLIGHT_W4A8_PIPE_LAUNCH(4); return;
        case 5: STARLIGHT_W4A8_PIPE_LAUNCH(5); return;
        case 6: STARLIGHT_W4A8_PIPE_LAUNCH(6); return;
        default: break;
    }
#endif
    STARLIGHT_W4A8_PIPE_LAUNCH(0);
#undef STARLIGHT_W4A8_PIPE_LAUNCH
}

__device__ __forceinline__ void w4a8_lds_only_barrier()
{
#if defined(__HIP_DEVICE_COMPILE__)
#if defined(__GFX11__) || defined(__gfx1100__)
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#else
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
#endif
    __builtin_amdgcn_s_barrier();
    asm volatile("" ::: "memory");
#endif
}

template <Mxfp4Fp8EpilogueKind Epilogue, int LBK = 64>
__launch_bounds__(256, 1)
__global__ void mxfp4_fp8_wmma_rad_bm256_atiled_pipe_kernel(
    const std::uint8_t* __restrict__ a_frag,
    const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out0,
    std::uint16_t* __restrict__ out1,
    std::uint16_t* __restrict__ out2,
    std::uint16_t* __restrict__ out3,
    int N, int K, int tokens, float inv_weight_divisor,
    int per32)
{
    constexpr int BM = 256;
    constexpr int BN = 64;
    constexpr int PAD = 16;
    constexpr int WSTR = LBK + PAD;
    constexpr int NS = LBK / 16;
    constexpr int NW = LBK / 64;
    static_assert(LBK == 64 || LBK == 128, "slab must be 64 or 128");

    __shared__ std::uint8_t sW[BN * WSTR];

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int wm = wave >> 1;
    const int wn = wave & 1;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int t0 = static_cast<int>(blockIdx.y) * BM;
    const int n0 = static_cast<int>(blockIdx.x) * BN;

    F32x8 acc[4][2];
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[i][j][e] = 0.f;

    const int ksteps = K / 16;
    const int mtiles = (tokens + 15) >> 4;
    const std::uint8_t* abase[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int mt = (t0 >> 4) + wm * 4 + i;
        mt = mt < mtiles - 1 ? mt : mtiles - 1;
        abase[i] = a_frag + static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(mt * ksteps * 256));
    }
    const unsigned aoff = static_cast<unsigned>(lane) * 8u;

    const int live_n = N - n0;
    const int w_r = tid >> 2;
    const int w_rc = live_n > 0 ? (w_r < live_n ? w_r : live_n - 1) : 0;
    const int w_n = n0 + w_rc;
    const int w_g = tid & 3;
    const std::uint8_t* w_src = codes + (static_cast<std::int64_t>(w_n) * K) / 2 + (tid & 3) * 8;

    unsigned long long wp[NW];
    unsigned sb[NW];
    auto load_w = [&](int k0) {
#pragma unroll
        for (int iw = 0; iw < NW; ++iw) {
            wp[iw] = *reinterpret_cast<const unsigned long long*>(w_src + ((k0 + iw * 64) >> 1));
            const int group16 = ((k0 + iw * 64) >> 4) + w_g;
            const std::int64_t so = per32
                ? ue8m0_scale_offset(w_n, group16 >> 1, K / 128)
                : nvfp4_scale_offset(w_n, group16, K / 64);
            sb[iw] = static_cast<unsigned>(scales[so]);
        }
    };
    auto stage_w = [&]() {
#pragma unroll
        for (int iw = 0; iw < NW; ++iw) {
            const float wscale = w4a8_pipe_scale_from_byte<0>(sb[iw], per32, inv_weight_divisor);
            *reinterpret_cast<U32x4*>(&sW[w_r * WSTR + iw * 64 + (tid & 3) * 16]) = w4a8_pipe_dequant16<0>(wp[iw], wscale);
        }
    };

    load_w(0);
    for (int k0 = 0; k0 < K; k0 += LBK) {
        Fp8x8 af[4][NS];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int st = 0; st < NS; ++st)
                af[i][st] = *reinterpret_cast<const Fp8x8*>(
                    abase[i] + (aoff + static_cast<unsigned>(k0) * 16u + static_cast<unsigned>(st) * 256u));
        stage_w();
        if (k0 + LBK < K) { load_w(k0 + LBK); }
        w4a8_lds_only_barrier();

#pragma unroll
        for (int st = 0; st < NS; ++st) {
            const int kk = st * 16 + kb8;
            Fp8x8 wf[2];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const std::uint8_t* p = &sW[(wn * 32 + j * 16 + col) * WSTR + kk];
                wf[j][0] = *reinterpret_cast<const int*>(p);
                wf[j][1] = *reinterpret_cast<const int*>(p + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i][st], wf[j], acc[i][j]);
#endif
        }
        w4a8_lds_only_barrier();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 2; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int out_t = t0 + wm * 64 + i * 16 + kb8 + e;
                const int out_n = n0 + wn * 32 + j * 16 + col;
                if (out_t >= tokens || out_n >= N) { continue; }
                const float val = acc[i][j][e] * a_scales[out_t];
                if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AddResidual) {
                    const std::int64_t idx = static_cast<std::int64_t>(out_t) * N + out_n;
                    out0[idx] = float_to_bf16_rne(bf16_to_float(out0[idx]) + val);
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::Store) {
                    out0[static_cast<std::int64_t>(out_t) * N + out_n] = float_to_bf16_rne(val);
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::AttnInput) {
                    constexpr int kQueryRows = 6144;
                    constexpr int kKeyRows = 1024;
                    constexpr int kGateRows = 6144;
                    constexpr int kKeyBegin = kQueryRows;
                    constexpr int kGateBegin = kKeyBegin + kKeyRows;
                    constexpr int kValueBegin = kGateBegin + kGateRows;
                    const std::uint16_t b = float_to_bf16_rne(val);
                    if (out_n < kKeyBegin) {
                        out0[static_cast<std::int64_t>(out_t) * kQueryRows + out_n] = b;
                    } else if (out_n < kGateBegin) {
                        out2[static_cast<std::int64_t>(out_t) * kKeyRows + (out_n - kKeyBegin)] = b;
                    } else if (out_n < kValueBegin) {
                        out1[static_cast<std::int64_t>(out_t) * kGateRows + (out_n - kGateBegin)] = b;
                    } else {
                        out3[static_cast<std::int64_t>(out_t) * 1024 + (out_n - kValueBegin)] = b;
                    }
                } else if constexpr (Epilogue == Mxfp4Fp8EpilogueKind::GdnInput) {
                    constexpr int kQkvRows = 10240;
                    const std::uint16_t b = float_to_bf16_rne(val);
                    if (out_n < kQkvRows) {
                        out0[static_cast<std::int64_t>(out_t) * kQkvRows + out_n] = b;
                    } else {
                        out1[static_cast<std::int64_t>(out_t) * 6144 + (out_n - kQkvRows)] = b;
                    }
                }
            }
}

template <Mxfp4Fp8EpilogueKind Epilogue, int LBK = 64>
void launch_mxfp4_fp8_bm256_atiled_pipe(
    const std::uint8_t* a_frag, const float* a_scales, const std::uint8_t* codes, const std::uint8_t* scales,
    std::uint16_t* out0, std::uint16_t* out1, std::uint16_t* out2, std::uint16_t* out3,
    int N, int K, int T, float inv_weight_divisor, int per32, hipStream_t stream)
{
    constexpr int BM = 256;
    constexpr int BN = 64;
    const dim3 grid((N + BN - 1) / BN, (T + BM - 1) / BM);
    hipLaunchKernelGGL((mxfp4_fp8_wmma_rad_bm256_atiled_pipe_kernel<Epilogue, LBK>), grid, dim3(256), 0, stream,
                       a_frag, a_scales, codes, scales, out0, out1, out2, out3, N, K, T, inv_weight_divisor, per32);
}

template <Mxfp4Fp8EpilogueKind Epilogue>
void launch_mxfp4_fp8_wmma(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T,
    std::uint16_t* out0, std::uint16_t* out1, std::uint16_t* out2, std::uint16_t* out3,
    hipStream_t stream, int per32)
{
    const bool k31 = T >= 256 && (K % 64) == 0 && mxfp4_w4a8_k31_enabled() && !mxfp4_w4a8_atiled_wanted() &&
                     (reinterpret_cast<std::uintptr_t>(x) % 16) == 0;
    const std::size_t rows_a = k31 ? static_cast<std::size_t>((T + 15) & ~15) : static_cast<std::size_t>(T);
    const std::size_t need_a = rows_a * static_cast<std::size_t>(K);
    const std::size_t need_s = static_cast<std::size_t>(T) * sizeof(float);
    mxfp4_fp8_ensure_act_scratch(need_a, need_s);
    auto& scratch = mxfp4_fp8_act_scratch();
    if (k31) {
        w4a8_k31_dispatch_counter().fetch_add(1, std::memory_order_relaxed);
        mxfp4_bf16_row_quant_fp8_frag_launch(x, scratch.a, scratch.scales, T, K, stream);
        launch_mxfp4_fp8_bm256_atiled_pipe<Epilogue, 64>(
            scratch.a, scratch.scales, codes, scales, out0, out1, out2, out3,
            N, K, T, inv_weight_divisor, per32, stream);
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return;
    }
    mxfp4_bf16_row_quant_fp8_launch(x, scratch.a, scratch.scales, T, K, stream);

    constexpr int BN = 64;
    if (mxfp4_w4a8_atiled_wanted()) {
        constexpr int BM = 128;
        const int mt = (T + 15) / 16;
        const int kt = K / 16;
        mxfp4_fp8_ensure_frag_scratch(
            static_cast<std::size_t>(mt) * static_cast<std::size_t>(kt) * 256u);
        auto* frag = mxfp4_fp8_frag_scratch().frag;
        mxfp4_fp8_pack_a_fragments_launch(scratch.a, frag, T, K, stream);
        hipLaunchKernelGGL(
            (mxfp4_fp8_wmma_rad_atiled_kernel<Epilogue>),
            dim3((N + BN - 1) / BN, (T + BM - 1) / BM), dim3(256), 0, stream,
            frag, scratch.scales, codes, scales, out0, out1, out2, out3,
            N, K, T, inv_weight_divisor, per32);
    } else if (T >= 256) {
        constexpr int BM = 256;
        if (mxfp4_w4a8_pipe_enabled()) {
            launch_mxfp4_fp8_bm256_pipe<Epilogue>(
                scratch.a, scratch.scales, codes, scales, out0, out1, out2, out3,
                N, K, T, inv_weight_divisor, per32, stream);
        } else {
            hipLaunchKernelGGL(
                (mxfp4_fp8_wmma_rad_bm256_kernel<Epilogue>),
                dim3((N + BN - 1) / BN, (T + BM - 1) / BM), dim3(256), 0, stream,
                scratch.a, scratch.scales, codes, scales, out0, out1, out2, out3,
                N, K, T, inv_weight_divisor, per32);
        }
    } else {
        constexpr int BM = 128;
        hipLaunchKernelGGL(
            (mxfp4_fp8_wmma_rad_kernel<Epilogue>),
            dim3((N + BN - 1) / BN, (T + BM - 1) / BM), dim3(256), 0, stream,
            scratch.a, scratch.scales, codes, scales, out0, out1, out2, out3,
            N, K, T, inv_weight_divisor, per32);
    }
    STARLIGHT_GPU_CHECK(hipGetLastError());
}

template void launch_mxfp4_fp8_wmma<Mxfp4Fp8EpilogueKind::Store>(
    const std::uint8_t*, const std::uint8_t*, const std::uint16_t*,
    float, int, int, int,
    std::uint16_t*, std::uint16_t*, std::uint16_t*, std::uint16_t*,
    hipStream_t, int);

template void launch_mxfp4_fp8_wmma<Mxfp4Fp8EpilogueKind::AddResidual>(
    const std::uint8_t*, const std::uint8_t*, const std::uint16_t*,
    float, int, int, int,
    std::uint16_t*, std::uint16_t*, std::uint16_t*, std::uint16_t*,
    hipStream_t, int);

template void launch_mxfp4_fp8_wmma<Mxfp4Fp8EpilogueKind::AttnInput>(
    const std::uint8_t*, const std::uint8_t*, const std::uint16_t*,
    float, int, int, int,
    std::uint16_t*, std::uint16_t*, std::uint16_t*, std::uint16_t*,
    hipStream_t, int);

template void launch_mxfp4_fp8_wmma<Mxfp4Fp8EpilogueKind::GdnInput>(
    const std::uint8_t*, const std::uint8_t*, const std::uint16_t*,
    float, int, int, int,
    std::uint16_t*, std::uint16_t*, std::uint16_t*, std::uint16_t*,
    hipStream_t, int);

bool launch_mxfp4_fp8_wmma_residual(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T, std::uint16_t* residual, hipStream_t stream,
    int per32)
{
    if ((K % 64) != 0 || (N % 16) != 0) { return false; }
    if (T < mxfp4_w4a8_min_tokens()) {
        return launch_mxfp4_bf16_wmma_decode_residual(
            codes, scales, x, inv_weight_divisor, N, K, T, residual, stream, per32);
    }
    if (!mxfp4_w4a8_wanted(T)) { return false; }
    if (mxfp4_w4a8_use_fp8()) {
        launch_mxfp4_fp8_wmma<Mxfp4Fp8EpilogueKind::AddResidual>(
            codes, scales, x, inv_weight_divisor, N, K, T, residual, nullptr, nullptr, nullptr,
            stream, per32);
    } else {
        launch_mxfp4_bf16_wmma<Mxfp4Fp8EpilogueKind::AddResidual>(
            codes, scales, x, inv_weight_divisor, N, K, T, residual, nullptr, nullptr, nullptr,
            stream, per32);
    }
    return true;
}

bool launch_mxfp4_fp8_wmma_store(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T, std::uint16_t* out, hipStream_t stream, int per32)
{
    if ((K % 64) != 0 || (N % 16) != 0) { return false; }
    if (!mxfp4_w4a8_wanted(T) || !mxfp4_w4a8_use_fp8()) { return false; }
    launch_mxfp4_fp8_wmma<Mxfp4Fp8EpilogueKind::Store>(
        codes, scales, x, inv_weight_divisor, N, K, T, out, nullptr, nullptr, nullptr, stream, per32);
    return true;
}

bool launch_mxfp4_fp8_wmma_attn(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T,
    std::uint16_t* q, std::uint16_t* gate, std::uint16_t* k, std::uint16_t* v,
    hipStream_t stream, int per32)
{
    if (!mxfp4_w4a8_wanted(T) || N != 14336 || (K % 64) != 0) { return false; }
    if (mxfp4_w4a8_use_fp8()) {
        launch_mxfp4_fp8_wmma<Mxfp4Fp8EpilogueKind::AttnInput>(
            codes, scales, x, inv_weight_divisor, N, K, T, q, gate, k, v, stream, per32);
    } else {
        launch_mxfp4_bf16_wmma<Mxfp4Fp8EpilogueKind::AttnInput>(
            codes, scales, x, inv_weight_divisor, N, K, T, q, gate, k, v, stream, per32);
    }
    return true;
}

bool launch_mxfp4_fp8_wmma_gdn(
    const std::uint8_t* codes, const std::uint8_t* scales, const std::uint16_t* x,
    float inv_weight_divisor, int N, int K, int T,
    std::uint16_t* qkv, std::uint16_t* z, hipStream_t stream, int per32)
{
    if (!mxfp4_w4a8_wanted(T) || N != 16384 || (K % 64) != 0) { return false; }
    if (mxfp4_w4a8_use_fp8()) {
        launch_mxfp4_fp8_wmma<Mxfp4Fp8EpilogueKind::GdnInput>(
            codes, scales, x, inv_weight_divisor, N, K, T, qkv, z, nullptr, nullptr, stream,
            per32);
    } else {
        launch_mxfp4_bf16_wmma<Mxfp4Fp8EpilogueKind::GdnInput>(
            codes, scales, x, inv_weight_divisor, N, K, T, qkv, z, nullptr, nullptr, stream,
            per32);
    }
    return true;
}

template <int DWN, int DBK, int DKS, int DTM, class Epilogue, bool kPlaneWs = false,
          bool kPlaneWsPer32 = false>
__global__ __launch_bounds__(DWN* 32) void mxfp4_mxfp4_decode_kernel(
    const std::uint8_t* __restrict__ a_fp8,
    const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ w_codes,
    const std::uint8_t* __restrict__ ws,
    const std::uint8_t* __restrict__ wplane,
    const std::uint8_t* __restrict__ wref,
    float* __restrict__ partials,
    int* __restrict__ cnt,
    Epilogue epilogue,
    int M, int N, int K, int nt)
{
    constexpr int BND = DWN * 16;
    constexpr int DASTR = DBK + kMxDecPad;
    constexpr int DWSTR = DBK + kMxDecPad;
    constexpr int DNTHREADS = DWN * 32;
    constexpr int MTILES = kMxDecMtile * DTM;
    __shared__ std::uint8_t sA[MTILES * DASTR];
    __shared__ std::uint8_t sW[BND * DWSTR];
    __shared__ int s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    const int n0 = static_cast<int>(blockIdx.x) * BND;
    const int ks = static_cast<int>(blockIdx.z);

    const int slabs = (K + DBK - 1) / DBK;
    const int spb = (slabs + DKS - 1) / DKS;
    const int s_lo = ks * spb;
    const int s_hi = min(slabs, s_lo + spb);

    F32x8 acc[DTM];
#pragma unroll
    for (int i = 0; i < DTM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) { acc[i][e] = 0.f; }
    }

    auto stage_a = [&](int k0) {
        for (int off = 0; off < MTILES * DBK; off += DNTHREADS * 16) {
            const int idx = off + tid * 16;
            if (idx < MTILES * DBK) {
                const int r = idx / DBK;
                const int c = idx % DBK;
                const int rc = r < M - 1 ? r : M - 1;
                *reinterpret_cast<U32x4*>(&sA[r * DASTR + c]) =
                    *reinterpret_cast<const U32x4*>(a_fp8 + static_cast<std::int64_t>(rc) * K +
                                                    k0 + c);
            }
        }
    };

    auto stage_w_row = [&](int k0) {
        constexpr int NITW = BND * DBK / 2 / (DNTHREADS * 8);
#pragma unroll
        for (int it = 0; it < NITW; ++it) {
            const int idx = it * DNTHREADS * 8 + tid * 8;
            const int r = idx / (DBK / 2);
            const int c = idx % (DBK / 2);
            const int gn = n0 + r;
            const int gc = gn < N - 1 ? gn : N - 1;
            const std::size_t w_off = (static_cast<std::size_t>(gc) * K + k0) / 2 + c;
            const unsigned long long packed =
                nt ? __builtin_nontemporal_load(
                         reinterpret_cast<const unsigned long long*>(w_codes + w_off))
                   : *reinterpret_cast<const unsigned long long*>(w_codes + w_off);
            const int blk = (k0 + c * 2) / 32;
            const int wsb = kPlaneWs
                ? (kPlaneWsPer32
                       ? static_cast<int>(wplane[ue8m0_scale_offset(gc, blk, K / 128)])
                       : static_cast<int>(
                             wplane[nvfp4_scale_offset(gc, blk * 2, K / 64)] >> 3) -
                             13 + 127)
                : static_cast<int>(ws[static_cast<std::size_t>(blk) * N + gc]);
            int dsh = static_cast<int>(wref[gc]) - wsb;
            dsh = dsh < 0 ? 0 : (dsh > 15 ? 15 : dsh);
            const unsigned int t0 = kMag[dsh][0];
            const unsigned int t1 = kMag[dsh][1];
            unsigned int outw[4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned int wv = static_cast<unsigned int>(packed >> (32 * h));
                const unsigned int ev = wv & 0x0F0F0F0Fu;
                const unsigned int od = (wv >> 4) & 0x0F0F0F0Fu;
                const unsigned int be = __builtin_amdgcn_perm(t1, t0, ev & 0x07070707u) |
                                        ((ev & 0x08080808u) << 4);
                const unsigned int bo = __builtin_amdgcn_perm(t1, t0, od & 0x07070707u) |
                                        ((od & 0x08080808u) << 4);
                outw[2 * h] = __builtin_amdgcn_perm(bo, be, 0x05010400u);
                outw[2 * h + 1] = __builtin_amdgcn_perm(bo, be, 0x07030602u);
            }
            *reinterpret_cast<U32x4*>(&sW[r * DWSTR + c * 2]) = U32x4{outw[0], outw[1], outw[2], outw[3]};
        }
    };

    auto mma_slab = [&]() {
        __syncthreads();
#pragma unroll
        for (int step = 0; step < DBK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[DTM];
            Fp8x8 wf;
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                const std::uint8_t* pa = &sA[(i * 16 + col) * DASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(pa);
                af[i][1] = *reinterpret_cast<const int*>(pa + 4);
            }
            const std::uint8_t* pw = &sW[(wave * 16 + col) * DWSTR + kk];
            wf[0] = *reinterpret_cast<const int*>(pw);
            wf[1] = *reinterpret_cast<const int*>(pw + 4);
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i], wf, acc[i]);
            }
        }
        __syncthreads();
    };

    for (int s = s_lo; s < s_hi; ++s) {
        const int k0 = s * DBK;
        stage_a(k0);
        stage_w_row(k0);
        mma_slab();
    }

    const int n = n0 + wave * 16 + col;
    if (n >= N) { return; }
    const float wref_factor = [](std::uint8_t b) {
        std::uint32_t bits = static_cast<std::uint32_t>(b) << 23;
        float f;
        __builtin_memcpy(&f, &bits, 4);
        return f;
    }(wref[n]);

    if constexpr (DKS == 1) {
#pragma unroll
        for (int i = 0; i < DTM; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = i * 16 + kb8 + e;
                if (m < M) {
                    epilogue.apply(n, m, acc[i][e] * wref_factor * a_scales[m]);
                }
            }
        }
        return;
    }

#pragma unroll
    for (int i = 0; i < DTM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int m = i * 16 + kb8 + e;
            if (m < M) {
                partials[(static_cast<std::size_t>(ks) * M + m) * N + n] = acc[i][e];
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = (atomicAdd(&cnt[blockIdx.x], 1) == DKS - 1);
    }
    __syncthreads();
    if (!s_last) { return; }
    if (tid == 0) { cnt[blockIdx.x] = 0; }

    const int nhi = min(n0 + BND, N);
    for (int nn = n0 + tid; nn < nhi; nn += DNTHREADS) {
        const float rf2 = [](std::uint8_t b) {
            std::uint32_t bits = static_cast<std::uint32_t>(b) << 23;
            float f;
            __builtin_memcpy(&f, &bits, 4);
            return f;
        }(wref[nn]);
        for (int m = 0; m < M; ++m) {
            float sum = 0.f;
            for (int k = 0; k < DKS; ++k) {
                sum += partials[(static_cast<std::size_t>(k) * M + m) * N + nn];
            }
            epilogue.apply(nn, m, sum * rf2 * a_scales[m]);
        }
    }
}

template <class Epilogue>
bool launch_mxfp4_mxfp4_decode(
    const std::uint8_t* codes, const std::uint8_t* ws, const std::uint8_t* wref,
    const std::uint8_t* wplane,
    const std::uint16_t* x, int N, int K, int T, Epilogue epilogue, hipStream_t stream,
    bool plane_per32)
{
    if (!mxfp4_decode_wanted()) { return false; }
    if (T <= 0 || T > 32 || (N % 16) != 0 || (K % 128) != 0) { return false; }
    if ((ws == nullptr) == (wplane == nullptr)) { return false; }
    if (plane_per32 && wplane == nullptr) { return false; }

    auto& act = mxfp4_act_quant_memo(x, T, K, stream);

    mxfp4_dec_ensure_scratch(N, T);
    auto& scr = mxfp4_dec_scratch();

    const int nblk = K / kMxDecDbk;
    const int dks = mxfp4_mxfp4_split_k(nblk, T);
    const int dtm = (T + 15) / 16;
    const int blocks = (N + kMxDecDwn * 16 - 1) / (kMxDecDwn * 16);
    const bool nt = mxfp4_mxfp4_nt_wanted();
    dim3 grid(static_cast<unsigned>(blocks), 1, static_cast<unsigned>(dks));

#define MX_DEC_LAUNCH(DTM_, DKS_, PLANE_, PER32_)                                     \
    hipLaunchKernelGGL(                                                            \
        (mxfp4_mxfp4_decode_kernel<kMxDecDwn, kMxDecDbk, DKS_, DTM_, Epilogue,     \
                                   PLANE_, PER32_>),                               \
        grid, dim3(kMxDecDwn * 32), 0, stream, act.a, act.scales, codes, ws,        \
        wplane, wref, scr.partials, scr.cnt, epilogue, T, N, K, nt ? 1 : 0)
    if (wplane != nullptr) {
        if (plane_per32) {
            if (dtm == 1) {
                if (dks == 1) { MX_DEC_LAUNCH(1, 1, true, true); }
                else if (dks == 2) { MX_DEC_LAUNCH(1, 2, true, true); }
                else { MX_DEC_LAUNCH(1, 4, true, true); }
            } else {
                if (dks == 1) { MX_DEC_LAUNCH(2, 1, true, true); }
                else if (dks == 2) { MX_DEC_LAUNCH(2, 2, true, true); }
                else { MX_DEC_LAUNCH(2, 4, true, true); }
            }
        } else if (dtm == 1) {
            if (dks == 1) { MX_DEC_LAUNCH(1, 1, true, false); }
            else if (dks == 2) { MX_DEC_LAUNCH(1, 2, true, false); }
            else { MX_DEC_LAUNCH(1, 4, true, false); }
        } else {
            if (dks == 1) { MX_DEC_LAUNCH(2, 1, true, false); }
            else if (dks == 2) { MX_DEC_LAUNCH(2, 2, true, false); }
            else { MX_DEC_LAUNCH(2, 4, true, false); }
        }
    } else {
        if (dtm == 1) {
            if (dks == 1) { MX_DEC_LAUNCH(1, 1, false, false); }
            else if (dks == 2) { MX_DEC_LAUNCH(1, 2, false, false); }
            else { MX_DEC_LAUNCH(1, 4, false, false); }
        } else {
            if (dks == 1) { MX_DEC_LAUNCH(2, 1, false, false); }
            else if (dks == 2) { MX_DEC_LAUNCH(2, 2, false, false); }
            else { MX_DEC_LAUNCH(2, 4, false, false); }
        }
    }
#undef MX_DEC_LAUNCH
    STARLIGHT_GPU_CHECK(hipGetLastError());
    return true;
}

void mxfp4_act_quant_reset() {
    auto& memo = mxfp4_act_memo();
    memo.ptr = nullptr;
    memo.t = 0;
    memo.k = 0;
}

template bool launch_mxfp4_mxfp4_decode<Mxfp4StoreEpilogue>(
    const std::uint8_t*, const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
    const std::uint16_t*, int, int, int, Mxfp4StoreEpilogue, hipStream_t, bool);

template bool launch_mxfp4_mxfp4_decode<Mxfp4AddResidualEpilogue>(
    const std::uint8_t*, const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
    const std::uint16_t*, int, int, int, Mxfp4AddResidualEpilogue, hipStream_t, bool);

template bool launch_mxfp4_mxfp4_decode<Mxfp4AttnInputEpilogue>(
    const std::uint8_t*, const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
    const std::uint16_t*, int, int, int, Mxfp4AttnInputEpilogue, hipStream_t, bool);

template bool launch_mxfp4_mxfp4_decode<Mxfp4GdnInputEpilogue>(
    const std::uint8_t*, const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
    const std::uint16_t*, int, int, int, Mxfp4GdnInputEpilogue, hipStream_t, bool);

template <int Block, bool UnitOffset>
__global__ void mxfp4_rmsnorm_fp8_fold_kernel(
    const std::uint16_t* __restrict__ x, const std::uint16_t* __restrict__ weight,
    std::uint16_t* __restrict__ out, std::uint8_t* __restrict__ a_fp8,
    float* __restrict__ a_scales, int d, int rows, float eps)
{
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(row) * d;

    float local_sum = 0.f;
    for (int i = tid; i < d; i += Block) {
        const float v = bf16_to_float(x[base + i]);
        local_sum = fmaf(v, v, local_sum);
    }
    const float total = mxfp4_fold_block_reduce_sum<Block>(local_sum);
    __shared__ float inv_rms;
    if (tid == 0) { inv_rms = rsqrtf(total / static_cast<float>(d) + eps); }
    __syncthreads();
    const float inv = inv_rms;

    float local_amax = 0.f;
    for (int i = tid; i < d; i += Block) {
        const float xv = bf16_to_float(x[base + i]);
        float gain = bf16_to_float(weight[i]);
        if constexpr (UnitOffset) { gain += 1.0f; }
        const std::uint16_t ob = float_to_bf16_rne(xv * inv * gain);
        out[base + i] = ob;
        const float xb = bf16_to_float(ob);
        const float av = xb < 0.f ? -xb : xb;
        if (av > local_amax) { local_amax = av; }
    }
    const float amax = mxfp4_fold_block_reduce_max<Block>(local_amax);
    __shared__ float s_inv_scale;
    if (tid == 0) {
        const float scale = amax > 0.f ? (amax / 448.f) : 1.f;
        a_scales[row] = scale;
        s_inv_scale = 1.f / scale;
    }
    __syncthreads();
    const float inv_scale = s_inv_scale;

    std::uint8_t* dst = a_fp8 + base;
    for (int i = tid; i < d; i += Block) {
        dst[i] = float_to_fp8_e4m3(bf16_to_float(out[base + i]) * inv_scale);
    }
}

void mxfp4_rmsnorm_fp8_fold(const std::uint16_t* x, const std::uint16_t* weight,
                            std::uint16_t* out, int d, int rows, float eps,
                            bool unit_offset, hipStream_t stream)
{
    auto& act = mxfp4_fp8_decode_act_scratch(d);
    if (unit_offset) {
        hipLaunchKernelGGL((mxfp4_rmsnorm_fp8_fold_kernel<512, true>), dim3(rows), dim3(512), 0,
                           stream, x, weight, out, act.a, act.scales, d, rows, eps);
    } else {
        hipLaunchKernelGGL((mxfp4_rmsnorm_fp8_fold_kernel<512, false>), dim3(rows), dim3(512), 0,
                           stream, x, weight, out, act.a, act.scales, d, rows, eps);
    }
    STARLIGHT_GPU_CHECK(hipGetLastError());
    mxfp4_act_quant_mark_folded(out, rows, d);
}

}
