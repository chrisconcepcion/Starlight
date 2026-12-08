#pragma once

#include "core/device.h"
#include <hip/hip_runtime.h>
#include <cstdlib>
#include <cstdint>

namespace starlight::ops::detail {

__device__ __forceinline__ float bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t float_to_bf16_rne(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x40U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ float decode_e4m3_fast(std::uint8_t byte) {
    const std::uint32_t sign = (byte >> 7) & 1;
    const std::uint32_t exp  = (byte >> 3) & 0x0F;
    const std::uint32_t mant = byte & 0x07;
    if (byte == 0x7F || byte == 0xFF) return 0.0f;
    if (exp == 0) {
        const float val = static_cast<float>(mant) / 512.0f;
        return sign ? -val : val;
    }
    const std::uint32_t f_bits = (sign << 31) | ((exp - 7 + 127) << 23) | (mant << 20);
    return __uint_as_float(f_bits);
}

__device__ __forceinline__ float wave_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down(val, offset, 32);
    }
    return val;
}

__host__ __device__ __forceinline__ std::int64_t nvfp4_scale_offset(int parent_row, int group, int k_scale_tiles_per_row) {
    const int m_tile       = parent_row / 128;
    const int row_inner    = parent_row - m_tile * 128;
    const int scale_tile   = group / 4;
    const int scale_lane   = group & 3;
    const int row_mod32    = row_inner & 31;
    const int row_quartile = row_inner >> 5;
    return static_cast<std::int64_t>(m_tile * k_scale_tiles_per_row + scale_tile) * 512 +
           row_mod32 * 16 + row_quartile * 4 + scale_lane;
}

__host__ __device__ __forceinline__ std::int64_t ue8m0_scale_offset(int parent_row, int group32,
                                                                    int k32_tiles_per_row) {
    return nvfp4_scale_offset(parent_row, group32, k32_tiles_per_row);
}

__device__ __forceinline__ float decode_mxfp4_scale_at(const std::uint8_t* __restrict__ scales,
                                                       int row, int group16, int K, int per32,
                                                       float inv_weight_divisor) {
    if (per32) {
        const std::uint32_t bits = static_cast<std::uint32_t>(
            scales[ue8m0_scale_offset(row, group16 >> 1, K / 128)]) << 23;
        float f;
        __builtin_memcpy(&f, &bits, 4);
        return f;
    }
    return decode_e4m3_fast(scales[nvfp4_scale_offset(row, group16, K / 64)]) * inv_weight_divisor;
}

__device__ __constant__ static const float kE2M1Table[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

struct Mxfp4StoreEpilogue {
    std::uint16_t* out;
    std::int32_t stride_t;
    __device__ __forceinline__ void apply(int row, int token, float sum) const {
        out[static_cast<std::int64_t>(token) * stride_t + row] = float_to_bf16_rne(sum);
    }
};

struct Mxfp4AddResidualEpilogue {
    std::uint16_t* residual;
    std::int32_t stride_t;
    __device__ __forceinline__ void apply(int row, int token, float sum) const {
        const std::int64_t idx = static_cast<std::int64_t>(token) * stride_t + row;
        residual[idx] = float_to_bf16_rne(bf16_to_float(residual[idx]) + sum);
    }
};

struct Mxfp4AttnInputEpilogue {
    std::uint16_t* q;
    std::uint16_t* gate;
    std::uint16_t* k;
    std::uint16_t* v;
    __device__ __forceinline__ void apply(int row, int token, float sum) const {
        constexpr int kQueryRows  = 6144;
        constexpr int kKeyRows    = 1024;
        constexpr int kGateRows   = 6144;
        constexpr int kKeyBegin   = kQueryRows;
        constexpr int kGateBegin  = kKeyBegin + kKeyRows;
        constexpr int kValueBegin = kGateBegin + kGateRows;

        const std::uint16_t val = float_to_bf16_rne(sum);
        if (row < kKeyBegin) {
            q[static_cast<std::int64_t>(token) * kQueryRows + row] = val;
        } else if (row < kGateBegin) {
            k[static_cast<std::int64_t>(token) * kKeyRows + row - kKeyBegin] = val;
        } else if (row < kValueBegin) {
            gate[static_cast<std::int64_t>(token) * kGateRows + row - kGateBegin] = val;
        } else {
            v[static_cast<std::int64_t>(token) * 1024 + row - kValueBegin] = val;
        }
    }
};

struct Mxfp4GdnInputEpilogue {
    std::uint16_t* qkv;
    std::uint16_t* z;
    __device__ __forceinline__ void apply(int row, int token, float sum) const {
        constexpr int kQkvRows = 10240;
        constexpr int kZRows   = 6144;
        const std::uint16_t val = float_to_bf16_rne(sum);
        if (row < kQkvRows) {
            qkv[static_cast<std::int64_t>(token) * kQkvRows + row] = val;
        } else {
            z[static_cast<std::int64_t>(token) * kZRows + row - kQkvRows] = val;
        }
    }
};

template <class Epilogue>
__global__ void mxfp4_gemv_kernel(
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,
    int N, int K,
    int k_scale_tiles_per_row,
    float inv_weight_divisor,
    int per32,
    Epilogue epilogue)
{
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wave;
    const int token = blockIdx.y;

    if (row >= N) return;

    const int steps = K / 64;
    const std::int64_t row_code_offset = static_cast<std::int64_t>(row) * (K / 2);
    const std::uint16_t* x_token = x + static_cast<std::int64_t>(token) * K;

    float sum = 0.0f;

    for (int step = 0; step < steps; ++step) {
        const int base = step * 64;
        const std::uint8_t packed = codes[row_code_offset + (base / 2) + lane];
        const std::uint8_t nib0 = packed & 0x0F;
        const std::uint8_t nib1 = packed >> 4;
        const float w0 = kE2M1Table[nib0];
        const float w1 = kE2M1Table[nib1];

        const int group = (base + lane * 2) / 16;
        const float scale = decode_mxfp4_scale_at(scales, row, group, K, per32, inv_weight_divisor);

        const float x0 = bf16_to_float(x_token[base + lane * 2]);
        const float x1 = bf16_to_float(x_token[base + lane * 2 + 1]);

        sum += (w0 * x0 + w1 * x1) * scale;
    }

    sum = wave_sum(sum);
    if (lane == 0) {
        epilogue.apply(row, token, sum);
    }
}

constexpr int kMxTokenTile = 32;

template <class Epilogue>
__global__ void mxfp4_gemv_ttile_kernel(
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,
    int N, int K,
    int k_scale_tiles_per_row,
    float inv_weight_divisor,
    int per32,
    Epilogue epilogue,
    int T)
{
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wave;

    if (row >= N) return;

    const int t0     = static_cast<int>(blockIdx.y) * kMxTokenTile;
    const int tcount = min(kMxTokenTile, T - t0);

    const int steps = K / 64;
    const std::int64_t row_code_offset = static_cast<std::int64_t>(row) * (K / 2);

    float sum[kMxTokenTile];
#pragma unroll
    for (int i = 0; i < kMxTokenTile; ++i) sum[i] = 0.0f;

    for (int step = 0; step < steps; ++step) {
        const int base = step * 64;
        const std::uint8_t packed = codes[row_code_offset + (base / 2) + lane];
        const std::uint8_t nib0 = packed & 0x0F;
        const std::uint8_t nib1 = packed >> 4;
        const float w0 = kE2M1Table[nib0];
        const float w1 = kE2M1Table[nib1];

        const int group = (base + lane * 2) / 16;
        const float scale = decode_mxfp4_scale_at(scales, row, group, K, per32, inv_weight_divisor);

#pragma unroll
        for (int i = 0; i < kMxTokenTile; ++i) {
            if (i < tcount) {
                const std::uint16_t* x_token = x + static_cast<std::int64_t>(t0 + i) * K;
                const float x0 = bf16_to_float(x_token[base + lane * 2]);
                const float x1 = bf16_to_float(x_token[base + lane * 2 + 1]);
                sum[i] += (w0 * x0 + w1 * x1) * scale;
            }
        }
    }

#pragma unroll
    for (int i = 0; i < kMxTokenTile; ++i) {
        if (i < tcount) {
            const float s = wave_sum(sum[i]);
            if (lane == 0) {
                epilogue.apply(row, t0 + i, s);
            }
        }
    }
}

inline bool mxfp4_ttile_enabled() {
    const char* v = std::getenv("STARLIGHT_HIP_TTILE");
    if (v == nullptr) { return true; }
    return v[0] != '\0' && v[0] != '0';
}

constexpr int kMxLdsRows = 8;

template <class Epilogue>
__global__ void mxfp4_gemv_lds_kernel(
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,
    int N, int K,
    int k_scale_tiles_per_row,
    float inv_weight_divisor,
    int per32,
    Epilogue epilogue)
{
    extern __shared__ std::uint8_t s_codes[];
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int row  = blockIdx.x * kMxLdsRows + wave;
    const int row_bytes = K / 2;
    if (row < N) {
        const std::uint8_t* src = codes + static_cast<std::int64_t>(row) * row_bytes;
        for (int i = lane; i < row_bytes; i += 32) {
            s_codes[wave * row_bytes + i] = src[i];
        }
    }
    __syncthreads();
    if (row >= N) { return; }

    const int steps = K / 64;
    const std::uint8_t* my_codes = s_codes + wave * row_bytes;

    float sum = 0.0f;

    for (int step = 0; step < steps; ++step) {
        const int base = step * 64;
        const std::uint8_t packed = my_codes[(base / 2) + lane];
        const std::uint8_t nib0 = packed & 0x0F;
        const std::uint8_t nib1 = packed >> 4;
        const float w0 = kE2M1Table[nib0];
        const float w1 = kE2M1Table[nib1];

        const int group = (base + lane * 2) / 16;
        const float scale = decode_mxfp4_scale_at(scales, row, group, K, per32, inv_weight_divisor);

        const float x0 = bf16_to_float(x[base + lane * 2]);
        const float x1 = bf16_to_float(x[base + lane * 2 + 1]);

        sum += (w0 * x0 + w1 * x1) * scale;
    }

    sum = wave_sum(sum);
    if (lane == 0) {
        epilogue.apply(row, 0, sum);
    }
}

constexpr int kMxPipe = 4;

template <class Epilogue>
__global__ void mxfp4_gemv_pipe_kernel(
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,
    int N, int K,
    int k_scale_tiles_per_row,
    float inv_weight_divisor,
    int per32,
    Epilogue epilogue)
{
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int row  = blockIdx.x * (blockDim.x >> 5) + wave;
    const int token = blockIdx.y;
    if (row >= N) { return; }

    const int steps = K / 64;
    const std::int64_t row_code_offset = static_cast<std::int64_t>(row) * (K / 2);
    const std::uint16_t* x_token = x + static_cast<std::int64_t>(token) * K;

    auto load_step = [&](int step, std::uint8_t& b, float& sc, float& x0, float& x1) {
        const int base = step * 64;
        b = codes[row_code_offset + (base / 2) + lane];
        const int group = (base + lane * 2) / 16;
        sc = decode_mxfp4_scale_at(scales, row, group, K, per32, inv_weight_divisor);
        x0 = bf16_to_float(x_token[base + lane * 2]);
        x1 = bf16_to_float(x_token[base + lane * 2 + 1]);
    };
    auto use_step = [&](const std::uint8_t& b, const float& sc, const float& x0,
                        const float& x1, float& acc) {
        const float w0 = kE2M1Table[b & 0x0F];
        const float w1 = kE2M1Table[b >> 4];
        acc += (w0 * x0 + w1 * x1) * sc;
    };

    std::uint8_t b0, b1, b2, b3;
    float s0, s1, s2, s3, x00, x01, x10, x11, x20, x21, x30, x31;
    if (steps > 0) { load_step(0, b0, s0, x00, x01); }
    if (steps > 1) { load_step(1, b1, s1, x10, x11); }
    if (steps > 2) { load_step(2, b2, s2, x20, x21); }
    if (steps > 3) { load_step(3, b3, s3, x30, x31); }

    float sum = 0.0f;
    int step = 0;
    for (; step + 4 <= steps; step += 4) {
        std::uint8_t nb0, nb1, nb2, nb3;
        float ns0, ns1, ns2, ns3, nx00, nx01, nx10, nx11, nx20, nx21, nx30, nx31;
        if (step + 4 < steps) {
            load_step(step + 4, nb0, ns0, nx00, nx01);
        }
        use_step(b0, s0, x00, x01, sum);
        if (step + 5 < steps) {
            load_step(step + 5, nb1, ns1, nx10, nx11);
        }
        use_step(b1, s1, x10, x11, sum);
        if (step + 6 < steps) {
            load_step(step + 6, nb2, ns2, nx20, nx21);
        }
        use_step(b2, s2, x20, x21, sum);
        if (step + 7 < steps) {
            load_step(step + 7, nb3, ns3, nx30, nx31);
        }
        use_step(b3, s3, x30, x31, sum);
        b0 = nb0; b1 = nb1; b2 = nb2; b3 = nb3;
        s0 = ns0; s1 = ns1; s2 = ns2; s3 = ns3;
        x00 = nx00; x01 = nx01; x10 = nx10; x11 = nx11;
        x20 = nx20; x21 = nx21; x30 = nx30; x31 = nx31;
    }
    if (step < steps)     { use_step(b0, s0, x00, x01, sum); ++step; }
    if (step < steps)     { use_step(b1, s1, x10, x11, sum); ++step; }
    if (step < steps)     { use_step(b2, s2, x20, x21, sum); ++step; }

    sum = wave_sum(sum);
    if (lane == 0) {
        epilogue.apply(row, token, sum);
    }
}

inline bool mxfp4_gemv_wide_enabled() {
    const char* v = std::getenv("STARLIGHT_HIP_GEMV_WIDE");
    return v != nullptr && v[0] != '0';
}

inline int mxfp4_gemv_wide_mode() {
    const char* v = std::getenv("STARLIGHT_HIP_GEMV_WIDE");
    if (v == nullptr || v[0] == '\0' || v[0] == '0') { return 0; }
    return (v[0] >= '0' && v[0] <= '9') ? (v[0] - '0') : 0;
}

constexpr int kMxWideGroupsPerLane = 5;

template <class Epilogue>
__global__ void mxfp4_gemv_wide2_kernel(
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,
    int N, int K,
    int k_scale_tiles_per_row,
    float inv_weight_divisor,
    int per32,
    Epilogue epilogue)
{
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int row  = blockIdx.x * kMxLdsRows + wave;
    if (row >= N) { return; }

    const std::uint8_t* row_codes = codes + static_cast<std::int64_t>(row) * (K / 2);
    const int u4_count = K / 32;

    float sum = 0.0f;
    for (int i = 0; i < kMxWideGroupsPerLane; ++i) {
        const int u4 = i * 32 + lane;
        if (u4 >= u4_count) { break; }
        const uint4 packed = *reinterpret_cast<const uint4*>(row_codes + u4 * 16);
        const unsigned* pw = reinterpret_cast<const unsigned*>(&packed);
        const int k_base = u4 * 32;
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const std::uint8_t byte =
                static_cast<std::uint8_t>((pw[b / 4] >> ((b % 4) * 8)) & 0xFFu);
            const float w0 = kE2M1Table[byte & 0x0F];
            const float w1 = kE2M1Table[byte >> 4];
            const int group = (k_base + b * 2) / 16;
            const float scale =
                decode_mxfp4_scale_at(scales, row, group, K, per32, inv_weight_divisor);
            const float x0 = bf16_to_float(x[k_base + b * 2]);
            const float x1 = bf16_to_float(x[k_base + b * 2 + 1]);
            sum = fmaf(w0 * x0 + w1 * x1, scale, sum);
        }
    }

    sum = wave_sum(sum);
    if (lane == 0) {
        epilogue.apply(row, 0, sum);
    }
}

template <class Epilogue>
__global__ void mxfp4_gemv_wide_ttile_kernel(
    const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales,
    const std::uint16_t* __restrict__ x,
    int N, int K,
    int k_scale_tiles_per_row,
    float inv_weight_divisor,
    int per32,
    Epilogue epilogue,
    int T)
{
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int row  = blockIdx.x * kMxLdsRows + wave;
    if (row >= N) { return; }

    const int t0 = static_cast<int>(blockIdx.y) * kMxTokenTile;
    const int tcount = min(kMxTokenTile, T - t0);
    const std::uint8_t* row_codes = codes + static_cast<std::int64_t>(row) * (K / 2);
    const int u4_count = K / 32;

    float sum[kMxTokenTile];
#pragma unroll
    for (int i = 0; i < kMxTokenTile; ++i) { sum[i] = 0.0f; }

    for (int i = 0; i < kMxWideGroupsPerLane; ++i) {
        const int u4 = i * 32 + lane;
        if (u4 >= u4_count) { break; }
        const uint4 packed = *reinterpret_cast<const uint4*>(row_codes + u4 * 16);
        const unsigned* pw = reinterpret_cast<const unsigned*>(&packed);
        const int k_base = u4 * 32;
        const float s0 = decode_mxfp4_scale_at(scales, row, k_base / 16, K, per32,
                                               inv_weight_divisor);
        const float s1 = decode_mxfp4_scale_at(scales, row, k_base / 16 + 1, K, per32,
                                               inv_weight_divisor);
#pragma unroll
        for (int b = 0; b < 16; ++b) {
            const std::uint8_t byte =
                static_cast<std::uint8_t>((pw[b / 4] >> ((b % 4) * 8)) & 0xFFu);
            const float w0 = kE2M1Table[byte & 0x0F];
            const float w1 = kE2M1Table[byte >> 4];
            const float scale = (b < 8) ? s0 : s1;
#pragma unroll
            for (int t = 0; t < kMxTokenTile; ++t) {
                if (t >= tcount) { break; }
                const std::uint16_t* xt =
                    x + static_cast<std::int64_t>(t0 + t) * K + k_base + b * 2;
                const float x0 = bf16_to_float(xt[0]);
                const float x1 = bf16_to_float(xt[1]);
                sum[t] = fmaf(w0 * x0 + w1 * x1, scale, sum[t]);
            }
        }
    }

#pragma unroll
    for (int i = 0; i < kMxTokenTile; ++i) {
        if (i < tcount) {
            const float s = wave_sum(sum[i]);
            if (lane == 0) {
                epilogue.apply(row, t0 + i, s);
            }
        }
    }
}

template <class Epilogue>
inline void launch_mxfp4_gemv(
    const std::uint8_t* codes,
    const std::uint8_t* scales,
    const std::uint16_t* x,
    float inv_weight_divisor,
    int N, int K, int T,
    Epilogue epilogue,
    hipStream_t stream,
    int per32 = 0)
{
    constexpr int kThreads = 256;
    constexpr int kRowsPerBlock = kThreads / 32;
    const int k_scale_tiles = K / 64;

    if (mxfp4_gemv_wide_mode() == 3) {
        const dim3 pipe_grid((N + kRowsPerBlock - 1) / kRowsPerBlock, static_cast<unsigned>(T));
        hipLaunchKernelGGL(
            (mxfp4_gemv_pipe_kernel<Epilogue>),
            pipe_grid, dim3(kThreads), 0, stream,
            codes, scales, x, N, K, k_scale_tiles, inv_weight_divisor, per32, epilogue);
        return;
    }
    if (T == 1 && mxfp4_gemv_wide_mode() != 0 && kRowsPerBlock * (K / 2) <= 60 * 1024) {
        const dim3 arm_grid((N + kRowsPerBlock - 1) / kRowsPerBlock, 1);
        if (mxfp4_gemv_wide_mode() >= 2) {
            hipLaunchKernelGGL(
                (mxfp4_gemv_wide2_kernel<Epilogue>),
                arm_grid, dim3(kThreads), 0, stream,
                codes, scales, x, N, K, k_scale_tiles, inv_weight_divisor, per32, epilogue);
        } else {
            hipLaunchKernelGGL(
                (mxfp4_gemv_lds_kernel<Epilogue>),
                arm_grid, dim3(kThreads), kRowsPerBlock * (K / 2), stream,
                codes, scales, x, N, K, k_scale_tiles, inv_weight_divisor, per32, epilogue);
        }
        return;
    }

    if (T > 1 && mxfp4_ttile_enabled()) {
        const dim3 ttile_grid((N + kRowsPerBlock - 1) / kRowsPerBlock,
                              static_cast<unsigned>((T + kMxTokenTile - 1) / kMxTokenTile));
        if (mxfp4_gemv_wide_mode() >= 2 && kRowsPerBlock * (K / 2) <= 60 * 1024) {
            hipLaunchKernelGGL(
                (mxfp4_gemv_wide_ttile_kernel<Epilogue>),
                ttile_grid, dim3(kThreads), 0, stream,
                codes, scales, x, N, K, k_scale_tiles, inv_weight_divisor, per32, epilogue, T);
        } else {
            hipLaunchKernelGGL(
                (mxfp4_gemv_ttile_kernel<Epilogue>),
                ttile_grid, dim3(kThreads), 0, stream,
                codes, scales, x, N, K, k_scale_tiles, inv_weight_divisor, per32, epilogue, T);
        }
        return;
    }

    const dim3 grid((N + kRowsPerBlock - 1) / kRowsPerBlock, static_cast<unsigned>(T));

    hipLaunchKernelGGL(
        (mxfp4_gemv_kernel<Epilogue>),
        grid, dim3(kThreads), 0, stream,
        codes, scales, x, N, K, k_scale_tiles, inv_weight_divisor, per32, epilogue);
}

}
