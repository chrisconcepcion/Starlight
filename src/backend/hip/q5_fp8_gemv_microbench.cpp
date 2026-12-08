#include "backend/hip/q45_g64_gemv_t1.cuh"

#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

namespace {

constexpr int kN     = 5120;
constexpr int kK     = 17408;
constexpr int kGroup = 64;
constexpr int kNG    = kK / kGroup;
constexpr int kT4    = 4;

using starlight::ops::detail::q45_gemv::kBlock;
using starlight::ops::detail::q45_gemv::kNwarps;
using starlight::ops::detail::q45_gemv::kWave;

using I32x2 = int __attribute__((ext_vector_type(2)));
using F32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ unsigned pack_e4m3x4(float a, float b, float c, float d) {
    const unsigned lo = __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false);
    const unsigned hi = __builtin_amdgcn_cvt_pk_fp8_f32(c, d, 0, false);
    return (lo & 0xffffu) | (hi << 16);
}

__device__ __forceinline__ unsigned pack_x8_lo(const float xs[8]) {
    return pack_e4m3x4(xs[0], xs[1], xs[2], xs[3]);
}

__device__ __forceinline__ unsigned pack_x8_hi(const float xs[8]) {
    return pack_e4m3x4(xs[4], xs[5], xs[6], xs[7]);
}

__device__ __forceinline__ unsigned pack_w8_lo(const float w[8], float scale) {
    return pack_e4m3x4(w[0] * scale, w[1] * scale, w[2] * scale, w[3] * scale);
}

__device__ __forceinline__ unsigned pack_w8_hi(const float w[8], float scale) {
    return pack_e4m3x4(w[4] * scale, w[5] * scale, w[6] * scale, w[7] * scale);
}

template <int Tokens>
__launch_bounds__(kBlock, 2) __global__ void current_q5_residual_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out) {
    constexpr int kChunks = kK / 8;
    const int row         = static_cast<int>(blockIdx.x);
    if (row >= kN) { return; }

    const auto* row_codes  = codes + static_cast<std::int64_t>(row) * kNG * 32;
    const auto* row_high   = high + static_cast<std::int64_t>(row) * kNG * 8;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * kNG * 2;
    float acc[Tokens]      = {};

#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < kChunks; chunk += kBlock) {
        const int k0         = chunk * 8;
        const int group      = k0 / kGroup;
        const int g_off      = k0 - group * kGroup;
        const int packed_off = group * 32 + (g_off >> 1);
        const std::uint32_t packed =
            starlight::ops::detail::q45_gemv::load_nt_u32(
                reinterpret_cast<const std::uint32_t*>(row_codes + packed_off));
        const std::uint8_t high_bits =
            starlight::ops::detail::q45_gemv::load_nt_u8(row_high + group * 8 + (g_off >> 3));
        const float scale = starlight::ops::detail::q45_gemv::load_scale_nt(row_scales, group);
        float w[8];
        starlight::ops::detail::q45_gemv::decode_q5_eight(packed, high_bits, w);
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float xs[8];
            starlight::ops::detail::q45_gemv::load_x8(
                x + static_cast<std::int64_t>(token) * kK + k0, xs);
            acc[token] = starlight::ops::detail::q45_gemv::fma8(acc[token], scale, w, xs);
        }
    }

    __shared__ float warp_partial[Tokens][kNwarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        acc[token] = starlight::ops::detail::q45_gemv::wave_sum(acc[token]);
        if (lane == 0) { warp_partial[token][warp] = acc[token]; }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float sum = lane < kNwarps ? warp_partial[token][lane] : 0.0f;
            sum += __shfl_down(sum, 4, kWave);
            sum += __shfl_down(sum, 2, kWave);
            sum += __shfl_down(sum, 1, kWave);
            if (lane == 0) {
                const std::int64_t index = static_cast<std::int64_t>(token) * kN + row;
                out[index]               = starlight::ops::detail::q45_gemv::float_to_bf16_rne(
                    starlight::ops::detail::q45_gemv::bf16_to_float(out[index]) + sum);
            }
        }
    }
}

template <int Tokens>
__launch_bounds__(kBlock, 2) __global__ void fp8_dot4_q5_residual_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out) {
    constexpr int kChunks = kK / 8;
    const int row         = static_cast<int>(blockIdx.x);
    if (row >= kN) { return; }

    const auto* row_codes  = codes + static_cast<std::int64_t>(row) * kNG * 32;
    const auto* row_high   = high + static_cast<std::int64_t>(row) * kNG * 8;
    const auto* row_scales = scales + static_cast<std::int64_t>(row) * kNG * 2;
    float acc[Tokens]      = {};

#pragma unroll 1
    for (int chunk = static_cast<int>(threadIdx.x); chunk < kChunks; chunk += kBlock) {
        const int k0         = chunk * 8;
        const int group      = k0 / kGroup;
        const int g_off      = k0 - group * kGroup;
        const int packed_off = group * 32 + (g_off >> 1);
        const std::uint32_t packed =
            starlight::ops::detail::q45_gemv::load_nt_u32(
                reinterpret_cast<const std::uint32_t*>(row_codes + packed_off));
        const std::uint8_t high_bits =
            starlight::ops::detail::q45_gemv::load_nt_u8(row_high + group * 8 + (g_off >> 3));
        const float scale = starlight::ops::detail::q45_gemv::load_scale_nt(row_scales, group);
        float w[8];
        starlight::ops::detail::q45_gemv::decode_q5_eight(packed, high_bits, w);
        const unsigned w_lo = pack_w8_lo(w, scale);
        const unsigned w_hi = pack_w8_hi(w, scale);
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float xs[8];
            starlight::ops::detail::q45_gemv::load_x8(
                x + static_cast<std::int64_t>(token) * kK + k0, xs);
            const unsigned x_lo = pack_x8_lo(xs);
            const unsigned x_hi = pack_x8_hi(xs);
            acc[token]          = __builtin_amdgcn_dot4_f32_fp8_fp8(w_lo, x_lo, acc[token]);
            acc[token]          = __builtin_amdgcn_dot4_f32_fp8_fp8(w_hi, x_hi, acc[token]);
        }
    }

    __shared__ float warp_partial[Tokens][kNwarps];
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int token = 0; token < Tokens; ++token) {
        acc[token] = starlight::ops::detail::q45_gemv::wave_sum(acc[token]);
        if (lane == 0) { warp_partial[token][warp] = acc[token]; }
    }
    __syncthreads();
    if (warp == 0) {
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            float sum = lane < kNwarps ? warp_partial[token][lane] : 0.0f;
            sum += __shfl_down(sum, 4, kWave);
            sum += __shfl_down(sum, 2, kWave);
            sum += __shfl_down(sum, 1, kWave);
            if (lane == 0) {
                const std::int64_t index = static_cast<std::int64_t>(token) * kN + row;
                out[index]               = starlight::ops::detail::q45_gemv::float_to_bf16_rne(
                    starlight::ops::detail::q45_gemv::bf16_to_float(out[index]) + sum);
            }
        }
    }
}

__launch_bounds__(32, 8) __global__ void fp8_wmma_q5_residual_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ high, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, int tokens) {
    constexpr int kBlockRows = 16;
    constexpr int kBlockCols = 16;
    constexpr int kBlockK    = 16;

    __shared__ __align__(16) std::uint8_t packed_low[kBlockRows * 32];
    __shared__ __align__(16) std::uint8_t packed_high[kBlockRows * 8];
    __shared__ float scale_shared[kBlockRows];
    __shared__ __align__(16) std::uint16_t act_shared[kBlockCols * 64];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kBlockRows;
    const int col0 = 0;
    F32x8 accum    = {};

    auto decode_q5 = [](const std::uint8_t* low, const std::uint8_t* hi, int j) -> int {
        const std::uint8_t packed = low[j >> 1];
        const unsigned lo         = (j & 1) ? static_cast<unsigned>(packed >> 4)
                                            : static_cast<unsigned>(packed & 0x0fU);
        const unsigned h = (static_cast<unsigned>(hi[j >> 3]) >> (j & 7)) & 1U;
        const unsigned u = lo | (h << 4);
        return (u & 0x10U) ? static_cast<int>(u) - 32 : static_cast<int>(u);
    };

#pragma unroll 1
    for (int group = 0; group < kNG; ++group) {
        if (tid < kBlockRows) {
            const std::int64_t gi = static_cast<std::int64_t>(row0 + tid) * kNG + group;
            const std::uint16_t bits =
                static_cast<std::uint16_t>(scales[gi * 2]) |
                static_cast<std::uint16_t>(static_cast<std::uint16_t>(scales[gi * 2 + 1]) << 8);
            scale_shared[tid] = __half2float(__ushort_as_half(bits));
            reinterpret_cast<uint4*>(packed_low)[tid * 2] =
                reinterpret_cast<const uint4*>(codes + gi * 32)[0];
            reinterpret_cast<uint4*>(packed_low)[tid * 2 + 1] =
                reinterpret_cast<const uint4*>(codes + gi * 32)[1];
            reinterpret_cast<uint2*>(packed_high)[tid] =
                *reinterpret_cast<const uint2*>(high + gi * 8);
        }
        for (int item = tid; item < kBlockCols * 8; item += 32) {
            const int local_col = item >> 3;
            const int vec       = item & 7;
            const int col       = col0 + local_col;
            reinterpret_cast<uint4*>(act_shared)[local_col * 8 + vec] =
                col < tokens ? reinterpret_cast<const uint4*>(
                                   x + static_cast<std::int64_t>(col) * kK + group * 64)[vec]
                             : uint4{0, 0, 0, 0};
        }
        __syncthreads();

        const int local_row = lane & 15;
        const int local_col = lane & 15;
        const float scale   = scale_shared[local_row];
        const std::uint8_t* low_row  = packed_low + local_row * 32;
        const std::uint8_t* high_row = packed_high + local_row * 8;
#pragma unroll
        for (int k_step = 0; k_step < 64; k_step += kBlockK) {
            const int fragment_k = k_step + (lane >> 4) * 8;
            float wa[8];
            float xb[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                wa[i] = static_cast<float>(decode_q5(low_row, high_row, fragment_k + i)) * scale;
                xb[i] = starlight::ops::detail::q45_gemv::bf16_to_float(
                    act_shared[local_col * 64 + fragment_k + i]);
            }
            I32x2 a;
            I32x2 b;
            a[0] = static_cast<int>(pack_w8_lo(wa, 1.0f));
            a[1] = static_cast<int>(pack_w8_hi(wa, 1.0f));
            b[0] = static_cast<int>(pack_x8_lo(xb));
            b[1] = static_cast<int>(pack_x8_hi(xb));
#if defined(__HIP_DEVICE_COMPILE__)
            accum = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, accum);
#endif
        }
        __syncthreads();
    }

    const int output_col = col0 + (lane & 15);
    const int output_row = row0 + (lane >> 4) * 8;
    if (output_col < tokens) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const std::int64_t index =
                static_cast<std::int64_t>(output_col) * kN + output_row + i;
            out[index] = starlight::ops::detail::q45_gemv::float_to_bf16_rne(
                starlight::ops::detail::q45_gemv::bf16_to_float(out[index]) + accum[i]);
        }
    }
}

std::uint16_t f32_to_bf16(float x) {
    std::uint32_t u;
    std::memcpy(&u, &x, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) { return static_cast<std::uint16_t>((u >> 16) | 0x40U); }
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

float bf16_to_f32(std::uint16_t x) {
    const std::uint32_t u = static_cast<std::uint32_t>(x) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

int q5_at(const std::uint8_t* lo, const std::uint8_t* hi, int i) {
    const std::uint8_t b = lo[i >> 1];
    const unsigned l     = (i & 1) ? (b >> 4) : (b & 15);
    const unsigned h     = (hi[i >> 3] >> (i & 7)) & 1;
    const unsigned u     = l | (h << 4);
    return (u & 16) ? static_cast<int>(u) - 32 : static_cast<int>(u);
}

float fp16_at(const std::vector<std::uint16_t>& s, std::size_t i) {
    __half h;
    std::memcpy(&h, &s[i], 2);
    return __half2float(h);
}

void check(hipError_t st, const char* what) {
    if (st != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(st));
        std::exit(1);
    }
}

struct KernelStats {
    const char* name        = "";
    int tokens              = 0;
    float ms                = 0.0f;
    float gbps              = 0.0f;
    int vgpr                = 0;
    int occupancy_blocks    = 0;
    int occupancy_waves     = 0;
    float occupancy_pct     = 0.0f;
    float max_err_oracle    = 0.0f;
    float max_err_current   = 0.0f;
    int mismatches          = 0;
};

template <typename Kernel>
void occupancy(Kernel kernel, int block, int smem, KernelStats& stats) {
    hipFuncAttributes attr{};
    check(hipFuncGetAttributes(&attr, reinterpret_cast<const void*>(kernel)), "hipFuncGetAttributes");
    stats.vgpr = attr.numRegs;
    int blocks = 0;
    check(hipOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, block, smem),
          "hipOccupancyMaxActiveBlocksPerMultiprocessor");
    stats.occupancy_blocks = blocks;
    stats.occupancy_waves  = (block / 32) * blocks;
    hipDeviceProp_t prop{};
    check(hipGetDeviceProperties(&prop, 0), "hipGetDeviceProperties");
    const int max_threads = prop.maxThreadsPerMultiProcessor;
    stats.occupancy_pct =
        max_threads > 0 ? 100.0f * static_cast<float>(blocks * block) / static_cast<float>(max_threads)
                        : 0.0f;
}

float time_ms(const std::function<void()>& launch, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) { launch(); }
    check(hipDeviceSynchronize(), "warmup sync");
    hipEvent_t start{};
    hipEvent_t stop{};
    check(hipEventCreate(&start), "event start");
    check(hipEventCreate(&stop), "event stop");
    check(hipEventRecord(start, nullptr), "record start");
    for (int i = 0; i < iters; ++i) { launch(); }
    check(hipEventRecord(stop, nullptr), "record stop");
    check(hipEventSynchronize(stop), "event sync");
    float ms = 0.0f;
    check(hipEventElapsedTime(&ms, start, stop), "elapsed");
    hipEventDestroy(start);
    hipEventDestroy(stop);
    return ms / static_cast<float>(iters);
}

}

int main() {
    const std::size_t x_elems   = static_cast<std::size_t>(kK) * kT4;
    const std::size_t y_elems   = static_cast<std::size_t>(kN) * kT4;
    const std::size_t q5_bytes  = static_cast<std::size_t>(kN) * kNG * 32;
    const std::size_t q5h_bytes = static_cast<std::size_t>(kN) * kNG * 8;
    const std::size_t sc_count  = static_cast<std::size_t>(kN) * kNG;
    const double weight_bytes =
        static_cast<double>(kN) * kNG * (32.0 + 8.0 + 2.0);

    std::vector<std::uint16_t> hx(x_elems);
    std::vector<std::uint16_t> hres(y_elems);
    std::vector<std::uint8_t> q5(q5_bytes);
    std::vector<std::uint8_t> q5h(q5h_bytes);
    std::vector<std::uint16_t> scales(sc_count);

    for (int token = 0; token < kT4; ++token) {
        for (int k = 0; k < kK; ++k) {
            hx[static_cast<std::size_t>(token) * kK + k] =
                f32_to_bf16(static_cast<float>((k * 7 + token * 11 + 5) % 43 - 21) * 0.011f);
        }
        for (int r = 0; r < kN; ++r) {
            hres[static_cast<std::size_t>(token) * kN + r] =
                f32_to_bf16(static_cast<float>((r * 13 + token * 7 + 3) % 37 - 18) * 0.017f);
        }
    }
    for (int r = 0; r < kN; ++r) {
        for (int g = 0; g < kNG; ++g) {
            const float sf = 0.00055f * static_cast<float>(1 + ((r * 5 + g * 3) % 23));
            const __half h = __float2half(sf);
            std::memcpy(&scales[static_cast<std::size_t>(r) * kNG + g], &h, 2);
            std::uint8_t* lo = &q5[(static_cast<std::size_t>(r) * kNG + g) * 32];
            std::uint8_t* hi = &q5h[(static_cast<std::size_t>(r) * kNG + g) * 8];
            for (int j = 0; j < kGroup; ++j) {
                const int q        = ((r * 13 + g * 7 + j * 3) % 32) - 16;
                const std::uint8_t u = static_cast<std::uint8_t>(q & 31);
                if (j & 1) {
                    lo[j >> 1] |= static_cast<std::uint8_t>((u & 15) << 4);
                } else {
                    lo[j >> 1] |= static_cast<std::uint8_t>(u & 15);
                }
                if (u & 16) { hi[j >> 3] |= static_cast<std::uint8_t>(1u << (j & 7)); }
            }
        }
    }

    auto oracle = [&](int tokens) {
        std::vector<float> ref(static_cast<std::size_t>(kN) * tokens);
        for (int token = 0; token < tokens; ++token) {
            for (int r = 0; r < kN; ++r) {
                long double sum =
                    bf16_to_f32(hres[static_cast<std::size_t>(token) * kN + r]);
                for (int k = 0; k < kK; ++k) {
                    const int g = k / kGroup;
                    sum += static_cast<long double>(
                               bf16_to_f32(hx[static_cast<std::size_t>(token) * kK + k])) *
                           static_cast<long double>(q5_at(
                               &q5[(static_cast<std::size_t>(r) * kNG + g) * 32],
                               &q5h[(static_cast<std::size_t>(r) * kNG + g) * 8], k % kGroup)) *
                           static_cast<long double>(
                               fp16_at(scales, static_cast<std::size_t>(r) * kNG + g));
                }
                ref[static_cast<std::size_t>(token) * kN + r] = static_cast<float>(sum);
            }
        }
        return ref;
    };

    std::uint16_t *dx = nullptr, *dres = nullptr, *dscales = nullptr;
    std::uint8_t *dq5 = nullptr, *dq5h = nullptr;
    check(hipMalloc(&dx, hx.size() * 2), "malloc x");
    check(hipMalloc(&dres, hres.size() * 2), "malloc y");
    check(hipMalloc(&dq5, q5.size()), "malloc q5");
    check(hipMalloc(&dq5h, q5h.size()), "malloc q5h");
    check(hipMalloc(&dscales, scales.size() * 2), "malloc scales");
    check(hipMemcpy(dx, hx.data(), hx.size() * 2, hipMemcpyHostToDevice), "copy x");
    check(hipMemcpy(dq5, q5.data(), q5.size(), hipMemcpyHostToDevice), "copy q5");
    check(hipMemcpy(dq5h, q5h.data(), q5h.size(), hipMemcpyHostToDevice), "copy q5h");
    check(hipMemcpy(dscales, scales.data(), scales.size() * 2, hipMemcpyHostToDevice), "copy scales");

    auto restore = [&](int tokens) {
        check(hipMemcpy(dres, hres.data(), static_cast<std::size_t>(kN) * tokens * 2,
                        hipMemcpyHostToDevice),
              "restore residual");
    };

    auto compare = [&](int tokens, const std::vector<float>& ref,
                       const std::vector<std::uint16_t>& current_out, KernelStats& stats) {
        std::vector<std::uint16_t> got(static_cast<std::size_t>(kN) * tokens);
        check(hipMemcpy(got.data(), dres, got.size() * 2, hipMemcpyDeviceToHost), "copy y");
        float max_oracle  = 0.0f;
        float max_current = 0.0f;
        int bad           = 0;
        for (int t = 0; t < tokens; ++t) {
            for (int r = 0; r < kN; ++r) {
                const std::size_t i = static_cast<std::size_t>(t) * kN + r;
                const float actual  = bf16_to_f32(got[i]);
                const float e0      = std::abs(actual - ref[i]);
                const float e1      = std::abs(actual - bf16_to_f32(current_out[i]));
                max_oracle          = std::max(max_oracle, e0);
                max_current         = std::max(max_current, e1);
                if (!std::isfinite(actual)) { ++bad; }
            }
        }
        stats.max_err_oracle  = max_oracle;
        stats.max_err_current  = max_current;
        stats.mismatches       = bad;
        return got;
    };

    auto run = [&](const char* name, int tokens, int block, auto launch_fn, auto kernel_ptr,
                   const std::vector<float>& ref, const std::vector<std::uint16_t>& current_out)
        -> KernelStats {
        KernelStats stats;
        stats.name   = name;
        stats.tokens = tokens;
        occupancy(kernel_ptr, block, 0, stats);
        restore(tokens);
        launch_fn();
        check(hipDeviceSynchronize(), "correctness sync");
        compare(tokens, ref, current_out, stats);
        stats.ms   = time_ms(launch_fn, 20, 80);
        stats.gbps = static_cast<float>((weight_bytes / 1.0e9) / (stats.ms * 1.0e-3));
        return stats;
    };

    const auto ref_t1 = oracle(1);
    const auto ref_t4 = oracle(kT4);

    restore(1);
    starlight::ops::detail::q45_gemv::launch<kK, kN, true, kN, 0, true>(
        dx, dq5, dq5h, reinterpret_cast<const std::uint8_t*>(dscales), dres, nullptr, nullptr);
    check(hipDeviceSynchronize(), "t1 current");
    std::vector<std::uint16_t> current_t1(kN);
    check(hipMemcpy(current_t1.data(), dres, current_t1.size() * 2, hipMemcpyDeviceToHost),
          "copy t1 current");

    restore(kT4);
    hipLaunchKernelGGL((current_q5_residual_kernel<kT4>), dim3(kN), dim3(kBlock), 0, nullptr, dx,
                       dq5, dq5h, reinterpret_cast<const std::uint8_t*>(dscales), dres);
    check(hipDeviceSynchronize(), "t4 current");
    std::vector<std::uint16_t> current_t4(y_elems);
    check(hipMemcpy(current_t4.data(), dres, current_t4.size() * 2, hipMemcpyDeviceToHost),
          "copy t4 current");

    auto print = [](const KernelStats& s) {
        std::printf(
            "%-22s T=%d  %8.3f us  %6.1f GB/s  VGPR=%3d  occ=%4.1f%% (%d waves/CU)  "
            "max|err| oracle=%.5f vs_current=%.5f\n",
            s.name, s.tokens, s.ms * 1000.0f, s.gbps, s.vgpr, s.occupancy_pct, s.occupancy_waves,
            s.max_err_oracle, s.max_err_current);
    };

    std::vector<KernelStats> all;
    all.push_back(run(
        "CURRENT_T1", 1, kBlock,
        [&] {
            starlight::ops::detail::q45_gemv::launch<kK, kN, true, kN, 0, true>(
                dx, dq5, dq5h, reinterpret_cast<const std::uint8_t*>(dscales), dres, nullptr,
                nullptr);
        },
        starlight::ops::detail::q45_gemv::kernel<kK, kN, true, kN, 0, true>, ref_t1, current_t1));
    all.push_back(run(
        "FP8_DOT4_T1", 1, kBlock,
        [&] {
            hipLaunchKernelGGL((fp8_dot4_q5_residual_kernel<1>), dim3(kN), dim3(kBlock), 0, nullptr,
                               dx, dq5, dq5h, reinterpret_cast<const std::uint8_t*>(dscales),
                               dres);
        },
        fp8_dot4_q5_residual_kernel<1>, ref_t1, current_t1));
    all.push_back(run(
        "CURRENT_T4", kT4, kBlock,
        [&] {
            hipLaunchKernelGGL((current_q5_residual_kernel<kT4>), dim3(kN), dim3(kBlock), 0,
                               nullptr, dx, dq5, dq5h, reinterpret_cast<const std::uint8_t*>(dscales),
                               dres);
        },
        current_q5_residual_kernel<kT4>, ref_t4, current_t4));
    all.push_back(run(
        "FP8_DOT4_T4", kT4, kBlock,
        [&] {
            hipLaunchKernelGGL((fp8_dot4_q5_residual_kernel<kT4>), dim3(kN), dim3(kBlock), 0,
                               nullptr, dx, dq5, dq5h, reinterpret_cast<const std::uint8_t*>(dscales),
                               dres);
        },
        fp8_dot4_q5_residual_kernel<kT4>, ref_t4, current_t4));
    all.push_back(run(
        "FP8_WMMA_T4", kT4, 32,
        [&] {
            hipLaunchKernelGGL(fp8_wmma_q5_residual_kernel, dim3(kN / 16), dim3(32), 0, nullptr, dx,
                               dq5, dq5h, reinterpret_cast<const std::uint8_t*>(dscales), dres, kT4);
        },
        fp8_wmma_q5_residual_kernel, ref_t4, current_t4));

    std::printf("Q5G64 residual GEMV microbench  N=%d K=%d  weight_bytes=%.1f MiB  device=gfx1201\n",
                kN, kK, weight_bytes / (1024.0 * 1024.0));
    for (const auto& s : all) { print(s); }

    auto find = [&](const char* n) -> const KernelStats& {
        for (const auto& s : all) {
            if (std::strcmp(s.name, n) == 0) { return s; }
        }
        std::abort();
    };
    const auto& cur  = find("CURRENT_T4");
    const auto& dot4 = find("FP8_DOT4_T4");
    const auto& wmma = find("FP8_WMMA_T4");
    const float best_speedup =
        std::max(cur.ms / dot4.ms, cur.ms / wmma.ms);

    std::printf("\nCURRENT Q5 T4:  %7.3f us  %6.1f GB/s  VGPR=%d  occ=%.1f%%  max|err|=%.5f\n",
                cur.ms * 1000.0f, cur.gbps, cur.vgpr, cur.occupancy_pct, cur.max_err_oracle);
    std::printf("FP8 DOT4 T4:    %7.3f us  %6.1f GB/s  VGPR=%d  occ=%.1f%%  max|err|=%.5f "
                "(vs current %.5f)  speedup %.3fx\n",
                dot4.ms * 1000.0f, dot4.gbps, dot4.vgpr, dot4.occupancy_pct, dot4.max_err_oracle,
                dot4.max_err_current, cur.ms / dot4.ms);
    std::printf("FP8 WMMA T4:    %7.3f us  %6.1f GB/s  VGPR=%d  occ=%.1f%%  max|err|=%.5f "
                "(vs current %.5f)  speedup %.3fx\n",
                wmma.ms * 1000.0f, wmma.gbps, wmma.vgpr, wmma.occupancy_pct, wmma.max_err_oracle,
                wmma.max_err_current, cur.ms / wmma.ms);
    std::printf("BEST SPEEDUP vs CURRENT T4: %.3fx\n", best_speedup);

    hipFree(dx);
    hipFree(dres);
    hipFree(dq5);
    hipFree(dq5h);
    hipFree(dscales);
    return 0;
}
