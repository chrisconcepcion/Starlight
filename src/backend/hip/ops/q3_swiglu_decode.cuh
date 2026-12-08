#pragma once
#include "backend/hip/ops/mxfp4_fp8_gemm.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>
#include <algorithm>

namespace starlight::ops::detail {

constexpr int kQ3DecN         = 34816;
constexpr int kQ3DecK         = 5120;
constexpr int kQ3DecNI        = kQ3DecN / 2;
constexpr int kQ3DecGroup     = 64;
constexpr int kQ3DecGroups    = kQ3DecK / kQ3DecGroup;
constexpr int kQ3DecCodeBytes = 24;
constexpr int kQ3DecDwn       = 8;
constexpr int kQ3DecKs        = 4;
constexpr int kQ3DecPad       = 8;
__device__ int q3_dec_perm = 0;
constexpr int kQ3DecMtile     = 16;
constexpr int kQ3DecMaxM      = 64;
constexpr int kQ3DecBDbk      = 64;
constexpr int kQ3DecFDbk      = 128;

using Bf16x8 = short __attribute__((ext_vector_type(8)));
using I32x8 = int __attribute__((ext_vector_type(8)));

inline bool q3_dec_wanted() {
    const char* v = std::getenv("STARLIGHT_HIP_Q3_DECODE");
    return v == nullptr || (v[0] != '\0' && v[0] != '0');
}

inline bool q3_dec_bf16_wanted() {
    const char* v = std::getenv("STARLIGHT_HIP_Q3_DECODE_PREC");
    if (v == nullptr) { return false; }
    return v[0] == 'b' && v[1] == 'f' && v[2] == '1' && v[3] == '6';
}

inline bool q3_dec_i8_wanted() {
    const char* v = std::getenv("STARLIGHT_HIP_Q3_I8");
    return v != nullptr && v[0] == '1';
}

inline bool q3_dec_regfed_wanted() {
    const char* v = std::getenv("STARLIGHT_Q3_REGFED");
    return v != nullptr && v[0] == '1';
}

struct Q3I8ActMemo {
    const std::uint16_t* ptr = nullptr;
    int t = 0;
    int k = 0;
};
inline Q3I8ActMemo& q3_i8_act_memo() {
    static Q3I8ActMemo memo;
    return memo;
}

__device__ __forceinline__ float q3_dec_bf16_to_float(std::uint16_t x) {
    return __uint_as_float(static_cast<std::uint32_t>(x) << 16);
}

__device__ __forceinline__ std::uint16_t q3_dec_float_to_bf16_rne(float x) {
    std::uint32_t u = __float_as_uint(x);
    if ((u & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((u >> 16) | 0x0040U);
    }
    u += 0x7fffU + ((u >> 16) & 1U);
    return static_cast<std::uint16_t>(u >> 16);
}

__device__ __forceinline__ float q3_dec_silu(float x) {
    return x / (1.0f + expf(-x));
}

struct Q3ExpandedCodes {
    const std::uint8_t* ptr = nullptr;
    int fmt = 0;
};
struct Q3ExpandedRegistry {
    std::mutex mu;
    std::unordered_map<const void*, std::pair<const std::uint8_t*, int>> map;
};
inline Q3ExpandedRegistry& q3_expanded_registry() {
    static Q3ExpandedRegistry r;
    return r;
}
inline Q3ExpandedCodes q3_expanded_get(const void* packed_codes) {
    auto& r = q3_expanded_registry();
    std::lock_guard<std::mutex> lock(r.mu);
    auto it = r.map.find(packed_codes);
    return it == r.map.end() ? Q3ExpandedCodes{}
                             : Q3ExpandedCodes{it->second.first, it->second.second};
}
inline void q3_expanded_put(const void* packed_codes, const std::uint8_t* expanded,
                            int fmt) {
    auto& r = q3_expanded_registry();
    std::lock_guard<std::mutex> lock(r.mu);
    r.map[packed_codes] = {expanded, fmt};
}
inline int q3_dec_expand_mode() {
    const char* v = std::getenv("STARLIGHT_HIP_Q3_EXPAND_MODE");
    if (v == nullptr || v[0] == '\0') { return 0; }
    if (v[0] == 'n' || v[0] == '1') { return 1; }
    if (v[0] == 'f' || v[0] == '2') { return 2; }
    if (v[0] == 'a' || v[0] == '3') { return 3; }
    return 0;
}

inline int q3_dec_dwn() {
    const char* v = std::getenv("STARLIGHT_Q3_DWN");
    if (v != nullptr && v[0] == '8') { return 8; }
    return 4;
}

inline void q3_expand_nibble_host(const std::uint8_t* in, int n, int groups,
                                  std::uint8_t* out) {
    auto worker = [&](int row_lo, int row_hi) {
        for (int r = row_lo; r < row_hi; ++r) {
            for (int g = 0; g < groups; ++g) {
                const std::uint8_t* src = in + (static_cast<std::size_t>(r) * groups + g) * 24;
                std::uint8_t* dst = out + (static_cast<std::size_t>(r) * groups + g) * 32;
                for (int p = 0; p < 8; ++p) {
                    const unsigned v24 = (static_cast<unsigned>(src[p * 3 + 2]) << 16) |
                        (static_cast<unsigned>(src[p * 3 + 1]) << 8) |
                        static_cast<unsigned>(src[p * 3]);
                    for (int b = 0; b < 4; ++b) {
                        const unsigned lo = (v24 >> (b * 6)) & 7u;
                        const unsigned hi = (v24 >> (b * 6 + 3)) & 7u;
                        dst[p * 4 + b] = static_cast<std::uint8_t>(lo | (hi << 4));
                    }
                }
            }
        }
    };
    int nthreads = std::thread::hardware_concurrency();
    if (nthreads == 0) { nthreads = 8; }
    std::vector<std::thread> pool;
    const int chunk = (n + nthreads - 1) / nthreads;
    for (int t = 0; t < nthreads; ++t) {
        const int lo = t * chunk;
        const int hi = std::min(n, lo + chunk);
        if (lo >= hi) { break; }
        pool.emplace_back(worker, lo, hi);
    }
    for (auto& th : pool) { th.join(); }
}

inline bool q3_dec_expand_wanted() {
    const char* v = std::getenv("STARLIGHT_HIP_Q3_EXPAND");
    if (v != nullptr) { return v[0] != '0' && v[0] != '\0'; }
    return q3_dec_wanted();
}

template <int FMT>
__global__ void q3_dec_expand_nibble_kernel(const std::uint8_t* __restrict__ in,
                                            const std::uint8_t* __restrict__ scales,
                                            std::uint8_t* __restrict__ out, int groups)
{
    const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::size_t NIg = static_cast<std::size_t>(kQ3DecNI) * groups;
    const bool is_up = idx >= NIg;
    const std::size_t local = is_up ? idx - NIg : idx;
    const std::uint8_t* src = in + idx * kQ3DecCodeBytes;
    const std::uint8_t* sc = scales + idx * 2;
    const float scale = __half2float(__ushort_as_half(
        static_cast<std::uint16_t>(sc[0]) | (static_cast<std::uint16_t>(sc[1]) << 8)));
    if (FMT == 3) {
        std::uint8_t* dst = out + (is_up ? NIg * 32 : 0) + local * 32;
        const U32x4 c0 = *reinterpret_cast<const U32x4*>(src);
        const uint2 c1 = *reinterpret_cast<const uint2*>(src + 16);
        *reinterpret_cast<U32x4*>(dst) = c0;
        *reinterpret_cast<uint2*>(dst + 16) = c1;
        *reinterpret_cast<uint2*>(dst + 24) = make_uint2(0u, 0u);
        return;
    }
    if (FMT == 2) {
        std::uint8_t* dst = out + (is_up ? NIg * 64 : 0) + local * 64;
        unsigned t0 = 0, t1 = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned pk = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(c) * scale, static_cast<float>(c - 4) * scale, 0, false);
            t0 |= (pk & 0xffu) << (8 * c);
            t1 |= ((pk >> 8) & 0xffu) << (8 * c);
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const unsigned v24 = (static_cast<unsigned>(src[p * 3 + 2]) << 16) |
                (static_cast<unsigned>(src[p * 3 + 1]) << 8) |
                static_cast<unsigned>(src[p * 3]);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const unsigned q = (v24 >> (b * 3)) & 7u;
                dst[p * 8 + b] =
                    static_cast<std::uint8_t>((q < 4u ? t0 : t1) >> (8 * (q & 3u)));
            }
        }
        return;
    }
    std::uint8_t* dst = out + (is_up ? NIg * 32 : 0) + local * 32;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned v24 = (static_cast<unsigned>(src[p * 3 + 2]) << 16) |
            (static_cast<unsigned>(src[p * 3 + 1]) << 8) |
            static_cast<unsigned>(src[p * 3]);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const unsigned lo = (v24 >> (b * 6)) & 7u;
            const unsigned hi = (v24 >> (b * 6 + 3)) & 7u;
            dst[p * 4 + b] = static_cast<std::uint8_t>(lo | (hi << 4));
        }
    }
}

inline void q3_dec_expand_at_load(const void* packed_codes, const void* scales,
                                  std::size_t n, std::size_t k) {
    const int mode = q3_dec_expand_mode();
    if (mode == 0 || !q3_dec_expand_wanted()) { return; }
    if (k % 64 != 0 || n == 0) { return; }
    if (q3_expanded_get(packed_codes).ptr != nullptr) { return; }
    static int expanded_count = 0;
    static int probe_calls = 0;
    const bool log_bails = probe_calls < 8;
    ++probe_calls;
    if (expanded_count >= 2) {
        if (log_bails) {
            std::fprintf(stderr, "[q3-decode] expand bail: count cap (n=%zu)\n", n);
            std::fflush(stderr);
        }
        return;
    }
    const std::size_t groups = k / 64;
    const std::size_t group_bytes = mode == 2 ? 64 : 32;
    {
        std::size_t free_b = 0, total_b = 0;
        if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) {
            if (log_bails) {
                std::fprintf(stderr, "[q3-decode] expand bail: hipMemGetInfo failed\n");
                std::fflush(stderr);
            }
            return;
        }
        const std::size_t need = n * groups * group_bytes;
        if (free_b < need + (static_cast<std::size_t>(768) << 20)) {
            if (log_bails) {
                std::fprintf(stderr,
                             "[q3-decode] expand bail: vram free=%zu need=%zu+768MiB\n", free_b,
                             need);
                std::fflush(stderr);
            }
            return;
        }
    }
    const std::size_t expanded_bytes = n * groups * group_bytes;
    const std::size_t total_groups = n * groups;
    std::uint8_t* dev = nullptr;
    if (hipMalloc(&dev, expanded_bytes) != hipSuccess) {
        if (log_bails) {
            std::fprintf(stderr, "[q3-decode] expand bail: hipMalloc %zu MB failed\n",
                         expanded_bytes >> 20);
            std::fflush(stderr);
        }
        return;
    }
    const int block = 256;
    const unsigned grid = static_cast<unsigned>((total_groups + block - 1) / block);
    if (mode == 2) {
        hipLaunchKernelGGL((q3_dec_expand_nibble_kernel<2>), dim3(grid), dim3(block), 0, 0,
                           static_cast<const std::uint8_t*>(packed_codes),
                           static_cast<const std::uint8_t*>(scales), dev,
                           static_cast<int>(groups));
    } else if (mode == 3) {
        hipLaunchKernelGGL((q3_dec_expand_nibble_kernel<3>), dim3(grid), dim3(block), 0, 0,
                           static_cast<const std::uint8_t*>(packed_codes),
                           static_cast<const std::uint8_t*>(scales), dev,
                           static_cast<int>(groups));
    } else {
        hipLaunchKernelGGL((q3_dec_expand_nibble_kernel<1>), dim3(grid), dim3(block), 0, 0,
                           static_cast<const std::uint8_t*>(packed_codes),
                           static_cast<const std::uint8_t*>(scales), dev,
                           static_cast<int>(groups));
    }
    if (hipGetLastError() != hipSuccess ||
        hipStreamSynchronize(nullptr) != hipSuccess) {
        (void)hipFree(dev);
        if (log_bails) {
            std::fprintf(stderr, "[q3-decode] expand bail: expand kernel failed\n");
            std::fflush(stderr);
        }
        return;
    }
    q3_expanded_put(packed_codes, dev, mode);
    ++expanded_count;
    std::fprintf(stderr, "[q3-decode] expanded codes %zu x %zu -> %zu MB fmt=%d (copy %d)\n",
                 n, k, expanded_bytes >> 20, mode, expanded_count);
    std::fflush(stderr);
}

struct Q3DecScratch {
    float* partials = nullptr;
    int* cnt = nullptr;
    std::int8_t* a_i8 = nullptr;
    float* a_i8_scales = nullptr;
    std::size_t cap_partials = 0;
    int cap_cnt = 0;
    std::size_t cap_a_i8 = 0;
};

inline Q3DecScratch& q3_dec_scratch() {
    static Q3DecScratch s;
    return s;
}

inline void q3_dec_ensure_scratch() {
    auto& s = q3_dec_scratch();
    const std::size_t need_p = static_cast<std::size_t>(2) * kQ3DecKs * kQ3DecMaxM *
        kQ3DecNI * sizeof(float);
    if (need_p > s.cap_partials) {
        retire_device_buffer(s.partials);
        s.partials = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.partials, need_p));
        s.cap_partials = need_p;
    }
    const int need_cnt = kQ3DecNI / (4 * 16);
    if (need_cnt > s.cap_cnt) {
        retire_device_buffer(s.cnt);
        s.cnt = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.cnt, static_cast<std::size_t>(need_cnt) * sizeof(int)));
        STARLIGHT_GPU_CHECK(
            hipMemset(s.cnt, 0, static_cast<std::size_t>(need_cnt) * sizeof(int)));
        s.cap_cnt = need_cnt;
    }
    const std::size_t need_ai8 =
        static_cast<std::size_t>(kQ3DecMaxM) * kQ3DecK * sizeof(std::int8_t) +
        kQ3DecMaxM * sizeof(float);
    if (need_ai8 > s.cap_a_i8) {
        retire_device_buffer(s.a_i8);
        s.a_i8 = nullptr;
        STARLIGHT_GPU_CHECK(hipMalloc(&s.a_i8, need_ai8));
        s.a_i8_scales = reinterpret_cast<float*>(s.a_i8 +
            static_cast<std::size_t>(kQ3DecMaxM) * kQ3DecK);
        s.cap_a_i8 = need_ai8;
    }
}

inline void q3_dec_prewarm() {
    q3_dec_ensure_scratch();
    mxfp4_fp8_ensure_act_scratch(static_cast<std::size_t>(32) * kQ3DecK,
                                 static_cast<std::size_t>(32) * sizeof(float));
}

template <int DWN, int DBK, int DKS, int DTM>
__global__ __launch_bounds__(DWN* 32) void q3_swiglu_dec_bf16_kernel(
    const std::uint16_t* __restrict__ x, const std::uint8_t* __restrict__ codes,
    const std::uint8_t* __restrict__ scales, std::uint16_t* __restrict__ out,
    float* __restrict__ partials, int* __restrict__ cnt, int M)
{
    constexpr int NI = kQ3DecNI;
    constexpr int K = kQ3DecK;
    constexpr int BND = DWN * 16;
    constexpr int DASTR = DBK + kQ3DecPad;
    constexpr int DWSTR = DBK + kQ3DecPad;
    constexpr int DNTHREADS = DWN * 32;
    constexpr int MTILES = kQ3DecMtile * DTM;
    __shared__ std::uint16_t sA[MTILES * DASTR];
    __shared__ std::uint16_t sGate[BND * DWSTR];
    __shared__ std::uint16_t sUp[BND * DWSTR];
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

    F32x8 gate_acc[DTM];
    F32x8 up_acc[DTM];
#pragma unroll
    for (int i = 0; i < DTM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            gate_acc[i][e] = 0.f;
            up_acc[i][e] = 0.f;
        }
    }

    auto stage_a = [&](int k0) {
        for (int off = 0; off < MTILES * DBK; off += DNTHREADS * 8) {
            const int idx = off + tid * 8;
            if (idx < MTILES * DBK) {
                const int r = idx / DBK;
                const int c = idx % DBK;
                const int rc = r < M - 1 ? r : M - 1;
                *reinterpret_cast<U32x4*>(&sA[r * DASTR + c]) =
                    *reinterpret_cast<const U32x4*>(
                        x + static_cast<std::int64_t>(rc) * K + k0 + c);
            }
        }
    };

    auto stage_w = [&](int k0) {
        const int r = tid >> 1;
        const int half = tid & 1;
        const int gn_raw = n0 + r;
        const int gn = gn_raw < NI - 1 ? gn_raw : NI - 1;
        const int g = k0 >> 6;
        const std::uint8_t* gc =
            codes + static_cast<std::size_t>(gn) * kQ3DecGroups * kQ3DecCodeBytes +
            static_cast<std::size_t>(g) * kQ3DecCodeBytes;
        const std::uint8_t* uc =
            gc + static_cast<std::size_t>(NI) * kQ3DecGroups * kQ3DecCodeBytes;
        const std::uint8_t* gs =
            scales + static_cast<std::size_t>(gn) * kQ3DecGroups * 2 + g * 2;
        const std::uint8_t* us = gs + static_cast<std::size_t>(NI) * kQ3DecGroups * 2;
        const float gscale = __half2float(__ushort_as_half(
            static_cast<std::uint16_t>(gs[0]) | (static_cast<std::uint16_t>(gs[1]) << 8)));
        const float uscale = __half2float(__ushort_as_half(
            static_cast<std::uint16_t>(us[0]) | (static_cast<std::uint16_t>(us[1]) << 8)));
        unsigned glut[4], ulut[4];
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int c0 = 2 * w;
            const int c1 = 2 * w + 1;
            const unsigned g0 = q3_dec_float_to_bf16_rne(
                static_cast<float>((c0 ^ 4) - 4) * gscale);
            const unsigned g1 = q3_dec_float_to_bf16_rne(
                static_cast<float>((c1 ^ 4) - 4) * gscale);
            const unsigned u0 = q3_dec_float_to_bf16_rne(
                static_cast<float>((c0 ^ 4) - 4) * uscale);
            const unsigned u1 = q3_dec_float_to_bf16_rne(
                static_cast<float>((c1 ^ 4) - 4) * uscale);
            glut[w] = g0 | (g1 << 16);
            ulut[w] = u0 | (u1 << 16);
        }
        std::uint16_t* dst_g = &sGate[r * DWSTR];
        std::uint16_t* dst_u = &sUp[r * DWSTR];
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int pb = half * 4 + p;
            const unsigned g24 =
                (static_cast<unsigned>(gc[pb * 3 + 2]) << 16) |
                (static_cast<unsigned>(gc[pb * 3 + 1]) << 8) |
                static_cast<unsigned>(gc[pb * 3]);
            const unsigned u24 =
                (static_cast<unsigned>(uc[pb * 3 + 2]) << 16) |
                (static_cast<unsigned>(uc[pb * 3 + 1]) << 8) |
                static_cast<unsigned>(uc[pb * 3]);
            const int j0 = half * 32 + p * 8;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const unsigned qg = (g24 >> (b * 3)) & 7u;
                const unsigned qu = (u24 >> (b * 3)) & 7u;
                dst_g[j0 + b] = static_cast<std::uint16_t>(glut[qg >> 1] >> (16 * (qg & 1u)));
                dst_u[j0 + b] = static_cast<std::uint16_t>(ulut[qu >> 1] >> (16 * (qu & 1u)));
            }
        }
    };

    auto mma_slab = [&]() {
        __syncthreads();
#pragma unroll
        for (int step = 0; step < DBK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Bf16x8 af[DTM];
            Bf16x8 gf, uf;
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                const std::uint16_t* pa = &sA[(i * 16 + col) * DASTR + kk];
#pragma unroll
                for (int e = 0; e < 8; ++e) { af[i][e] = static_cast<short>(pa[e]); }
            }
            const std::uint16_t* pg = &sGate[(wave * 16 + col) * DWSTR + kk];
            const std::uint16_t* pu = &sUp[(wave * 16 + col) * DWSTR + kk];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                gf[e] = static_cast<short>(pg[e]);
                uf[e] = static_cast<short>(pu[e]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                gate_acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    af[i], gf, gate_acc[i]);
                up_acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(
                    af[i], uf, up_acc[i]);
            }
#endif
        }
        __syncthreads();
    };

    for (int s = s_lo; s < s_hi; ++s) {
        const int k0 = s * DBK;
        stage_a(k0);
        stage_w(k0);
        mma_slab();
    }

    const int n = n0 + wave * 16 + col;
    if (n >= NI) { return; }

    if constexpr (DKS == 1) {
#pragma unroll
        for (int i = 0; i < DTM; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = i * 16 + kb8 + e;
                if (m < M) {
                    out[static_cast<std::size_t>(m) * NI + n] =
                        q3_dec_float_to_bf16_rne(
                            q3_dec_silu(gate_acc[i][e]) * up_acc[i][e]);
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
                partials[(static_cast<std::size_t>((0 * kQ3DecKs + ks) * M + m)) * NI + n] =
                    gate_acc[i][e];
                partials[(static_cast<std::size_t>((1 * kQ3DecKs + ks) * M + m)) * NI + n] =
                    up_acc[i][e];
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

    const int nhi = min(n0 + BND, NI);
    for (int nn = n0 + tid; nn < nhi; nn += DNTHREADS) {
        for (int m = 0; m < M; ++m) {
            float sg = 0.f;
            float su = 0.f;
            for (int k = 0; k < DKS; ++k) {
                sg += partials[static_cast<std::size_t>((0 * kQ3DecKs + k) * M + m) * NI + nn];
                su += partials[static_cast<std::size_t>((1 * kQ3DecKs + k) * M + m) * NI + nn];
            }
            out[static_cast<std::size_t>(m) * NI + nn] =
                q3_dec_float_to_bf16_rne(q3_dec_silu(sg) * su);
        }
    }
}

template <int DWN, int DBK, int DKS, int DTM, bool PAIRK>
__global__ __launch_bounds__(DWN* 32, 3) void q3_swiglu_dec_fp8_kernel(
    const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, float* __restrict__ partials, int* __restrict__ cnt,
    int M, const std::uint8_t* __restrict__ codes_x, int codes_fmt)
{
    constexpr int NI = kQ3DecNI;
    constexpr int K = kQ3DecK;
    constexpr int BND = DWN * 16;
    constexpr int DASTR = DBK + kQ3DecPad;
    constexpr int DWSTR = DBK + kQ3DecPad;
    constexpr int DWSTR_P = DBK + kQ3DecPad;
    constexpr int DASTR_P = DBK + kQ3DecPad;
    constexpr int DNTHREADS = DWN * 32;
    constexpr int MTILES = kQ3DecMtile * DTM;
    __shared__ std::uint8_t sA[2][MTILES * DASTR_P];
    __shared__ std::uint8_t sGate[BND * DWSTR_P];
    __shared__ std::uint8_t sUp[BND * DWSTR_P];
    __shared__ int s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int col = lane & 15;
    const int kb8 = (lane >> 4) * 8;
    constexpr bool pairk = PAIRK;
    constexpr int wstr = pairk ? DWSTR_P : DWSTR;
    constexpr int astr = pairk ? DASTR_P : DASTR;
    auto swz32 = [](int w) {
        return w < 8 ? w : (w < 16 ? w + 8 : (w < 24 ? w - 8 : w));
    };
    const int n0 = static_cast<int>(blockIdx.x) * BND;
    const int ks = static_cast<int>(blockIdx.z);

    const int slabs = (K + DBK - 1) / DBK;
    const int spb = (slabs + DKS - 1) / DKS;
    const int s_lo = ks * spb;
    const int s_hi = min(slabs, s_lo + spb);

    F32x8 gate_acc[DTM];
    F32x8 up_acc[DTM];
#pragma unroll
    for (int i = 0; i < DTM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            gate_acc[i][e] = 0.f;
            up_acc[i][e] = 0.f;
        }
    }

    auto stage_a = [&](int k0, int buf) {
        for (int off = 0; off < MTILES * DBK; off += DNTHREADS * 16) {
            const int idx = off + tid * 16;
            if (idx < MTILES * DBK) {
                const int r = idx / DBK;
                const int c = idx % DBK;
                const int rc = r < M - 1 ? r : M - 1;
                *reinterpret_cast<U32x4*>(&sA[buf][r * astr + c]) =
                    *reinterpret_cast<const U32x4*>(
                        a_fp8 + static_cast<std::int64_t>(rc) * K + k0 + c);
            }
        }
    };

    const bool use_perm = q3_dec_perm != 0;
    auto stage_w = [&](int k0) {
        const int r = tid >> 1;
        const int gh = tid & 1;
        const int gn_raw = n0 + r;
        const int gn = gn_raw < NI - 1 ? gn_raw : NI - 1;
        const int g = (k0 >> 6) + gh;
        const std::uint8_t* gc =
            codes + static_cast<std::size_t>(gn) * kQ3DecGroups * kQ3DecCodeBytes +
            static_cast<std::size_t>(g) * kQ3DecCodeBytes;
        const std::uint8_t* uc =
            gc + static_cast<std::size_t>(NI) * kQ3DecGroups * kQ3DecCodeBytes;
        const std::uint8_t* gs =
            scales + static_cast<std::size_t>(gn) * kQ3DecGroups * 2 + g * 2;
        const std::uint8_t* us = gs + static_cast<std::size_t>(NI) * kQ3DecGroups * 2;
        const float gscale = __half2float(__ushort_as_half(
            static_cast<std::uint16_t>(gs[0]) | (static_cast<std::uint16_t>(gs[1]) << 8)));
        const float uscale = __half2float(__ushort_as_half(
            static_cast<std::uint16_t>(us[0]) | (static_cast<std::uint16_t>(us[1]) << 8)));
        unsigned gt0 = 0, gt1 = 0, ut0 = 0, ut1 = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned pk = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(c) * gscale, static_cast<float>(c - 4) * gscale, 0, false);
            gt0 |= (pk & 0xffu) << (8 * c);
            gt1 |= ((pk >> 8) & 0xffu) << (8 * c);
            const unsigned upk = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(c) * uscale, static_cast<float>(c - 4) * uscale, 0, false);
            ut0 |= (upk & 0xffu) << (8 * c);
            ut1 |= ((upk >> 8) & 0xffu) << (8 * c);
        }
        std::uint8_t* dst_g = &sGate[r * DWSTR + gh * 64];
        std::uint8_t* dst_u = &sUp[r * DWSTR + gh * 64];
        if (codes_x != nullptr && codes_fmt == 2) {
            const std::uint8_t* gcx =
                codes_x + static_cast<std::size_t>(gn) * kQ3DecGroups * 64 +
                static_cast<std::size_t>(g) * 64;
            const std::uint8_t* ucx = gcx + static_cast<std::size_t>(NI) * kQ3DecGroups * 64;
            const U32x4 g0 = *reinterpret_cast<const U32x4*>(gcx);
            const U32x4 g1 = *reinterpret_cast<const U32x4*>(gcx + 16);
            const U32x4 g2 = *reinterpret_cast<const U32x4*>(gcx + 32);
            const U32x4 g3 = *reinterpret_cast<const U32x4*>(gcx + 48);
            const U32x4 u0 = *reinterpret_cast<const U32x4*>(ucx);
            const U32x4 u1 = *reinterpret_cast<const U32x4*>(ucx + 16);
            const U32x4 u2 = *reinterpret_cast<const U32x4*>(ucx + 32);
            const U32x4 u3 = *reinterpret_cast<const U32x4*>(ucx + 48);
            const U32x4 gv[4] = {g0, g1, g2, g3};
            const U32x4 uv[4] = {u0, u1, u2, u3};
#pragma unroll
            for (int w = 0; w < 4; ++w) {
                const unsigned* gw = reinterpret_cast<const unsigned*>(&gv[w]);
                const unsigned* uw = reinterpret_cast<const unsigned*>(&uv[w]);
#pragma unroll
                for (int b = 0; b < 4; ++b) {
                    dst_g[w * 16 + b * 4 + 0] = static_cast<std::uint8_t>(gw[b]);
                    dst_g[w * 16 + b * 4 + 1] = static_cast<std::uint8_t>(gw[b] >> 8);
                    dst_g[w * 16 + b * 4 + 2] = static_cast<std::uint8_t>(gw[b] >> 16);
                    dst_g[w * 16 + b * 4 + 3] = static_cast<std::uint8_t>(gw[b] >> 24);
                    dst_u[w * 16 + b * 4 + 0] = static_cast<std::uint8_t>(uw[b]);
                    dst_u[w * 16 + b * 4 + 1] = static_cast<std::uint8_t>(uw[b] >> 8);
                    dst_u[w * 16 + b * 4 + 2] = static_cast<std::uint8_t>(uw[b] >> 16);
                    dst_u[w * 16 + b * 4 + 3] = static_cast<std::uint8_t>(uw[b] >> 24);
                }
            }
            return;
        }
        if (codes_x != nullptr && codes_fmt == 1) {
            const std::uint8_t* gcx =
                codes_x + static_cast<std::size_t>(gn) * kQ3DecGroups * 32 +
                static_cast<std::size_t>(g) * 32;
            const std::uint8_t* ucx = gcx + static_cast<std::size_t>(NI) * kQ3DecGroups * 32;
            const U32x4 gw = *reinterpret_cast<const U32x4*>(gcx);
            const U32x4 uw = *reinterpret_cast<const U32x4*>(ucx);
            const unsigned* gw32 = reinterpret_cast<const unsigned*>(&gw);
            const unsigned* uw32 = reinterpret_cast<const unsigned*>(&uw);
#pragma unroll
            for (int b = 0; b < 32; ++b) {
                const unsigned gb = (gw32[b >> 2] >> (8 * (b & 3))) & 0xffu;
                const unsigned ub = (uw32[b >> 2] >> (8 * (b & 3))) & 0xffu;
                const unsigned qg0 = gb & 15u;
                const unsigned qg1 = gb >> 4;
                const unsigned qu0 = ub & 15u;
                const unsigned qu1 = ub >> 4;
                dst_g[2 * b] = static_cast<std::uint8_t>(
                    (qg0 < 4u ? gt0 : gt1) >> (8 * (qg0 & 3u)));
                dst_g[2 * b + 1] = static_cast<std::uint8_t>(
                    (qg1 < 4u ? gt0 : gt1) >> (8 * (qg1 & 3u)));
                dst_u[2 * b] = static_cast<std::uint8_t>(
                    (qu0 < 4u ? ut0 : ut1) >> (8 * (qu0 & 3u)));
                dst_u[2 * b + 1] = static_cast<std::uint8_t>(
                    (qu1 < 4u ? ut0 : ut1) >> (8 * (qu1 & 3u)));
            }
            return;
        }
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const unsigned g24 =
                (static_cast<unsigned>(gc[p * 3 + 2]) << 16) |
                (static_cast<unsigned>(gc[p * 3 + 1]) << 8) |
                static_cast<unsigned>(gc[p * 3]);
            const unsigned u24 =
                (static_cast<unsigned>(uc[p * 3 + 2]) << 16) |
                (static_cast<unsigned>(uc[p * 3 + 1]) << 8) |
                static_cast<unsigned>(uc[p * 3]);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const unsigned qg = (g24 >> (b * 3)) & 7u;
                const unsigned qu = (u24 >> (b * 3)) & 7u;
                dst_g[p * 8 + b] = static_cast<std::uint8_t>(
                    (qg < 4u ? gt0 : gt1) >> (8 * (qg & 3u)));
                dst_u[p * 8 + b] = static_cast<std::uint8_t>(
                    (qu < 4u ? ut0 : ut1) >> (8 * (qu & 3u)));
            }
        }
    };

    auto mma_slab = [&](int buf) {
        __syncthreads();
#pragma unroll
        for (int step = 0; step < DBK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[DTM];
            Fp8x8 gf, uf;
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                const std::uint8_t* pa = &sA[buf][(i * 16 + col) * DASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(pa);
                af[i][1] = *reinterpret_cast<const int*>(pa + 4);
            }
            const std::uint8_t* pg = &sGate[(wave * 16 + col) * DWSTR + kk];
            const std::uint8_t* pu = &sUp[(wave * 16 + col) * DWSTR + kk];
            gf[0] = *reinterpret_cast<const int*>(pg);
            gf[1] = *reinterpret_cast<const int*>(pg + 4);
            uf[0] = *reinterpret_cast<const int*>(pu);
            uf[1] = *reinterpret_cast<const int*>(pu + 4);
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                gate_acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    af[i], gf, gate_acc[i]);
                up_acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    af[i], uf, up_acc[i]);
            }
#endif
        }
    };

    struct Q3PackedSlab {
        unsigned g[6];
        unsigned u[6];
        unsigned sh;
        unsigned su;
    };
    const bool aligned3 = codes_x != nullptr && codes_fmt == 3;
    const std::uint8_t* code_base = aligned3 ? codes_x : codes;
    const std::size_t code_gstride = aligned3 ? 32 : static_cast<std::size_t>(kQ3DecCodeBytes);
    auto load_packed_slab = [&](int s) {
        Q3PackedSlab out{};
        const int r = tid >> 1;
        const int gh = tid & 1;
        const int gn_raw = n0 + r;
        const int gn = gn_raw < NI - 1 ? gn_raw : NI - 1;
        const int g = ((s * DBK) >> 6) + gh;
        const std::uint8_t* gc =
            code_base + static_cast<std::size_t>(gn) * kQ3DecGroups * code_gstride +
            static_cast<std::size_t>(g) * code_gstride;
        const std::uint8_t* uc =
            gc + static_cast<std::size_t>(NI) * kQ3DecGroups * code_gstride;
        const std::uint8_t* gs =
            scales + static_cast<std::size_t>(gn) * kQ3DecGroups * 2 + g * 2;
        const std::uint8_t* us = gs + static_cast<std::size_t>(NI) * kQ3DecGroups * 2;
        const U32x4 gv0 = *reinterpret_cast<const U32x4*>(gc);
        const uint2 gv1 = *reinterpret_cast<const uint2*>(gc + 16);
        const U32x4 uv0 = *reinterpret_cast<const U32x4*>(uc);
        const uint2 uv1 = *reinterpret_cast<const uint2*>(uc + 16);
        out.g[0] = gv0[0];
        out.g[1] = gv0[1];
        out.g[2] = gv0[2];
        out.g[3] = gv0[3];
        out.g[4] = gv1.x;
        out.g[5] = gv1.y;
        out.u[0] = uv0[0];
        out.u[1] = uv0[1];
        out.u[2] = uv0[2];
        out.u[3] = uv0[3];
        out.u[4] = uv1.x;
        out.u[5] = uv1.y;
        out.sh = static_cast<unsigned>(*reinterpret_cast<const std::uint16_t*>(gs));
        out.su = static_cast<unsigned>(*reinterpret_cast<const std::uint16_t*>(us));
        return out;
    };
    auto stage_w_packed = [&](const Q3PackedSlab& slab, unsigned sh, unsigned su) {
        const int r = tid >> 1;
        const int gh = tid & 1;
        const float gscale =
            __half2float(__ushort_as_half(static_cast<std::uint16_t>(sh & 0xffffu)));
        const float uscale =
            __half2float(__ushort_as_half(static_cast<std::uint16_t>(su & 0xffffu)));
        unsigned gt0 = 0, gt1 = 0, ut0 = 0, ut1 = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned pk = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(c) * gscale, static_cast<float>(c - 4) * gscale, 0, false);
            gt0 |= (pk & 0xffu) << (8 * c);
            gt1 |= ((pk >> 8) & 0xffu) << (8 * c);
            const unsigned upk = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(c) * uscale, static_cast<float>(c - 4) * uscale, 0, false);
            ut0 |= (upk & 0xffu) << (8 * c);
            ut1 |= ((upk >> 8) & 0xffu) << (8 * c);
        }
        const int wbase = r * wstr + gh * 64;
        auto swz_off = [&](int j) { return (j / 32) * 32 + swz32(j % 32); };
        std::uint8_t* dst_g = &sGate[wbase];
        std::uint8_t* dst_u = &sUp[wbase];
        const unsigned gw[6] = {slab.g[0], slab.g[1], slab.g[2], slab.g[3], slab.g[4], slab.g[5]};
        const unsigned uw[6] = {slab.u[0], slab.u[1], slab.u[2], slab.u[3], slab.u[4], slab.u[5]};
        if (use_perm) {
#pragma unroll
            for (int p = 0; p < 8; p += 2) {
                const unsigned g24a =
                    (((gw[(3 * p + 2) / 4] >> (((3 * p + 2) % 4) * 8)) & 0xffu) << 16) |
                    (((gw[(3 * p + 1) / 4] >> (((3 * p + 1) % 4) * 8)) & 0xffu) << 8) |
                    ((gw[(3 * p) / 4] >> (((3 * p) % 4) * 8)) & 0xffu);
                const unsigned u24a =
                    (((uw[(3 * p + 2) / 4] >> (((3 * p + 2) % 4) * 8)) & 0xffu) << 16) |
                    (((uw[(3 * p + 1) / 4] >> (((3 * p + 1) % 4) * 8)) & 0xffu) << 8) |
                    ((uw[(3 * p) / 4] >> (((3 * p) % 4) * 8)) & 0xffu);
                const unsigned sela =
                    (g24a & 7u) | (((g24a >> 3) & 7u) << 4) | (((g24a >> 6) & 7u) << 8) |
                    (((g24a >> 9) & 7u) << 12);
                const unsigned selua =
                    (u24a & 7u) | (((u24a >> 3) & 7u) << 4) | (((u24a >> 6) & 7u) << 8) |
                    (((u24a >> 9) & 7u) << 12);
                const unsigned out_ga = __builtin_amdgcn_perm(gt0, gt1, sela);
                const unsigned out_ua = __builtin_amdgcn_perm(ut0, ut1, selua);
                *reinterpret_cast<unsigned*>(dst_g + swz_off(gh * 64 + p * 8)) = out_ga;
                *reinterpret_cast<unsigned*>(dst_u + swz_off(gh * 64 + p * 8)) = out_ua;

                const int q = p + 1;
                const unsigned g24b =
                    (((gw[(3 * q + 2) / 4] >> (((3 * q + 2) % 4) * 8)) & 0xffu) << 16) |
                    (((gw[(3 * q + 1) / 4] >> (((3 * q + 1) % 4) * 8)) & 0xffu) << 8) |
                    ((gw[(3 * q) / 4] >> (((3 * q) % 4) * 8)) & 0xffu);
                const unsigned u24b =
                    (((uw[(3 * q + 2) / 4] >> (((3 * q + 2) % 4) * 8)) & 0xffu) << 16) |
                    (((uw[(3 * q + 1) / 4] >> (((3 * q + 1) % 4) * 8)) & 0xffu) << 8) |
                    ((uw[(3 * q) / 4] >> (((3 * q) % 4) * 8)) & 0xffu);
                const unsigned selb =
                    (g24b & 7u) | (((g24b >> 3) & 7u) << 4) | (((g24b >> 6) & 7u) << 8) |
                    (((g24b >> 9) & 7u) << 12);
                const unsigned selub =
                    (u24b & 7u) | (((u24b >> 3) & 7u) << 4) | (((u24b >> 6) & 7u) << 8) |
                    (((u24b >> 9) & 7u) << 12);
                const unsigned out_gb = __builtin_amdgcn_perm(gt0, gt1, selb);
                const unsigned out_ub = __builtin_amdgcn_perm(ut0, ut1, selub);
                *reinterpret_cast<unsigned*>(dst_g + swz_off(gh * 64 + q * 8)) = out_gb;
                *reinterpret_cast<unsigned*>(dst_u + swz_off(gh * 64 + q * 8)) = out_ub;
            }
            return;
        }
        auto get_u24 = [](const unsigned w[6], int p) {
            switch (p) {
                case 0: return w[0] & 0x00ffffffu;
                case 1: return __builtin_amdgcn_alignbyte(w[1], w[0], 3) & 0x00ffffffu;
                case 2: return __builtin_amdgcn_alignbyte(w[2], w[1], 2) & 0x00ffffffu;
                case 3: return __builtin_amdgcn_alignbyte(w[3], w[2], 1) & 0x00ffffffu;
                case 4: return w[3] & 0x00ffffffu;
                case 5: return __builtin_amdgcn_alignbyte(w[4], w[3], 3) & 0x00ffffffu;
                case 6: return __builtin_amdgcn_alignbyte(w[5], w[4], 2) & 0x00ffffffu;
                case 7: return (w[5] >> 8) & 0x00ffffffu;
                default: return 0u;
            }
        };
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const unsigned g24 = get_u24(gw, p);
            const unsigned u24 = get_u24(uw, p);
            if constexpr (!pairk) {
                auto make_sel = [](unsigned x) {
                    const unsigned t = (x & 0x03fu) | ((x & 0xfc0u) << 10);
                    return (t & 0x00070007u) | ((t & 0x00380038u) << 5);
                };
                const unsigned sel_g0 = make_sel(g24 & 0xfffu);
                const unsigned sel_g1 = make_sel(g24 >> 12);
                const unsigned sel_u0 = make_sel(u24 & 0xfffu);
                const unsigned sel_u1 = make_sel(u24 >> 12);

                const unsigned gp0 = __builtin_amdgcn_perm(gt1, gt0, sel_g0);
                const unsigned gp1 = __builtin_amdgcn_perm(gt1, gt0, sel_g1);
                const unsigned up0 = __builtin_amdgcn_perm(ut1, ut0, sel_u0);
                const unsigned up1 = __builtin_amdgcn_perm(ut1, ut0, sel_u1);

                *reinterpret_cast<uint2*>(dst_g + p * 8) = make_uint2(gp0, gp1);
                *reinterpret_cast<uint2*>(dst_u + p * 8) = make_uint2(up0, up1);
            } else {
#pragma unroll
                for (int b = 0; b < 8; ++b) {
                    const unsigned qg = (g24 >> (b * 3)) & 7u;
                    const unsigned qu = (u24 >> (b * 3)) & 7u;
                    const int so = swz_off(gh * 64 + p * 8 + b);
                    dst_g[so] = static_cast<std::uint8_t>(
                        (qg < 4u ? gt0 : gt1) >> (8 * (qg & 3u)));
                    dst_u[so] = static_cast<std::uint8_t>(
                        (qu < 4u ? ut0 : ut1) >> (8 * (qu & 3u)));
                }
            }
        }
    };

    if (codes_x == nullptr || aligned3) {
        const int r = tid >> 1;
        const int gh = tid & 1;
        const int gn_raw = n0 + r;
        const int gn = gn_raw < NI - 1 ? gn_raw : NI - 1;
        const std::uint8_t* gs_base = scales + static_cast<std::size_t>(gn) * kQ3DecGroups * 2;
        const std::uint8_t* us_base = gs_base + static_cast<std::size_t>(NI) * kQ3DecGroups * 2;
        const auto* gs16 = reinterpret_cast<const std::uint16_t*>(gs_base);
        const auto* us16 = reinterpret_cast<const std::uint16_t*>(us_base);
        constexpr int SPB = (slabs + DKS - 1) / DKS;
        unsigned sreg[SPB];
#pragma unroll
        for (int step = 0; step < SPB; ++step) {
            const int s = s_lo + step;
            if (s < s_hi) {
                const int g = ((s * DBK) >> 6) + gh;
                const unsigned sh = static_cast<unsigned>(gs16[g]);
                const unsigned su = static_cast<unsigned>(us16[g]);
                sreg[step] = sh | (su << 16);
            } else {
                sreg[step] = 0;
            }
        }

        auto get_scale = [&](int step) {
            if constexpr (SPB == 10) {
                switch (step) {
                    case 0: return sreg[0]; case 1: return sreg[1];
                    case 2: return sreg[2]; case 3: return sreg[3];
                    case 4: return sreg[4]; case 5: return sreg[5];
                    case 6: return sreg[6]; case 7: return sreg[7];
                    case 8: return sreg[8]; case 9: return sreg[9];
                    default: return 0u;
                }
            } else if constexpr (SPB == 20) {
                switch (step) {
                    case 0: return sreg[0]; case 1: return sreg[1];
                    case 2: return sreg[2]; case 3: return sreg[3];
                    case 4: return sreg[4]; case 5: return sreg[5];
                    case 6: return sreg[6]; case 7: return sreg[7];
                    case 8: return sreg[8]; case 9: return sreg[9];
                    case 10: return sreg[10]; case 11: return sreg[11];
                    case 12: return sreg[12]; case 13: return sreg[13];
                    case 14: return sreg[14]; case 15: return sreg[15];
                    case 16: return sreg[16]; case 17: return sreg[17];
                    case 18: return sreg[18]; case 19: return sreg[19];
                    default: return 0u;
                }
            } else {
                switch (step) {
                    case 0: return sreg[0]; case 1: return sreg[1]; case 2: return sreg[2]; case 3: return sreg[3];
                    case 4: return sreg[4]; case 5: return sreg[5]; case 6: return sreg[6]; case 7: return sreg[7];
                    case 8: return sreg[8]; case 9: return sreg[9]; case 10: return sreg[10]; case 11: return sreg[11];
                    case 12: return sreg[12]; case 13: return sreg[13]; case 14: return sreg[14]; case 15: return sreg[15];
                    case 16: return sreg[16]; case 17: return sreg[17]; case 18: return sreg[18]; case 19: return sreg[19];
                    case 20: return sreg[20]; case 21: return sreg[21]; case 22: return sreg[22]; case 23: return sreg[23];
                    case 24: return sreg[24]; case 25: return sreg[25]; case 26: return sreg[26]; case 27: return sreg[27];
                    case 28: return sreg[28]; case 29: return sreg[29]; case 30: return sreg[30]; case 31: return sreg[31];
                    case 32: return sreg[32]; case 33: return sreg[33]; case 34: return sreg[34]; case 35: return sreg[35];
                    case 36: return sreg[36]; case 37: return sreg[37]; case 38: return sreg[38]; case 39: return sreg[39];
                    default: return 0u;
                }
            }
        };

        Q3PackedSlab cur{};
        if (s_hi > s_lo) { cur = load_packed_slab(s_lo); }
        for (int s = s_lo; s < s_hi; ++s) {
            Q3PackedSlab nxt{};
            const bool have_next = (s + 1) < s_hi;
            if (have_next) { nxt = load_packed_slab(s + 1); }
            const int buf = (s - s_lo) & 1;
            stage_a(s * DBK, buf);
            const unsigned sc = get_scale(s - s_lo);
            stage_w_packed(cur, sc & 0xffffu, (sc >> 16) & 0xffffu);
            mma_slab(buf);
            if (have_next) { cur = nxt; }
        }
    } else {
        for (int s = s_lo; s < s_hi; ++s) {
            const int k0 = s * DBK;
            const int buf = (s - s_lo) & 1;
            stage_a(k0, buf);
            stage_w(k0);
            mma_slab(buf);
        }
    }

    const int n = n0 + wave * 16 + col;
    if (n >= NI) { return; }

    if constexpr (DKS == 1) {
#pragma unroll
        for (int i = 0; i < DTM; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = i * 16 + kb8 + e;
                if (m < M) {
                    const float g = gate_acc[i][e] * a_scales[m];
                    const float u = up_acc[i][e] * a_scales[m];
                    out[static_cast<std::size_t>(m) * NI + n] =
                        q3_dec_float_to_bf16_rne(q3_dec_silu(g) * u);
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
                partials[(static_cast<std::size_t>((0 * kQ3DecKs + ks) * M + m)) * NI + n] =
                    gate_acc[i][e];
                partials[(static_cast<std::size_t>((1 * kQ3DecKs + ks) * M + m)) * NI + n] =
                    up_acc[i][e];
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

    const int nhi = min(n0 + BND, NI);
    for (int nn = n0 + tid; nn < nhi; nn += DNTHREADS) {
        for (int m = 0; m < M; ++m) {
            float sg = 0.f;
            float su = 0.f;
            for (int k = 0; k < DKS; ++k) {
                sg += partials[static_cast<std::size_t>((0 * kQ3DecKs + k) * M + m) * NI + nn];
                su += partials[static_cast<std::size_t>((1 * kQ3DecKs + k) * M + m) * NI + nn];
            }
            sg *= a_scales[m];
            su *= a_scales[m];
            out[static_cast<std::size_t>(m) * NI + nn] =
                q3_dec_float_to_bf16_rne(q3_dec_silu(sg) * su);
        }
    }
}

template <int DWN, int DBK, int DKS, int DTM>
__global__ __launch_bounds__(DWN* 32) void q3_swiglu_dec_fp8_regfed_kernel(
    const std::uint8_t* __restrict__ a_fp8, const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, float* __restrict__ partials, int* __restrict__ cnt,
    int M, const std::uint8_t* __restrict__ codes_x, int codes_fmt)
{
    constexpr int NI = kQ3DecNI;
    constexpr int K = kQ3DecK;
    constexpr int BND = DWN * 16;
    constexpr int DASTR = DBK + kQ3DecPad;
    constexpr int DNTHREADS = DWN * 32;
    constexpr int MTILES = kQ3DecMtile * DTM;
    __shared__ std::uint8_t sA[MTILES * DASTR];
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

    F32x8 gate_acc[DTM];
    F32x8 up_acc[DTM];
#pragma unroll
    for (int i = 0; i < DTM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            gate_acc[i][e] = 0.f;
            up_acc[i][e] = 0.f;
        }
    }

    auto stage_a = [&](int k0) {
        for (int off = 0; off < MTILES * DBK; off += DNTHREADS * 16) {
            const int idx = off + tid * 16;
            if (idx < MTILES * DBK) {
                const int r_a = idx / DBK;
                const int c_a = idx % DBK;
                const int rc = r_a < M - 1 ? r_a : M - 1;
                *reinterpret_cast<U32x4*>(&sA[r_a * DASTR + c_a]) =
                    *reinterpret_cast<const U32x4*>(
                        a_fp8 + static_cast<std::int64_t>(rc) * K + k0 + c_a);
            }
        }
    };

    struct Q3PackedSlab {
        unsigned g[6];
        unsigned u[6];
        unsigned sh;
        unsigned su;
    };
    const bool aligned3 = codes_x != nullptr && codes_fmt == 3;
    const std::uint8_t* code_base = aligned3 ? codes_x : codes;
    const std::size_t code_gstride = aligned3 ? 32 : static_cast<std::size_t>(kQ3DecCodeBytes);

    auto load_packed_slab = [&](int s) {
        Q3PackedSlab out{};
        const int r = wave * 16 + (lane >> 1);
        const int gh = lane & 1;
        const int gn_raw = n0 + r;
        const int gn = gn_raw < NI - 1 ? gn_raw : NI - 1;
        const int g = ((s * DBK) >> 6) + gh;
        const std::uint8_t* gc =
            code_base + static_cast<std::size_t>(gn) * kQ3DecGroups * code_gstride +
            static_cast<std::size_t>(g) * code_gstride;
        const std::uint8_t* uc =
            gc + static_cast<std::size_t>(NI) * kQ3DecGroups * code_gstride;
        const std::uint8_t* gs =
            scales + static_cast<std::size_t>(gn) * kQ3DecGroups * 2 + g * 2;
        const std::uint8_t* us = gs + static_cast<std::size_t>(NI) * kQ3DecGroups * 2;
        const U32x4 gv0 = *reinterpret_cast<const U32x4*>(gc);
        const uint2 gv1 = *reinterpret_cast<const uint2*>(gc + 16);
        const U32x4 uv0 = *reinterpret_cast<const U32x4*>(uc);
        const uint2 uv1 = *reinterpret_cast<const uint2*>(uc + 16);
        out.g[0] = gv0[0]; out.g[1] = gv0[1]; out.g[2] = gv0[2];
        out.g[3] = gv0[3]; out.g[4] = gv1.x;  out.g[5] = gv1.y;
        out.u[0] = uv0[0]; out.u[1] = uv0[1]; out.u[2] = uv0[2];
        out.u[3] = uv0[3]; out.u[4] = uv1.x;  out.u[5] = uv1.y;
        out.sh = static_cast<unsigned>(gs[0]) | (static_cast<unsigned>(gs[1]) << 8);
        out.su = static_cast<unsigned>(us[0]) | (static_cast<unsigned>(us[1]) << 8);
        return out;
    };

    auto permute_slab = [&](const Q3PackedSlab& in) {
        const int src = (lane < 16) ? (2 * lane) : (2 * (lane - 16) + 1);
        Q3PackedSlab res;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            res.g[i] = __shfl(static_cast<int>(in.g[i]), src, 32);
            res.u[i] = __shfl(static_cast<int>(in.u[i]), src, 32);
        }
        const unsigned sc_in = (in.sh & 0xffffu) | ((in.su & 0xffffu) << 16);
        const unsigned sc_out = __shfl(static_cast<int>(sc_in), src, 32);
        res.sh = sc_out & 0xffffu;
        res.su = (sc_out >> 16) & 0xffffu;
        return res;
    };

    auto decode_slab_to_regs = [&](const Q3PackedSlab& slab, Fp8x8 wmma_g[8], Fp8x8 wmma_u[8]) {
        const float gscale =
            __half2float(__ushort_as_half(static_cast<std::uint16_t>(slab.sh & 0xffffu)));
        const float uscale =
            __half2float(__ushort_as_half(static_cast<std::uint16_t>(slab.su & 0xffffu)));
        unsigned gt0 = 0, gt1 = 0, ut0 = 0, ut1 = 0;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const unsigned pk = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(c) * gscale, static_cast<float>(c - 4) * gscale, 0, false);
            gt0 |= (pk & 0xffu) << (8 * c);
            gt1 |= ((pk >> 8) & 0xffu) << (8 * c);
            const unsigned upk = __builtin_amdgcn_cvt_pk_fp8_f32(
                static_cast<float>(c) * uscale, static_cast<float>(c - 4) * uscale, 0, false);
            ut0 |= (upk & 0xffu) << (8 * c);
            ut1 |= ((upk >> 8) & 0xffu) << (8 * c);
        }

        const unsigned gw[6] = {slab.g[0], slab.g[1], slab.g[2], slab.g[3], slab.g[4], slab.g[5]};
        const unsigned uw[6] = {slab.u[0], slab.u[1], slab.u[2], slab.u[3], slab.u[4], slab.u[5]};

        Fp8x8 chunk_g[8], chunk_u[8];
        auto get_u24 = [](const unsigned w[6], int p) {
            switch (p) {
                case 0: return w[0] & 0x00ffffffu;
                case 1: return __builtin_amdgcn_alignbyte(w[1], w[0], 3) & 0x00ffffffu;
                case 2: return __builtin_amdgcn_alignbyte(w[2], w[1], 2) & 0x00ffffffu;
                case 3: return __builtin_amdgcn_alignbyte(w[3], w[2], 1) & 0x00ffffffu;
                case 4: return w[3] & 0x00ffffffu;
                case 5: return __builtin_amdgcn_alignbyte(w[4], w[3], 3) & 0x00ffffffu;
                case 6: return __builtin_amdgcn_alignbyte(w[5], w[4], 2) & 0x00ffffffu;
                case 7: return (w[5] >> 8) & 0x00ffffffu;
                default: return 0u;
            }
        };

#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const unsigned g24 = get_u24(gw, p);
            const unsigned u24 = get_u24(uw, p);
            unsigned gp0 = 0, gp1 = 0, up0 = 0, up1 = 0;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const unsigned qg = (g24 >> (b * 3)) & 7u;
                const unsigned qu = (u24 >> (b * 3)) & 7u;
                const unsigned gb = (qg < 4u ? gt0 : gt1) >> (8 * (qg & 3u));
                const unsigned ub = (qu < 4u ? ut0 : ut1) >> (8 * (qu & 3u));
                if (b < 4) {
                    gp0 |= (gb & 0xffu) << (8 * b);
                    up0 |= (ub & 0xffu) << (8 * b);
                } else {
                    gp1 |= (gb & 0xffu) << (8 * (b - 4));
                    up1 |= (ub & 0xffu) << (8 * (b - 4));
                }
            }
            chunk_g[p][0] = gp0; chunk_g[p][1] = gp1;
            chunk_u[p][0] = up0; chunk_u[p][1] = up1;
        }

        Fp8x8 send_g[4], send_u[4];
        if (lane < 16) {
            send_g[0] = chunk_g[1]; send_g[1] = chunk_g[3];
            send_g[2] = chunk_g[5]; send_g[3] = chunk_g[7];
            send_u[0] = chunk_u[1]; send_u[1] = chunk_u[3];
            send_u[2] = chunk_u[5]; send_u[3] = chunk_u[7];
        } else {
            send_g[0] = chunk_g[0]; send_g[1] = chunk_g[2];
            send_g[2] = chunk_g[4]; send_g[3] = chunk_g[6];
            send_u[0] = chunk_u[0]; send_u[1] = chunk_u[2];
            send_u[2] = chunk_u[4]; send_u[3] = chunk_u[6];
        }

        Fp8x8 recv_g[4], recv_u[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            recv_g[i][0] = __shfl_xor(send_g[i][0], 16);
            recv_g[i][1] = __shfl_xor(send_g[i][1], 16);
            recv_u[i][0] = __shfl_xor(send_u[i][0], 16);
            recv_u[i][1] = __shfl_xor(send_u[i][1], 16);
        }

        if (lane < 16) {
            wmma_g[0] = chunk_g[0]; wmma_g[1] = chunk_g[2];
            wmma_g[2] = chunk_g[4]; wmma_g[3] = chunk_g[6];
            wmma_g[4] = recv_g[0];  wmma_g[5] = recv_g[1];
            wmma_g[6] = recv_g[2];  wmma_g[7] = recv_g[3];

            wmma_u[0] = chunk_u[0]; wmma_u[1] = chunk_u[2];
            wmma_u[2] = chunk_u[4]; wmma_u[3] = chunk_u[6];
            wmma_u[4] = recv_u[0];  wmma_u[5] = recv_u[1];
            wmma_u[6] = recv_u[2];  wmma_u[7] = recv_u[3];
        } else {
            wmma_g[0] = recv_g[0];  wmma_g[1] = recv_g[1];
            wmma_g[2] = recv_g[2];  wmma_g[3] = recv_g[3];
            wmma_g[4] = chunk_g[1]; wmma_g[5] = chunk_g[3];
            wmma_g[6] = chunk_g[5]; wmma_g[7] = chunk_g[7];

            wmma_u[0] = recv_u[0];  wmma_u[1] = recv_u[1];
            wmma_u[2] = recv_u[2];  wmma_u[3] = recv_u[3];
            wmma_u[4] = chunk_u[1]; wmma_u[5] = chunk_u[3];
            wmma_u[6] = chunk_u[5]; wmma_u[7] = chunk_u[7];
        }
    };

    auto mma_slab_regfed = [&](const Fp8x8 wmma_g[8], const Fp8x8 wmma_u[8]) {
        __syncthreads();
#pragma unroll
        for (int step = 0; step < DBK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[DTM];
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                const std::uint8_t* pa = &sA[(i * 16 + col) * DASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(pa);
                af[i][1] = *reinterpret_cast<const int*>(pa + 4);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                gate_acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    af[i], wmma_g[step], gate_acc[i]);
                up_acc[i] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(
                    af[i], wmma_u[step], up_acc[i]);
            }
#endif
        }
        __syncthreads();
    };

    Q3PackedSlab cur{};
    if (s_hi > s_lo) { cur = permute_slab(load_packed_slab(s_lo)); }
    for (int s = s_lo; s < s_hi; ++s) {
        Q3PackedSlab nxt{};
        const bool have_next = (s + 1) < s_hi;
        if (have_next) { nxt = load_packed_slab(s + 1); }
        stage_a(s * DBK);
        Fp8x8 wmma_g[8], wmma_u[8];
        decode_slab_to_regs(cur, wmma_g, wmma_u);
        mma_slab_regfed(wmma_g, wmma_u);
        if (have_next) { cur = permute_slab(nxt); }
    }

    const int n = n0 + wave * 16 + col;
    if (n >= NI) { return; }

    if constexpr (DKS == 1) {
#pragma unroll
        for (int i = 0; i < DTM; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = i * 16 + kb8 + e;
                if (m < M) {
                    const float g = gate_acc[i][e] * a_scales[m];
                    const float u = up_acc[i][e] * a_scales[m];
                    out[static_cast<std::size_t>(m) * NI + n] =
                        q3_dec_float_to_bf16_rne(q3_dec_silu(g) * u);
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
                partials[(static_cast<std::size_t>((0 * kQ3DecKs + ks) * M + m)) * NI + n] =
                    gate_acc[i][e];
                partials[(static_cast<std::size_t>((1 * kQ3DecKs + ks) * M + m)) * NI + n] =
                    up_acc[i][e];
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

    const int nhi = min(n0 + BND, NI);
    for (int nn = n0 + tid; nn < nhi; nn += DNTHREADS) {
        for (int m = 0; m < M; ++m) {
            float sg = 0.f;
            float su = 0.f;
            for (int k = 0; k < DKS; ++k) {
                sg += partials[static_cast<std::size_t>((0 * kQ3DecKs + k) * M + m) * NI + nn];
                su += partials[static_cast<std::size_t>((1 * kQ3DecKs + k) * M + m) * NI + nn];
            }
            sg *= a_scales[m];
            su *= a_scales[m];
            out[static_cast<std::size_t>(m) * NI + nn] =
                q3_dec_float_to_bf16_rne(q3_dec_silu(sg) * su);
        }
    }
}

template <int = 0>
__global__ void q3_i8_act_quant_kernel(const std::uint16_t* __restrict__ x,
                                       std::int8_t* __restrict__ a8,
                                       float* __restrict__ a8_scales, int tokens,
                                       int K)
{
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) { return; }
    const int tid = static_cast<int>(threadIdx.x);
    const std::uint16_t* row = x + static_cast<std::int64_t>(t) * K;
    float amax = 0.f;
    for (int k = tid; k < K; k += blockDim.x) {
        const float v = q3_dec_bf16_to_float(row[k]);
        const float av = v < 0.f ? -v : v;
        amax = av > amax ? av : amax;
    }
    __shared__ float smax[128];
    smax[tid] = amax;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            const float o = smax[tid + off];
            if (o > smax[tid]) { smax[tid] = o; }
        }
        __syncthreads();
    }
    const float scale = smax[0] > 0.f ? (smax[0] / 127.f) : 1.f;
    if (tid == 0) { a8_scales[t] = scale; }
    const float inv = 1.f / scale;
    std::int8_t* dst = a8 + static_cast<std::int64_t>(t) * K;
    for (int k = tid; k < K; k += blockDim.x) {
        const float q = q3_dec_bf16_to_float(row[k]) * inv;
        int qi = static_cast<int>(rintf(q));
        if (qi > 127) { qi = 127; }
        if (qi < -127) { qi = -127; }
        dst[k] = static_cast<std::int8_t>(qi);
    }
}

template <int DWN, int DBK, int DKS, int DTM>
__global__ __launch_bounds__(DWN* 32) void q3_swiglu_dec_i8_kernel(
    const std::int8_t* __restrict__ a_i8, const float* __restrict__ a_scales,
    const std::uint8_t* __restrict__ codes, const std::uint8_t* __restrict__ scales,
    std::uint16_t* __restrict__ out, float* __restrict__ partials, int* __restrict__ cnt,
    int M)
{
    constexpr int NI = kQ3DecNI;
    constexpr int K = kQ3DecK;
    constexpr int BND = DWN * 16;
    constexpr int DASTR = DBK + kQ3DecPad;
    constexpr int DWSTR = DBK + kQ3DecPad;
    constexpr int DNTHREADS = DWN * 32;
    constexpr int MTILES = kQ3DecMtile * DTM;
    __shared__ std::int8_t sA[MTILES * DASTR];
    __shared__ std::uint8_t sGate[BND * DWSTR];
    __shared__ std::uint8_t sUp[BND * DWSTR];
    __shared__ float sGS[BND][2];
    __shared__ float sUS[BND][2];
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

    F32x8 gate_acc[DTM];
    F32x8 up_acc[DTM];
    I32x8 iacc_gq[DTM];
    I32x8 iacc_gs[DTM];
    I32x8 iacc_uq[DTM];
    I32x8 iacc_us[DTM];
#pragma unroll
    for (int i = 0; i < DTM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            gate_acc[i][e] = 0.f;
            up_acc[i][e] = 0.f;
            iacc_gq[i][e] = 0;
            iacc_gs[i][e] = 0;
            iacc_uq[i][e] = 0;
            iacc_us[i][e] = 0;
        }
    }

    auto stage_a = [&](int k0) {
        for (int off = 0; off < MTILES * DBK; off += DNTHREADS * 16) {
            const int idx = off + tid * 16;
            if (idx < MTILES * DBK) {
                const int r = idx / DBK;
                const int c = idx % DBK;
                const int rc = r < M - 1 ? r : M - 1;
                *reinterpret_cast<U32x4*>(&sA[r * DASTR + c]) =
                    *reinterpret_cast<const U32x4*>(
                        a_i8 + static_cast<std::int64_t>(rc) * K + k0 + c);
            }
        }
    };

    struct Q3PackedSlab {
        unsigned g[6];
        unsigned u[6];
        unsigned sh;
        unsigned su;
    };
    auto load_packed_slab = [&](int s) {
        Q3PackedSlab out{};
        const int r = tid >> 1;
        const int gh = tid & 1;
        const int gn_raw = n0 + r;
        const int gn = gn_raw < NI - 1 ? gn_raw : NI - 1;
        const int g = ((s * DBK) >> 6) + gh;
        const std::uint8_t* gc =
            codes + static_cast<std::size_t>(gn) * kQ3DecGroups * kQ3DecCodeBytes +
            static_cast<std::size_t>(g) * kQ3DecCodeBytes;
        const std::uint8_t* uc =
            gc + static_cast<std::size_t>(NI) * kQ3DecGroups * kQ3DecCodeBytes;
        const std::uint8_t* gs =
            scales + static_cast<std::size_t>(gn) * kQ3DecGroups * 2 + g * 2;
        const std::uint8_t* us = gs + static_cast<std::size_t>(NI) * kQ3DecGroups * 2;
        const U32x4 gv0 = *reinterpret_cast<const U32x4*>(gc);
        const uint2 gv1 = *reinterpret_cast<const uint2*>(gc + 16);
        const U32x4 uv0 = *reinterpret_cast<const U32x4*>(uc);
        const uint2 uv1 = *reinterpret_cast<const uint2*>(uc + 16);
        out.g[0] = gv0[0];
        out.g[1] = gv0[1];
        out.g[2] = gv0[2];
        out.g[3] = gv0[3];
        out.g[4] = gv1.x;
        out.g[5] = gv1.y;
        out.u[0] = uv0[0];
        out.u[1] = uv0[1];
        out.u[2] = uv0[2];
        out.u[3] = uv0[3];
        out.u[4] = uv1.x;
        out.u[5] = uv1.y;
        out.sh = static_cast<unsigned>(gs[0]) | (static_cast<unsigned>(gs[1]) << 8);
        out.su = static_cast<unsigned>(us[0]) | (static_cast<unsigned>(us[1]) << 8);
        return out;
    };

    auto stage_w_i8 = [&](const Q3PackedSlab& slab) {
        const int r = tid >> 1;
        const int gh = tid & 1;
        sGS[r][gh] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(slab.sh & 0xffffu)));
        sUS[r][gh] = __half2float(__ushort_as_half(static_cast<std::uint16_t>(slab.su & 0xffffu)));
        std::uint8_t* dst_g = &sGate[r * DWSTR + gh * 64];
        std::uint8_t* dst_u = &sUp[r * DWSTR + gh * 64];
        const unsigned gw[6] = {slab.g[0], slab.g[1], slab.g[2], slab.g[3], slab.g[4], slab.g[5]};
        const unsigned uw[6] = {slab.u[0], slab.u[1], slab.u[2], slab.u[3], slab.u[4], slab.u[5]};
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            const unsigned g24 =
                (((gw[(3 * p + 2) / 4] >> (((3 * p + 2) % 4) * 8)) & 0xffu) << 16) |
                (((gw[(3 * p + 1) / 4] >> (((3 * p + 1) % 4) * 8)) & 0xffu) << 8) |
                ((gw[(3 * p) / 4] >> (((3 * p) % 4) * 8)) & 0xffu);
            const unsigned u24 =
                (((uw[(3 * p + 2) / 4] >> (((3 * p + 2) % 4) * 8)) & 0xffu) << 16) |
                (((uw[(3 * p + 1) / 4] >> (((3 * p + 1) % 4) * 8)) & 0xffu) << 8) |
                ((uw[(3 * p) / 4] >> (((3 * p) % 4) * 8)) & 0xffu);
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                dst_g[p * 8 + b] = static_cast<std::uint8_t>((g24 >> (b * 3)) & 7u);
                dst_u[p * 8 + b] = static_cast<std::uint8_t>((u24 >> (b * 3)) & 7u);
            }
        }
    };

    auto mma_slab_i8 = [&]() {
        __syncthreads();
#pragma unroll
        for (int step = 0; step < DBK / 16; ++step) {
            const int kk = step * 16 + kb8;
            Fp8x8 af[DTM];
            Fp8x8 gf, uf, gf_s, uf_s;
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                const std::int8_t* pa = &sA[(i * 16 + col) * DASTR + kk];
                af[i][0] = *reinterpret_cast<const int*>(pa);
                af[i][1] = *reinterpret_cast<const int*>(pa + 4);
            }
            const std::uint8_t* pg = &sGate[(wave * 16 + col) * DWSTR + kk];
            const std::uint8_t* pu = &sUp[(wave * 16 + col) * DWSTR + kk];
            gf[0] = *reinterpret_cast<const int*>(pg);
            gf[1] = *reinterpret_cast<const int*>(pg + 4);
            uf[0] = *reinterpret_cast<const int*>(pu);
            uf[1] = *reinterpret_cast<const int*>(pu + 4);
            gf_s[0] = gf[0] & 0x04040404;
            gf_s[1] = gf[1] & 0x04040404;
            uf_s[0] = uf[0] & 0x04040404;
            uf_s[1] = uf[1] & 0x04040404;
#if defined(__HIP_DEVICE_COMPILE__)
            __builtin_amdgcn_sched_barrier(0);
#pragma unroll
            for (int i = 0; i < DTM; ++i) {
                iacc_gq[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    false, af[i], false, gf, iacc_gq[i], false);
                iacc_gs[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    false, af[i], false, gf_s, iacc_gs[i], false);
                iacc_uq[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    false, af[i], false, uf, iacc_uq[i], false);
                iacc_us[i] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(
                    false, af[i], false, uf_s, iacc_us[i], false);
            }
#endif
            if ((step & 3) == 3) {
                const int gi = step >> 2;
                const int rl = wave * 16 + col;
                const float gs = sGS[rl][gi];
                const float us = sUS[rl][gi];
#pragma unroll
                for (int i = 0; i < DTM; ++i) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        gate_acc[i][e] = fmaf(
                            static_cast<float>(iacc_gq[i][e] - 2 * iacc_gs[i][e]), gs,
                            gate_acc[i][e]);
                        up_acc[i][e] = fmaf(
                            static_cast<float>(iacc_uq[i][e] - 2 * iacc_us[i][e]), us,
                            up_acc[i][e]);
                        iacc_gq[i][e] = 0;
                        iacc_gs[i][e] = 0;
                        iacc_uq[i][e] = 0;
                        iacc_us[i][e] = 0;
                    }
                }
            }
        }
        __syncthreads();
    };

    Q3PackedSlab cur{};
    if (s_hi > s_lo) { cur = load_packed_slab(s_lo); }
    for (int s = s_lo; s < s_hi; ++s) {
        Q3PackedSlab nxt{};
        const bool have_next = (s + 1) < s_hi;
        if (have_next) { nxt = load_packed_slab(s + 1); }
        stage_a(s * DBK);
        stage_w_i8(cur);
        mma_slab_i8();
        if (have_next) { cur = nxt; }
    }

    const int n = n0 + wave * 16 + col;
    if (n >= NI) { return; }

    if constexpr (DKS == 1) {
#pragma unroll
        for (int i = 0; i < DTM; ++i) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int m = i * 16 + kb8 + e;
                if (m < M) {
                    const float g = gate_acc[i][e] * a_scales[m];
                    const float u = up_acc[i][e] * a_scales[m];
                    out[static_cast<std::size_t>(m) * NI + n] =
                        q3_dec_float_to_bf16_rne(q3_dec_silu(g) * u);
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
                partials[(static_cast<std::size_t>((0 * kQ3DecKs + ks) * M + m)) * NI + n] =
                    gate_acc[i][e];
                partials[(static_cast<std::size_t>((1 * kQ3DecKs + ks) * M + m)) * NI + n] =
                    up_acc[i][e];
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

    const int nhi = min(n0 + BND, NI);
    for (int nn = n0 + tid; nn < nhi; nn += DNTHREADS) {
        for (int m = 0; m < M; ++m) {
            float sg = 0.f;
            float su = 0.f;
            for (int k = 0; k < DKS; ++k) {
                sg += partials[static_cast<std::size_t>((0 * kQ3DecKs + k) * M + m) * NI + nn];
                su += partials[static_cast<std::size_t>((1 * kQ3DecKs + k) * M + m) * NI + nn];
            }
            sg *= a_scales[m];
            su *= a_scales[m];
            out[static_cast<std::size_t>(m) * NI + nn] =
                q3_dec_float_to_bf16_rne(q3_dec_silu(sg) * su);
        }
    }
}

inline bool launch_q3_swiglu_decode(const std::uint16_t* x, const std::uint8_t* codes,
                                    const std::uint8_t* scales, std::uint16_t* out, int T,
                                    hipStream_t stream, int pairk_force = -1, int regfed_force = -1)
{
    if (!q3_dec_wanted()) { return false; }
    if (T <= 0 || T > kQ3DecMtile * 2) { return false; }
    const int dwn = q3_dec_dwn();
    if (dwn != 8 && dwn != 4) { return false; }
    if ((kQ3DecK % kQ3DecBDbk) != 0 || (kQ3DecNI % (dwn * 16)) != 0) { return false; }

    auto& scr = q3_dec_scratch();
    hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
    (void)hipStreamIsCapturing(stream, &cap);
    const std::size_t need_p =
        static_cast<std::size_t>(2) * kQ3DecKs * kQ3DecMaxM * kQ3DecNI * sizeof(float);
    if (scr.cap_partials < need_p) {
        if (cap != hipStreamCaptureStatusNone) { return false; }
        q3_dec_ensure_scratch();
    }

    const int blocks = kQ3DecNI / (dwn * 16);
    const int dtm = (T + 15) / 16;

    if (q3_dec_bf16_wanted()) {
        const int nblk = kQ3DecK / kQ3DecBDbk;
        const int dks = mxfp4_mxfp4_split_k(nblk, T);
        dim3 grid(static_cast<unsigned>(blocks), 1, static_cast<unsigned>(dks));
#define Q3_DECB_LAUNCH(DWN_, DTM_, DKS_)                                               \
    hipLaunchKernelGGL(                                                                \
        (q3_swiglu_dec_bf16_kernel<DWN_, kQ3DecBDbk, DKS_, DTM_>), grid,               \
        dim3(DWN_ * 32), 0, stream, x, codes, scales, out, scr.partials, scr.cnt, T)
#define Q3_DECB_SEL(DTM_, DKS_)                                                        \
    do {                                                                               \
        if (dwn == 4) { Q3_DECB_LAUNCH(4, DTM_, DKS_); }                               \
        else { Q3_DECB_LAUNCH(8, DTM_, DKS_); }                                        \
    } while (0)
        if (dtm == 1) {
            if (dks == 1) { Q3_DECB_SEL(1, 1); }
            else if (dks == 2) { Q3_DECB_SEL(1, 2); }
            else { Q3_DECB_SEL(1, 4); }
        } else {
            if (dks == 1) { Q3_DECB_SEL(2, 1); }
            else if (dks == 2) { Q3_DECB_SEL(2, 2); }
            else { Q3_DECB_SEL(2, 4); }
        }
#undef Q3_DECB_SEL
#undef Q3_DECB_LAUNCH
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return true;
    }

    if (q3_dec_i8_wanted()) {
        const std::size_t need_ai8 =
            static_cast<std::size_t>(kQ3DecMaxM) * kQ3DecK + kQ3DecMaxM * sizeof(float);
        auto& scr8 = q3_dec_scratch();
        if (scr8.cap_a_i8 < need_ai8) {
            hipStreamCaptureStatus cap8 = hipStreamCaptureStatusNone;
            (void)hipStreamIsCapturing(stream, &cap8);
            if (cap8 != hipStreamCaptureStatusNone) { return false; }
            q3_dec_ensure_scratch();
        }
        auto& memo8 = q3_i8_act_memo();
        if (!(memo8.ptr == x && memo8.t == T && memo8.k == kQ3DecK)) {
            hipLaunchKernelGGL((q3_i8_act_quant_kernel<0>), dim3(static_cast<unsigned>(T)),
                               dim3(128), 0, stream, x, scr8.a_i8, scr8.a_i8_scales, T,
                               kQ3DecK);
            STARLIGHT_GPU_CHECK(hipGetLastError());
            memo8.ptr = x;
            memo8.t = T;
            memo8.k = kQ3DecK;
        }
        const int nblk8 = kQ3DecK / kQ3DecFDbk;
        const int dks8 = mxfp4_mxfp4_split_k(nblk8, T);
        dim3 grid8(static_cast<unsigned>(blocks), 1, static_cast<unsigned>(dks8));
#define Q3_DECI_LAUNCH(DWN_, DTM_, DKS_)                                               \
    hipLaunchKernelGGL(                                                                \
        (q3_swiglu_dec_i8_kernel<DWN_, kQ3DecFDbk, DKS_, DTM_>), grid8,                \
        dim3(DWN_ * 32), 0, stream, scr8.a_i8, scr8.a_i8_scales, codes, scales, out,   \
        scr8.partials, scr8.cnt, T)
#define Q3_DECI_SEL(DTM_, DKS_)                                                        \
    do {                                                                               \
        if (dwn == 4) { Q3_DECI_LAUNCH(4, DTM_, DKS_); }                               \
        else { Q3_DECI_LAUNCH(8, DTM_, DKS_); }                                        \
    } while (0)
        if (dtm == 1) {
            if (dks8 == 1) { Q3_DECI_SEL(1, 1); }
            else if (dks8 == 2) { Q3_DECI_SEL(1, 2); }
            else { Q3_DECI_SEL(1, 4); }
        } else {
            if (dks8 == 1) { Q3_DECI_SEL(2, 1); }
            else if (dks8 == 2) { Q3_DECI_SEL(2, 2); }
            else { Q3_DECI_SEL(2, 4); }
        }
#undef Q3_DECI_SEL
#undef Q3_DECI_LAUNCH
        STARLIGHT_GPU_CHECK(hipGetLastError());
        return true;
    }

    auto& act = mxfp4_act_quant_memo(x, T, kQ3DecK, stream);

    static bool perm_set = false;
    static bool pairk_static = false;
    if (!perm_set) {
        const char* pv = std::getenv("STARLIGHT_Q3_PERM");
        const int perm_env = (pv != nullptr && pv[0] == '1') ? 1 : 0;
        STARLIGHT_GPU_CHECK(hipMemcpyToSymbol(HIP_SYMBOL(q3_dec_perm), &perm_env, sizeof(int)));
        const char* em = std::getenv("STARLIGHT_HIP_Q3_EXPAND_MODE");
        const bool expand_armed = em != nullptr && em[0] != '\0' && em[0] != '0';
        const char* kv = std::getenv("STARLIGHT_Q3_PAIRK");
        pairk_static = (kv != nullptr && kv[0] == '1' && !expand_armed);
        perm_set = true;
    }

    const int nblk = kQ3DecK / kQ3DecFDbk;
    const int dks = mxfp4_mxfp4_split_k(nblk, T);
    dim3 grid(static_cast<unsigned>(blocks), 1, static_cast<unsigned>(dks));
    const Q3ExpandedCodes xpd = q3_expanded_get(codes);
    const bool use_regfed = (regfed_force >= 0) ? (regfed_force != 0) : q3_dec_regfed_wanted();
    const bool use_pairk = (pairk_force >= 0) ? (pairk_force != 0) : pairk_static;

#define Q3_DECR_LAUNCH(DWN_, DTM_, DKS_)                                               \
    hipLaunchKernelGGL(                                                                \
        (q3_swiglu_dec_fp8_regfed_kernel<DWN_, kQ3DecFDbk, DKS_, DTM_>), grid,        \
        dim3(DWN_ * 32), 0, stream, act.a, act.scales, codes, scales, out,             \
        scr.partials, scr.cnt, T, xpd.ptr, xpd.fmt)
#define Q3_DECF_LAUNCH(DWN_, DTM_, DKS_)                                               \
    hipLaunchKernelGGL(                                                                \
        (q3_swiglu_dec_fp8_kernel<DWN_, kQ3DecFDbk, DKS_, DTM_, false>), grid,         \
        dim3(DWN_ * 32), 0, stream, act.a, act.scales, codes, scales, out,             \
        scr.partials, scr.cnt, T, xpd.ptr, xpd.fmt)
#define Q3_DECF_LAUNCH_P(DWN_, DTM_, DKS_)                                             \
    hipLaunchKernelGGL(                                                                \
        (q3_swiglu_dec_fp8_kernel<DWN_, kQ3DecFDbk, DKS_, DTM_, true>), grid,          \
        dim3(DWN_ * 32), 0, stream, act.a, act.scales, codes, scales, out,             \
        scr.partials, scr.cnt, T, xpd.ptr, xpd.fmt)
#define Q3_DECF_SEL(DTM_, DKS_)                                                        \
    do {                                                                               \
        if (use_regfed) {                                                              \
            if (dwn == 4) { Q3_DECR_LAUNCH(4, DTM_, DKS_); }                           \
            else { Q3_DECR_LAUNCH(8, DTM_, DKS_); }                                    \
        } else if (use_pairk) {                                                        \
            if (dwn == 4) { Q3_DECF_LAUNCH_P(4, DTM_, DKS_); }                         \
            else { Q3_DECF_LAUNCH_P(8, DTM_, DKS_); }                                  \
        } else {                                                                       \
            if (dwn == 4) { Q3_DECF_LAUNCH(4, DTM_, DKS_); }                           \
            else { Q3_DECF_LAUNCH(8, DTM_, DKS_); }                                    \
        }                                                                              \
    } while (0)
    if (dtm == 1) {
        if (dks == 1) { Q3_DECF_SEL(1, 1); }
        else if (dks == 2) { Q3_DECF_SEL(1, 2); }
        else { Q3_DECF_SEL(1, 4); }
    } else {
        if (dks == 1) { Q3_DECF_SEL(2, 1); }
        else if (dks == 2) { Q3_DECF_SEL(2, 2); }
        else { Q3_DECF_SEL(2, 4); }
    }
#undef Q3_DECF_SEL
#undef Q3_DECF_LAUNCH_P
#undef Q3_DECF_LAUNCH
#undef Q3_DECR_LAUNCH
    STARLIGHT_GPU_CHECK(hipGetLastError());
    return true;
}

}
