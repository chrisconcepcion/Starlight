#include "backend/hip/ops/qgemm_wmma.h"
#include "backend/hip/ops/q4_f16_cvt.h"
#include "backend/hip/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace starlight::hip_backend::ops {

template <int F, int kAsBlocks = 1>
__global__ void qgemm_wmma_t16_w_kernel(
    const std::uint8_t* __restrict__ qdata, const std::uint8_t* __restrict__ qhigh,
    const std::uint16_t* __restrict__ scales, const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ out, int n, int k, int tokens, int groups_per_row, int vec_store);

namespace {

constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBM_OCC = 128;
constexpr int kBN_OCC = 64;
constexpr int kBM16 = 64;
constexpr int kBN16 = 16;
constexpr int kBK = 64;
constexpr int kLds = 72;
constexpr int kThreads = 256;
constexpr int kThreads_OCC = 256;
constexpr int kThreads16 = 128;

using Bf16x8 = short __attribute__((ext_vector_type(8)));
using F32x8 = float __attribute__((ext_vector_type(8)));

enum : int { kFmtQ4 = 4, kFmtQ5 = 5, kFmtQ6 = 6, kFmtW8 = 8 };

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
    uint4 c1;
    std::uint32_t h0;
    std::uint32_t h1;
    std::uint32_t scale;
    bool valid;
};

template <int F, bool kExact = false>
__device__ __forceinline__ ARegs load_a(const std::uint8_t* __restrict__ qdata,
                                        const std::uint8_t* __restrict__ qhigh,
                                        const std::uint16_t* __restrict__ scales, int grow, int n,
                                        int groups_per_row, int kt, int half) {
    ARegs r;
    r.c0 = make_uint4(0, 0, 0, 0);
    r.c1 = make_uint4(0, 0, 0, 0);
    r.h0 = 0;
    r.h1 = 0;
    r.scale = 0;
    r.valid = false;
    if constexpr (!kExact) {
        if (grow >= n) { return r; }
    }
    if constexpr (F == kFmtW8) {
        const int g = 2 * kt + half;
        if constexpr (!kExact) {
            if (g >= groups_per_row) { return r; }
        }
        const std::int64_t gi = static_cast<std::int64_t>(grow) * groups_per_row + g;
        const uint4* p = reinterpret_cast<const uint4*>(qdata + gi * 32);
        r.c0 = p[0];
        r.c1 = p[1];
        r.scale = scales[gi];
    } else {
        const std::int64_t gi = static_cast<std::int64_t>(grow) * groups_per_row + kt;
        r.c0 = *reinterpret_cast<const uint4*>(qdata + gi * 32 + half * 16);
        if constexpr (F == kFmtQ5) {
            r.h0 = *reinterpret_cast<const std::uint32_t*>(qhigh + gi * 8 + half * 4);
        } else if constexpr (F == kFmtQ6) {
            const uint2 hv = *reinterpret_cast<const uint2*>(qhigh + gi * 16 + half * 8);
            r.h0 = hv.x;
            r.h1 = hv.y;
        }
        r.scale = scales[gi];
    }
    r.valid = true;
    return r;
}

template <int F, bool kExact = false>
__device__ __forceinline__ void decode_store_a(const ARegs& r, std::uint16_t* __restrict__ dst,
                                               int valid_elems) {
    const float scale = kExact ? half_bits_to_float(r.scale) : (r.valid ? half_bits_to_float(r.scale) : 0.0f);
    const std::uint32_t words[4] = {r.c0.x, r.c0.y, r.c0.z, r.c0.w};
    const std::uint32_t bytes_w8[8] = {r.c0.x, r.c0.y, r.c0.z, r.c0.w, r.c1.x, r.c1.y, r.c1.z, r.c1.w};
    std::uint32_t packed[16];
#pragma unroll
    for (int pair = 0; pair < 16; ++pair) {
        std::uint32_t bits[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = pair * 2 + i;
            int q;
            if constexpr (F == kFmtW8) {
                q = static_cast<int>(static_cast<std::int8_t>((bytes_w8[e >> 2] >> (8 * (e & 3))) & 0xffU));
            } else {
                const std::uint32_t nib = (words[e >> 3] >> (4 * (e & 7))) & 0xfU;
                if constexpr (F == kFmtQ4) {
                    q = (static_cast<int>(nib) ^ 8) - 8;
                } else if constexpr (F == kFmtQ5) {
                    const std::uint32_t hb = (r.h0 >> e) & 1U;
                    q = (static_cast<int>(nib | (hb << 4)) ^ 16) - 16;
                } else {
                    const std::uint32_t h2 = e < 16 ? ((r.h0 >> (2 * e)) & 3U) : ((r.h1 >> (2 * (e - 16))) & 3U);
                    q = (static_cast<int>(nib | (h2 << 4)) ^ 32) - 32;
                }
            }
            const float value = kExact ? (static_cast<float>(q) * scale)
                                       : ((r.valid && e < valid_elems) ? static_cast<float>(q) * scale : 0.0f);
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

template <int F, bool kExactK, int MinBlocks = 2>
__launch_bounds__(kThreads, MinBlocks) __global__ void qgemm_wmma_kernel(
    const std::uint8_t* __restrict__ qdata, const std::uint8_t* __restrict__ qhigh,
    const std::uint16_t* __restrict__ scales, const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ out, int n, int k, int tokens, int groups_per_row, int vec_store) {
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
    const bool full_t = (t0 + kBN <= tokens);

    const int a_row = tid >> 1;
    const int a_half = tid & 1;
    const int grow = r0 + a_row;
    const int b_chunk = tid & 7;
    const int b_tok0 = tid >> 3;

    const int nt = (k + kBK - 1) / kBK;

    ARegs ar = load_a<F, kExactK>(qdata, qhigh, scales, grow, n, groups_per_row, 0, a_half);
    uint4 br[4];
    auto load_b = [&](int kt) {
        const int kk = kt * kBK + b_chunk * 8;
        if constexpr (kExactK) {
            if (full_t) {
                const std::uint16_t* xb = x + static_cast<std::int64_t>(t0 + b_tok0) * k + kk;
                const std::int64_t stride32 = static_cast<std::int64_t>(32) * k;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    br[i] = *reinterpret_cast<const uint4*>(xb + i * stride32);
                }
                return;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int tok = t0 + b_tok0 + 32 * i;
            if constexpr (kExactK) {
                br[i] = (tok < tokens)
                            ? *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * k + kk)
                            : make_uint4(0, 0, 0, 0);
            } else {
                br[i] = (tok < tokens && kk < k)
                            ? *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * k + kk)
                            : make_uint4(0, 0, 0, 0);
            }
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
            if constexpr (kExactK) {
                decode_store_a<F, true>(ar, &As[a_row * kLds + a_half * 32], 32);
            } else {
                const int kbase = kt * kBK + a_half * 32;
                int valid = k - kbase;
                valid = valid < 0 ? 0 : (valid > 32 ? 32 : valid);
                decode_store_a<F, false>(ar, &As[a_row * kLds + a_half * 32], valid);
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                *reinterpret_cast<uint4*>(&Bs[(b_tok0 + 32 * i) * kLds + b_chunk * 8]) = br[i];
            }
        }
        __syncthreads();
        if (kt + 1 < nt) {
            ar = load_a<F, kExactK>(qdata, qhigh, scales, grow, n, groups_per_row, kt + 1, a_half);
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

#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tok = t0 + wt * 64 + j * 16 + lane16;
            const int row = r0 + wr * 32 + f * 16 + lane_half * 8;
            if (tok >= tokens) { continue; }
            std::uint32_t bits[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float value = acc[f][j][i];
                bits[i] = ((__float_as_uint(value) & 0x7fffffffU) > 0x7f800000U)
                              ? ((__float_as_uint(value) >> 16) | 0x0040U)
                              : f32_to_bf16_rne_bits(value);
            }
            std::uint16_t* o = out + static_cast<std::int64_t>(tok) * n + row;
            if constexpr (kExactK) {
                *reinterpret_cast<uint4*>(o) =
                    make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                               bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
            } else if (vec_store && row + 8 <= n) {
                *reinterpret_cast<uint4*>(o) =
                    make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                               bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (row + i < n) { o[i] = static_cast<std::uint16_t>(bits[i]); }
                }
            }
        }
    }
}

template <int F>
__launch_bounds__(kThreads, 2) __global__ void qgemm_wmma_areg_kernel(
    const std::uint8_t* __restrict__ qdata, const std::uint8_t* __restrict__ qhigh,
    const std::uint16_t* __restrict__ scales, const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ out, int n, int k, int tokens, int groups_per_row, int vec_store) {
    __shared__ __attribute__((aligned(16))) std::uint16_t Bs[kBN * kLds];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_half = lane >> 4;
    const int r0 = static_cast<int>(blockIdx.x) * kBM;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const bool full_t = (t0 + 64 <= tokens);

    const int a_row = r0 + wave * 16 + lane16;
    const int a_half = lane_half;

    const int b_chunk = tid & 7;
    const int b_tok0 = tid >> 3;

    const int nt = k / kBK;

    ARegs ar = load_a<F, true>(qdata, qhigh, scales, a_row, n, groups_per_row, 0, a_half);
    uint4 br[2];
    auto load_b = [&](int kt) {
        const int kk = kt * kBK + b_chunk * 8;
        if (full_t) {
            const std::uint16_t* xb = x + static_cast<std::int64_t>(t0 + b_tok0) * k + kk;
            const std::int64_t stride32 = static_cast<std::int64_t>(32) * k;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                br[i] = *reinterpret_cast<const uint4*>(xb + i * stride32);
            }
            return;
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tok = t0 + b_tok0 + 32 * i;
            br[i] = (tok < tokens)
                        ? *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * k + kk)
                        : make_uint4(0, 0, 0, 0);
        }
    };
    load_b(0);

    F32x8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) { acc[j] = F32x8{}; }

    for (int kt = 0; kt < nt; ++kt) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            *reinterpret_cast<uint4*>(&Bs[(b_tok0 + 32 * i) * kLds + b_chunk * 8]) = br[i];
        }
        __syncthreads();

        const float scale = ar.valid ? half_bits_to_float(ar.scale) : 0.0f;
        auto dec8 = [&](std::uint32_t w, std::uint32_t hbits, std::uint32_t& d0,
                        std::uint32_t& d1, std::uint32_t& d2, std::uint32_t& d3) {
            std::uint32_t pk[4];
#pragma unroll
            for (int pair = 0; pair < 4; ++pair) {
                std::uint32_t bits[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int e = pair * 2 + i;
                    const std::uint32_t nib = (w >> (4 * e)) & 0xfU;
                    int qv;
                    if constexpr (F == kFmtQ5) {
                        const std::uint32_t hb = (hbits >> e) & 1U;
                        qv = (static_cast<int>(nib | (hb << 4)) ^ 16) - 16;
                    } else {
                        qv = (static_cast<int>(nib) ^ 8) - 8;
                    }
                    bits[i] = f32_to_bf16_rne_bits(static_cast<float>(qv) * scale);
                }
                pk[pair] = bits[0] | (bits[1] << 16);
            }
            d0 = pk[0]; d1 = pk[1]; d2 = pk[2]; d3 = pk[3];
        };
        unsigned x0, x1, x2, x3, y0, y1, y2, y3, z0, z1, z2, z3, w0, w1, w2, w3;
        dec8(ar.c0.x, ar.h0, x0, x1, x2, x3);
        dec8(ar.c0.y, ar.h0 >> 8, y0, y1, y2, y3);
        dec8(ar.c0.z, ar.h0 >> 16, z0, z1, z2, z3);
        dec8(ar.c0.w, ar.h0 >> 24, w0, w1, w2, w3);
        const unsigned q0 = __shfl_sync(0xffffffffull, x0, lane ^ 16);
        const unsigned q1 = __shfl_sync(0xffffffffull, x1, lane ^ 16);
        const unsigned q2 = __shfl_sync(0xffffffffull, x2, lane ^ 16);
        const unsigned q3 = __shfl_sync(0xffffffffull, x3, lane ^ 16);
        const unsigned q4 = __shfl_sync(0xffffffffull, y0, lane ^ 16);
        const unsigned q5 = __shfl_sync(0xffffffffull, y1, lane ^ 16);
        const unsigned q6 = __shfl_sync(0xffffffffull, y2, lane ^ 16);
        const unsigned q7 = __shfl_sync(0xffffffffull, y3, lane ^ 16);
        const unsigned q8 = __shfl_sync(0xffffffffull, z0, lane ^ 16);
        const unsigned q9 = __shfl_sync(0xffffffffull, z1, lane ^ 16);
        const unsigned qa = __shfl_sync(0xffffffffull, z2, lane ^ 16);
        const unsigned qb = __shfl_sync(0xffffffffull, z3, lane ^ 16);
        const unsigned qc = __shfl_sync(0xffffffffull, w0, lane ^ 16);
        const unsigned qd = __shfl_sync(0xffffffffull, w1, lane ^ 16);
        const unsigned qe = __shfl_sync(0xffffffffull, w2, lane ^ 16);
        const unsigned qf = __shfl_sync(0xffffffffull, w3, lane ^ 16);

        if (kt + 1 < nt) {
            ar = load_a<F, true>(qdata, qhigh, scales, a_row, n, groups_per_row, kt + 1, a_half);
            load_b(kt + 1);
        }

        using s16x16 = short __attribute__((ext_vector_type(16)));
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            unsigned fw[8];
            if (ks == 0) {
                if (lane_half == 0) { fw[0]=x0; fw[1]=x1; fw[2]=x2; fw[3]=x3; fw[4]=y0; fw[5]=y1; fw[6]=y2; fw[7]=y3; }
                else                { fw[0]=q0; fw[1]=q1; fw[2]=q2; fw[3]=q3; fw[4]=q4; fw[5]=q5; fw[6]=q6; fw[7]=q7; }
            } else if (ks == 1) {
                if (lane_half == 0) { fw[0]=z0; fw[1]=z1; fw[2]=z2; fw[3]=z3; fw[4]=w0; fw[5]=w1; fw[6]=w2; fw[7]=w3; }
                else                { fw[0]=q8; fw[1]=q9; fw[2]=qa; fw[3]=qb; fw[4]=qc; fw[5]=qd; fw[6]=qe; fw[7]=qf; }
            } else if (ks == 2) {
                if (lane_half == 1) { fw[0]=x0; fw[1]=x1; fw[2]=x2; fw[3]=x3; fw[4]=y0; fw[5]=y1; fw[6]=y2; fw[7]=y3; }
                else                { fw[0]=q0; fw[1]=q1; fw[2]=q2; fw[3]=q3; fw[4]=q4; fw[5]=q5; fw[6]=q6; fw[7]=q7; }
            } else {
                if (lane_half == 1) { fw[0]=z0; fw[1]=z1; fw[2]=z2; fw[3]=z3; fw[4]=w0; fw[5]=w1; fw[6]=w2; fw[7]=w3; }
                else                { fw[0]=q8; fw[1]=q9; fw[2]=qa; fw[3]=qb; fw[4]=qc; fw[5]=qd; fw[6]=qe; fw[7]=qf; }
            }
            s16x16 a;
            __builtin_memcpy(&a, fw, 32);
            s16x16 b[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                b[j] = *reinterpret_cast<const s16x16*>(
                    &Bs[(j * 16 + lane16) * kLds + ks * 16]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b[j], acc[j]);
            }
        }
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        acc[j] = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(acc[j], lane_half != 0);
    }
#endif

#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tok = t0 + j * 16 + lane16;
        const int row = r0 + wave * 16 + lane_half * 8;
        if (tok >= tokens) { continue; }
        std::uint32_t bits[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float value = acc[j][i];
            bits[i] = ((__float_as_uint(value) & 0x7fffffffU) > 0x7f800000U)
                          ? ((__float_as_uint(value) >> 16) | 0x0040U)
                          : f32_to_bf16_rne_bits(value);
        }
        std::uint16_t* o = out + static_cast<std::int64_t>(tok) * n + row;
        *reinterpret_cast<uint4*>(o) =
            make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                       bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
    }
}

template <int F>
__device__ __forceinline__ void decode_store_a_f16(const ARegs& r, std::uint16_t* __restrict__ dst,
                                                   int valid_elems) {
    const __half2 s2 = __float2half2_rn(
        r.valid ? half_bits_to_float(r.scale) : 0.0f);
    const __half2 m2 = __float2half2_rn(F == kFmtQ5 ? 1040.0f : 1032.0f);
    const std::uint32_t words[4] = {r.c0.x, r.c0.y, r.c0.z, r.c0.w};
    const std::uint32_t hq = r.h0;
#pragma unroll
    for (int pair = 0; pair < 16; ++pair) {
        std::uint32_t bits[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int e = pair * 2 + i;
            std::uint32_t b;
            if constexpr (F == kFmtQ5) {
                b = ((words[e >> 3] >> (4 * (e & 7))) & 0xfU) | (((hq >> e) & 1U) << 4);
            } else if constexpr (F == kFmtQ4) {
                b = ((words[e >> 3] >> (4 * (e & 7))) & 0xfU) ^ 8U;
            } else {
                b = 0;
            }
            const bool live = r.valid && e < valid_elems;
            bits[i] = live ? (0x6400U | b) : 0x0000U;
        }
        const __half2 h = __builtin_bit_cast(__half2, bits[0] | (bits[1] << 16));
        const __half2 qs = __hmul2(__hsub2(h, m2), s2);
        *reinterpret_cast<std::uint32_t*>(dst + pair * 2) = __builtin_bit_cast(unsigned, qs);
    }
}

constexpr int kBM_W256 = 256;
constexpr int kBN_W256 = 32;

template <int F, bool kExactK>
__launch_bounds__(kThreads_OCC, 2) __global__ void qgemm_wmma_w256_kernel(
    const std::uint8_t* __restrict__ qdata, const std::uint8_t* __restrict__ qhigh,
    const std::uint16_t* __restrict__ scales, const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ out, int n, int k, int tokens, int groups_per_row, int vec_store) {
    __shared__ __attribute__((aligned(16))) std::uint16_t As[kBM_W256 * kLds];
    __shared__ __attribute__((aligned(16))) std::uint16_t Bs[kBN_W256 * kLds];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_half = lane >> 4;
    const int wr = wave;
    const int r0 = static_cast<int>(blockIdx.x) * kBM_W256;
    const int t0 = static_cast<int>(blockIdx.y) * kBN_W256;
    const bool full_t = (t0 + kBN_W256 <= tokens);

    const int a_row0 = tid >> 1;
    const int a_half = tid & 1;
    const int b_chunk = tid & 7;
    const int b_tok0 = tid >> 3;

    const int nt = k / kBK;

    ARegs ar[2] = {
        load_a<F, true>(qdata, qhigh, scales, r0 + a_row0, n, groups_per_row, 0, a_half),
        load_a<F, true>(qdata, qhigh, scales, r0 + a_row0 + 128, n, groups_per_row, 0, a_half)};
    uint4 br;
    auto load_b = [&](int kt) {
        const int kk = kt * kBK + b_chunk * 8;
        if (full_t) {
            br = *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t0 + b_tok0) * k + kk);
            return;
        }
        const int tok = t0 + b_tok0;
        br = (tok < tokens) ? *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * k + kk)
                            : make_uint4(0, 0, 0, 0);
    };
    load_b(0);

    F32x8 acc[2][2];
#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 2; ++j) { acc[f][j] = F32x8{}; }
    }

    for (int kt = 0; kt < nt; ++kt) {
        __syncthreads();
        {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                decode_store_a<F, true>(ar[r], &As[(a_row0 + r * 128) * kLds + a_half * 32], 32);
            }
            *reinterpret_cast<uint4*>(&Bs[b_tok0 * kLds + b_chunk * 8]) = br;
        }
        __syncthreads();
        if (kt + 1 < nt) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                ar[r] = load_a<F, true>(qdata, qhigh, scales, r0 + a_row0 + r * 128, n,
                                        groups_per_row, kt + 1, a_half);
            }
            load_b(kt + 1);
        }
#pragma unroll
        for (int ks = 0; ks < kBK / 16; ++ks) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            using s16x16 = short __attribute__((ext_vector_type(16)));
            s16x16 a[2];
            s16x16 b[2];
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                a[f] = *reinterpret_cast<const s16x16*>(
                    &As[(wr * 32 + f * 16 + lane16) * kLds + ks * 16]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                b[j] = *reinterpret_cast<const s16x16*>(
                    &Bs[(j * 16 + lane16) * kLds + ks * 16]);
            }
#pragma unroll
            for (int f = 0; f < 2; ++f) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    acc[f][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[f], b[j], acc[f][j]);
                }
            }
#else
            Bf16x8 a[2];
            Bf16x8 b[2];
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                a[f] = *reinterpret_cast<const Bf16x8*>(
                    &As[(wr * 32 + f * 16 + lane16) * kLds + ks * 16 + lane_half * 8]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                b[j] = *reinterpret_cast<const Bf16x8*>(
                    &Bs[(j * 16 + lane16) * kLds + ks * 16 + lane_half * 8]);
            }
#pragma unroll
            for (int f = 0; f < 2; ++f) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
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
        for (int j = 0; j < 2; ++j) {
            acc[f][j] = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(acc[f][j], lane_half != 0);
        }
    }
#endif

#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tok = t0 + j * 16 + lane16;
            const int row = r0 + wr * 32 + f * 16 + lane_half * 8;
            if (tok >= tokens) { continue; }
            std::uint32_t bits[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float value = acc[f][j][i];
                bits[i] = ((__float_as_uint(value) & 0x7fffffffU) > 0x7f800000U)
                              ? ((__float_as_uint(value) >> 16) | 0x0040U)
                              : f32_to_bf16_rne_bits(value);
            }
            std::uint16_t* o = out + static_cast<std::int64_t>(tok) * n + row;
            if constexpr (kExactK) {
                *reinterpret_cast<uint4*>(o) =
                    make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                               bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
            } else if (vec_store && row + 8 <= n) {
                *reinterpret_cast<uint4*>(o) =
                    make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                               bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (row + i < n) { o[i] = static_cast<std::uint16_t>(bits[i]); }
                }
            }
        }
    }
}

template <int F, bool kExactK, int MinBlocks = 2>
__launch_bounds__(kThreads16, MinBlocks) __global__ void qgemm_wmma_t16_kernel(
    const std::uint8_t* __restrict__ qdata, const std::uint8_t* __restrict__ qhigh,
    const std::uint16_t* __restrict__ scales, const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ out, int n, int k, int tokens, int groups_per_row, int vec_store) {
    __shared__ __attribute__((aligned(16))) std::uint16_t As[kBM16 * kLds];
    __shared__ __attribute__((aligned(16))) std::uint16_t Bs[kExactK ? 1 : (kBN16 * kLds)];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_half = lane >> 4;
    const int r0 = static_cast<int>(blockIdx.x) * kBM16;

    const int a_row = tid >> 1;
    const int a_half = tid & 1;
    const int grow = r0 + a_row;
    const int b_chunk = tid & 7;
    const int b_tok = tid >> 3;
    const bool tok_ok = (lane16 < tokens);
    const std::uint16_t* x_tok = x + static_cast<std::int64_t>(tok_ok ? lane16 : 0) * k;

    const int nt = (k + kBK - 1) / kBK;

    ARegs ar = load_a<F, kExactK>(qdata, qhigh, scales, grow, n, groups_per_row, 0, a_half);
    uint4 br{};
    auto load_b = [&](int kt) {
        if constexpr (!kExactK) {
            const int kk = kt * kBK + b_chunk * 8;
            br = (b_tok < tokens && kk < k)
                     ? *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(b_tok) * k + kk)
                     : make_uint4(0, 0, 0, 0);
        }
    };
    load_b(0);

    F32x8 acc = F32x8{};

    for (int kt = 0; kt < nt; ++kt) {
        if constexpr (kExactK) {
            __builtin_amdgcn_wave_barrier();
            decode_store_a<F, true>(ar, &As[a_row * kLds + a_half * 32], 32);
            __builtin_amdgcn_wave_barrier();
        } else {
            __syncthreads();
            const int kbase = kt * kBK + a_half * 32;
            int valid = k - kbase;
            valid = valid < 0 ? 0 : (valid > 32 ? 32 : valid);
            decode_store_a<F, false>(ar, &As[a_row * kLds + a_half * 32], valid);
            *reinterpret_cast<uint4*>(&Bs[b_tok * kLds + b_chunk * 8]) = br;
            __syncthreads();
        }
        if (kt + 1 < nt) {
            ar = load_a<F, kExactK>(qdata, qhigh, scales, grow, n, groups_per_row, kt + 1, a_half);
            load_b(kt + 1);
        }
#pragma unroll
        for (int ks = 0; ks < kBK / 16; ++ks) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            using s16x16 = short __attribute__((ext_vector_type(16)));
            const s16x16 a = *reinterpret_cast<const s16x16*>(
                &As[(wave * 16 + lane16) * kLds + ks * 16]);
            s16x16 b;
            if constexpr (kExactK) {
                b = tok_ok ? *reinterpret_cast<const s16x16*>(x_tok + kt * kBK + ks * 16) : s16x16{};
            } else {
                b = *reinterpret_cast<const s16x16*>(&Bs[lane16 * kLds + ks * 16]);
            }
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
#else
            const Bf16x8 a = *reinterpret_cast<const Bf16x8*>(
                &As[(wave * 16 + lane16) * kLds + ks * 16 + lane_half * 8]);
            Bf16x8 b;
            if constexpr (kExactK) {
                b = tok_ok ? *reinterpret_cast<const Bf16x8*>(x_tok + kt * kBK + ks * 16 + lane_half * 8) : Bf16x8{};
            } else {
                b = *reinterpret_cast<const Bf16x8*>(&Bs[lane16 * kLds + ks * 16 + lane_half * 8]);
            }
#if defined(__HIP_DEVICE_COMPILE__)
            acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
#endif
#endif
        }
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    acc = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(acc, lane_half != 0);
#endif

    const int tok = lane16;
    const int row = r0 + wave * 16 + lane_half * 8;
    if (tok < tokens) {
        std::uint32_t bits[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float value = acc[i];
            bits[i] = ((__float_as_uint(value) & 0x7fffffffU) > 0x7f800000U)
                          ? ((__float_as_uint(value) >> 16) | 0x0040U)
                          : f32_to_bf16_rne_bits(value);
        }
        std::uint16_t* o = out + static_cast<std::int64_t>(tok) * n + row;
        if constexpr (kExactK) {
            *reinterpret_cast<uint4*>(o) =
                make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                           bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
        } else if (vec_store && row + 8 <= n) {
            *reinterpret_cast<uint4*>(o) =
                make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                           bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (row + i < n) { o[i] = static_cast<std::uint16_t>(bits[i]); }
            }
        }
    }
}

template <int F, bool kExactK, bool kF16Ops = false>
__launch_bounds__(kThreads_OCC, 2) __global__ void qgemm_wmma_occ2_kernel(
    const std::uint8_t* __restrict__ qdata, const std::uint8_t* __restrict__ qhigh,
    const std::uint16_t* __restrict__ scales, const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ out, int n, int k, int tokens, int groups_per_row, int vec_store) {
    __shared__ __attribute__((aligned(16))) std::uint16_t As[kBM_OCC * kLds];
    __shared__ __attribute__((aligned(16))) std::uint16_t Bs[kBN_OCC * kLds];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_half = lane >> 4;
    const int wr = wave & 3;
    const int wt = wave >> 2;
    const int r0 = static_cast<int>(blockIdx.x) * kBM_OCC;
    const int t0 = static_cast<int>(blockIdx.y) * kBN_OCC;
    const bool full_t = (t0 + kBN_OCC <= tokens);

    const int a_row = tid >> 1;
    const int a_half = tid & 1;
    const int grow = r0 + a_row;
    const int b_chunk = tid & 7;
    const int b_tok0 = tid >> 3;

    const int nt = (k + kBK - 1) / kBK;

    ARegs ar = load_a<F, kExactK>(qdata, qhigh, scales, grow, n, groups_per_row, 0, a_half);
    uint4 br[2];
    auto load_b = [&](int kt) {
        const int kk = kt * kBK + b_chunk * 8;
        if constexpr (kExactK) {
            if (full_t) {
                const std::uint16_t* xb = x + static_cast<std::int64_t>(t0 + b_tok0) * k + kk;
                const std::int64_t stride32 = static_cast<std::int64_t>(32) * k;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    br[i] = *reinterpret_cast<const uint4*>(xb + i * stride32);
                }
                return;
            }
        }
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tok = t0 + b_tok0 + 32 * i;
            if constexpr (kExactK) {
                br[i] = (tok < tokens)
                            ? *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * k + kk)
                            : make_uint4(0, 0, 0, 0);
            } else {
                br[i] = (tok < tokens && kk < k)
                            ? *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * k + kk)
                            : make_uint4(0, 0, 0, 0);
            }
        }
    };
    load_b(0);

    F32x8 acc[2][2];
#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 2; ++j) { acc[f][j] = F32x8{}; }
    }

    for (int kt = 0; kt < nt; ++kt) {
        __syncthreads();
        {
            if constexpr (kF16Ops) {
                decode_store_a_f16<F>(ar, &As[a_row * kLds + a_half * 32], 32);
            } else if constexpr (kExactK) {
                decode_store_a<F, true>(ar, &As[a_row * kLds + a_half * 32], 32);
            } else {
                const int kbase = kt * kBK + a_half * 32;
                int valid = k - kbase;
                valid = valid < 0 ? 0 : (valid > 32 ? 32 : valid);
                decode_store_a<F, false>(ar, &As[a_row * kLds + a_half * 32], valid);
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                *reinterpret_cast<uint4*>(&Bs[(b_tok0 + 32 * i) * kLds + b_chunk * 8]) = br[i];
            }
        }
        __syncthreads();
        if (kt + 1 < nt) {
            ar = load_a<F, kExactK>(qdata, qhigh, scales, grow, n, groups_per_row, kt + 1, a_half);
            load_b(kt + 1);
        }
#pragma unroll
        for (int ks = 0; ks < kBK / 16; ++ks) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            using s16x16 = short __attribute__((ext_vector_type(16)));
            s16x16 a[2];
            s16x16 b[2];
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                a[f] = *reinterpret_cast<const s16x16*>(
                    &As[(wr * 32 + f * 16 + lane16) * kLds + ks * 16]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                b[j] = *reinterpret_cast<const s16x16*>(
                    &Bs[(wt * 32 + j * 16 + lane16) * kLds + ks * 16]);
            }
#pragma unroll
            for (int f = 0; f < 2; ++f) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    if constexpr (kF16Ops) {
                        using h16x16 = _Float16 __attribute__((ext_vector_type(16)));
                        acc[f][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                            __builtin_bit_cast(h16x16, a[f]), __builtin_bit_cast(h16x16, b[j]), acc[f][j]);
                    } else {
                        acc[f][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[f], b[j], acc[f][j]);
                    }
                }
            }
#else
            Bf16x8 a[2];
            Bf16x8 b[2];
#pragma unroll
            for (int f = 0; f < 2; ++f) {
                a[f] = *reinterpret_cast<const Bf16x8*>(
                    &As[(wr * 32 + f * 16 + lane16) * kLds + ks * 16 + lane_half * 8]);
            }
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                b[j] = *reinterpret_cast<const Bf16x8*>(
                    &Bs[(wt * 32 + j * 16 + lane16) * kLds + ks * 16 + lane_half * 8]);
            }
#pragma unroll
            for (int f = 0; f < 2; ++f) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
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
        for (int j = 0; j < 2; ++j) {
            acc[f][j] = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(acc[f][j], lane_half != 0);
        }
    }
#endif

#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int tok = t0 + wt * 32 + j * 16 + lane16;
            const int row = r0 + wr * 32 + f * 16 + lane_half * 8;
            if (tok >= tokens) { continue; }
            std::uint32_t bits[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float value = acc[f][j][i];
                bits[i] = ((__float_as_uint(value) & 0x7fffffffU) > 0x7f800000U)
                              ? ((__float_as_uint(value) >> 16) | 0x0040U)
                              : f32_to_bf16_rne_bits(value);
            }
            std::uint16_t* o = out + static_cast<std::int64_t>(tok) * n + row;
            if constexpr (kExactK) {
                *reinterpret_cast<uint4*>(o) =
                    make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                               bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
            } else if (vec_store && row + 8 <= n) {
                *reinterpret_cast<uint4*>(o) =
                    make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                               bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
            } else {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if (row + i < n) { o[i] = static_cast<std::uint16_t>(bits[i]); }
                }
            }
        }
    }
}

bool small_t_route_enabled() {
    const char* v = std::getenv("STARLIGHT_HIP_QGEMM_SMALL_T");
    return v == nullptr || v[0] != '0';
}

bool occ2_route_enabled(int tokens) {
    const char* v = std::getenv("STARLIGHT_HIP_QGEMM_OCC2");
    if (v != nullptr) {
        return v[0] != '0';
    }
#if defined(__GFX11__) || defined(STARLIGHT_GFX1100)
    static const int cap = [] {
        const char* c = std::getenv("STARLIGHT_HIP_QGEMM_OCC2_T");
        return (c != nullptr && std::atoi(c) > 0) ? std::atoi(c) : 384;
    }();
    return tokens <= cap;
#else
    return false;
#endif
}

bool aligned_to(const void* p, std::uintptr_t a) {
    return p != nullptr && (reinterpret_cast<std::uintptr_t>(p) & (a - 1)) == 0;
}

template <int F>
void launch(const Weight& w, const std::uint16_t* x, std::uint16_t* out, int tokens, int groups_per_row,
            hipStream_t stream) {
    if (const char* lg = std::getenv("STARLIGHT_QGEMM_ROUTE_LOG")) {
        static std::FILE* logf = [] { return std::fopen(getenv("STARLIGHT_QGEMM_ROUTE_LOG"), "a"); }();
        if (logf) std::fprintf(logf, "F=%d tokens=%d n=%d k=%d%s\n", F, tokens, w.n, w.k,
                               (std::getenv("STARLIGHT_HIP_QGEMM_SMALL_T") && std::getenv("STARLIGHT_HIP_QGEMM_SMALL_T")[0] == '0') ? " smallt=0" : "");
    }
    const int vec_store = (w.n % 8 == 0) ? 1 : 0;
    if (tokens <= kBN16 && small_t_route_enabled()) {
        const dim3 grid16(static_cast<unsigned>((w.n + kBM16 - 1) / kBM16), 1u);
        const bool exact_k16 = (w.k % kBK == 0) && (w.n % kBM16 == 0);
        const char* v_lb4 = std::getenv("STARLIGHT_HIP_QGEMM_T16_LB4");
        const int min_blocks = (v_lb4 != nullptr && v_lb4[0] == '1') ? 4 : 2;
        const char* v_wide = std::getenv("STARLIGHT_HIP_QGEMM_T16_WIDE");
        bool wide;
#if defined(STARLIGHT_GFX1100)
        wide = v_wide != nullptr && v_wide[0] == '1';
#else
        wide = v_wide == nullptr || v_wide[0] != '0';
#endif
        if constexpr (F == kFmtQ5) {
#if defined(STARLIGHT_GFX1100)
            static const bool wide_ab_gfx1100 = [] {
                const char* v = std::getenv("STARLIGHT_HIP_QGEMM_T16_WIDE");
                return v != nullptr && v[0] == '2';
            }();
            if (wide_ab_gfx1100 && (w.k % kBK == 0) && (w.n % kBM16 == 0) &&
                ((w.k / kBK) % 8 == 0)) {
#else
            if (wide && (w.k % kBK == 0) && (w.n % kBM16 == 0) &&
                ((w.k / kBK) % 8 == 0)) {
#endif
                const dim3 gridw(static_cast<unsigned>(w.n / kBM16), 1u);
                hipLaunchKernelGGL((qgemm_wmma_t16_w_kernel<F, 4>), gridw, dim3(kThreads16), 0, stream,
                                   static_cast<const std::uint8_t*>(w.qdata),
                                   static_cast<const std::uint8_t*>(w.qhigh),
                                   static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                                   groups_per_row, vec_store);
                STARLIGHT_HIP_CHECK(hipGetLastError());
                return;
            }
        }
        if (exact_k16) {
            if (min_blocks == 4) {
                hipLaunchKernelGGL((qgemm_wmma_t16_kernel<F, true, 4>), grid16, dim3(kThreads16), 0, stream,
                                   static_cast<const std::uint8_t*>(w.qdata),
                                   static_cast<const std::uint8_t*>(w.qhigh),
                                   static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                                   groups_per_row, vec_store);
            } else {
                hipLaunchKernelGGL((qgemm_wmma_t16_kernel<F, true>), grid16, dim3(kThreads16), 0, stream,
                                   static_cast<const std::uint8_t*>(w.qdata),
                                   static_cast<const std::uint8_t*>(w.qhigh),
                                   static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                                   groups_per_row, vec_store);
            }
        } else {
            hipLaunchKernelGGL((qgemm_wmma_t16_kernel<F, false>), grid16, dim3(kThreads16), 0, stream,
                               static_cast<const std::uint8_t*>(w.qdata),
                               static_cast<const std::uint8_t*>(w.qhigh),
                               static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                               groups_per_row, vec_store);
        }
        STARLIGHT_HIP_CHECK(hipGetLastError());
        return;
    }
#if defined(STARLIGHT_GFX1100)
    static const bool areg_env = [] {
        const char* v = std::getenv("STARLIGHT_HIP_QGEMM_AREG");
        return v != nullptr && v[0] == '1';
    }();
    if (areg_env && tokens > 16 && (w.n % kBM == 0) && (w.k % kBK == 0) &&
        (F == kFmtQ4 || F == kFmtQ5)) {
        const dim3 grid_areg(static_cast<unsigned>(w.n / kBM),
                             static_cast<unsigned>((tokens + 63) / 64));
        hipLaunchKernelGGL((qgemm_wmma_areg_kernel<F>), grid_areg, dim3(kThreads), 0, stream,
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint8_t*>(w.qhigh),
                           static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                           groups_per_row, vec_store);
        STARLIGHT_HIP_CHECK(hipGetLastError());
        return;
    }
#endif
    if (occ2_route_enabled(tokens)) {
        const dim3 grid_occ(static_cast<unsigned>((w.n + kBM_OCC - 1) / kBM_OCC),
                            static_cast<unsigned>((tokens + kBN_OCC - 1) / kBN_OCC));
        const bool exact_k_occ = (w.k % kBK == 0) && (w.n % kBM_OCC == 0);
#if defined(STARLIGHT_GFX1100)
        static const bool w256_env = [] {
            const char* v = std::getenv("STARLIGHT_HIP_QGEMM_W256");
            return v != nullptr && v[0] == '1';
        }();
        if (w256_env && exact_k_occ && (w.n % kBM_W256 == 0) && (w.k % kBK == 0)) {
            static const bool w256_announce = [] {
                std::fprintf(stderr, "[w256] 256x32 tile ENGAGED\n");
                return true;
            }();
            (void)w256_announce;
            const dim3 grid_w(static_cast<unsigned>(w.n / kBM_W256),
                              static_cast<unsigned>((tokens + kBN_W256 - 1) / kBN_W256));
            hipLaunchKernelGGL((qgemm_wmma_w256_kernel<F, true>), grid_w, dim3(kThreads_OCC), 0, stream,
                               static_cast<const std::uint8_t*>(w.qdata),
                               static_cast<const std::uint8_t*>(w.qhigh),
                               static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                               groups_per_row, vec_store);
            STARLIGHT_HIP_CHECK(hipGetLastError());
            return;
        }
        static const bool f16q_env = [] {
            const char* v = std::getenv("STARLIGHT_HIP_QGEMM_F16OPS");
            return v != nullptr && v[0] == '1';
        }();
        if (f16q_env && exact_k_occ && (F == kFmtQ4 || F == kFmtQ5) &&
            static_cast<std::int64_t>(tokens) * w.k <= (4 << 20)) {
            const std::int64_t elems = static_cast<std::int64_t>(tokens) * w.k;
            std::uint16_t* scratch =
                ::starlight::hip_backend::ops::q4_f16_scratch(elems * 2, stream);
            if (scratch != nullptr) {
                const unsigned cvt_blocks =
                    static_cast<unsigned>((elems + 2047) / 2048);
                hipLaunchKernelGGL((::starlight::hip_backend::ops::q4_cvt_bf16_f16_kernel),
                                   dim3(cvt_blocks), dim3(256), 0, stream, x, scratch, elems);
                STARLIGHT_HIP_CHECK(hipGetLastError());
                hipLaunchKernelGGL((qgemm_wmma_occ2_kernel<F, true, true>), grid_occ, dim3(kThreads_OCC), 0, stream,
                                   static_cast<const std::uint8_t*>(w.qdata),
                                   static_cast<const std::uint8_t*>(w.qhigh),
                                   static_cast<const std::uint16_t*>(w.scales),
                                   reinterpret_cast<const std::uint16_t*>(scratch), out, w.n, w.k, tokens,
                                   groups_per_row, vec_store);
                STARLIGHT_HIP_CHECK(hipGetLastError());
                return;
            }
        }
#endif
        if (exact_k_occ) {
            hipLaunchKernelGGL((qgemm_wmma_occ2_kernel<F, true>), grid_occ, dim3(kThreads_OCC), 0, stream,
                               static_cast<const std::uint8_t*>(w.qdata),
                               static_cast<const std::uint8_t*>(w.qhigh),
                               static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                               groups_per_row, vec_store);
        } else {
            hipLaunchKernelGGL((qgemm_wmma_occ2_kernel<F, false>), grid_occ, dim3(kThreads_OCC), 0, stream,
                               static_cast<const std::uint8_t*>(w.qdata),
                               static_cast<const std::uint8_t*>(w.qhigh),
                               static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                               groups_per_row, vec_store);
        }
        STARLIGHT_HIP_CHECK(hipGetLastError());
        return;
    }
    const dim3 grid(static_cast<unsigned>((w.n + kBM - 1) / kBM),
                    static_cast<unsigned>((tokens + kBN - 1) / kBN));
    const bool exact_k = (w.k % kBK == 0) && (w.n % kBM == 0);
    static const int lb_env = [] {
        const char* v = std::getenv("STARLIGHT_HIP_QGEMM_LB");
        const int n = v != nullptr ? std::atoi(v) : 2;
        return (n == 3 || n == 4) ? n : 2;
    }();
    if (exact_k) {
        if (lb_env == 3) {
            hipLaunchKernelGGL((qgemm_wmma_kernel<F, true, 3>), grid, dim3(kThreads), 0, stream,
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint8_t*>(w.qhigh),
                           static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                           groups_per_row, vec_store);
            STARLIGHT_HIP_CHECK(hipGetLastError());
            return;
        }
        if (lb_env == 4) {
            hipLaunchKernelGGL((qgemm_wmma_kernel<F, true, 4>), grid, dim3(kThreads), 0, stream,
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint8_t*>(w.qhigh),
                           static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                           groups_per_row, vec_store);
            STARLIGHT_HIP_CHECK(hipGetLastError());
            return;
        }
        hipLaunchKernelGGL((qgemm_wmma_kernel<F, true>), grid, dim3(kThreads), 0, stream,
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint8_t*>(w.qhigh),
                           static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                           groups_per_row, vec_store);
    } else {
        hipLaunchKernelGGL((qgemm_wmma_kernel<F, false>), grid, dim3(kThreads), 0, stream,
                           static_cast<const std::uint8_t*>(w.qdata),
                           static_cast<const std::uint8_t*>(w.qhigh),
                           static_cast<const std::uint16_t*>(w.scales), x, out, w.n, w.k, tokens,
                           groups_per_row, vec_store);
    }
    STARLIGHT_HIP_CHECK(hipGetLastError());
}

}


bool qgemm_wmma_supports(QType qtype) {
    return qtype == QType::Q4G64_F16S || qtype == QType::Q5G64_F16S || qtype == QType::Q6G64_F16S ||
           qtype == QType::W8G32_F16S;
}

void qgemm_wmma(const Weight& w, const void* x_bf16, void* out_bf16, int tokens, hipStream_t stream) {
    if (!qgemm_wmma_supports(w.qtype)) {
        throw std::invalid_argument("qgemm_wmma: qtype must be Q4G64 / Q5G64 / Q6G64 / W8G32");
    }
    if (tokens < 1) { throw std::invalid_argument("qgemm_wmma: T must be >= 1"); }
    if (w.n <= 0 || w.k <= 0 || (w.k % 8) != 0) {
        throw std::invalid_argument("qgemm_wmma: N > 0 and K > 0 with K % 8 == 0 required");
    }
    if (w.layout != QuantLayout::RowSplit || w.scale_dtype != DType::FP16 || w.qdata == nullptr ||
        w.scales == nullptr) {
        throw std::invalid_argument("qgemm_wmma: RowSplit layout with FP16 scales and non-null planes required");
    }
    const int group = w.qtype == QType::W8G32_F16S ? 32 : 64;
    if (static_cast<int>(w.group_size) != group && w.group != group) {
        throw std::invalid_argument("qgemm_wmma: group size does not match the format");
    }
    if ((w.qtype == QType::Q5G64_F16S || w.qtype == QType::Q6G64_F16S) && w.qhigh == nullptr) {
        throw std::invalid_argument("qgemm_wmma: Q5/Q6 need the high-bit plane");
    }
    if (!aligned_to(x_bf16, 16) || !aligned_to(out_bf16, 16)) {
        throw std::invalid_argument("qgemm_wmma: x/out must be 16-byte aligned");
    }
    const int padded_k = w.padded_shape[1] >= w.k ? w.padded_shape[1] : ((w.k + 127) / 128) * 128;
    if (padded_k % group != 0) {
        throw std::invalid_argument("qgemm_wmma: padded K is not a whole number of groups");
    }
    const int groups_per_row = padded_k / group;
    if (!aligned_to(w.qdata, 16) || !aligned_to(w.scales, 2) ||
        (w.qhigh != nullptr && !aligned_to(w.qhigh, 8))) {
        throw std::invalid_argument("qgemm_wmma: weight planes are not aligned (codes 16, high 8, scales 2)");
    }
    const auto* x = static_cast<const std::uint16_t*>(x_bf16);
    auto* out = static_cast<std::uint16_t*>(out_bf16);
    switch (w.qtype) {
    case QType::Q4G64_F16S: launch<kFmtQ4>(w, x, out, tokens, groups_per_row, stream); break;
    case QType::Q5G64_F16S: launch<kFmtQ5>(w, x, out, tokens, groups_per_row, stream); break;
    case QType::Q6G64_F16S: launch<kFmtQ6>(w, x, out, tokens, groups_per_row, stream); break;
    case QType::W8G32_F16S: launch<kFmtW8>(w, x, out, tokens, groups_per_row, stream); break;
    default: break;
    }
}

void qgemm_wmma_t16_attributes(int min_blocks, int* regs, int* local_bytes, int* shared_bytes) {
    hipFuncAttributes attr{};
    const void* k_ptr = min_blocks == 4
        ? reinterpret_cast<const void*>(qgemm_wmma_t16_kernel<kFmtQ5, true, 4>)
        : reinterpret_cast<const void*>(qgemm_wmma_t16_kernel<kFmtQ5, true>);
    if (hipFuncGetAttributes(&attr, k_ptr) != hipSuccess) {
        throw std::runtime_error("qgemm_wmma_t16_attributes: hipFuncGetAttributes failed");
    }
    if (regs) *regs = attr.numRegs;
    if (local_bytes) *local_bytes = static_cast<int>(attr.localSizeBytes);
    if (shared_bytes) *shared_bytes = static_cast<int>(attr.sharedSizeBytes);
}

namespace {
template <int F>
struct AWide {
    uint4 codes[8];
    std::uint32_t high[8];
    std::uint32_t sc[4];
    std::uint32_t valid;
};

template <int F>
__device__ __forceinline__ AWide<F> load_w(const std::uint8_t* __restrict__ qdata,
                                           const std::uint8_t* __restrict__ qhigh,
                                           const std::uint16_t* __restrict__ scales,
                                           int grow, int groups_per_row, int super_step, int part) {
    AWide<F> r;
    const int g0 = super_step * 8 + part * 4;
    const std::int64_t gi =
        static_cast<std::int64_t>(grow) * groups_per_row + g0;
    const uint4* p = reinterpret_cast<const uint4*>(qdata + gi * 32);
#pragma unroll
    for (int j = 0; j < 8; ++j) r.codes[j] = p[j];
    if constexpr (F == kFmtQ5) {
        const std::uint32_t* hp =
            reinterpret_cast<const std::uint32_t*>(qhigh + gi * 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) r.high[j] = hp[j];
    }
    const uint2 sp = *reinterpret_cast<const uint2*>(
        reinterpret_cast<const std::uint8_t*>(scales) + gi * 2);
    r.sc[0] = sp.x & 0xffffU;
    r.sc[1] = sp.x >> 16;
    r.sc[2] = sp.y & 0xffffU;
    r.sc[3] = sp.y >> 16;
    r.valid = 1;
    return r;
}
}

template <int F, int kAsBlocks>
__launch_bounds__(kThreads16, 2) __global__ void qgemm_wmma_t16_w_kernel(
    const std::uint8_t* __restrict__ qdata, const std::uint8_t* __restrict__ qhigh,
    const std::uint16_t* __restrict__ scales, const std::uint16_t* __restrict__ x,
    std::uint16_t* __restrict__ out, int n, int k, int tokens, int groups_per_row, int vec_store) {
    static_assert(kAsBlocks == 1 || kAsBlocks == 2 || kAsBlocks == 4, "batched-As arm");
    __shared__ __attribute__((aligned(16))) std::uint16_t As[kAsBlocks * kBM16 * kLds];

    const int tid = static_cast<int>(threadIdx.x);
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int lane16 = lane & 15;
    const int lane_half = lane >> 4;
    const int r0 = static_cast<int>(blockIdx.x) * kBM16;

    const int l_row = tid & (kBM16 - 1);
    const int l_part = tid >> 6;
    const int grow_l = r0 + l_row;

    const bool tok_ok = (lane16 < tokens);
    const std::uint16_t* x_tok = x + static_cast<std::int64_t>(tok_ok ? lane16 : 0) * k;

    const int supers = groups_per_row / 8;

    F32x8 acc = F32x8{};

    AWide<F> cur = load_w<F>(qdata, qhigh, scales, grow_l, groups_per_row, 0, l_part);
#pragma unroll 1
    for (int sup = 0; sup < supers; ++sup) {
        AWide<F> next{};
        if (sup + 1 < supers) {
            next = load_w<F>(qdata, qhigh, scales, grow_l, groups_per_row, sup + 1, l_part);
        }
#pragma unroll 1
        for (int gb = 0; gb < 8 / kAsBlocks; ++gb) {
            __syncthreads();
#pragma unroll
            for (int gi = 0; gi < kAsBlocks; ++gi) {
                const int g = gb * kAsBlocks + gi;
                const int gg = g & 3;
                if (g >> 2 == l_part) {
                    ARegs ar{};
                    ar.scale = static_cast<std::uint16_t>(cur.sc[gg]);
                    if constexpr (F == kFmtQ5) {
                        ar.h0 = cur.high[2 * gg];
                        ar.c0 = cur.codes[2 * gg];
                    } else {
                        ar.c0 = cur.codes[2 * gg];
                    }
                    decode_store_a<F, true>(ar, &As[gi * kBM16 * kLds + l_row * kLds], 32);
                    if constexpr (F == kFmtQ5) {
                        ar.h0 = cur.high[2 * gg + 1];
                    }
                    ar.c0 = cur.codes[2 * gg + 1];
                    decode_store_a<F, true>(ar, &As[gi * kBM16 * kLds + l_row * kLds + 32], 32);
                }
            }
            __syncthreads();
#pragma unroll
            for (int gi = 0; gi < kAsBlocks; ++gi) {
            const int kt = sup * 8 + gb * kAsBlocks + gi;
#pragma unroll
            for (int ks = 0; ks < kBK / 16; ++ks) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
                using s16x16 = short __attribute__((ext_vector_type(16)));
                const s16x16 a = *reinterpret_cast<const s16x16*>(
                    &As[gi * kBM16 * kLds + (wave * 16 + lane16) * kLds + ks * 16]);
                const s16x16 b = tok_ok
                    ? *reinterpret_cast<const s16x16*>(x_tok + kt * kBK + ks * 16)
                    : s16x16{};
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, acc);
#else
                const Bf16x8 a = *reinterpret_cast<const Bf16x8*>(
                    &As[gi * kBM16 * kLds + (wave * 16 + lane16) * kLds + ks * 16 + lane_half * 8]);
                const Bf16x8 b = tok_ok
                    ? *reinterpret_cast<const Bf16x8*>(x_tok + kt * kBK + ks * 16 + lane_half * 8)
                    : Bf16x8{};
#if defined(__HIP_DEVICE_COMPILE__)
                acc = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc);
#endif
#endif
            }
            }
        }
        cur = next;
    }

#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    acc = ::starlight::gfx11::acc11_to_acc12<F32x8, float>(acc, lane_half != 0);
#endif

    const int tok = lane16;
    const int row = r0 + wave * 16 + lane_half * 8;
    if (tok < tokens) {
        std::uint32_t bits[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float value = acc[i];
            bits[i] = ((__float_as_uint(value) & 0x7fffffffU) > 0x7f800000U)
                          ? ((__float_as_uint(value) >> 16) | 0x0040U)
                          : f32_to_bf16_rne_bits(value);
        }
        std::uint16_t* o = out + static_cast<std::int64_t>(tok) * n + row;
        if (vec_store && row + 8 <= n) {
            *reinterpret_cast<uint4*>(o) =
                make_uint4(bits[0] | (bits[1] << 16), bits[2] | (bits[3] << 16),
                           bits[4] | (bits[5] << 16), bits[6] | (bits[7] << 16));
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (row + i < n) { o[i] = static_cast<std::uint16_t>(bits[i]); }
            }
        }
    }
}

}
