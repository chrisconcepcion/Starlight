#pragma once

#include "backend/hip/ops/iq_tables.h"
#include "backend/hip/ops/mxfp4_gemv.cuh"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace starlight::ops::detail::iq {

namespace tables = ::starlight::hip_backend::ops::iq;

constexpr int kFmtIq4Xs  = 0;
constexpr int kFmtIq3S   = 1;
constexpr int kFmtIq3Xxs = 2;

constexpr int block_bytes(int fmt) {
    return fmt == kFmtIq4Xs ? 136 : (fmt == kFmtIq3S ? 110 : 98);
}

constexpr int kMaxColumns = 8;

constexpr int waves_per_block(int fmt) { return fmt == kFmtIq4Xs ? 4 : 8; }

constexpr std::size_t act_scratch_bytes(int t, int k) {
    return static_cast<std::size_t>(t) * static_cast<std::size_t>(k) +
           static_cast<std::size_t>(t) * static_cast<std::size_t>(k >> 5) * sizeof(float);
}

__device__ __forceinline__ int dp4a(int a, int b, int c) {
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
}

__device__ __forceinline__ int ld4(const void* p, int i) {
    return reinterpret_cast<const int*>(p)[i];
}

__device__ __forceinline__ std::uint32_t ld32_u16(const std::uint8_t* p) {
    const std::uint16_t* q = reinterpret_cast<const std::uint16_t*>(p);
    return static_cast<std::uint32_t>(q[0]) | (static_cast<std::uint32_t>(q[1]) << 16);
}

__device__ __forceinline__ float half_bits_to_float(std::uint32_t bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

constexpr std::uint32_t pack_i8x4(const std::int8_t* v, int i) {
    return static_cast<std::uint32_t>(static_cast<std::uint8_t>(v[i])) |
           (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v[i + 1])) << 8) |
           (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v[i + 2])) << 16) |
           (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v[i + 3])) << 24);
}

__device__ __forceinline__ int2 table16(int q4) {
    constexpr std::uint32_t kV0 = pack_i8x4(tables::kValuesIq4nl, 0);
    constexpr std::uint32_t kV1 = pack_i8x4(tables::kValuesIq4nl, 4);
    constexpr std::uint32_t kV2 = pack_i8x4(tables::kValuesIq4nl, 8);
    constexpr std::uint32_t kV3 = pack_i8x4(tables::kValuesIq4nl, 12);
    const std::uint32_t q_even = static_cast<std::uint32_t>(q4);
    const std::uint32_t q_odd  = static_cast<std::uint32_t>(q4) >> 4;
    const std::uint32_t v_even_low  = __builtin_amdgcn_perm(kV1, kV0, q_even & 0x07070707U);
    const std::uint32_t v_odd_low   = __builtin_amdgcn_perm(kV1, kV0, q_odd & 0x07070707U);
    const std::uint32_t v_even_high = __builtin_amdgcn_perm(kV3, kV2, q_even & 0x07070707U);
    const std::uint32_t v_odd_high  = __builtin_amdgcn_perm(kV3, kV2, q_odd & 0x07070707U);
    const std::uint32_t mask_even   = 0x03020100U | ((q_even & 0x08080808U) >> 1);
    const std::uint32_t res_x       = __builtin_amdgcn_perm(v_even_high, v_even_low, mask_even);
    const std::uint32_t mask_odd    = 0x03020100U | ((q_odd & 0x08080808U) >> 1);
    const std::uint32_t res_y       = __builtin_amdgcn_perm(v_odd_high, v_odd_low, mask_odd);
    return make_int2(static_cast<int>(res_x), static_cast<int>(res_y));
}

__device__ __forceinline__ int vcmpne4(int a) {
    const std::uint32_t x = static_cast<std::uint32_t>(a);
    const std::uint32_t m = (((x & 0x7f7f7f7fU) + 0x7f7f7f7fU) | x) & 0x80808080U;
    return static_cast<int>((m >> 7) * 0xFFU);
}

__device__ __forceinline__ int vsub4(int a, int b) {
    const std::uint32_t x = static_cast<std::uint32_t>(a);
    const std::uint32_t y = static_cast<std::uint32_t>(b);
    return static_cast<int>(((x | 0x80808080U) - (y & 0x7f7f7f7fU)) ^ ((x ^ ~y) & 0x80808080U));
}

__device__ __forceinline__ std::uint32_t unpack_ksigns(std::uint8_t v) {
    const std::uint32_t p = __popc(v) & 1U;
    const std::uint32_t s = v ^ (p << 7);
    return s * 0x01010101U;
}

struct RawIq4Xs {
    std::uint32_t d, sh, sl;
    std::uint32_t q[4];
};
struct RawIq3S {
    std::uint32_t d, q_lo, q_hi, s32, qh, sc4;
};
struct RawIq3Xxs {
    std::uint32_t d, q_lo, q_hi, aux;
};

template <int FMT>
struct RawOf;
template <>
struct RawOf<kFmtIq4Xs> {
    using type = RawIq4Xs;
};
template <>
struct RawOf<kFmtIq3S> {
    using type = RawIq3S;
};
template <>
struct RawOf<kFmtIq3Xxs> {
    using type = RawIq3Xxs;
};
template <int FMT>
using Raw = typename RawOf<FMT>::type;

__device__ __forceinline__ RawIq4Xs load_raw_iq4(const std::uint8_t* __restrict__ blk, int sub) {
    RawIq4Xs r;
    r.d  = *reinterpret_cast<const std::uint16_t*>(blk);
    r.sh = *reinterpret_cast<const std::uint16_t*>(blk + 2);
    r.sl = blk[4 + (sub >> 1)];
    const std::uint32_t* qs = reinterpret_cast<const std::uint32_t*>(blk + 8) + 4 * sub;
#pragma unroll
    for (int j = 0; j < 4; ++j) { r.q[j] = qs[j]; }
    return r;
}

__device__ __forceinline__ RawIq3S load_raw_iq3s(const std::uint8_t* __restrict__ blk, int sub) {
    RawIq3S r;
    r.d    = *reinterpret_cast<const std::uint16_t*>(blk);
    r.q_lo = ld32_u16(blk + 2 + 8 * sub);
    r.q_hi = ld32_u16(blk + 6 + 8 * sub);
    r.qh   = blk[66 + sub];
    r.s32  = ld32_u16(blk + 74 + 4 * sub);
    r.sc4  = (static_cast<std::uint32_t>(blk[106 + (sub >> 1)]) >> (4 * (sub & 1))) & 0x0FU;
    return r;
}

__device__ __forceinline__ RawIq3Xxs load_raw_iq3xxs(const std::uint8_t* __restrict__ blk, int sub) {
    RawIq3Xxs r;
    r.d    = *reinterpret_cast<const std::uint16_t*>(blk);
    r.q_lo = ld32_u16(blk + 2 + 8 * sub);
    r.q_hi = ld32_u16(blk + 6 + 8 * sub);
    r.aux  = ld32_u16(blk + 66 + 4 * sub);
    return r;
}

template <int FMT>
__device__ __forceinline__ Raw<FMT> load_raw(const std::uint8_t* __restrict__ blk, int sub) {
    if constexpr (FMT == kFmtIq4Xs) {
        return load_raw_iq4(blk, sub);
    } else if constexpr (FMT == kFmtIq3S) {
        return load_raw_iq3s(blk, sub);
    } else {
        return load_raw_iq3xxs(blk, sub);
    }
}

template <int T>
struct ActRegs {
    uint4 q0[T];
    uint4 q1[T];
    float d[T];
};

template <int T>
__device__ __forceinline__ ActRegs<T> load_act(const std::uint8_t* __restrict__ aq,
                                               const float* __restrict__ ad, int K, int nb, int b) {
    ActRegs<T> a;
#pragma unroll
    for (int t = 0; t < T; ++t) {
#ifdef STARLIGHT_GEMV_ABL_NOACT
        const std::uint32_t z = static_cast<std::uint32_t>(b + t);
        a.q0[t] = make_uint4(0x01010101U * z, 0x02020202U + z, 0x03030303U ^ z, 0x04040404U - z);
        a.q1[t] = make_uint4(0x05050505U * z, 0x06060606U + z, 0x07070707U ^ z, 0x08080808U - z);
        a.d[t]  = 0.01f * static_cast<float>(z + 1);
        (void)aq; (void)ad; (void)K; (void)nb;
#else
        const uint4* p = reinterpret_cast<const uint4*>(aq + static_cast<std::size_t>(t) * K +
                                                        static_cast<std::size_t>(b) * 32);
        a.q0[t] = p[0];
        a.q1[t] = p[1];
        a.d[t]  = ad[static_cast<std::size_t>(b) * T + t];
#endif
    }
    return a;
}

template <int FMT>
constexpr int table_entries() {
    return FMT == kFmtIq3S ? 8192 : (FMT == kFmtIq3Xxs ? 4096 : 1);
}

template <int FMT, int NW>
__device__ __forceinline__ void stage_signed_table(std::uint32_t* s_tab, int tid) {
    if constexpr (FMT != kFmtIq4Xs) {
        constexpr int kEntries  = table_entries<FMT>();
        constexpr int kGridMask = FMT == kFmtIq3S ? 511 : 255;
        constexpr int kShift    = FMT == kFmtIq3S ? 9 : 8;
        const std::uint32_t* src = FMT == kFmtIq3S ? tables::kIq3sGridDev : tables::kIq3xxsGridDev;
        for (int i = tid; i < kEntries; i += 32 * NW) {
            const std::uint32_t g = src[i & kGridMask];
            const std::uint32_t x =
                ((static_cast<std::uint32_t>(i) >> kShift) * 0x00204081U) & 0x01010101U;
            s_tab[i] = (g ^ (x * 0xFFU)) + x;
        }
        __syncthreads();
    }
}

template <int FMT>
constexpr int grid_entries() {
    return FMT == kFmtIq3S ? 512 : (FMT == kFmtIq3Xxs ? 256 : 1);
}

template <int FMT, int NW>
__device__ __forceinline__ const std::uint32_t* stage_grid(std::uint32_t* s_grid, int tid) {
    if constexpr (FMT == kFmtIq4Xs) {
        return nullptr;
    } else {
        const std::uint32_t* src =
            FMT == kFmtIq3S ? tables::kIq3sGridDev : tables::kIq3xxsGridDev;
        for (int i = tid; i < grid_entries<FMT>(); i += 32 * NW) { s_grid[i] = src[i]; }
        __syncthreads();
        return s_grid;
    }
}

template <int FMT>
__device__ __forceinline__ float decode_sub(const Raw<FMT>& r, const std::uint32_t* __restrict__ tab,
                                            int sub, int (&w)[8]) {
#ifdef STARLIGHT_GEMV_ABL_NODECODE
    {
        const std::uint32_t x = *reinterpret_cast<const std::uint32_t*>(&r);
        const std::uint32_t* q = reinterpret_cast<const std::uint32_t*>(&r);
#pragma unroll
        for (int g = 0; g < 8; ++g) { w[g] = static_cast<int>(q[g & 3] + x * g); }
        (void)tab; (void)sub;
        return 0.5f;
    }
#endif
    if constexpr (FMT == kFmtIq4Xs) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = table16(static_cast<int>(r.q[j]));
            w[j]         = v.x;
            w[j + 4]     = v.y;
        }
        const int lsx = static_cast<int>(((r.sl >> (4 * (sub & 1))) & 0x0FU) |
                                         (((r.sh >> (2 * sub)) & 0x03U) << 4));
#ifdef STARLIGHT_IQ_CELL_BREAK
        return half_bits_to_float(r.d) * static_cast<float>((sub & 1) ? 32 - lsx : lsx - 32);
#else
        return half_bits_to_float(r.d) * static_cast<float>(lsx - 32);
#endif
    } else if constexpr (FMT == kFmtIq3S) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const std::uint32_t word = g < 4 ? r.q_lo : r.q_hi;
            const std::uint32_t b    = (word >> (8 * (g & 3))) & 0xFFU;
            const std::uint32_t h    = (r.qh << (8 - g)) & 0x100U;
#ifdef STARLIGHT_IQ_CELL_BREAK
            const std::uint32_t nib  = (r.s32 >> (4 * (g ^ 1))) & 0x0FU;
#else
            const std::uint32_t nib  = (r.s32 >> (4 * g)) & 0x0FU;
#endif
            w[g] = static_cast<int>(tab[b | h | (nib << 9)]);
        }
        return half_bits_to_float(r.d) * static_cast<float>(1 + 2 * static_cast<int>(r.sc4));
    } else {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const std::uint32_t s7  = (r.aux >> (7 * p)) & 0x7FU;
            const std::uint32_t s8  = s7 | ((static_cast<std::uint32_t>(__popc(s7)) & 1U) << 7);
            const std::uint32_t wl  = (2 * p) < 4 ? r.q_lo : r.q_hi;
            const std::uint32_t wh  = (2 * p + 1) < 4 ? r.q_lo : r.q_hi;
            const std::uint32_t b0  = (wl >> (8 * ((2 * p) & 3))) & 0xFFU;
            const std::uint32_t b1  = (wh >> (8 * ((2 * p + 1) & 3))) & 0xFFU;
            w[2 * p]     = static_cast<int>(tab[b0 | ((s8 & 0x0FU) << 8)]);
            w[2 * p + 1] = static_cast<int>(tab[b1 | ((s8 >> 4) << 8)]);
        }
#ifdef STARLIGHT_IQ_CELL_BREAK
        const int ls = static_cast<int>(r.aux >> 27);
#else
        const int ls = static_cast<int>(r.aux >> 28);
#endif
        return half_bits_to_float(r.d) * (0.5f + static_cast<float>(ls)) * 0.5f;
    }
}

template <int T>
__device__ __forceinline__ void accumulate(const int (&w)[8], float dd, const ActRegs<T>& a, float* acc) {
#pragma unroll
    for (int t = 0; t < T; ++t) {
        int s = dp4a(w[0], static_cast<int>(a.q0[t].x), 0);
        s     = dp4a(w[1], static_cast<int>(a.q0[t].y), s);
        s     = dp4a(w[2], static_cast<int>(a.q0[t].z), s);
        s     = dp4a(w[3], static_cast<int>(a.q0[t].w), s);
        s     = dp4a(w[4], static_cast<int>(a.q1[t].x), s);
        s     = dp4a(w[5], static_cast<int>(a.q1[t].y), s);
        s     = dp4a(w[6], static_cast<int>(a.q1[t].z), s);
        s     = dp4a(w[7], static_cast<int>(a.q1[t].w), s);
        acc[t] += dd * a.d[t] * static_cast<float>(s);
    }
}

__device__ __forceinline__ float wave_reduce32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor(v, o); }
    return v;
}

template <int FMT, int T, int NW, class Epilogue>
__global__ __launch_bounds__(32 * NW) void iq_gemv_kernel(const std::uint8_t* __restrict__ W,
                                                          const std::uint8_t* __restrict__ act,
                                                          int N, int K, int t_valid, Epilogue epilogue) {
    __shared__ std::uint32_t s_tab[table_entries<FMT>()];
    const int lane = threadIdx.x & 31;
    const int wv   = threadIdx.x >> 5;
    stage_signed_table<FMT, NW>(s_tab, threadIdx.x);

    const int nsb               = K >> 8;
    const int nb                = K >> 5;
    const int sub               = lane & 7;
    const int sb0               = lane >> 3;
    const std::size_t row_bytes = static_cast<std::size_t>(nsb) * block_bytes(FMT);
    const float* ad = reinterpret_cast<const float*>(act + static_cast<std::size_t>(T) * K);

    for (int row = blockIdx.x * NW + wv; row < N; row += gridDim.x * NW) {
        float acc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) { acc[t] = 0.0f; }
        const std::uint8_t* wrow = W + static_cast<std::size_t>(row) * row_bytes;
        Raw<FMT> cur = load_raw<FMT>(wrow + static_cast<std::size_t>(sb0) * block_bytes(FMT), sub);
        for (int sb = sb0; sb < nsb; sb += 4) {
            Raw<FMT> nxt = cur;
            if (sb + 4 < nsb) {
                nxt = load_raw<FMT>(wrow + static_cast<std::size_t>(sb + 4) * block_bytes(FMT), sub);
            }
            const ActRegs<T> a = load_act<T>(act, ad, K, nb, sb * 8 + sub);
            int w[8];
            const float dd = decode_sub<FMT>(cur, s_tab, sub, w);
            accumulate<T>(w, dd, a, acc);
            cur = nxt;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float v = wave_reduce32(acc[t]);
            if (lane == t && t < t_valid) { epilogue.apply(row, t, v); }
        }
    }
}

template <int FMT, int T, int NW>
__global__ __launch_bounds__(32 * NW) void iq_swiglu_kernel(const std::uint8_t* __restrict__ W,
                                                            const std::uint8_t* __restrict__ act,
                                                            int NI, int K, int t_valid,
                                                            std::uint16_t* __restrict__ out) {
    __shared__ std::uint32_t s_tab[table_entries<FMT>()];
    const int lane = threadIdx.x & 31;
    const int wv   = threadIdx.x >> 5;
    stage_signed_table<FMT, NW>(s_tab, threadIdx.x);

    const int nsb               = K >> 8;
    const int nb                = K >> 5;
    const int sub               = lane & 7;
    const int sb0               = lane >> 3;
    const std::size_t row_bytes = static_cast<std::size_t>(nsb) * block_bytes(FMT);
    const float* ad = reinterpret_cast<const float*>(act + static_cast<std::size_t>(T) * K);

    for (int row = blockIdx.x * NW + wv; row < NI; row += gridDim.x * NW) {
        float gacc[T];
        float uacc[T];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            gacc[t] = 0.0f;
            uacc[t] = 0.0f;
        }
        const std::uint8_t* grow = W + static_cast<std::size_t>(row) * row_bytes;
        const std::uint8_t* urow = W + static_cast<std::size_t>(row + NI) * row_bytes;
        Raw<FMT> gcur = load_raw<FMT>(grow + static_cast<std::size_t>(sb0) * block_bytes(FMT), sub);
        Raw<FMT> ucur = load_raw<FMT>(urow + static_cast<std::size_t>(sb0) * block_bytes(FMT), sub);
        for (int sb = sb0; sb < nsb; sb += 4) {
            Raw<FMT> gnxt = gcur;
            Raw<FMT> unxt = ucur;
            if (sb + 4 < nsb) {
                gnxt = load_raw<FMT>(grow + static_cast<std::size_t>(sb + 4) * block_bytes(FMT), sub);
                unxt = load_raw<FMT>(urow + static_cast<std::size_t>(sb + 4) * block_bytes(FMT), sub);
            }
            const ActRegs<T> a = load_act<T>(act, ad, K, nb, sb * 8 + sub);
            int w[8];
            float dd = decode_sub<FMT>(gcur, s_tab, sub, w);
            accumulate<T>(w, dd, a, gacc);
            dd = decode_sub<FMT>(ucur, s_tab, sub, w);
            accumulate<T>(w, dd, a, uacc);
            gcur = gnxt;
            ucur = unxt;
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float g = wave_reduce32(gacc[t]);
            const float u = wave_reduce32(uacc[t]);
            if (lane == t && t < t_valid) {
                out[static_cast<std::size_t>(t) * NI + row] =
                    float_to_bf16_rne(g / (1.0f + expf(-g)) * u);
            }
        }
    }
}

template <bool kTiledV>
__global__ __launch_bounds__(64) void iq_quantize_act_kernel(const std::uint16_t* __restrict__ x,
                                                            std::uint8_t* __restrict__ out, int K,
                                                            int T_valid, int k_heads) {
    const int nb = K >> 5;
    const int b  = blockIdx.x * blockDim.x + threadIdx.x;
    const int t  = blockIdx.y;
    if (b >= nb) { return; }
    const int t_pad = gridDim.y;
    uint4* oq = reinterpret_cast<uint4*>(out + static_cast<std::size_t>(t) * K +
                                         static_cast<std::size_t>(b) * 32);
    float* od = reinterpret_cast<float*>(out + static_cast<std::size_t>(t_pad) * K) +
                static_cast<std::size_t>(b) * t_pad + t;
    if (t >= T_valid) {
        *od   = 0.0f;
        oq[0] = make_uint4(0U, 0U, 0U, 0U);
        oq[1] = make_uint4(0U, 0U, 0U, 0U);
        return;
    }
    int src_b = b;
    if constexpr (kTiledV) {
        const int head_g = b >> 2;
        const int v_per_k = (K >> 7) / k_heads;
        const int head_e = (head_g % k_heads) * v_per_k + head_g / k_heads;
        src_b            = (head_e << 2) | (b & 3);
    }
    const uint4* p =
        reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(t) * K + static_cast<std::size_t>(src_b) * 32);
    float f[32];
    float amax = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint4 v = p[c];
        const std::uint32_t words[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            f[c * 8 + 2 * i]     = __uint_as_float(words[i] << 16);
            f[c * 8 + 2 * i + 1] = __uint_as_float(words[i] & 0xffff0000U);
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) { amax = fmaxf(amax, fabsf(f[i])); }
    const float d = amax / 127.0f;
    *od           = d;
    std::uint32_t packed[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        std::uint32_t pk = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = amax == 0.0f ? 0 : static_cast<int>(roundf(f[4 * i + j] / d));
            pk |= static_cast<std::uint32_t>(q & 0xFF) << (8 * j);
        }
        packed[i] = pk;
    }
    oq[0] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
    oq[1] = make_uint4(packed[4], packed[5], packed[6], packed[7]);
}

inline int pad_columns(int t) {
    return t <= 1 ? 1 : (t == 2 ? 2 : (t <= 4 ? 4 : 8));
}

inline void launch_quantize(const std::uint16_t* x, std::uint8_t* act, int K, int t_valid, int t_pad,
                            bool tiled_v, int k_heads, hipStream_t stream) {
    const int nb = K >> 5;
    const dim3 grid((nb + 63) / 64, t_pad);
    if (tiled_v) {
        hipLaunchKernelGGL((iq_quantize_act_kernel<true>), grid, dim3(64), 0, stream, x, act, K,
                           t_valid, k_heads);
    } else {
        hipLaunchKernelGGL((iq_quantize_act_kernel<false>), grid, dim3(64), 0, stream, x, act, K,
                           t_valid, k_heads);
    }
}

inline int gemv_grid(int rows, int cus, int fmt) {
    const int per_block = waves_per_block(fmt);
    const int want      = (rows + per_block - 1) / per_block;
    const int cap       = fmt == kFmtIq4Xs ? want : cus * 4;
    return want < cap ? want : cap;
}

template <int FMT, class Epilogue>
inline void launch_gemv_t(int t_pad, const std::uint8_t* W, const std::uint8_t* act, int N, int K, int t_valid,
                          int grid, const Epilogue& epilogue, hipStream_t stream) {
    constexpr int NW = waves_per_block(FMT);
    switch (t_pad) {
    case 1:
        hipLaunchKernelGGL((iq_gemv_kernel<FMT, 1, NW, Epilogue>), dim3(grid), dim3(32 * NW), 0,
                           stream, W, act, N, K, t_valid, epilogue);
        break;
    case 2:
        hipLaunchKernelGGL((iq_gemv_kernel<FMT, 2, NW, Epilogue>), dim3(grid), dim3(32 * NW), 0,
                           stream, W, act, N, K, t_valid, epilogue);
        break;
    case 4:
        hipLaunchKernelGGL((iq_gemv_kernel<FMT, 4, NW, Epilogue>), dim3(grid), dim3(32 * NW), 0,
                           stream, W, act, N, K, t_valid, epilogue);
        break;
    default:
        hipLaunchKernelGGL((iq_gemv_kernel<FMT, 8, NW, Epilogue>), dim3(grid), dim3(32 * NW), 0,
                           stream, W, act, N, K, t_valid, epilogue);
        break;
    }
}

template <class Epilogue>
inline void launch_gemv(int fmt, int t_pad, int t_valid, const std::uint8_t* W, const std::uint8_t* act, int N,
                        int K, int cus, const Epilogue& epilogue, hipStream_t stream) {
    const int grid = gemv_grid(N, cus, fmt);
    switch (fmt) {
    case kFmtIq4Xs:
        launch_gemv_t<kFmtIq4Xs>(t_pad, W, act, N, K, t_valid, grid, epilogue, stream);
        break;
    case kFmtIq3S:
        launch_gemv_t<kFmtIq3S>(t_pad, W, act, N, K, t_valid, grid, epilogue, stream);
        break;
    default:
        launch_gemv_t<kFmtIq3Xxs>(t_pad, W, act, N, K, t_valid, grid, epilogue, stream);
        break;
    }
}

template <int FMT>
inline void launch_swiglu_t(int t_pad, const std::uint8_t* W, const std::uint8_t* act, int NI, int K, int t_valid,
                            int grid, std::uint16_t* out, hipStream_t stream) {
    constexpr int NW = waves_per_block(FMT);
    switch (t_pad) {
    case 1:
        hipLaunchKernelGGL((iq_swiglu_kernel<FMT, 1, NW>), dim3(grid), dim3(32 * NW), 0, stream, W,
                           act, NI, K, t_valid, out);
        break;
    case 2:
        hipLaunchKernelGGL((iq_swiglu_kernel<FMT, 2, NW>), dim3(grid), dim3(32 * NW), 0, stream, W,
                           act, NI, K, t_valid, out);
        break;
    case 4:
        hipLaunchKernelGGL((iq_swiglu_kernel<FMT, 4, NW>), dim3(grid), dim3(32 * NW), 0, stream, W,
                           act, NI, K, t_valid, out);
        break;
    default:
        hipLaunchKernelGGL((iq_swiglu_kernel<FMT, 8, NW>), dim3(grid), dim3(32 * NW), 0, stream, W,
                           act, NI, K, t_valid, out);
        break;
    }
}

inline void launch_swiglu(int fmt, int t_pad, int t_valid, const std::uint8_t* W, const std::uint8_t* act, int NI,
                          int K, int cus, std::uint16_t* out, hipStream_t stream) {
    const int grid = gemv_grid(NI, cus, fmt);
    switch (fmt) {
    case kFmtIq4Xs:
        launch_swiglu_t<kFmtIq4Xs>(t_pad, W, act, NI, K, t_valid, grid, out, stream);
        break;
    case kFmtIq3S:
        launch_swiglu_t<kFmtIq3S>(t_pad, W, act, NI, K, t_valid, grid, out, stream);
        break;
    default:
        launch_swiglu_t<kFmtIq3Xxs>(t_pad, W, act, NI, K, t_valid, grid, out, stream);
        break;
    }
}

}
