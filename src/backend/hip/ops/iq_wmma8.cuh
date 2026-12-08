#pragma once

#include "backend/hip/ops/iq_gemv.cuh"

namespace starlight::ops::detail::iq {

constexpr int kWmma8Columns = 16;

using I32x2 = int __attribute__((ext_vector_type(2)));
using I32x8 = int __attribute__((ext_vector_type(8)));

__device__ __forceinline__ I32x8 wmma_iu8(I32x2 a, I32x2 b, I32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

struct W8Iq4 {
    std::uint32_t d, sh, sl;
    std::uint32_t q[8][4];
};
struct W8Iq3S {
    std::uint32_t d, sc;
    std::uint32_t q[8];
    std::uint32_t sg[8];
    std::uint32_t qh[2];
};
struct W8Iq3Xxs {
    std::uint32_t d;
    std::uint32_t q[8];
    std::uint32_t aux[8];
};

template <int FMT>
struct W8Of;
template <>
struct W8Of<kFmtIq4Xs> {
    using type = W8Iq4;
};
template <>
struct W8Of<kFmtIq3S> {
    using type = W8Iq3S;
};
template <>
struct W8Of<kFmtIq3Xxs> {
    using type = W8Iq3Xxs;
};
template <int FMT>
using W8Raw = typename W8Of<FMT>::type;

__device__ __forceinline__ std::uint32_t ld_u32_a4(const std::uint8_t* p) {
    return *reinterpret_cast<const std::uint32_t*>(p);
}

__device__ __forceinline__ W8Iq4 w8_load_iq4(const std::uint8_t* __restrict__ blk, int ) {
    W8Iq4 r;
    r.d  = *reinterpret_cast<const std::uint16_t*>(blk);
    r.sh = *reinterpret_cast<const std::uint16_t*>(blk + 2);
    r.sl = ld_u32_a4(blk + 4);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
#pragma unroll
        for (int j = 0; j < 4; ++j) { r.q[s][j] = ld_u32_a4(blk + 8 + 16 * s + 4 * j); }
    }
    return r;
}

__device__ __forceinline__ W8Iq3S w8_load_iq3s(const std::uint8_t* __restrict__ blk, int h) {
    W8Iq3S r;
    r.d  = *reinterpret_cast<const std::uint16_t*>(blk);
    r.sc = ld32_u16(blk + 106);
    r.qh[0] = ld32_u16(blk + 66);
    r.qh[1] = ld32_u16(blk + 70);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        r.q[s]  = ld32_u16(blk + 2 + 8 * s + 4 * h);
        r.sg[s] = *reinterpret_cast<const std::uint16_t*>(blk + 74 + 4 * s + 2 * h);
    }
    return r;
}

__device__ __forceinline__ W8Iq3Xxs w8_load_iq3xxs(const std::uint8_t* __restrict__ blk, int h) {
    W8Iq3Xxs r;
    r.d = *reinterpret_cast<const std::uint16_t*>(blk);
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        r.q[s]   = ld32_u16(blk + 2 + 8 * s + 4 * h);
        r.aux[s] = ld32_u16(blk + 66 + 4 * s);
    }
    return r;
}

template <int FMT>
__device__ __forceinline__ W8Raw<FMT> w8_load(const std::uint8_t* __restrict__ blk, int h) {
    if constexpr (FMT == kFmtIq4Xs) {
        return w8_load_iq4(blk, h);
    } else if constexpr (FMT == kFmtIq3S) {
        return w8_load_iq3s(blk, h);
    } else {
        return w8_load_iq3xxs(blk, h);
    }
}

template <int FMT, int S>
__device__ __forceinline__ float w8_decode(const W8Raw<FMT>& r, const std::uint32_t* __restrict__ tab, int h,
                                           I32x2& b1, I32x2& b2) {
    if constexpr (FMT == kFmtIq4Xs) {
        const int sh4 = 4 * h;
        b1 = I32x2{table16(static_cast<int>(r.q[S][0] >> sh4)).x, table16(static_cast<int>(r.q[S][1] >> sh4)).x};
        b2 = I32x2{table16(static_cast<int>(r.q[S][2] >> sh4)).x, table16(static_cast<int>(r.q[S][3] >> sh4)).x};
        const int lsx = static_cast<int>(((r.sl >> (4 * S)) & 0x0FU) | (((r.sh >> (2 * S)) & 0x03U) << 4));
#ifdef STARLIGHT_IQ_CELL_BREAK_WMMA8
        return half_bits_to_float(r.d) * static_cast<float>((S & 1) ? 32 - lsx : lsx - 32);
#else
        return half_bits_to_float(r.d) * static_cast<float>(lsx - 32);
#endif
    } else if constexpr (FMT == kFmtIq3S) {
        const std::uint32_t qh = ((S < 4 ? r.qh[0] : r.qh[1]) >> (8 * (S & 3))) & 0xFFU;
        int w[4];
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int l                = 4 * h + g;
            const std::uint32_t b      = (r.q[S] >> (8 * g)) & 0xFFU;
            const std::uint32_t h9     = (qh << (8 - l)) & 0x100U;
            const std::uint32_t nib    = (r.sg[S] >> (4 * g)) & 0x0FU;
            w[g]                       = static_cast<int>(tab[b | h9 | (nib << 9)]);
        }
        b1 = I32x2{w[0], w[1]};
        b2 = I32x2{w[2], w[3]};
        const int sc4 = static_cast<int>((r.sc >> (4 * S)) & 0x0FU);
        return half_bits_to_float(r.d) * static_cast<float>(1 + 2 * sc4);
    } else {
        const std::uint32_t aux = r.aux[S];
        int w[4];
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const std::uint32_t s7 = (aux >> (7 * (2 * h + p))) & 0x7FU;
            const std::uint32_t s8 = s7 | ((static_cast<std::uint32_t>(__popc(s7)) & 1U) << 7);
            const std::uint32_t b0 = (r.q[S] >> (16 * p)) & 0xFFU;
            const std::uint32_t b1w = (r.q[S] >> (16 * p + 8)) & 0xFFU;
            w[2 * p]     = static_cast<int>(tab[b0 | ((s8 & 0x0FU) << 8)]);
            w[2 * p + 1] = static_cast<int>(tab[b1w | ((s8 >> 4) << 8)]);
        }
        b1 = I32x2{w[0], w[1]};
        b2 = I32x2{w[2], w[3]};
        return half_bits_to_float(r.d) * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
    }
}

struct W8Act {
    I32x2 a0, a1;
    float4 s0, s1;
};

__device__ __forceinline__ W8Act w8_load_act(const std::uint8_t* __restrict__ aq_lane, const float* __restrict__ ad_lane,
                                             int kb) {
    W8Act a;
    const uint4 v = *reinterpret_cast<const uint4*>(aq_lane + static_cast<std::size_t>(kb) * 32);
    a.a0          = I32x2{static_cast<int>(v.x), static_cast<int>(v.y)};
    a.a1          = I32x2{static_cast<int>(v.z), static_cast<int>(v.w)};
    const float4* sp = reinterpret_cast<const float4*>(ad_lane + static_cast<std::size_t>(kb) * kWmma8Columns);
    a.s0          = sp[0];
    a.s1          = sp[1];
    return a;
}

__device__ __forceinline__ void w8_mac(const W8Act& a, I32x2 b1, I32x2 b2, float dd, float (&F)[8]) {
    I32x8 acc = wmma_iu8(a.a0, b1, I32x8{});
    acc       = wmma_iu8(a.a1, b2, acc);
    F[0] = __builtin_fmaf(static_cast<float>(acc[0]), dd * a.s0.x, F[0]);
    F[1] = __builtin_fmaf(static_cast<float>(acc[1]), dd * a.s0.y, F[1]);
    F[2] = __builtin_fmaf(static_cast<float>(acc[2]), dd * a.s0.z, F[2]);
    F[3] = __builtin_fmaf(static_cast<float>(acc[3]), dd * a.s0.w, F[3]);
    F[4] = __builtin_fmaf(static_cast<float>(acc[4]), dd * a.s1.x, F[4]);
    F[5] = __builtin_fmaf(static_cast<float>(acc[5]), dd * a.s1.y, F[5]);
    F[6] = __builtin_fmaf(static_cast<float>(acc[6]), dd * a.s1.z, F[6]);
    F[7] = __builtin_fmaf(static_cast<float>(acc[7]), dd * a.s1.w, F[7]);
}

template <int FMT, int S>
__device__ __forceinline__ void w8_sub(const W8Raw<FMT>& r, const std::uint32_t* __restrict__ tab, int h,
                                       const W8Act& a, float (&F)[8]) {
    I32x2 b1, b2;
    const float dd = w8_decode<FMT, S>(r, tab, h, b1, b2);
    w8_mac(a, b1, b2, dd, F);
}

template <int FMT>
__device__ __forceinline__ void w8_super(const W8Raw<FMT>& r, const std::uint32_t* __restrict__ tab, int h,
                                         const std::uint8_t* __restrict__ aq_lane, const float* __restrict__ ad_lane,
                                         int sb, float (&F)[8]) {
    const int kb0 = sb * 8;
    const W8Act a0 = w8_load_act(aq_lane, ad_lane, kb0 + 0);
    const W8Act a1 = w8_load_act(aq_lane, ad_lane, kb0 + 1);
    w8_sub<FMT, 0>(r, tab, h, a0, F);
    w8_sub<FMT, 1>(r, tab, h, a1, F);
    const W8Act a2 = w8_load_act(aq_lane, ad_lane, kb0 + 2);
    const W8Act a3 = w8_load_act(aq_lane, ad_lane, kb0 + 3);
    w8_sub<FMT, 2>(r, tab, h, a2, F);
    w8_sub<FMT, 3>(r, tab, h, a3, F);
    const W8Act a4 = w8_load_act(aq_lane, ad_lane, kb0 + 4);
    const W8Act a5 = w8_load_act(aq_lane, ad_lane, kb0 + 5);
    w8_sub<FMT, 4>(r, tab, h, a4, F);
    w8_sub<FMT, 5>(r, tab, h, a5, F);
    const W8Act a6 = w8_load_act(aq_lane, ad_lane, kb0 + 6);
    const W8Act a7 = w8_load_act(aq_lane, ad_lane, kb0 + 7);
    w8_sub<FMT, 6>(r, tab, h, a6, F);
    w8_sub<FMT, 7>(r, tab, h, a7, F);
}

template <int FMT>
__device__ __forceinline__ void w8_tile(const std::uint8_t* wrow, int nsb, int h, const std::uint32_t* s_tab,
                                        const std::uint8_t* aq_lane, const float* ad_lane, float (&F)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { F[i] = 0.0f; }
    if constexpr (FMT == kFmtIq4Xs) {
        for (int sb = 0; sb < nsb; ++sb) {
            const W8Raw<FMT> cur = w8_load<FMT>(wrow + static_cast<std::size_t>(sb) * block_bytes(FMT), h);
            w8_super<FMT>(cur, s_tab, h, aq_lane, ad_lane, sb, F);
        }
    } else {
        W8Raw<FMT> cur = w8_load<FMT>(wrow, h);
        for (int sb = 0; sb < nsb; ++sb) {
            W8Raw<FMT> nxt = cur;
            if (sb + 1 < nsb) { nxt = w8_load<FMT>(wrow + static_cast<std::size_t>(sb + 1) * block_bytes(FMT), h); }
            w8_super<FMT>(cur, s_tab, h, aq_lane, ad_lane, sb, F);
            cur = nxt;
        }
    }
}

template <int FMT, int NW, class Epilogue>
__global__ __launch_bounds__(32 * NW) void iq_wmma8_kernel(const std::uint8_t* __restrict__ W,
                                                           const std::uint8_t* __restrict__ act, int N, int K, int T,
                                                           Epilogue epilogue) {
    __shared__ std::uint32_t s_tab[table_entries<FMT>()];
    const int lane = threadIdx.x & 31;
    const int wv   = threadIdx.x >> 5;
    stage_signed_table<FMT, NW>(s_tab, threadIdx.x);

    const int l16 = lane & 15;
    const int h   = lane >> 4;
    const int nsb = K >> 8;
    const std::size_t row_bytes = static_cast<std::size_t>(nsb) * block_bytes(FMT);
    const std::uint8_t* aq_lane = act + static_cast<std::size_t>(l16) * K + 16 * h;
    const float* ad_lane = reinterpret_cast<const float*>(act + static_cast<std::size_t>(kWmma8Columns) * K) + 8 * h;
    const int ntiles = (N + 15) >> 4;

    for (int tile = blockIdx.x * NW + wv; tile < ntiles; tile += gridDim.x * NW) {
        const int row  = tile * 16 + l16;
        const int rrow = row < N ? row : N - 1;
        const std::uint8_t* wrow = W + static_cast<std::size_t>(rrow) * row_bytes;
        float F[8];
        w8_tile<FMT>(wrow, nsb, h, s_tab, aq_lane, ad_lane, F);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = 8 * h + i;
            if (row < N && tok < T) { epilogue.apply(row, tok, F[i]); }
        }
    }
}

template <int FMT, int NW>
__global__ __launch_bounds__(32 * NW) void iq_wmma8_swiglu_kernel(const std::uint8_t* __restrict__ W,
                                                                  const std::uint8_t* __restrict__ act, int NI, int K,
                                                                  int T, std::uint16_t* __restrict__ out) {
    __shared__ std::uint32_t s_tab[table_entries<FMT>()];
    const int lane = threadIdx.x & 31;
    const int wv   = threadIdx.x >> 5;
    stage_signed_table<FMT, NW>(s_tab, threadIdx.x);

    const int l16 = lane & 15;
    const int h   = lane >> 4;
    const int nsb = K >> 8;
    const std::size_t row_bytes = static_cast<std::size_t>(nsb) * block_bytes(FMT);
    const std::uint8_t* aq_lane = act + static_cast<std::size_t>(l16) * K + 16 * h;
    const float* ad_lane = reinterpret_cast<const float*>(act + static_cast<std::size_t>(kWmma8Columns) * K) + 8 * h;
    const int ntiles = (NI + 15) >> 4;

    for (int tile = blockIdx.x * NW + wv; tile < ntiles; tile += gridDim.x * NW) {
        const int row  = tile * 16 + l16;
        const int rrow = row < NI ? row : NI - 1;
        const std::uint8_t* grow = W + static_cast<std::size_t>(rrow) * row_bytes;
        const std::uint8_t* urow = W + static_cast<std::size_t>(rrow + NI) * row_bytes;
        float G[8], U[8];
        w8_tile<FMT>(grow, nsb, h, s_tab, aq_lane, ad_lane, G);
        w8_tile<FMT>(urow, nsb, h, s_tab, aq_lane, ad_lane, U);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tok = 8 * h + i;
            if (row < NI && tok < T) {
                const float g = G[i];
                out[static_cast<std::size_t>(tok) * NI + row] = float_to_bf16_rne(g / (1.0f + expf(-g)) * U[i]);
            }
        }
    }
}

constexpr int kWmma8WideRows = 16384;

inline int wmma8_grid(int rows, int cus, int fmt, int nw) {
    const int tiles = (rows + 15) / 16;
    const int want  = (tiles + nw - 1) / nw;
    const int cap   = (fmt == kFmtIq4Xs || nw == 4) ? want : cus * 4;
    return want < cap ? want : cap;
}

template <int FMT, int NW, class Epilogue>
inline void launch_wmma8_nw(const std::uint8_t* W, const std::uint8_t* act, int N, int K, int T, int cus,
                            const Epilogue& epilogue, hipStream_t stream) {
    hipLaunchKernelGGL((iq_wmma8_kernel<FMT, NW, Epilogue>), dim3(wmma8_grid(N, cus, FMT, NW)), dim3(32 * NW), 0,
                       stream, W, act, N, K, T, epilogue);
}

template <int FMT, class Epilogue>
inline void launch_wmma8_t(const std::uint8_t* W, const std::uint8_t* act, int N, int K, int T, int cus,
                           const Epilogue& epilogue, hipStream_t stream) {
    if constexpr (FMT == kFmtIq4Xs) {
        launch_wmma8_nw<FMT, 4>(W, act, N, K, T, cus, epilogue, stream);
    } else if (N >= kWmma8WideRows) {
        launch_wmma8_nw<FMT, 8>(W, act, N, K, T, cus, epilogue, stream);
    } else {
        launch_wmma8_nw<FMT, 4>(W, act, N, K, T, cus, epilogue, stream);
    }
}

template <class Epilogue>
inline void launch_wmma8(int fmt, const std::uint8_t* W, const std::uint8_t* act, int N, int K, int T, int cus,
                         const Epilogue& epilogue, hipStream_t stream) {
    switch (fmt) {
    case kFmtIq4Xs: launch_wmma8_t<kFmtIq4Xs>(W, act, N, K, T, cus, epilogue, stream); break;
    case kFmtIq3S: launch_wmma8_t<kFmtIq3S>(W, act, N, K, T, cus, epilogue, stream); break;
    default: launch_wmma8_t<kFmtIq3Xxs>(W, act, N, K, T, cus, epilogue, stream); break;
    }
}

template <int FMT, int NW>
inline void launch_wmma8_swiglu_nw(const std::uint8_t* W, const std::uint8_t* act, int NI, int K, int T, int cus,
                                   std::uint16_t* out, hipStream_t stream) {
    hipLaunchKernelGGL((iq_wmma8_swiglu_kernel<FMT, NW>), dim3(wmma8_grid(NI, cus, FMT, NW)), dim3(32 * NW), 0, stream,
                       W, act, NI, K, T, out);
}

template <int FMT>
inline void launch_wmma8_swiglu_t(const std::uint8_t* W, const std::uint8_t* act, int NI, int K, int T, int cus,
                                  std::uint16_t* out, hipStream_t stream) {
    if constexpr (FMT == kFmtIq4Xs) {
        launch_wmma8_swiglu_nw<FMT, 4>(W, act, NI, K, T, cus, out, stream);
    } else if (NI >= kWmma8WideRows / 2) {
        launch_wmma8_swiglu_nw<FMT, 8>(W, act, NI, K, T, cus, out, stream);
    } else {
        launch_wmma8_swiglu_nw<FMT, 4>(W, act, NI, K, T, cus, out, stream);
    }
}

inline void launch_wmma8_swiglu(int fmt, const std::uint8_t* W, const std::uint8_t* act, int NI, int K, int T, int cus,
                                std::uint16_t* out, hipStream_t stream) {
    switch (fmt) {
    case kFmtIq4Xs: launch_wmma8_swiglu_t<kFmtIq4Xs>(W, act, NI, K, T, cus, out, stream); break;
    case kFmtIq3S: launch_wmma8_swiglu_t<kFmtIq3S>(W, act, NI, K, T, cus, out, stream); break;
    default: launch_wmma8_swiglu_t<kFmtIq3Xxs>(W, act, NI, K, T, cus, out, stream); break;
    }
}

}
