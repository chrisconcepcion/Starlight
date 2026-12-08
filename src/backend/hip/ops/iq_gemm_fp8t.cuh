#pragma once

#include "backend/hip/ops/iq_gemm_fp8.cuh"

namespace starlight::ops::detail::iq {

constexpr int kT8Tokens  = 256;
constexpr int kT8Rows    = 64;
constexpr int kT8Lds     = 80;
constexpr int kT8Threads = 256;
constexpr int kT8Prefetch = 2;

template <int FMT>
__device__ __forceinline__ GemmRegs gemm_load16(const std::uint8_t* __restrict__ blk, int sub, int h) {
    GemmRegs r;
#ifdef STARLIGHT_GEMM_ABL_NOWLOAD
    {
        const std::uint32_t x = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(blk)) * 2654435761U +
                                static_cast<std::uint32_t>(sub * 2 + h) * 40503U;
#pragma unroll
        for (int i = 0; i < 6; ++i) { r.w[i] = x * static_cast<std::uint32_t>(2 * i + 1) + 0x9E3779B9U * static_cast<std::uint32_t>(i); }
        return r;
    }
#endif
#pragma unroll
    for (int i = 0; i < 6; ++i) { r.w[i] = 0; }
    if constexpr (FMT == kFmtIq4Xs) {
        r.w[0] = static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(blk)) |
                 (static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(blk + 2)) << 16);
        r.w[1] = blk[4 + (sub >> 1)];
        const std::uint32_t* qs = reinterpret_cast<const std::uint32_t*>(blk + 8) + 4 * sub + 2 * h;
        r.w[2] = qs[0];
        r.w[3] = qs[1];
    } else if constexpr (FMT == kFmtIq3S) {
        const std::uint32_t d_bits = *reinterpret_cast<const std::uint16_t*>(blk);
        const std::uint32_t qh     = blk[66 + sub];
        const std::uint32_t sc4    = (blk[106 + (sub >> 1)] >> (4 * (sub & 1))) & 0x0FU;
        r.w[0] = d_bits | (qh << 16) | (sc4 << 24);
        r.w[1] = ld32_u16(blk + 2 + 8 * sub + 4 * h);
        r.w[2] = *reinterpret_cast<const std::uint16_t*>(blk + 74 + 4 * sub + 2 * h);
    } else {
        r.w[0] = *reinterpret_cast<const std::uint16_t*>(blk);
        r.w[1] = ld32_u16(blk + 2 + 8 * sub + 4 * h);
        r.w[3] = ld32_u16(blk + 66 + 4 * sub);
    }
    return r;
}

template <int FMT>
__device__ __forceinline__ void gemm_decode16(const GemmRegs& r, const std::uint32_t* __restrict__ grid, int sub, int h, int (&w)[4],
                                              float& dd) {
    if constexpr (FMT == kFmtIq4Xs) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int2 v = table16(static_cast<int>(r.w[2 + j]));
            w[j]     = v.x;
            w[2 + j] = v.y;
        }
        const std::uint32_t scales_h = r.w[0] >> 16;
        const std::uint32_t scales_l = r.w[1];
        const int ls = static_cast<int>(((scales_l >> (4 * (sub & 1))) & 0x0FU) | (((scales_h >> (2 * sub)) & 0x03U) << 4));
        dd = half_bits_to_float(r.w[0] & 0xFFFFU) * static_cast<float>(ls - 32);
    } else if constexpr (FMT == kFmtIq3S) {
        const int qh             = static_cast<int>((r.w[0] >> 16) & 0xFFU);
        const int sc4            = static_cast<int>(r.w[0] >> 24);
        const std::uint32_t q    = r.w[1];
        const std::uint32_t s16  = r.w[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int l0 = 4 * h + 2 * j;
            const std::uint32_t b0 = (q >> (16 * j)) & 0xFFU;
            const std::uint32_t b1 = (q >> (16 * j + 8)) & 0xFFU;
            const int i0 = static_cast<int>(b0) | ((qh << (8 - l0)) & 0x100);
            const int i1 = static_cast<int>(b1) | ((qh << (7 - l0)) & 0x100);
            const int gx = static_cast<int>(grid_at(grid, i0));
            const int gy = static_cast<int>(grid_at(grid, i1));
            const std::uint32_t sg = (s16 >> (8 * j)) & 0xFFU;
            const int signs0 = vcmpne4(static_cast<int>(((sg & 0x03U) << 7) | ((sg & 0x0CU) << 21)));
            const int signs1 = vcmpne4(static_cast<int>(((sg & 0x30U) << 3) | ((sg & 0xC0U) << 17)));
            w[2 * j]     = vsub4(gx ^ signs0, signs0);
            w[2 * j + 1] = vsub4(gy ^ signs1, signs1);
        }
        dd = half_bits_to_float(r.w[0] & 0xFFFFU) * static_cast<float>(1 + 2 * sc4);
    } else {
        const std::uint32_t q     = r.w[1];
        const std::uint32_t aux32 = r.w[3];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const std::uint32_t signs = unpack_ksigns(static_cast<std::uint8_t>(aux32 >> (14 * h + 7 * j)));
            const int signs0          = vcmpne4(static_cast<int>(signs & 0x08040201U));
            const int signs1          = vcmpne4(static_cast<int>(signs & 0x80402010U));
            const std::uint32_t b0    = (q >> (16 * j)) & 0xFFU;
            const std::uint32_t b1    = (q >> (16 * j + 8)) & 0xFFU;
            w[2 * j]     = vsub4(static_cast<int>(grid_at(grid, static_cast<int>(b0))) ^ signs0, signs0);
            w[2 * j + 1] = vsub4(static_cast<int>(grid_at(grid, static_cast<int>(b1))) ^ signs1, signs1);
        }
        dd = half_bits_to_float(r.w[0] & 0xFFFFU) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    }
}

template <int FMT>
__device__ __forceinline__ void gemm8t_decode_store(const GemmRegs& r, const std::uint32_t* __restrict__ grid, int sub, int h, bool valid,
                                                    float wscale, std::uint8_t* __restrict__ row_base, int unit_a, int unit_b, int swz) {
#ifdef STARLIGHT_GEMM_ABL_NODECODE
    {
        const std::uint32_t x = r.w[0] ^ r.w[1] ^ r.w[2] ^ r.w[3] ^ r.w[4] ^ r.w[5];
        *reinterpret_cast<uint2*>(row_base + 8 * (unit_a ^ swz)) = make_uint2(x, r.w[1]);
        *reinterpret_cast<uint2*>(row_base + 8 * (unit_b ^ swz)) = make_uint2(x + 1, r.w[2]);
        return;
    }
#endif
    int w[4];
    float dd;
    gemm_decode16<FMT>(r, grid, sub, h, w, dd);
#ifdef STARLIGHT_IQ_CELL_BREAK_GEMM8T
    if (h) { dd = -dd; }
#endif
    if (!valid) { dd = 0.0f; }
    const float s = dd * wscale;
    const float c = -128.0f * s;
    *reinterpret_cast<uint2*>(row_base + 8 * (unit_a ^ swz)) = make_uint2(gemm8_pack4(w[0], s, c), gemm8_pack4(w[1], s, c));
    *reinterpret_cast<uint2*>(row_base + 8 * (unit_b ^ swz)) = make_uint2(gemm8_pack4(w[2], s, c), gemm8_pack4(w[3], s, c));
}

template <int FMT, bool kFused, class RowOf>
__device__ __forceinline__ void gemm8t_mainloop(const std::uint8_t* __restrict__ W, const std::uint8_t* __restrict__ a_frag, int N, int K,
                                                int T, int t0, bool tiled_v, float wscale, RowOf row_of,
                                                std::uint8_t* __restrict__ Ws, const std::uint32_t* __restrict__ grid,
                                                F32x8 (&acc)[4][2]) {
    const int tid       = static_cast<int>(threadIdx.x);
    const int wave      = tid >> 5;
    const int lane      = tid & 31;
    const int lane16    = lane & 15;
    const int lane_half = lane >> 4;
    const int wm        = wave >> 1;
    const int wn        = wave & 1;

    const int a_row  = tid >> 2;
    const int q      = tid & 3;
    const int sb     = q >> 1;
    const int hh     = q & 1;
    const int a_swz  = (a_row >> 3) & 1;
    const int grow   = row_of(a_row);
    const bool row_ok = grow < N;
    const std::size_t row_bytes = static_cast<std::size_t>(K >> 8) * block_bytes(FMT);
    const std::uint8_t* wrow = W + static_cast<std::size_t>(row_ok ? grow : 0) * row_bytes;
    const int unit_a = FMT == kFmtIq4Xs ? 4 * sb + hh : 4 * sb + 2 * hh;
    const int unit_b = FMT == kFmtIq4Xs ? 4 * sb + 2 + hh : 4 * sb + 2 * hh + 1;

    const int ksteps = K >> 4;
    const int mtiles = (T + 15) >> 4;
    const std::uint8_t* abase[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int mt = (t0 >> 4) + wm * 4 + i;
        mt     = mt < mtiles - 1 ? mt : mtiles - 1;
        abase[i] = a_frag + static_cast<std::size_t>(__builtin_amdgcn_readfirstlane(mt * ksteps * 256));
    }
    const unsigned aoff = static_cast<unsigned>(lane) * 8U;

    const int nt = K / kGemmBK;
    auto gload = [&](int kt) {
        const std::uint8_t* blk = wrow + static_cast<std::size_t>(kt >> 2) * block_bytes(FMT);
        return gemm_load16<FMT>(blk, ((kt & 3) << 1) | sb, hh);
    };
    constexpr int P = kT8Prefetch;
    GemmRegs ar[P];
#pragma unroll
    for (int s = 0; s < P; ++s) { ar[s] = gload(s < nt ? s : nt - 1); }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) { acc[i][j] = F32x8{}; }
    }

    const int frag_k = 8 * (lane_half ^ (lane16 >> 3));
    const int wf_row0 = kFused ? wn * 16 + lane16 : wn * 32 + lane16;
    const int wf_row1 = kFused ? 32 + wn * 16 + lane16 : wn * 32 + 16 + lane16;

    for (int kt0 = 0; kt0 < nt; kt0 += P) {
#pragma unroll
        for (int s = 0; s < P; ++s) {
            const int kt = kt0 + s;
            if (kt < nt) {
                const int ka = tiled_v ? tiled_v_column(kt * kGemmBK) : kt * kGemmBK;
                I32x2 af[4][4];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#pragma unroll
                    for (int st = 0; st < 4; ++st) {
#ifdef STARLIGHT_GEMM_ABL_NOBLOAD
                        af[i][st] = I32x2{static_cast<int>(aoff) + ka + i, st + kt};
#else
                        af[i][st] = *reinterpret_cast<const I32x2*>(abase[i] + aoff + static_cast<unsigned>(ka >> 4) * 256U + static_cast<unsigned>(st) * 256U);
#endif
                    }
                }
                std::uint8_t* const wbuf = Ws + (kt & 1) * (kT8Rows * kT8Lds);
                gemm8t_decode_store<FMT>(ar[s], grid, ((kt & 3) << 1) | sb, hh, row_ok, wscale, wbuf + a_row * kT8Lds, unit_a, unit_b, a_swz);
                if (kt + P < nt) { ar[s] = gload(kt + P); }
                lds_barrier();
                const std::uint8_t* const rbuf = Ws + (kt & 1) * (kT8Rows * kT8Lds);
#pragma unroll
                for (int st = 0; st < 4; ++st) {
                    const I32x2 w0 = *reinterpret_cast<const I32x2*>(&rbuf[wf_row0 * kT8Lds + st * 16 + frag_k]);
                    const I32x2 w1 = *reinterpret_cast<const I32x2*>(&rbuf[wf_row1 * kT8Lds + st * 16 + frag_k]);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(STARLIGHT_GEMM_ABL_NOWMMA)
                        acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i][st], w0, acc[i][0]);
                        acc[i][1] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(af[i][st], w1, acc[i][1]);
#elif defined(STARLIGHT_GEMM_ABL_NOWMMA)
                        acc[i][0][0] += static_cast<float>(af[i][st][0]) + static_cast<float>(w0[0]);
                        acc[i][1][0] += static_cast<float>(af[i][st][1]) + static_cast<float>(w1[0]);
#endif
                    }
                }
            }
        }
    }
}

template <int FMT, class Epilogue>
__global__ __launch_bounds__(kT8Threads) void iq_gemm8t_kernel(const std::uint8_t* __restrict__ W, const std::uint8_t* __restrict__ a_frag,
                                                              const float* __restrict__ xs, int N, int K, int T, int tiled_v,
                                                              float wscale, Epilogue epilogue) {
    __shared__ __attribute__((aligned(16))) std::uint8_t smem[2 * kT8Rows * kT8Lds];
    __shared__ std::uint32_t s_grid[grid_entries<FMT>()];
    const std::uint32_t* grid = stage_grid<FMT, kT8Threads / 32>(s_grid, threadIdx.x);

    const int n0 = static_cast<int>(blockIdx.x) * kT8Rows;
    const int t0 = static_cast<int>(blockIdx.y) * kT8Tokens;
    F32x8 acc[4][2];
    gemm8t_mainloop<FMT, false>(W, a_frag, N, K, T, t0, tiled_v != 0, wscale, [&](int a_row) { return n0 + a_row; }, smem, grid, acc);

    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int wave      = static_cast<int>(threadIdx.x) >> 5;
    const int lane16    = lane & 15;
    const int lane_half = lane >> 4;
    const int wm        = wave >> 1;
    const int wn        = wave & 1;
    const float inv_w   = 1.0f / wscale;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int tok = t0 + wm * 64 + i * 16 + lane_half * 8 + e;
            if (tok >= T) { continue; }
            const float ts = xs[tok] * inv_w;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int row = n0 + wn * 32 + j * 16 + lane16;
                if (row < N) { epilogue.apply(row, tok, acc[i][j][e] * ts); }
            }
        }
    }
}

template <int FMT>
__global__ __launch_bounds__(kT8Threads) void iq_gemm8t_swiglu_kernel(const std::uint8_t* __restrict__ W,
                                                                     const std::uint8_t* __restrict__ a_frag,
                                                                     const float* __restrict__ xs, int NI, int K, int T, float wscale,
                                                                     std::uint16_t* __restrict__ out) {
    __shared__ __attribute__((aligned(16))) std::uint8_t smem[2 * kT8Rows * kT8Lds];
    __shared__ std::uint32_t s_grid[grid_entries<FMT>()];
    const std::uint32_t* grid = stage_grid<FMT, kT8Threads / 32>(s_grid, threadIdx.x);

    const int r0h = static_cast<int>(blockIdx.x) * (kT8Rows / 2);
    const int t0  = static_cast<int>(blockIdx.y) * kT8Tokens;
    F32x8 acc[4][2];
    gemm8t_mainloop<FMT, true>(
        W, a_frag, 2 * NI, K, T, t0, false, wscale,
        [&](int a_row) { return a_row < kT8Rows / 2 ? r0h + a_row : NI + r0h + (a_row - kT8Rows / 2); }, smem, grid, acc);

    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int wave      = static_cast<int>(threadIdx.x) >> 5;
    const int lane16    = lane & 15;
    const int lane_half = lane >> 4;
    const int wm        = wave >> 1;
    const int wn        = wave & 1;
    const float inv_w   = 1.0f / wscale;
    const int ch        = r0h + wn * 16 + lane16;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int tok = t0 + wm * 64 + i * 16 + lane_half * 8 + e;
            if (tok >= T) { continue; }
            const float ts = xs[tok] * inv_w;
            const float g  = acc[i][0][e] * ts;
            const float up = acc[i][1][e] * ts;
            out[static_cast<std::size_t>(tok) * NI + ch] = float_to_bf16_rne(g / (1.0f + expf(-g)) * up);
        }
    }
}

template <int FMT, class Epilogue>
inline void launch_gemm8t(bool tiled_v, const std::uint8_t* W, const std::uint8_t* a_frag, const float* xs, int N, int K, int T,
                          float wscale, const Epilogue& epilogue, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>((N + kT8Rows - 1) / kT8Rows), static_cast<unsigned>((T + kT8Tokens - 1) / kT8Tokens));
    hipLaunchKernelGGL((iq_gemm8t_kernel<FMT, Epilogue>), grid, dim3(kT8Threads), 0, stream, W, a_frag, xs, N, K, T, tiled_v ? 1 : 0,
                       wscale, epilogue);
}

template <int FMT>
inline void launch_gemm8t_swiglu(const std::uint8_t* W, const std::uint8_t* a_frag, const float* xs, int NI, int K, int T, float wscale,
                                 std::uint16_t* out, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(NI / (kT8Rows / 2)), static_cast<unsigned>((T + kT8Tokens - 1) / kT8Tokens));
    hipLaunchKernelGGL((iq_gemm8t_swiglu_kernel<FMT>), grid, dim3(kT8Threads), 0, stream, W, a_frag, xs, NI, K, T, wscale, out);
}

__global__ __launch_bounds__(256) void iq_quant_fp8_frag_kernel(const std::uint16_t* __restrict__ x, std::uint8_t* __restrict__ a_frag,
                                                                float* __restrict__ a_scales, int tokens, int K) {
    const int t      = static_cast<int>(blockIdx.x);
    const int tid    = static_cast<int>(threadIdx.x);
    const int nvec   = K / 8;
    const int n_kt   = K / 16;
    uint2* frag      = reinterpret_cast<uint2*>(a_frag);
    const std::int64_t tile_slots = static_cast<std::int64_t>(t >> 4) * n_kt * 32;
    const int r16 = t & 15;
#ifdef STARLIGHT_IQ_CELL_BREAK_QUANT8
    auto slot = [&](int c) -> std::int64_t { return tile_slots + static_cast<std::int64_t>(c >> 1) * 32 + ((c & 1) ^ 1) * 16 + r16; };
#else
    auto slot = [&](int c) -> std::int64_t { return tile_slots + static_cast<std::int64_t>(c >> 1) * 32 + (c & 1) * 16 + r16; };
#endif
    if (t >= tokens) {
        for (int c = tid; c < nvec; c += 256) { frag[slot(c)] = make_uint2(0u, 0u); }
        return;
    }
    const uint4* row = reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(t) * K);
    float amax = 0.0f;
    for (int c = tid; c < nvec; c += 256) {
        const uint4 v = row[c];
        const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            amax = fmaxf(amax, fabsf(__uint_as_float(w[i] << 16)));
            amax = fmaxf(amax, fabsf(__uint_as_float(w[i] & 0xffff0000u)));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) { amax = fmaxf(amax, __shfl_down(amax, off, 32)); }
    __shared__ float wave_max[8];
    if ((tid & 31) == 0) { wave_max[tid >> 5] = amax; }
    __syncthreads();
    float m = 0.0f;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) { m = fmaxf(m, wave_max[w2]); }
    const float scale = m > 0.0f ? (m / 448.0f) : 1.0f;
    if (tid == 0) { a_scales[t] = scale; }
    const float inv = 1.0f / scale;
    for (int c = tid; c < nvec; c += 256) {
        const uint4 v = row[c];
        const std::uint32_t w[4] = {v.x, v.y, v.z, v.w};
        int p0 = __builtin_amdgcn_cvt_pk_fp8_f32(__uint_as_float(w[0] << 16) * inv, __uint_as_float(w[0] & 0xffff0000u) * inv, 0, false);
        p0     = __builtin_amdgcn_cvt_pk_fp8_f32(__uint_as_float(w[1] << 16) * inv, __uint_as_float(w[1] & 0xffff0000u) * inv, p0, true);
        int p1 = __builtin_amdgcn_cvt_pk_fp8_f32(__uint_as_float(w[2] << 16) * inv, __uint_as_float(w[2] & 0xffff0000u) * inv, 0, false);
        p1     = __builtin_amdgcn_cvt_pk_fp8_f32(__uint_as_float(w[3] << 16) * inv, __uint_as_float(w[3] & 0xffff0000u) * inv, p1, true);
        frag[slot(c)] = make_uint2(static_cast<std::uint32_t>(p0), static_cast<std::uint32_t>(p1));
    }
}

inline void launch_quant_fp8_frag(const std::uint16_t* x, std::uint8_t* a_frag, float* a_scales, int tokens, int K, hipStream_t stream) {
    const int rows = (tokens + 15) & ~15;
    hipLaunchKernelGGL(iq_quant_fp8_frag_kernel, dim3(static_cast<unsigned>(rows)), dim3(256), 0, stream, x, a_frag, a_scales, tokens, K);
}

template <class Epilogue>
inline void launch_gemm8t_fmt(int fmt, bool tiled_v, const std::uint8_t* W, const std::uint8_t* a_frag, const float* xs, int N, int K,
                              int T, float wscale, const Epilogue& epilogue, hipStream_t stream) {
    switch (fmt) {
    case kFmtIq4Xs: launch_gemm8t<kFmtIq4Xs>(tiled_v, W, a_frag, xs, N, K, T, wscale, epilogue, stream); break;
    case kFmtIq3S: launch_gemm8t<kFmtIq3S>(tiled_v, W, a_frag, xs, N, K, T, wscale, epilogue, stream); break;
    default: launch_gemm8t<kFmtIq3Xxs>(tiled_v, W, a_frag, xs, N, K, T, wscale, epilogue, stream); break;
    }
}

inline void launch_gemm8t_swiglu_fmt(int fmt, const std::uint8_t* W, const std::uint8_t* a_frag, const float* xs, int NI, int K, int T,
                                     float wscale, std::uint16_t* out, hipStream_t stream) {
    switch (fmt) {
    case kFmtIq4Xs: launch_gemm8t_swiglu<kFmtIq4Xs>(W, a_frag, xs, NI, K, T, wscale, out, stream); break;
    case kFmtIq3S: launch_gemm8t_swiglu<kFmtIq3S>(W, a_frag, xs, NI, K, T, wscale, out, stream); break;
    default: launch_gemm8t_swiglu<kFmtIq3Xxs>(W, a_frag, xs, NI, K, T, wscale, out, stream); break;
    }
}

}
