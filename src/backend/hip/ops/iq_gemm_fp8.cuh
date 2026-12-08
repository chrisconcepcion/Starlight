#pragma once

#include "backend/hip/ops/iq_gemm.cuh"

namespace starlight::ops::detail::iq {

constexpr int kGemmLds8 = 80;

using I32x2 = int __attribute__((ext_vector_type(2)));

__device__ __forceinline__ std::uint32_t gemm8_pack4(int w, float s, float c) {
    const std::uint32_t u = static_cast<std::uint32_t>(w) ^ 0x80808080U;
    const float f0 = __builtin_fmaf(static_cast<float>(u & 0xFFU), s, c);
    const float f1 = __builtin_fmaf(static_cast<float>((u >> 8) & 0xFFU), s, c);
    const float f2 = __builtin_fmaf(static_cast<float>((u >> 16) & 0xFFU), s, c);
    const float f3 = __builtin_fmaf(static_cast<float>(u >> 24), s, c);
#if defined(__HIP_DEVICE_COMPILE__)
    int pk = __builtin_amdgcn_cvt_pk_fp8_f32(f0, f1, 0, false);
    pk     = __builtin_amdgcn_cvt_pk_fp8_f32(f2, f3, pk, true);
    return static_cast<std::uint32_t>(pk);
#else
    (void)f0; (void)f1; (void)f2; (void)f3;
    return 0;
#endif
}

template <int FMT>
__device__ __forceinline__ void gemm8_decode_store(const GemmRegs& r, const std::uint32_t* __restrict__ grid, int sub,
                                                   bool valid, float wscale, std::uint8_t* __restrict__ row_base,
                                                   int unit0, int swz) {
#ifdef STARLIGHT_GEMM_ABL_NODECODE
    {
        const std::uint32_t x = r.w[0] ^ r.w[1] ^ r.w[2] ^ r.w[3] ^ r.w[4] ^ r.w[5];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            *reinterpret_cast<uint2*>(row_base + 8 * ((unit0 + j) ^ swz)) = make_uint2(x + j, r.w[1 + (j & 3)]);
        }
        return;
    }
#endif
    int w[8];
    float dd;
    gemm_decode<FMT>(r, grid, sub, w, dd);
#ifdef STARLIGHT_IQ_CELL_BREAK_GEMM8
    if (sub & 1) { dd = -dd; }
#endif
    if (!valid) { dd = 0.0f; }
    const float s = dd * wscale;
    const float c = -128.0f * s;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const std::uint32_t p0 = gemm8_pack4(w[2 * j], s, c);
        const std::uint32_t p1 = gemm8_pack4(w[2 * j + 1], s, c);
        *reinterpret_cast<uint2*>(row_base + 8 * ((unit0 + j) ^ swz)) = make_uint2(p0, p1);
    }
}

template <int FMT, int BN, class RowOf>
__device__ __forceinline__ void gemm8_mainloop(const std::uint8_t* __restrict__ W, const std::uint8_t* __restrict__ x8,
                                               int N, int K, int T, int t0, bool tiled_v, float wscale, RowOf row_of,
                                               std::uint8_t* __restrict__ As, std::uint8_t* __restrict__ Bs,
                                               const std::uint32_t* __restrict__ grid,
                                               F32x8 (&acc)[GemmShape<BN>::RF][GemmShape<BN>::TF]) {
    using S = GemmShape<BN>;
    constexpr int kBPasses = (BN + 63) / 64;
    const int tid       = static_cast<int>(threadIdx.x);
    const int wave      = tid >> 5;
    const int lane      = tid & 31;
    const int lane16    = lane & 15;
    const int lane_half = lane >> 4;
    const int wr        = wave % S::WR;
    const int wt        = wave / S::WR;

    const int a_row  = tid >> 1;
    const int a_half = tid & 1;
    const int a_swz  = (a_row >> 3) & 1;
    const int grow   = row_of(a_row);
    const bool row_ok = grow < N;
    const std::size_t row_bytes = static_cast<std::size_t>(K >> 8) * block_bytes(FMT);
    const std::uint8_t* wrow = W + static_cast<std::size_t>(row_ok ? grow : 0) * row_bytes;
    std::uint8_t* a_base     = As + a_row * kGemmLds8;

    const int b_chunk = tid & 3;
    const int b_tok0  = tid >> 2;
    const int b_swz   = (b_tok0 >> 3) & 1;
    const int nt      = K / kGemmBK;

    auto gload = [&](int kt) {
        const std::uint8_t* blk = wrow + static_cast<std::size_t>(kt >> 2) * block_bytes(FMT);
        return gemm_load<FMT>(blk, ((kt & 3) << 1) | a_half);
    };
    constexpr int P = S::PREFETCH;
    GemmRegs ar[P];
#pragma unroll
    for (int s = 0; s < P; ++s) { ar[s] = gload(s < nt ? s : nt - 1); }
    uint4 br[kBPasses];
    auto load_b = [&](int kt) {
        int kk = kt * kGemmBK + b_chunk * 16;
        if (tiled_v) { kk = tiled_v_column(kk); }
#pragma unroll
        for (int i = 0; i < kBPasses; ++i) {
            const int tl  = b_tok0 + 64 * i;
            const int tok = t0 + tl;
#ifdef STARLIGHT_GEMM_ABL_NOBLOAD
            br[i] = make_uint4(static_cast<std::uint32_t>(kk + tok), static_cast<std::uint32_t>(kk) ^ 0x38383838U, static_cast<std::uint32_t>(tok), static_cast<std::uint32_t>(kk));
#else
            br[i] = (tl < BN && tok < T) ? *reinterpret_cast<const uint4*>(x8 + static_cast<std::int64_t>(tok) * K + kk)
                                         : make_uint4(0, 0, 0, 0);
#endif
        }
    };
    load_b(0);

#pragma unroll
    for (int f = 0; f < S::RF; ++f) {
#pragma unroll
        for (int j = 0; j < S::TF; ++j) { acc[f][j] = F32x8{}; }
    }

    const int frag_k = 8 * (lane_half ^ (lane16 >> 3));

    for (int kt0 = 0; kt0 < nt; kt0 += P) {
#pragma unroll
        for (int s = 0; s < P; ++s) {
            const int kt = kt0 + s;
            if (kt < nt) {
                lds_barrier();
                gemm8_decode_store<FMT>(ar[s], grid, ((kt & 3) << 1) | a_half, row_ok, wscale, a_base, a_half * 4, a_swz);
#pragma unroll
                for (int i = 0; i < kBPasses; ++i) {
                    const int tl = b_tok0 + 64 * i;
                    if (tl < BN) {
                        std::uint8_t* d = Bs + tl * kGemmLds8;
                        *reinterpret_cast<uint2*>(d + 8 * ((2 * b_chunk) ^ b_swz))     = make_uint2(br[i].x, br[i].y);
                        *reinterpret_cast<uint2*>(d + 8 * ((2 * b_chunk + 1) ^ b_swz)) = make_uint2(br[i].z, br[i].w);
                    }
                }
                lds_barrier();
                if (kt + P < nt) { ar[s] = gload(kt + P); }
                if (kt + 1 < nt) { load_b(kt + 1); }
#pragma unroll
                for (int ks = 0; ks < kGemmBK / 16; ++ks) {
                    I32x2 a[S::RF];
                    I32x2 b[S::TF];
#pragma unroll
                    for (int f = 0; f < S::RF; ++f) {
                        a[f] = *reinterpret_cast<const I32x2*>(&As[(wr * (16 * S::RF) + f * 16 + lane16) * kGemmLds8 + ks * 16 + frag_k]);
                    }
#pragma unroll
                    for (int j = 0; j < S::TF; ++j) {
                        b[j] = *reinterpret_cast<const I32x2*>(&Bs[(wt * (16 * S::TF) + j * 16 + lane16) * kGemmLds8 + ks * 16 + frag_k]);
                    }
#pragma unroll
                    for (int f = 0; f < S::RF; ++f) {
#pragma unroll
                        for (int j = 0; j < S::TF; ++j) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(STARLIGHT_GEMM_ABL_NOWMMA)
                            acc[f][j] = __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a[f], b[j], acc[f][j]);
#elif defined(STARLIGHT_GEMM_ABL_NOWMMA)
                            acc[f][j][0] += static_cast<float>(a[f][0]) + static_cast<float>(b[j][0]);
#endif
                        }
                    }
                }
            }
        }
    }
}

template <int FMT, int BN, class Epilogue>
__global__ __launch_bounds__(kGemmThreads) void iq_gemm8_kernel(const std::uint8_t* __restrict__ W,
                                                               const std::uint8_t* __restrict__ x8,
                                                               const float* __restrict__ xs, int N, int K, int T,
                                                               int tiled_v, float wscale, Epilogue epilogue) {
    using S = GemmShape<BN>;
    __shared__ __attribute__((aligned(16))) std::uint8_t smem[(kGemmBM + BN) * kGemmLds8];
    __shared__ std::uint32_t s_grid[grid_entries<FMT>()];
    const std::uint32_t* grid = stage_grid<FMT, kGemmThreads / 32>(s_grid, threadIdx.x);
    std::uint8_t* As = smem;
    std::uint8_t* Bs = smem + kGemmBM * kGemmLds8;

    const int r0 = static_cast<int>(blockIdx.x) * kGemmBM;
    const int t0 = static_cast<int>(blockIdx.y) * BN;
    F32x8 acc[S::RF][S::TF];
    gemm8_mainloop<FMT, BN>(W, x8, N, K, T, t0, tiled_v != 0, wscale, [&](int a_row) { return r0 + a_row; }, As, Bs, grid, acc);

    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int wave      = static_cast<int>(threadIdx.x) >> 5;
    const int lane16    = lane & 15;
    const int lane_half = lane >> 4;
    const int wr        = wave % S::WR;
    const int wt        = wave / S::WR;
    const float inv_w   = 1.0f / wscale;
#pragma unroll
    for (int f = 0; f < S::RF; ++f) {
#pragma unroll
        for (int j = 0; j < S::TF; ++j) {
            const int tok = t0 + wt * (16 * S::TF) + j * 16 + lane16;
            const int row = r0 + wr * (16 * S::RF) + f * 16 + lane_half * 8;
            if (tok >= T) { continue; }
            const float ts = xs[tok] * inv_w;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (row + i < N) { epilogue.apply(row + i, tok, acc[f][j][i] * ts); }
            }
        }
    }
}

template <int FMT, int BN>
__global__ __launch_bounds__(kGemmThreads) void iq_gemm8_swiglu_kernel(const std::uint8_t* __restrict__ W,
                                                                      const std::uint8_t* __restrict__ x8,
                                                                      const float* __restrict__ xs, int NI, int K, int T,
                                                                      float wscale, std::uint16_t* __restrict__ out) {
    using S = GemmShape<BN>;
    constexpr int kSmemBytes = (kGemmBM + BN) * kGemmLds8;
    __shared__ __attribute__((aligned(16))) std::uint8_t smem[kSmemBytes];
    __shared__ std::uint32_t s_grid[grid_entries<FMT>()];
    const std::uint32_t* grid = stage_grid<FMT, kGemmThreads / 32>(s_grid, threadIdx.x);
    std::uint8_t* As = smem;
    std::uint8_t* Bs = smem + kGemmBM * kGemmLds8;

    const int r0h = static_cast<int>(blockIdx.x) * (kGemmBM / 2);
    const int t0  = static_cast<int>(blockIdx.y) * BN;
    F32x8 acc[S::RF][S::TF];
    gemm8_mainloop<FMT, BN>(
        W, x8, 2 * NI, K, T, t0, false, wscale,
        [&](int a_row) { return a_row < kGemmBM / 2 ? r0h + a_row : NI + r0h + (a_row - kGemmBM / 2); }, As, Bs, grid, acc);

    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int wave      = static_cast<int>(threadIdx.x) >> 5;
    const int lane16    = lane & 15;
    const int lane_half = lane >> 4;
    const int wr        = wave % S::WR;
    const int wt        = wave / S::WR;
    constexpr int kHalf = S::WR / 2;
    float* xch          = reinterpret_cast<float*>(smem);
    const int pair      = (wr % kHalf) + kHalf * wt;
    constexpr int JC = (4 * S::RF * S::TF * 1024 <= kSmemBytes) ? S::TF
                       : (4 * S::RF * (S::TF / 2) * 1024 <= kSmemBytes) ? S::TF / 2
                       : (4 * S::RF * (S::TF / 4) * 1024 <= kSmemBytes) ? S::TF / 4 : S::TF / 8;
    const float inv_w = 1.0f / wscale;

#pragma unroll
    for (int jc = 0; jc < S::TF; jc += JC) {
        __syncthreads();
        if (wr >= kHalf) {
#pragma unroll
            for (int f = 0; f < S::RF; ++f) {
#pragma unroll
                for (int jj = 0; jj < JC; ++jj) {
                    const int j = jc + jj;
                    float4* d = reinterpret_cast<float4*>(xch + (((pair * (S::RF * JC) + f * JC + jj) * 32 + lane) * 8));
                    d[0] = make_float4(acc[f][j][0], acc[f][j][1], acc[f][j][2], acc[f][j][3]);
                    d[1] = make_float4(acc[f][j][4], acc[f][j][5], acc[f][j][6], acc[f][j][7]);
                }
            }
        }
        __syncthreads();
        if (wr < kHalf) {
#pragma unroll
            for (int f = 0; f < S::RF; ++f) {
#pragma unroll
                for (int jj = 0; jj < JC; ++jj) {
                    const int j   = jc + jj;
                    const int tok = t0 + wt * (16 * S::TF) + j * 16 + lane16;
                    const int row = r0h + wr * (16 * S::RF) + f * 16 + lane_half * 8;
                    if (tok >= T) { continue; }
                    const float ts = xs[tok] * inv_w;
                    const float4* u = reinterpret_cast<const float4*>(xch + (((pair * (S::RF * JC) + f * JC + jj) * 32 + lane) * 8));
                    const float4 u0 = u[0];
                    const float4 u1 = u[1];
                    const float uv[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float g  = acc[f][j][i] * ts;
                        const float up = uv[i] * ts;
                        out[static_cast<std::size_t>(tok) * NI + row + i] = float_to_bf16_rne(g / (1.0f + expf(-g)) * up);
                    }
                }
            }
        }
    }
}

template <int FMT, int BN, class Epilogue>
inline void launch_gemm8_bn(bool tiled_v, const std::uint8_t* W, const std::uint8_t* x8, const float* xs, int N, int K,
                            int T, float wscale, const Epilogue& epilogue, hipStream_t stream) {
    static_assert(BN == 128 || BN == 256, "the fp8 route has 128 / 256 token tiles");
    const dim3 grid(static_cast<unsigned>((N + kGemmBM - 1) / kGemmBM), static_cast<unsigned>((T + BN - 1) / BN));
    hipLaunchKernelGGL((iq_gemm8_kernel<FMT, BN, Epilogue>), grid, dim3(kGemmThreads), 0, stream, W, x8, xs, N, K, T,
                       tiled_v ? 1 : 0, wscale, epilogue);
}

template <int FMT, int BN>
inline void launch_gemm8_swiglu_bn(const std::uint8_t* W, const std::uint8_t* x8, const float* xs, int NI, int K, int T,
                                   float wscale, std::uint16_t* out, hipStream_t stream) {
    static_assert(BN == 128 || BN == 256, "the fp8 route has 128 / 256 token tiles");
    const dim3 grid(static_cast<unsigned>(NI / (kGemmBM / 2)), static_cast<unsigned>((T + BN - 1) / BN));
    hipLaunchKernelGGL((iq_gemm8_swiglu_kernel<FMT, BN>), grid, dim3(kGemmThreads), 0, stream, W, x8, xs, NI, K, T, wscale,
                       out);
}

}
