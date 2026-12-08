#pragma once

#include "backend/hip/ops/iq_gemv.cuh"

#include <atomic>
#include <cstdlib>

namespace starlight::ops::detail::iq {

constexpr int kGemmBM         = 128;
constexpr int kGemmBN         = 128;
constexpr int kGemmBK         = 64;
constexpr int kGemmLds        = 72;
constexpr int kGemmThreads    = 256;
constexpr int kGemmMinTokens  = 9;

template <int BN>
struct GemmShape {
    static_assert(BN == 16 || BN == 32 || BN == 64 || BN == 128 || BN == 256, "BN must be 16/32/64/128/256");
    static constexpr int WR       = BN == 16 ? 8 : 4;
    static constexpr int WT       = 8 / WR;
    static constexpr int RF       = kGemmBM / (16 * WR);
    static constexpr int TF       = BN / (16 * WT);
    static constexpr int B_PASSES = (BN + 31) / 32;
    static constexpr int PREFETCH = BN <= 32 ? 4 : 2;
};

__device__ __forceinline__ void lds_barrier() {
#if defined(__gfx1200__) || defined(__gfx1201__)
    asm volatile("s_wait_dscnt 0x0\n\ts_barrier_signal -1\n\ts_barrier_wait -1" ::: "memory");
#else
    __syncthreads();
#endif
}

using Bf16x8 = short __attribute__((ext_vector_type(8)));
using F32x8  = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ std::uint32_t gemm_bf16_bits(float x) {
    const std::uint32_t bits = __float_as_uint(x);
    return (bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16;
}

constexpr float kGemmTruncBias = 1.0f + 1.0f / 512.0f;

struct GemmRegs {
    std::uint32_t w[6];
};

template <int FMT>
__device__ __forceinline__ GemmRegs gemm_load(const std::uint8_t* __restrict__ blk, int sub) {
    GemmRegs r;
#ifdef STARLIGHT_GEMM_ABL_NOWLOAD
    {
        const std::uint32_t h = static_cast<std::uint32_t>(reinterpret_cast<std::uintptr_t>(blk)) * 2654435761U + static_cast<std::uint32_t>(sub) * 40503U;
#pragma unroll
        for (int i = 0; i < 6; ++i) { r.w[i] = h * static_cast<std::uint32_t>(2 * i + 1) + 0x9E3779B9U * static_cast<std::uint32_t>(i); }
        return r;
    }
#endif
#pragma unroll
    for (int i = 0; i < 6; ++i) { r.w[i] = 0; }
    if constexpr (FMT == kFmtIq4Xs) {
        r.w[0] = static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(blk)) |
                 (static_cast<std::uint32_t>(*reinterpret_cast<const std::uint16_t*>(blk + 2)) << 16);
        r.w[1] = blk[4 + (sub >> 1)];
        const std::uint32_t* qs = reinterpret_cast<const std::uint32_t*>(blk + 8) + 4 * sub;
#pragma unroll
        for (int j = 0; j < 4; ++j) { r.w[2 + j] = qs[j]; }
    } else if constexpr (FMT == kFmtIq3S) {
        const std::uint32_t d_bits = *reinterpret_cast<const std::uint16_t*>(blk);
        const std::uint8_t* qs     = blk + 2 + 8 * sub;
        const std::uint32_t qh     = blk[66 + sub];
        const std::uint32_t sc4    = (blk[106 + (sub >> 1)] >> (4 * (sub & 1))) & 0x0FU;
        r.w[0] = d_bits | (qh << 16) | (sc4 << 24);
        r.w[1] = ld32_u16(qs);
        r.w[2] = ld32_u16(qs + 4);
        r.w[3] = ld32_u16(blk + 74 + 4 * sub);
    } else {
        const std::uint8_t* qs = blk + 2;
        r.w[0] = *reinterpret_cast<const std::uint16_t*>(blk);
        r.w[1] = ld32_u16(qs + 8 * sub);
        r.w[2] = ld32_u16(qs + 8 * sub + 4);
        r.w[3] = ld32_u16(qs + 64 + 4 * sub);
    }
    return r;
}

#ifdef STARLIGHT_GEMM_ABL_NOGRID
__device__ __forceinline__ std::uint32_t grid_at(const std::uint32_t*, int i) { return static_cast<std::uint32_t>(i) * 0x01010101U + 0x01010101U; }
#else
__device__ __forceinline__ std::uint32_t grid_at(const std::uint32_t* grid, int i) { return grid[i]; }
#endif

template <int FMT>
__device__ __forceinline__ void gemm_decode(const GemmRegs& r, const std::uint32_t* __restrict__ grid,
                                            int sub, int (&w)[8], float& dd) {
    if constexpr (FMT == kFmtIq4Xs) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int2 v = table16(static_cast<int>(r.w[2 + j]));
            w[j]         = v.x;
            w[j + 4]     = v.y;
        }
        const std::uint32_t scales_h = r.w[0] >> 16;
        const std::uint32_t scales_l = r.w[1];
        const int ls = static_cast<int>(((scales_l >> (4 * (sub & 1))) & 0x0FU) |
                                        (((scales_h >> (2 * sub)) & 0x03U) << 4));
        dd = half_bits_to_float(r.w[0] & 0xFFFFU) * static_cast<float>(ls - 32);
    } else if constexpr (FMT == kFmtIq3S) {
        const int qh             = static_cast<int>((r.w[0] >> 16) & 0xFFU);
        const int sc4            = static_cast<int>(r.w[0] >> 24);
        const std::uint32_t q_lo = r.w[1];
        const std::uint32_t q_hi = r.w[2];
        const std::uint32_t s32  = r.w[3];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const std::uint32_t b0 = (l0 < 4 ? (q_lo >> (8 * l0)) : (q_hi >> (8 * (l0 - 4)))) & 0xFFU;
            const std::uint32_t b1 =
                (l0 + 1 < 4 ? (q_lo >> (8 * (l0 + 1))) : (q_hi >> (8 * (l0 + 1 - 4)))) & 0xFFU;
            const int i0 = static_cast<int>(b0) | ((qh << (8 - l0)) & 0x100);
            const int i1 = static_cast<int>(b1) | ((qh << (7 - l0)) & 0x100);
            const int gx = static_cast<int>(grid_at(grid, i0));
            const int gy = static_cast<int>(grid_at(grid, i1));
            const std::uint32_t sg = (s32 >> (8 * (l0 / 2))) & 0xFFU;
            const int signs0 = vcmpne4(static_cast<int>(((sg & 0x03U) << 7) | ((sg & 0x0CU) << 21)));
            const int signs1 = vcmpne4(static_cast<int>(((sg & 0x30U) << 3) | ((sg & 0xC0U) << 17)));
            w[l0]     = vsub4(gx ^ signs0, signs0);
            w[l0 + 1] = vsub4(gy ^ signs1, signs1);
        }
        dd = half_bits_to_float(r.w[0] & 0xFFFFU) * static_cast<float>(1 + 2 * sc4);
    } else {
        const std::uint32_t q_lo  = r.w[1];
        const std::uint32_t q_hi  = r.w[2];
        const std::uint32_t aux32 = r.w[3];
#pragma unroll
        for (int l0 = 0; l0 < 8; l0 += 2) {
            const std::uint32_t signs = unpack_ksigns(static_cast<std::uint8_t>(aux32 >> (7 * l0 / 2)));
            const int signs0          = vcmpne4(static_cast<int>(signs & 0x08040201U));
            const int signs1          = vcmpne4(static_cast<int>(signs & 0x80402010U));
            const std::uint32_t b0 = (l0 < 4 ? (q_lo >> (8 * l0)) : (q_hi >> (8 * (l0 - 4)))) & 0xFFU;
            const std::uint32_t b1 =
                (l0 + 1 < 4 ? (q_lo >> (8 * (l0 + 1))) : (q_hi >> (8 * (l0 + 1 - 4)))) & 0xFFU;
            w[l0]     = vsub4(static_cast<int>(grid_at(grid, static_cast<int>(b0))) ^ signs0, signs0);
            w[l0 + 1] = vsub4(static_cast<int>(grid_at(grid, static_cast<int>(b1))) ^ signs1, signs1);
        }
        dd = half_bits_to_float(r.w[0] & 0xFFFFU) * (0.5f + static_cast<float>(aux32 >> 28)) * 0.5f;
    }
}

template <int FMT>
__device__ __forceinline__ void gemm_decode_store(const GemmRegs& r, const std::uint32_t* __restrict__ grid,
                                                  int sub, bool valid, std::uint16_t* __restrict__ dst) {
#ifdef STARLIGHT_GEMM_ABL_NODECODE
    {
        uint4* d0 = reinterpret_cast<uint4*>(dst);
        const std::uint32_t x = r.w[0] ^ r.w[1] ^ r.w[2] ^ r.w[3] ^ r.w[4] ^ r.w[5];
#pragma unroll
        for (int v = 0; v < 4; ++v) { d0[v] = make_uint4(x + v, r.w[1], r.w[2], r.w[3]); }
        return;
    }
#endif
    int w[8];
    float dd;
    gemm_decode<FMT>(r, grid, sub, w, dd);
#ifdef STARLIGHT_IQ_CELL_BREAK_GEMM
    if (sub & 1) { dd = -dd; }
#endif
    if (!valid) { dd = 0.0f; }
    const float s = dd * kGemmTruncBias;
    const float c = -128.0f * s;
    std::uint32_t packed[16];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const std::uint32_t u = static_cast<std::uint32_t>(w[g]) ^ 0x80808080U;
        const float f0 = __builtin_fmaf(static_cast<float>(u & 0xFFU), s, c);
        const float f1 = __builtin_fmaf(static_cast<float>((u >> 8) & 0xFFU), s, c);
        const float f2 = __builtin_fmaf(static_cast<float>((u >> 16) & 0xFFU), s, c);
        const float f3 = __builtin_fmaf(static_cast<float>(u >> 24), s, c);
        packed[2 * g]     = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302U);
        packed[2 * g + 1] = __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302U);
    }
    uint4* d = reinterpret_cast<uint4*>(dst);
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        d[v] = make_uint4(packed[4 * v], packed[4 * v + 1], packed[4 * v + 2], packed[4 * v + 3]);
    }
}

__device__ __forceinline__ int tiled_v_column(int c) {
    const int head_g = c >> 7;
    const int head_e = (head_g & 15) * 3 + (head_g >> 4);
    return (head_e << 7) | (c & 127);
}

template <int FMT, int BN, class RowOf>
__device__ __forceinline__ void gemm_mainloop(const std::uint8_t* __restrict__ W, const std::uint16_t* __restrict__ x,
                                              int N, int K, int T, int t0, bool tiled_v, RowOf row_of,
                                              std::uint16_t* __restrict__ As, std::uint16_t* __restrict__ Bs,
                                              const std::uint32_t* __restrict__ grid,
                                              F32x8 (&acc)[GemmShape<BN>::RF][GemmShape<BN>::TF]) {
    using S = GemmShape<BN>;
    const int tid       = static_cast<int>(threadIdx.x);
    const int wave      = tid >> 5;
    const int lane      = tid & 31;
    const int lane16    = lane & 15;
    const int lane_half = lane >> 4;
    const int wr        = wave % S::WR;
    const int wt        = wave / S::WR;

    const int a_row = tid >> 1;
    const int a_half = tid & 1;
    const int grow  = row_of(a_row);
    const bool row_ok = grow < N;
    const std::size_t row_bytes = static_cast<std::size_t>(K >> 8) * block_bytes(FMT);
    const std::uint8_t* wrow = W + static_cast<std::size_t>(row_ok ? grow : 0) * row_bytes;

    const int b_chunk = tid & 7;
    const int b_tok0  = tid >> 3;
    const int nt      = K / kGemmBK;

    auto gload = [&](int kt) {
        const std::uint8_t* blk = wrow + static_cast<std::size_t>(kt >> 2) * block_bytes(FMT);
        return gemm_load<FMT>(blk, ((kt & 3) << 1) | a_half);
    };
    constexpr int P = S::PREFETCH;
    GemmRegs ar[P];
#pragma unroll
    for (int s = 0; s < P; ++s) { ar[s] = gload(s < nt ? s : nt - 1); }
    uint4 br[S::B_PASSES];
    auto load_b = [&](int kt) {
        int kk = kt * kGemmBK + b_chunk * 8;
        if (tiled_v) { kk = tiled_v_column(kk); }
#pragma unroll
        for (int i = 0; i < S::B_PASSES; ++i) {
            const int tl  = b_tok0 + 32 * i;
            const int tok = t0 + tl;
#ifdef STARLIGHT_GEMM_ABL_NOBLOAD
            br[i] = make_uint4(static_cast<std::uint32_t>(kk + tok), static_cast<std::uint32_t>(kk) ^ 0x3C00U, static_cast<std::uint32_t>(tok), static_cast<std::uint32_t>(kk));
#else
            br[i] = (tl < BN && tok < T) ? *reinterpret_cast<const uint4*>(x + static_cast<std::int64_t>(tok) * K + kk)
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

    for (int kt0 = 0; kt0 < nt; kt0 += P) {
#pragma unroll
        for (int s = 0; s < P; ++s) {
            const int kt = kt0 + s;
            if (kt < nt) {
                lds_barrier();
                gemm_decode_store<FMT>(ar[s], grid, ((kt & 3) << 1) | a_half, row_ok, &As[a_row * kGemmLds + a_half * 32]);
#pragma unroll
                for (int i = 0; i < S::B_PASSES; ++i) {
                    const int tl = b_tok0 + 32 * i;
                    if (tl < BN) { *reinterpret_cast<uint4*>(&Bs[tl * kGemmLds + b_chunk * 8]) = br[i]; }
                }
                lds_barrier();
                if (kt + P < nt) { ar[s] = gload(kt + P); }
                if (kt + 1 < nt) { load_b(kt + 1); }
#pragma unroll
                for (int ks = 0; ks < kGemmBK / 16; ++ks) {
                    Bf16x8 a[S::RF];
                    Bf16x8 b[S::TF];
#pragma unroll
                    for (int f = 0; f < S::RF; ++f) {
                        a[f] = *reinterpret_cast<const Bf16x8*>(
                            &As[(wr * (16 * S::RF) + f * 16 + lane16) * kGemmLds + ks * 16 + lane_half * 8]);
                    }
#pragma unroll
                    for (int j = 0; j < S::TF; ++j) {
                        b[j] = *reinterpret_cast<const Bf16x8*>(
                            &Bs[(wt * (16 * S::TF) + j * 16 + lane16) * kGemmLds + ks * 16 + lane_half * 8]);
                    }
#pragma unroll
                    for (int f = 0; f < S::RF; ++f) {
#pragma unroll
                        for (int j = 0; j < S::TF; ++j) {
#if defined(__HIP_DEVICE_COMPILE__) && !defined(STARLIGHT_GEMM_ABL_NOWMMA)
                            acc[f][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[f], b[j], acc[f][j]);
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
__global__ __launch_bounds__(kGemmThreads) void iq_gemm_kernel(const std::uint8_t* __restrict__ W,
                                                              const std::uint16_t* __restrict__ x,
                                                              int N, int K, int T, int tiled_v, Epilogue epilogue) {
    using S = GemmShape<BN>;
    __shared__ __attribute__((aligned(16))) std::uint16_t smem[(kGemmBM + BN) * kGemmLds];
    __shared__ std::uint32_t s_grid[grid_entries<FMT>()];
    const std::uint32_t* grid = stage_grid<FMT, kGemmThreads / 32>(s_grid, threadIdx.x);
    std::uint16_t* As = smem;
    std::uint16_t* Bs = smem + kGemmBM * kGemmLds;

    const int r0 = static_cast<int>(blockIdx.x) * kGemmBM;
    const int t0 = static_cast<int>(blockIdx.y) * BN;
    F32x8 acc[S::RF][S::TF];
    gemm_mainloop<FMT, BN>(W, x, N, K, T, t0, tiled_v != 0, [&](int a_row) { return r0 + a_row; }, As, Bs, grid, acc);

    const int lane      = static_cast<int>(threadIdx.x) & 31;
    const int wave      = static_cast<int>(threadIdx.x) >> 5;
    const int lane16    = lane & 15;
    const int lane_half = lane >> 4;
    const int wr        = wave % S::WR;
    const int wt        = wave / S::WR;
#pragma unroll
    for (int f = 0; f < S::RF; ++f) {
#pragma unroll
        for (int j = 0; j < S::TF; ++j) {
            const int tok = t0 + wt * (16 * S::TF) + j * 16 + lane16;
            const int row = r0 + wr * (16 * S::RF) + f * 16 + lane_half * 8;
            if (tok >= T) { continue; }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (row + i < N) { epilogue.apply(row + i, tok, acc[f][j][i]); }
            }
        }
    }
}

template <int FMT, int BN>
__global__ __launch_bounds__(kGemmThreads) void iq_gemm_swiglu_kernel(const std::uint8_t* __restrict__ W,
                                                                     const std::uint16_t* __restrict__ x,
                                                                     int NI, int K, int T,
                                                                     std::uint16_t* __restrict__ out) {
    using S = GemmShape<BN>;
    __shared__ __attribute__((aligned(16))) std::uint16_t smem[(kGemmBM + BN) * kGemmLds];
    __shared__ std::uint32_t s_grid[grid_entries<FMT>()];
    const std::uint32_t* grid = stage_grid<FMT, kGemmThreads / 32>(s_grid, threadIdx.x);
    std::uint16_t* As = smem;
    std::uint16_t* Bs = smem + kGemmBM * kGemmLds;

    const int r0h = static_cast<int>(blockIdx.x) * (kGemmBM / 2);
    const int t0  = static_cast<int>(blockIdx.y) * BN;
    F32x8 acc[S::RF][S::TF];
    gemm_mainloop<FMT, BN>(
        W, x, 2 * NI, K, T, t0, false,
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
    constexpr int JC = (4 * S::RF * S::TF * 1024 <= (kGemmBM + BN) * kGemmLds * 2) ? S::TF : S::TF / 2;

#pragma unroll
    for (int jc = 0; jc < S::TF; jc += JC) {
#ifdef STARLIGHT_IQ_CELL_BREAK_GEMM256
        if (jc > 0) { break; }
#endif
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
                    const float4* u = reinterpret_cast<const float4*>(xch + (((pair * (S::RF * JC) + f * JC + jj) * 32 + lane) * 8));
                    const float4 u0 = u[0];
                    const float4 u1 = u[1];
                    const float uv[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float g = acc[f][j][i];
                        out[static_cast<std::size_t>(tok) * NI + row + i] =
                            float_to_bf16_rne(g / (1.0f + expf(-g)) * uv[i]);
                    }
                }
            }
        }
    }
}

inline int gemm_bn_cap() {
    static const int v = [] {
        const char* e = std::getenv("STARLIGHT_IQ_GEMM_BN");
        return e != nullptr ? std::atoi(e) : 256;
    }();
    return v;
}
inline std::atomic<int> g_gemm_bn_force{0};

inline int gemm_tile_tokens(int t, int blocks_per_token_tile) {
    const int forced = g_gemm_bn_force.load(std::memory_order_relaxed);
    if (forced > 0) { return forced; }
    if (t <= 16) { return 16; }
    if (t <= 32) { return 32; }
    if (t <= 64) { return 64; }
    if (t <= 128 || gemm_bn_cap() < 256) { return 128; }
    const int rem = t & 255;
    const bool tail_ok = t >= 1024 || rem == 0 || rem >= 192;
    const bool fills   = blocks_per_token_tile * ((t + 255) / 256) >= 128;
    return (tail_ok && fills) ? 256 : 128;
}

template <int FMT, int BN, class Epilogue>
inline void launch_gemm_bn(bool tiled_v, const std::uint8_t* W, const std::uint16_t* x, int N, int K, int T,
                           const Epilogue& epilogue, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>((N + kGemmBM - 1) / kGemmBM), static_cast<unsigned>((T + BN - 1) / BN));
    hipLaunchKernelGGL((iq_gemm_kernel<FMT, BN, Epilogue>), grid, dim3(kGemmThreads), 0, stream, W, x, N, K, T,
                       tiled_v ? 1 : 0, epilogue);
}

template <int FMT, class Epilogue>
inline void launch_gemm_t(bool tiled_v, const std::uint8_t* W, const std::uint16_t* x, int N, int K, int T,
                          const Epilogue& epilogue, hipStream_t stream) {
    switch (gemm_tile_tokens(T, (N + kGemmBM - 1) / kGemmBM)) {
    case 16: launch_gemm_bn<FMT, 16>(tiled_v, W, x, N, K, T, epilogue, stream); break;
    case 32: launch_gemm_bn<FMT, 32>(tiled_v, W, x, N, K, T, epilogue, stream); break;
    case 64: launch_gemm_bn<FMT, 64>(tiled_v, W, x, N, K, T, epilogue, stream); break;
    case 256: launch_gemm_bn<FMT, 256>(tiled_v, W, x, N, K, T, epilogue, stream); break;
    default: launch_gemm_bn<FMT, 128>(tiled_v, W, x, N, K, T, epilogue, stream); break;
    }
}

template <class Epilogue>
inline void launch_gemm(int fmt, bool tiled_v, const std::uint8_t* W, const std::uint16_t* x, int N, int K, int T,
                        const Epilogue& epilogue, hipStream_t stream) {
    switch (fmt) {
    case kFmtIq4Xs: launch_gemm_t<kFmtIq4Xs>(tiled_v, W, x, N, K, T, epilogue, stream); break;
    case kFmtIq3S: launch_gemm_t<kFmtIq3S>(tiled_v, W, x, N, K, T, epilogue, stream); break;
    default: launch_gemm_t<kFmtIq3Xxs>(tiled_v, W, x, N, K, T, epilogue, stream); break;
    }
}

template <int FMT, int BN>
inline void launch_gemm_swiglu_bn(const std::uint8_t* W, const std::uint16_t* x, int NI, int K, int T,
                                  std::uint16_t* out, hipStream_t stream) {
    const dim3 grid(static_cast<unsigned>(NI / (kGemmBM / 2)), static_cast<unsigned>((T + BN - 1) / BN));
    hipLaunchKernelGGL((iq_gemm_swiglu_kernel<FMT, BN>), grid, dim3(kGemmThreads), 0, stream, W, x, NI, K, T, out);
}

template <int FMT>
inline void launch_gemm_swiglu_t(const std::uint8_t* W, const std::uint16_t* x, int NI, int K, int T,
                                 std::uint16_t* out, hipStream_t stream) {
    switch (gemm_tile_tokens(T, NI / (kGemmBM / 2))) {
    case 16: launch_gemm_swiglu_bn<FMT, 16>(W, x, NI, K, T, out, stream); break;
    case 32: launch_gemm_swiglu_bn<FMT, 32>(W, x, NI, K, T, out, stream); break;
    case 64: launch_gemm_swiglu_bn<FMT, 64>(W, x, NI, K, T, out, stream); break;
    case 256: launch_gemm_swiglu_bn<FMT, 256>(W, x, NI, K, T, out, stream); break;
    default: launch_gemm_swiglu_bn<FMT, 128>(W, x, NI, K, T, out, stream); break;
    }
}

inline void launch_gemm_swiglu(int fmt, const std::uint8_t* W, const std::uint16_t* x, int NI, int K, int T,
                               std::uint16_t* out, hipStream_t stream) {
    switch (fmt) {
    case kFmtIq4Xs: launch_gemm_swiglu_t<kFmtIq4Xs>(W, x, NI, K, T, out, stream); break;
    case kFmtIq3S: launch_gemm_swiglu_t<kFmtIq3S>(W, x, NI, K, T, out, stream); break;
    default: launch_gemm_swiglu_t<kFmtIq3Xxs>(W, x, NI, K, T, out, stream); break;
    }
}

}
