#pragma once

#include "ops/common/warp.cuh"
#include "ops/common/memory.cuh"
#include "ops/linear/q2/q2_rowsplit_storage.h"
#include "ops/linear/q2/q2_codebook_e4m3_lut.cuh"
#include "ops/linear/q3/q3_rowsplit_storage.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstdlib>

namespace starlight::ops::detail {

template <int CodeBytesPerGroup, float (*Decode)(const std::uint8_t*, int, float)>
struct RowsplitSimtCodecT {
    static constexpr int kGroupK    = 64;
    static constexpr int kCodeBytes = CodeBytesPerGroup;
    __host__ __device__ static __forceinline__ float decode(const std::uint8_t* cg, int i,
                                                            float scale) {
        return Decode(cg, i, scale);
    }
};
using Q2RowsplitSimtCodec =
    RowsplitSimtCodecT<Q2RowSplitStorage::kCodeBytesPerGroup, &q2_decode_one>;
using Q3RowsplitSimtCodec =
    RowsplitSimtCodecT<Q3RowSplitStorage::kCodeBytesPerGroup, &q3_decode_one>;
using Q1RowsplitSimtCodec =
    RowsplitSimtCodecT<Q1RowSplitStorage::kCodeBytesPerGroup, &q1_decode_one>;

constexpr int kQ2PipeGroupsPerTile = 16;

__device__ __forceinline__ void
q2_pipe_issue_tile(uint4* __restrict__ s_code, uint4* __restrict__ s_sc,
                   const std::uint8_t* __restrict__ code_row,
                   const std::uint8_t* __restrict__ scale_row, int tile, int lane) {
    const int g0 = tile * kQ2PipeGroupsPerTile;
    if (lane < kQ2PipeGroupsPerTile) {
        pipe_copy<16>(&s_code[lane],
                      reinterpret_cast<const uint4*>(code_row + static_cast<std::size_t>(g0) * 16) +
                          lane);
    }
    if (lane < 2) {
        pipe_copy<16>(&s_sc[lane],
                      reinterpret_cast<const uint4*>(scale_row + static_cast<std::size_t>(g0) * 2) +
                          lane);
    }
    pipe_commit();
}

template <int kK_, int kTokens>
__device__ __forceinline__ void
q2_pipe_consume_tile(const __nv_bfloat16* __restrict__ x, const uint4* __restrict__ s_code,
                     const uint4* __restrict__ s_sc, int tile, int lane, std::int32_t t_begin,
                     std::int32_t tokens_here, float* acc) {
    const auto* tn  = reinterpret_cast<const std::uint8_t*>(s_code);
    const auto* tsc = reinterpret_cast<const std::uint16_t*>(s_sc);
    const int g0    = tile * kQ2PipeGroupsPerTile;
#pragma unroll
    for (int tg = 0; tg < kQ2PipeGroupsPerTile; ++tg) {
        const float scale = __half2float(__ushort_as_half(tsc[tg]));
        const std::uint8_t* cg = tn + tg * (Q2RowSplitStorage::kGroupK / 4);
        const float w0 = q2_decode_one(cg, lane, scale);
        const float w1 = q2_decode_one(cg, lane + 32, scale);
        for (int ti = 0; ti < tokens_here; ++ti) {
            const __nv_bfloat16* xt = x + static_cast<std::size_t>(t_begin + ti) * kK_ +
                                      static_cast<std::size_t>(g0 + tg) * Q2RowSplitStorage::kGroupK;
            acc[ti] = fmaf(w0, __bfloat162float(xt[lane]),
                           fmaf(w1, __bfloat162float(xt[lane + 32]), acc[ti]));
        }
    }
}

template <int kK_, int kTokens, int kStages>
__global__ void q2_simt_pipeline_kernel(const __nv_bfloat16* __restrict__ x,
                                        const std::uint8_t* __restrict__ codes,
                                        const std::uint16_t* __restrict__ scales,
                                        __nv_bfloat16* __restrict__ out, std::int32_t n,
                                        std::int32_t out_ld, std::int32_t a_row0,
                                        std::int32_t t_count) {
    constexpr int kGroupK_       = Q2RowSplitStorage::kGroupK;
    constexpr int kGroups_       = kK_ / kGroupK_;
    constexpr int kTiles         = kGroups_ / kQ2PipeGroupsPerTile;
    constexpr int kPrefetch      = kStages - 1;
    constexpr int kWarpsPerBlock_ = 4;
    static_assert(kK_ % Q2RowSplitStorage::kGroupK == 0, "");
    static_assert(kGroups_ % kQ2PipeGroupsPerTile == 0, "K must be a multiple of 1024");
    static_assert(kStages >= 2, "need at least double buffering");

    __shared__ __align__(16) uint4 s_code[kWarpsPerBlock_][kStages][kQ2PipeGroupsPerTile];
    __shared__ __align__(16) uint4 s_sc[kWarpsPerBlock_][kStages][2];

    const std::int32_t t_begin = static_cast<std::int32_t>(blockIdx.y) * kTokens;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * kWarpsPerBlock_ + warp;
    if (row >= n) { return; }

    const std::uint8_t* code_row =
        codes + static_cast<std::size_t>(row) * kGroups_ * Q2RowSplitStorage::kCodeBytesPerGroup;
    const std::uint8_t* scale_row = reinterpret_cast<const std::uint8_t*>(scales) +
                                    static_cast<std::size_t>(row) * kGroups_ * 2;

    float acc[kTokens];
#pragma unroll
    for (int ti = 0; ti < kTokens; ++ti) { acc[ti] = 0.0f; }

    const std::int32_t tokens_here =
        t_count - t_begin < kTokens ? t_count - t_begin : kTokens;

#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
        if (p < kTiles) {
            q2_pipe_issue_tile(s_code[warp][p], s_sc[warp][p], code_row, scale_row, p, lane);
        } else {
            pipe_commit();
        }
    }

#pragma unroll 1
    for (int tile = 0; tile < kTiles; ++tile) {
        const int fetch = tile + kPrefetch;
        if (fetch < kTiles) {
            const int buf = fetch % kStages;
            q2_pipe_issue_tile(s_code[warp][buf], s_sc[warp][buf], code_row, scale_row, fetch,
                               lane);
        } else {
            pipe_commit();
        }
        pipe_wait<kPrefetch>();
        __syncwarp();

        const int buf = tile % kStages;
        q2_pipe_consume_tile<kK_, kTokens>(x, s_code[warp][buf], s_sc[warp][buf], tile, lane,
                                           t_begin, tokens_here, acc);
        __syncwarp();
    }

    for (int ti = 0; ti < tokens_here; ++ti) {
        const float v = warp_reduce_sum(acc[ti]);
        if (lane != 0) { continue; }
        out[static_cast<std::size_t>(t_begin + ti) * out_ld + (row - a_row0)] =
            __float2bfloat16_rn(v);
    }
}

template <int kK_, int kTokens = 8, int kStages = 3>
inline void q2_simt_pipeline_launch_kernel(const __nv_bfloat16* x, const std::uint8_t* codes,
                                           const std::uint16_t* scales, __nv_bfloat16* out,
                                           std::int32_t n, std::int32_t out_ld,
                                           std::int32_t a_row0, std::int32_t T,
                                           cudaStream_t stream) {
    constexpr int kWarpsPerBlock_ = 4;
    dim3 grid(static_cast<unsigned>((n + kWarpsPerBlock_ - 1) / kWarpsPerBlock_),
              static_cast<unsigned>((T + kTokens - 1) / kTokens));
    q2_simt_pipeline_kernel<kK_, kTokens, kStages>
        <<<grid, kWarpsPerBlock_ * 32, 0, stream>>>(x, codes, scales, out, n, out_ld, a_row0, T);
    CUDA_CHECK(cudaGetLastError());
}

inline bool q2_simt_pipeline_env_on() {
    const char* v = std::getenv("STARLIGHT_Q2_SIMT_PIPELINE");
    return v != nullptr && v[0] == '1';
}

template <int kK, int kTokens, bool kSplitOutput, bool kResidual = false,
          class Codec = Q2RowsplitSimtCodec, bool kCodebook = false, bool kQuad = false>
__global__ void q2_rowsplit_gemm_simt_kernel(const __nv_bfloat16* __restrict__ x,
                                             const std::uint8_t* __restrict__ codes,
                                             const std::uint16_t* __restrict__ scales,
                                             __nv_bfloat16* __restrict__ a,
                                             __nv_bfloat16* __restrict__ b, std::int32_t n,
                                             std::int32_t n_split, std::int32_t a_row0,
                                             std::int32_t a_ld, std::int32_t b_row0,
                                             std::int32_t b_ld, std::int32_t t_count) {
    static_assert(!(kSplitOutput && kResidual),
                  "q2 simt gemm: kSplitOutput and kResidual are exclusive");
    constexpr int kGroupK    = Codec::kGroupK;
    constexpr int kGroups    = kK / kGroupK;
    constexpr int kCodeBytes = Codec::kCodeBytes;
    static_assert(kK % kGroupK == 0);

    static_assert(!(kCodebook && kQuad), "pair and quad arms are exclusive");
    __shared__ float s_cbook[16][2];
    __shared__ float s_qbook[256][4];
    if constexpr (kCodebook) {
        q2_cbook_stage_table(s_cbook);
        __syncthreads();
    } else if constexpr (kQuad) {
        q2_quad_stage_table(s_qbook);
        __syncthreads();
    }

    const std::int32_t t_begin = static_cast<std::int32_t>(blockIdx.y) * kTokens;

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int row  = static_cast<int>(blockIdx.x) * (blockDim.x >> 5) + warp;
    if (row >= n) { return; }

    const std::uint8_t* row_codes   = codes + static_cast<std::size_t>(row) * kGroups * kCodeBytes;
    const std::uint16_t* row_scales = scales + static_cast<std::size_t>(row) * kGroups;

    float acc[kTokens];
#pragma unroll
    for (int ti = 0; ti < kTokens; ++ti) { acc[ti] = 0.0f; }

    const std::int32_t tokens_here =
        t_count - t_begin < kTokens ? t_count - t_begin : kTokens;

#pragma unroll 2
    for (int g = 0; g < kGroups; ++g) {
        const float scale = __half2float(__ushort_as_half(row_scales[g]));
        if constexpr (kQuad) {
            const int e_lo = row_codes[static_cast<std::size_t>(g) * kCodeBytes + (lane >> 2)];
            const int e_hi = row_codes[static_cast<std::size_t>(g) * kCodeBytes + 8 + (lane >> 2)];
            const float w0 = s_qbook[e_lo][lane & 3] * scale;
            const float w1 = s_qbook[e_hi][lane & 3] * scale;
            for (int ti = 0; ti < tokens_here; ++ti) {
                const __nv_bfloat16* xt = x + static_cast<std::size_t>(t_begin + ti) * kK +
                                          static_cast<std::size_t>(g) * kGroupK;
                acc[ti] = fmaf(w0, __bfloat162float(xt[lane]),
                               fmaf(w1, __bfloat162float(xt[lane + 32]), acc[ti]));
            }
        } else if constexpr (kCodebook) {
            const std::uint8_t cb =
                row_codes[static_cast<std::size_t>(g) * kCodeBytes + (lane >> 1)];
            const int entry = (lane & 1) ? ((cb >> 4) & 0xF) : (cb & 0xF);
            const float2 e  = *reinterpret_cast<const float2*>(&s_cbook[entry][0]);
            const float w0  = e.x * scale;
            const float w1  = e.y * scale;
            for (int ti = 0; ti < tokens_here; ++ti) {
                const __nv_bfloat16* xt = x + static_cast<std::size_t>(t_begin + ti) * kK +
                                          static_cast<std::size_t>(g) * kGroupK;
                const float2 xv =
                    __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(xt + 2 * lane));
                acc[ti] = fmaf(w0, xv.x, fmaf(w1, xv.y, acc[ti]));
            }
        } else {
            const std::uint8_t* cg = row_codes + static_cast<std::size_t>(g) * kCodeBytes;
            const float w0         = Codec::decode(cg, lane, scale);
            const float w1         = Codec::decode(cg, lane + 32, scale);
            for (int ti = 0; ti < tokens_here; ++ti) {
                const __nv_bfloat16* xt = x + static_cast<std::size_t>(t_begin + ti) * kK +
                                          static_cast<std::size_t>(g) * kGroupK;
                acc[ti] = fmaf(w0, __bfloat162float(xt[lane]),
                               fmaf(w1, __bfloat162float(xt[lane + 32]), acc[ti]));
            }
        }
    }

    for (int ti = 0; ti < tokens_here; ++ti) {
        float v = starlight::ops::warp_reduce_sum(acc[ti]);
        if (lane != 0) { continue; }
        const std::int32_t t = t_begin + ti;
        if constexpr (kSplitOutput) {
            if (row < n_split) {
                a[static_cast<std::size_t>(t) * a_ld + (row - a_row0)] = __float2bfloat16_rn(v);
            } else {
                b[static_cast<std::size_t>(t) * b_ld + (row - b_row0)] = __float2bfloat16_rn(v);
            }
        } else {
            const std::size_t o = static_cast<std::size_t>(t) * a_ld + (row - a_row0);
            if constexpr (kResidual) { v += __bfloat162float(a[o]); }
            a[o] = __float2bfloat16_rn(v);
        }
    }
}

template <int kK, bool kSplitOutput, bool kResidual = false, class Codec = Q2RowsplitSimtCodec>
inline void q2_rowsplit_gemm_simt_launch_kernel(const __nv_bfloat16* x, const std::uint8_t* codes,
                                                const std::uint16_t* scales, __nv_bfloat16* a,
                                                __nv_bfloat16* b, std::int32_t n,
                                                std::int32_t n_split, std::int32_t a_row0,
                                                std::int32_t a_ld, std::int32_t b_row0,
                                                std::int32_t b_ld, std::int32_t T,
                                                cudaStream_t stream) {
    constexpr int kTokens        = 8;
    constexpr int kWarpsPerBlock = 4;
    dim3 grid(static_cast<unsigned>((n + kWarpsPerBlock - 1) / kWarpsPerBlock),
              static_cast<unsigned>((T + kTokens - 1) / kTokens));
    constexpr bool kQ2Codebook =
        (Codec::kCodeBytes == Q2RowSplitStorage::kCodeBytesPerGroup);
    if (kQ2Codebook && q2_quad_codebook_env_on()) {
        q2_rowsplit_gemm_simt_kernel<kK, kTokens, kSplitOutput, kResidual, Codec, false, true>
            <<<grid, kWarpsPerBlock * 32, 0, stream>>>(x, codes, scales, a, b, n, n_split,
                                                       a_row0, a_ld, b_row0, b_ld, T);
    } else if (kQ2Codebook && q2_pair_codebook_env_on()) {
        q2_rowsplit_gemm_simt_kernel<kK, kTokens, kSplitOutput, kResidual, Codec, true>
            <<<grid, kWarpsPerBlock * 32, 0, stream>>>(x, codes, scales, a, b, n, n_split,
                                                       a_row0, a_ld, b_row0, b_ld, T);
    } else if constexpr (kQ2Codebook && !kSplitOutput && !kResidual &&
                         kK % (kQ2PipeGroupsPerTile * Q2RowSplitStorage::kGroupK) == 0) {
        if (q2_simt_pipeline_env_on()) {
            q2_simt_pipeline_launch_kernel<kK, kTokens, 3>(
                x, codes, scales, a, n, a_ld, a_row0, T, stream);
        } else {
            q2_rowsplit_gemm_simt_kernel<kK, kTokens, kSplitOutput, kResidual, Codec, false>
                <<<grid, kWarpsPerBlock * 32, 0, stream>>>(x, codes, scales, a, b, n, n_split,
                                                           a_row0, a_ld, b_row0, b_ld, T);
        }
    } else {
        q2_rowsplit_gemm_simt_kernel<kK, kTokens, kSplitOutput, kResidual, Codec, false>
            <<<grid, kWarpsPerBlock * 32, 0, stream>>>(x, codes, scales, a, b, n, n_split,
                                                       a_row0, a_ld, b_row0, b_ld, T);
    }
    CUDA_CHECK(cudaGetLastError());
}

template <int kK, bool kSplitOutput = false, bool kResidual = false>
inline void q1_rowsplit_gemm_simt_launch_kernel(const __nv_bfloat16* x, const std::uint8_t* codes,
                                                const std::uint16_t* scales, __nv_bfloat16* a,
                                                __nv_bfloat16* b, std::int32_t n,
                                                std::int32_t n_split, std::int32_t a_row0,
                                                std::int32_t a_ld, std::int32_t b_row0,
                                                std::int32_t b_ld, std::int32_t T,
                                                cudaStream_t stream) {
    constexpr int kTokens        = 8;
    constexpr int kWarpsPerBlock = 4;
    dim3 grid(static_cast<unsigned>((n + kWarpsPerBlock - 1) / kWarpsPerBlock),
              static_cast<unsigned>((T + kTokens - 1) / kTokens));
    q2_rowsplit_gemm_simt_kernel<kK, kTokens, kSplitOutput, kResidual, Q1RowsplitSimtCodec, false>
        <<<grid, kWarpsPerBlock * 32, 0, stream>>>(x, codes, scales, a, b, n, n_split, a_row0,
                                                   a_ld, b_row0, b_ld, T);
    CUDA_CHECK(cudaGetLastError());
}

}
