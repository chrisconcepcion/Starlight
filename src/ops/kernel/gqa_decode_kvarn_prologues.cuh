#pragma once
#include <cuda_fp8.h>

#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_attention_kvarn_mma.cuh"
#include "ops/kernel/gqa_attention_decode.cuh"

#include <cuda_bf16.h>
#include <cuda_pipeline.h>
#include <math_constants.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace starlight::ops {

inline constexpr int kKvarnK4RowBytes   = 16;
inline constexpr int kKvarnK4TileBytes  = 4224;

inline constexpr int kKvarnK5RowBytes   = 20;
inline constexpr int kKvarnK5TileBytes  = 256 * kKvarnK5RowBytes + 16;

inline constexpr int kKvarnV2RowBytes   = 64;
inline constexpr int kKvarnV2TileBytes  = 32 * kKvarnV2RowBytes;

inline constexpr int kKvarnV4RowBytes   = 128;
inline constexpr int kKvarnV4TileBytes  = 32 * kKvarnV4RowBytes;

inline constexpr int kKvarnK3RowBytes   = 12;
inline constexpr int kKvarnK3TileBytes  = 256 * kKvarnK3RowBytes + 32 * 4;

inline constexpr int kKvarnV3RowBytes   = 96;
inline constexpr int kKvarnV3TileBytes  = 32 * kKvarnV3RowBytes;

inline constexpr int kKvarnK4V2StageBytes = 2 * (kKvarnK4TileBytes + kKvarnV2TileBytes);
inline constexpr int kKvarnK5V4StageBytes = kKvarnK5TileBytes + kKvarnV4TileBytes;
inline constexpr int kKvarnK4V4StageBytes = kKvarnK4TileBytes + kKvarnV4TileBytes;
inline constexpr int kKvarnK3V3StageBytes = kKvarnK3TileBytes + kKvarnV3TileBytes;

__device__ __forceinline__ int kvarn_k4_tile_off(int d, int j) {
    return 16 * d + 8 * (d >> 4) + j;
}

__device__ __forceinline__ int kvarn_k5_tile_off(int d, int byte) {
    return d * kKvarnK5RowBytes + byte;
}

__device__ __forceinline__ int kvarn_k3_tile_off(int d, int byte) {
    return 12 * d + 4 * (d >> 3) + byte;
}

__device__ __forceinline__ void kvarn_prefetch_k4(std::uint8_t* kbuf,
                                                  const std::uint8_t* k_src_page,
                                                  int page_offset, int tid, int nthr) {
    const std::uint8_t* k_src = k_src_page + (page_offset >> 1);
    for (int op = tid; op < 512; op += nthr) {
        const int d = op >> 1, hw = op & 1;
        __pipeline_memcpy_async(kbuf + kvarn_k4_tile_off(d, 0) + hw * 8,
                                k_src + d * 32 + hw * 8, 8);
    }
}

__device__ __forceinline__ void kvarn_prefetch_k5(std::uint8_t* kbuf,
                                                  const std::uint8_t* k_src_page,
                                                  int page_offset, int tid, int nthr) {
    const int hw = page_offset >> 5;
    for (int op = tid; op < 1280; op += nthr) {
        const int d = op / 5, q = op - d * 5;
        __pipeline_memcpy_async(kbuf + d * kKvarnK5RowBytes + q * 4,
                                k_src_page + d * 40 + hw * 20 + q * 4, 4);
    }
}

__device__ __forceinline__ void kvarn_prefetch_v2(std::uint8_t* vbuf,
                                                  const std::uint8_t* v_src_page,
                                                  int page_offset, int tid, int nthr) {
    const std::uint8_t* v_src = v_src_page + page_offset * (kGqaHeadDim / 4);
    for (int op = tid; op < 128; op += nthr) {
        const int q = op;
        __pipeline_memcpy_async(vbuf + q * 16, v_src + q * 16, 16);
    }
}

__device__ __forceinline__ void kvarn_prefetch_v4(std::uint8_t* vbuf,
                                                  const std::uint8_t* v_src_page,
                                                  int page_offset, int tid, int nthr) {
    const std::uint8_t* v_src = v_src_page + page_offset * kKvarnV4RowBytes;
    for (int op = tid; op < 256; op += nthr) {
        const int q = op;
        __pipeline_memcpy_async(vbuf + q * 16, v_src + q * 16, 16);
    }
}

__device__ __forceinline__ float k4v4_fp8_val(const std::uint8_t* p, float e) {
    return __half2float(__nv_cvt_fp8_to_halfraw(*p, __NV_E4M3)) * e;
}

struct K4v4Scales {
    const std::uint8_t* base;
    float e_scol_k, e_zp_k, e_srow_k, e_scol_v, e_zp_v, e_srow_v;
};

__device__ __forceinline__ K4v4Scales k4v4_scales_load(const void* tile) {
    const std::uint8_t* b = static_cast<const std::uint8_t*>(tile);
    K4v4Scales s;
    s.base     = b;
    s.e_scol_k = __half2float(*reinterpret_cast<const __half*>(b + 960));
    s.e_zp_k   = __half2float(*reinterpret_cast<const __half*>(b + 962));
    s.e_srow_k = __half2float(*reinterpret_cast<const __half*>(b + 964));
    s.e_scol_v = __half2float(*reinterpret_cast<const __half*>(b + 966));
    s.e_zp_v   = __half2float(*reinterpret_cast<const __half*>(b + 968));
    s.e_srow_v = __half2float(*reinterpret_cast<const __half*>(b + 970));
    return s;
}

__device__ __forceinline__ void kvarn_prefetch_k3(std::uint8_t* kbuf,
                                                  const std::uint8_t* k_src_page,
                                                  int page_offset, int tid, int nthr) {
    const int hw = page_offset >> 5;
    for (int op = tid; op < 768; op += nthr) {
        const int d = op / 3, q = op - d * 3;
        __pipeline_memcpy_async(kbuf + kvarn_k3_tile_off(d, 0) + q * 4,
                                k_src_page + d * 24 + hw * 12 + q * 4, 4);
    }
}

__device__ __forceinline__ void kvarn_prefetch_v3(std::uint8_t* vbuf,
                                                  const std::uint8_t* v_src_page,
                                                  int page_offset, int tid, int nthr) {
    const std::uint8_t* v_src = v_src_page + page_offset * kKvarnV3RowBytes;
    for (int op = tid; op < 192; op += nthr) {
        const int q = op;
        __pipeline_memcpy_async(vbuf + q * 16, v_src + q * 16, 16);
    }
}

__device__ __forceinline__ void kvarn_dequant_k4_tile(
    __nv_bfloat16* k_s, const std::uint8_t* kbuf, const __half* T, int page_offset,
    int lane, int warp, int warps) {
    constexpr int Bc = 32, D = kGqaHeadDim;
    for (int t0 = 2 * warp; t0 < Bc; t0 += 2 * warps) {
        const int pkey0 = page_offset + t0;
        const float sr0 = __half2float(T[512 + pkey0]), sr1 = __half2float(T[512 + pkey0 + 1]);
        float x0[8], x1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = 8 * lane + i;
            const std::uint8_t b = kbuf[kvarn_k4_tile_off(d, t0 >> 1)];
            const float s = __half2float(T[d]), z = __half2float(__half2float(T[256 + d]));
            x0[i] = (static_cast<float>(b & 0x0F) * s + z) * sr0;
            x1[i] = (static_cast<float>(b >> 4) * s + z) * sr1;
        }
        store_vec(&k_s[t0 * D + gqa_small_t_tc_swz(t0, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x0, 1.0f));
        store_vec(&k_s[(t0 + 1) * D + gqa_small_t_tc_swz(t0 + 1, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x1, 1.0f));
    }
}

__device__ __forceinline__ void kvarn_dequant_k5_tile(
    __nv_bfloat16* k_s, const std::uint8_t* kbuf, const __half* T, int page_offset,
    int lane, int warp, int warps, float* dbg = nullptr,
    const __half* ScalesBase = nullptr, int ScaleStrideArg = 0) {
    constexpr int Bc = 32, D = kGqaHeadDim;
    for (int t0 = 2 * warp; t0 < Bc; t0 += 2 * warps) {
        const int pkey0 = page_offset + t0;
        const float sr0 = __half2float(T[512 + pkey0]), sr1 = __half2float(T[512 + pkey0 + 1]);
        float x0[8], x1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = 8 * lane + i;
            const std::uint8_t* row = kbuf + kvarn_k5_tile_off(d, 0);
            const float s = __half2float(T[d]), z = __half2float(__half2float(T[256 + d]));
            const float code = kvarn_unpack_code(row, t0, 5);
            if (dbg != nullptr && warp == 0 && t0 == 0 && lane == 0 && i == 0) {
                dbg[0] = code; dbg[1] = s; dbg[2] = z; dbg[3] = sr0; dbg[4] = code * s + z;
                dbg[5] = (code * s + z) * sr0;
                dbg[6] = __half2float(T[0]); dbg[7] = __half2float(T[256]);
                dbg[8] = (float)((const __half*)T - (const __half*)ScalesBase);
                dbg[9] = (float)ScaleStrideArg;
                const std::uintptr_t sbits = reinterpret_cast<std::uintptr_t>(ScalesBase);
                const std::uintptr_t tbits = reinterpret_cast<std::uintptr_t>(T);
                dbg[10] = (float)(std::uint32_t)(sbits & 0xFFFFFFFFu);
                dbg[11] = (float)(std::uint32_t)(sbits >> 32);
                dbg[12] = (float)(std::uint32_t)(tbits & 0xFFFFFFFFu);
                dbg[13] = (float)(std::uint32_t)(tbits >> 32);
                dbg[14] = __half2float(T[512 + 63]);
                dbg[15] = __half2float(T[3]);
            }
            x0[i] = (code * s + z) * sr0;
            x1[i] = (kvarn_unpack_code(row, t0 + 1, 5) * s + z) * sr1;
        }
        store_vec(&k_s[t0 * D + gqa_small_t_tc_swz(t0, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x0, 1.0f));
        store_vec(&k_s[(t0 + 1) * D + gqa_small_t_tc_swz(t0 + 1, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x1, 1.0f));
    }
}

__device__ __forceinline__ void kvarn_dequant_v2_tile(
    __nv_bfloat16* v_s, const std::uint8_t* vbuf, const __half* T, int page_offset,
    int lane, int warp, int warps) {    constexpr int Bc = 32, D = kGqaHeadDim;
    for (int t = warp; t < Bc; t += warps) {
        const int pkey = page_offset + t;
        const float sr = __half2float(T[1088 + pkey]), zp = __half2float(T[832 + pkey]);
        const std::uint16_t codes =
            *reinterpret_cast<const std::uint16_t*>(vbuf + 2 * (t * (D / 8) + lane));
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            x[i] = (static_cast<float>((codes >> (2 * i)) & 0x3u) * sr + zp) *
                   __half2float(T[576 + 8 * lane + i]);
        store_vec(&v_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x, 1.0f / 16.0f));
    }
}

__device__ __forceinline__ void kvarn_dequant_v4_tile(
    __nv_bfloat16* v_s, const std::uint8_t* vbuf, const __half* T, int page_offset,
    int lane, int warp, int warps) {
    constexpr int Bc = 32, D = kGqaHeadDim;
    for (int t = warp; t < Bc; t += warps) {
        const int pkey = page_offset + t;
        const float sr = __half2float(T[1088 + pkey]), zp = __half2float(T[832 + pkey]);
        const std::uint32_t codes = *reinterpret_cast<const std::uint32_t*>(
            vbuf + t * kKvarnV4RowBytes + 4 * lane);
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            x[i] = (static_cast<float>((codes >> (4 * i)) & 0x0Fu) * sr + zp) *
                   __half2float(T[576 + 8 * lane + i]);
        store_vec(&v_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x, 1.0f / 16.0f));
    }
}

__device__ __forceinline__ void kvarn_dequant_k4_tile_fp8(
    __nv_bfloat16* k_s, const std::uint8_t* kbuf, const K4v4Scales& sc, int page_offset,
    int lane, int warp, int warps) {
    constexpr int Bc = 32, D = kGqaHeadDim;
    for (int t0 = 2 * warp; t0 < Bc; t0 += 2 * warps) {
        const int pkey0 = page_offset + t0;
        const float sr0 = k4v4_fp8_val(sc.base + 512 + pkey0, sc.e_srow_k);
        const float sr1 = k4v4_fp8_val(sc.base + 512 + pkey0 + 1, sc.e_srow_k);
        float x0[8], x1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = 8 * lane + i;
            const std::uint8_t b = kbuf[kvarn_k4_tile_off(d, t0 >> 1)];
            const float s = k4v4_fp8_val(sc.base + d, sc.e_scol_k);
            const float z = k4v4_fp8_val(sc.base + 256 + d, sc.e_zp_k);
            x0[i] = (static_cast<float>(b & 0x0F) * s + z) * sr0;
            x1[i] = (static_cast<float>(b >> 4) * s + z) * sr1;
        }
        store_vec(&k_s[t0 * D + gqa_small_t_tc_swz(t0, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x0, 1.0f));
        store_vec(&k_s[(t0 + 1) * D + gqa_small_t_tc_swz(t0 + 1, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x1, 1.0f));
    }
}

__device__ __forceinline__ void kvarn_dequant_v4_tile_fp8(
    __nv_bfloat16* v_s, const std::uint8_t* vbuf, const K4v4Scales& sc, int page_offset,
    int lane, int warp, int warps) {
    constexpr int Bc = 32, D = kGqaHeadDim;
    for (int t = warp; t < Bc; t += warps) {
        const int pkey = page_offset + t;
        const float sr = k4v4_fp8_val(sc.base + 896 + pkey, sc.e_srow_v);
        const float zp = k4v4_fp8_val(sc.base + 832 + pkey, sc.e_zp_v);
        const std::uint32_t codes = *reinterpret_cast<const std::uint32_t*>(
            vbuf + t * kKvarnV4RowBytes + 4 * lane);
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            x[i] = (static_cast<float>((codes >> (4 * i)) & 0x0Fu) * sr + zp) *
                   k4v4_fp8_val(sc.base + 576 + 8 * lane + i, sc.e_scol_v);
        store_vec(&v_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x, 1.0f / 16.0f));
    }
}

__device__ __forceinline__ void kvarn_dequant_k3_tile(
    __nv_bfloat16* k_s, const std::uint8_t* kbuf, const __half* T, int page_offset,
    int lane, int warp, int warps) {
    constexpr int Bc = 32, D = kGqaHeadDim;
    for (int t0 = 2 * warp; t0 < Bc; t0 += 2 * warps) {
        const int pkey0 = page_offset + t0;
        const float sr0 = __half2float(T[512 + pkey0]), sr1 = __half2float(T[512 + pkey0 + 1]);
        float x0[8], x1[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = 8 * lane + i;
            const std::uint8_t* row = kbuf + kvarn_k3_tile_off(d, 0);
            const float s = __half2float(T[d]), z = __half2float(__half2float(T[256 + d]));
            x0[i] = (kvarn_unpack_code(row, t0, 3) * s + z) * sr0;
            x1[i] = (kvarn_unpack_code(row, t0 + 1, 3) * s + z) * sr1;
        }
        store_vec(&k_s[t0 * D + gqa_small_t_tc_swz(t0, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x0, 1.0f));
        store_vec(&k_s[(t0 + 1) * D + gqa_small_t_tc_swz(t0 + 1, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x1, 1.0f));
    }
}

__device__ __forceinline__ void kvarn_dequant_v3_tile(
    __nv_bfloat16* v_s, const std::uint8_t* vbuf, const __half* T, int page_offset,
    int lane, int warp, int warps) {
    constexpr int Bc = 32, D = kGqaHeadDim;
    for (int t = warp; t < Bc; t += warps) {
        const int pkey = page_offset + t;
        const float sr = __half2float(T[1088 + pkey]), zp = __half2float(T[832 + pkey]);
        const std::uint8_t* row = vbuf + t * kKvarnV3RowBytes;
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            x[i] = (kvarn_unpack_code(row, 8 * lane + i, 3) * sr + zp) *
                   __half2float(T[576 + 8 * lane + i]);
        store_vec(&v_s[t * D + gqa_small_t_tc_swz(t, 8 * lane)],
                  kvarn_mma_pack_bf16x8(x, 1.0f / 16.0f));
    }
}

}
