#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/kernel/gqa_decode_kvarn_prologues.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_attention_kvarn_mma.cuh"

#include <cstdint>

namespace starlight::ops {

inline constexpr int kKvarnFlashMatThreads = 256;

static __global__ void gqa_attention_kvarn_flash_merge_kernel(
    const float* __restrict__ b_acc, const float* __restrict__ b_m, const float* __restrict__ b_l,
    float* __restrict__ run_acc, float* __restrict__ run_m, float* __restrict__ run_l, int rows,
    int dim, float scale_l2, int mode, int width, int q_heads, __nv_bfloat16* __restrict__ out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int r   = idx / dim;
    if (r >= rows) { return; }
    const int d              = idx - r * dim;
    const std::size_t off    = static_cast<std::size_t>(r) * dim + d;
    const bool init          = (mode == 0 || mode == 3);
    const bool finalize      = (mode == 2 || mode == 3);
    const float mr = run_m[r];
    const float rl = run_l[r];
    const float mb = b_m[r];
    const float bl = b_l[r];
    __syncthreads();
    float merged;
    float l_merged;
    if (init) {
        merged   = b_acc[off];
        l_merged = bl;
        run_acc[off] = merged;
        if (d == 0) { run_m[r] = mb; run_l[r] = bl; }
    } else {
        const float M  = fmaxf(mr, mb);
        if (M == -CUDART_INF_F) {
            run_acc[off] = 0.0f;
            merged       = 0.0f;
            l_merged     = 0.0f;
            if (d == 0) { run_m[r] = -CUDART_INF_F; run_l[r] = 0.0f; }
        } else {
            const float cr = (mr == -CUDART_INF_F) ? 0.0f : exp2f((mr - M) * scale_l2);
            const float cb = (mb == -CUDART_INF_F) ? 0.0f : exp2f((mb - M) * scale_l2);
            merged         = run_acc[off] * cr + b_acc[off] * cb;
            l_merged       = rl * cr + bl * cb;
            run_acc[off]   = merged;
            if (d == 0) {
                run_m[r] = M;
                run_l[r] = l_merged;
            }
        }
    }
    if (finalize) {
        const float inv_l   = (l_merged > 0.0f) ? __frcp_rn(l_merged) : 0.0f;
        const int q_head    = r / width;
        const int qrow      = r - q_head * width;
        out[static_cast<std::int64_t>(d) +
            static_cast<std::int64_t>(dim) *
                (static_cast<std::int64_t>(q_head) + static_cast<std::int64_t>(q_heads) * qrow)] =
            __float2bfloat16_rn(merged * inv_l);
    }
}



static __launch_bounds__(kKvarnFlashMatThreads, 1) __global__
    void gqa_attention_kvarn_materialize_kernel(
        const std::uint8_t* __restrict__ k_codes, const std::uint8_t* __restrict__ v_codes,
        const float* __restrict__ scales, const std::int32_t* __restrict__ block_table,
        const __nv_bfloat16* __restrict__ tail_k, const __nv_bfloat16* __restrict__ tail_v,
        const __nv_bfloat16* __restrict__ staged_k, const __nv_bfloat16* __restrict__ staged_v,
        __nv_bfloat16* __restrict__ k_temp, __nv_bfloat16* __restrict__ v_temp,
        std::int32_t* __restrict__ temp_block_table, int staged_pages, int packed_pages,
        int tail_count, int kv_heads, int layer, int n_layers, int n_heads_scale,
        int n_pages_scale) {
    constexpr int D    = kKvarnAttnD;
    constexpr int G    = kKvarnAttnG;
    constexpr int Tiles = G * (D / 8);
    const int kb       = static_cast<int>(blockIdx.x);
    const int h        = static_cast<int>(blockIdx.y);
    const int tid      = static_cast<int>(threadIdx.x);
    __shared__ __align__(16) std::uint8_t kstage[kKvarnKCodeBytes];

    __nv_bfloat16* kd =
        k_temp + (static_cast<std::size_t>(kb) * kv_heads + h) * static_cast<std::size_t>(G * D);
    __nv_bfloat16* vd =
        v_temp + (static_cast<std::size_t>(kb) * kv_heads + h) * static_cast<std::size_t>(G * D);
    if (tid == 0) { temp_block_table[kb] = kb; }

    if (kb < staged_pages) {
        const std::size_t tile_off =
            static_cast<std::size_t>(D) * G * h + static_cast<std::size_t>(D) * G * kv_heads * kb;
        const __nv_bfloat16* sk = staged_k + tile_off;
        const __nv_bfloat16* sv = staged_v + tile_off;
        for (int c = tid; c < Tiles; c += kKvarnFlashMatThreads) {
            const int g  = c >> 5;
            const int d0 = 8 * (c & 31);
            *reinterpret_cast<int4*>(&kd[g * D + d0]) =
                *reinterpret_cast<const int4*>(&sk[d0 + D * g]);
            *reinterpret_cast<int4*>(&vd[g * D + d0]) =
                *reinterpret_cast<const int4*>(&sv[d0 + D * g]);
        }
        return;
    }

    if (kb < packed_pages) {
        const int phys = block_table[kb];
        if (phys < 0) { return; }
        {
            const std::uint8_t* qk_src =
                k_codes + (static_cast<std::size_t>(h) +
                           static_cast<std::size_t>(phys) * static_cast<std::size_t>(kv_heads)) *
                kKvarnKCodeBytes;
            constexpr int kWords = kKvarnKCodeBytes / 4;
            const uint32_t* src32 = reinterpret_cast<const uint32_t*>(qk_src);
            auto* kstage32 = reinterpret_cast<uint32_t*>(kstage);
            for (int w = tid; w < kWords; w += kKvarnFlashMatThreads) kstage32[w] = src32[w];
            __syncthreads();
        }
        const std::uint8_t* qv =
            v_codes + (static_cast<std::size_t>(h) +
                       static_cast<std::size_t>(phys) * static_cast<std::size_t>(kv_heads)) *
            kKvarnVCodeBytes;
        constexpr int RowsPerWarp = G / 8;
        const __half* T             = reinterpret_cast<const __half*>(scales) + 1152 * (layer + n_layers * (h + n_heads_scale * phys));
        const int F                = 1;
        (void)n_pages_scale;
        const int warp             = tid >> 5;
        const int lane             = tid & 31;
        float kcol0[8], kcol1[8], krow[RowsPerWarp];
        float vcol[8], vzp[RowsPerWarp], vrow[RowsPerWarp];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kcol0[i] = __half2float(T[F * (8 * lane + i)]);
            kcol1[i] = __half2float(T[F * (256 + 8 * lane + i)]);
            vcol[i]  = __half2float(T[F * (576 + 8 * lane + i)]);
        }
#pragma unroll
        for (int i = 0; i < RowsPerWarp; ++i) {
            krow[i] = __half2float(T[F * (512 + RowsPerWarp * warp + i)]);
            vzp[i]  = __half2float(T[F * (832 + RowsPerWarp * warp + i)]);
            vrow[i] = __half2float(T[F * (1088 + RowsPerWarp * warp + i)]);
        }
        const float norm = rsqrtf(static_cast<float>(D));
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int g  = RowsPerWarp * warp + r;
            const float sr = krow[r];
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d   = 8 * lane + i;
                const std::uint8_t b = kstage[d * (kKvarnAttnG / 2) + (g >> 1)];
                const float code = (g & 1) ? static_cast<float>((b >> 4) & 0x0F)
                                           : static_cast<float>(b & 0x0F);
                x[i] = (code * kcol0[i] + kcol1[i]) * sr;
            }
            kvarn_mma_warp_fwht(x, lane);
            *reinterpret_cast<int4*>(&kd[g * D + 8 * lane]) = kvarn_mma_pack_bf16x8(x, norm);
        }
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int g  = RowsPerWarp * warp + r;
            const float sr = vrow[r];
            const float zp = vzp[r];
            const std::uint16_t codes =
                *reinterpret_cast<const std::uint16_t*>(qv + g * (kKvarnAttnD / 4) + 2 * lane);
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float code = static_cast<float>((codes >> (2 * i)) & 0x03);
                x[i] = (code * sr + zp) * vcol[i];
            }
            kvarn_mma_warp_fwht(x, lane);
            *reinterpret_cast<int4*>(&vd[g * D + 8 * lane]) = kvarn_mma_pack_bf16x8(x, norm);
        }
        return;
    }

    for (int idx = tid; idx < G * D; idx += kKvarnFlashMatThreads) {
        const int d = idx % D;
        const int g = idx / D;
        if (g < tail_count) {
            kd[idx] = tail_k[g + G * (d + D * h)];
            vd[idx] = tail_v[d + D * (g + G * h)];
        } else {
            kd[idx] = __float2bfloat16(0.0f);
            vd[idx] = __float2bfloat16(0.0f);
        }
    }
}


static __launch_bounds__(kKvarnFlashMatThreads, 1) __global__
    void gqa_attention_kvarn_materialize_kernel_w(
        const std::uint8_t* __restrict__ k_codes, const std::uint8_t* __restrict__ v_codes,
        const float* __restrict__ scales, const std::int32_t* __restrict__ block_table,
        const __nv_bfloat16* __restrict__ tail_k, const __nv_bfloat16* __restrict__ tail_v,
        const __nv_bfloat16* __restrict__ staged_k, const __nv_bfloat16* __restrict__ staged_v,
        __nv_bfloat16* __restrict__ k_temp, __nv_bfloat16* __restrict__ v_temp,
        std::int32_t* __restrict__ temp_block_table, int staged_pages, int packed_pages,
        int tail_count, int kv_heads, int layer, int n_layers, int n_heads_scale,
        int n_pages_scale, int k_bits, int v_bits, bool scales_fp8 = false) {
    constexpr int D    = kKvarnAttnD;
    constexpr int G    = kKvarnAttnG;
    constexpr int Tiles = G * (D / 8);
    const int tile     = static_cast<int>(blockIdx.x);
    const int h        = static_cast<int>(blockIdx.y);
    const int tid      = static_cast<int>(threadIdx.x);

    __nv_bfloat16* kd =
        k_temp + (static_cast<std::size_t>(tile) * kv_heads + h) * static_cast<std::size_t>(G * D);
    __nv_bfloat16* vd =
        v_temp + (static_cast<std::size_t>(tile) * kv_heads + h) * static_cast<std::size_t>(G * D);
    if (tid == 0) { temp_block_table[tile] = tile; }

    if (tile < staged_pages) {
        if (tile >= packed_pages) { return; }
        const std::size_t tile_off =
            static_cast<std::size_t>(D) * G * h +
            static_cast<std::size_t>(D) * G * kv_heads * static_cast<std::size_t>(tile);
        const __nv_bfloat16* sk = staged_k + tile_off;
        const __nv_bfloat16* sv = staged_v + tile_off;
        for (int c = tid; c < Tiles; c += kKvarnFlashMatThreads) {
            const int g  = c >> 5;
            const int d0 = 8 * (c & 31);
            *reinterpret_cast<int4*>(&kd[g * D + d0]) =
                *reinterpret_cast<const int4*>(&sk[d0 + D * g]);
            *reinterpret_cast<int4*>(&vd[g * D + d0]) =
                *reinterpret_cast<const int4*>(&sv[d0 + D * g]);
        }
        return;
    }

    if (tile < packed_pages) {
        const int phys = block_table[tile];
        if (phys < 0) { return; }
        const std::size_t base = static_cast<std::size_t>(h) +
                                 static_cast<std::size_t>(phys) *
                                     static_cast<std::size_t>(kv_heads);
        const std::uint8_t* qk = k_codes + base * kvarn_code_bytes(k_bits);
        const std::uint8_t* qv = v_codes + base * kvarn_code_bytes(v_bits);
        constexpr int RowsPerWarp = G / 8;
        if (k_bits == 4 && v_bits == 4 && scales_fp8) {
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const std::uint8_t* Tb =
                reinterpret_cast<const std::uint8_t*>(scales) +
                972ull * static_cast<std::size_t>(layer + n_layers * (h + n_heads_scale * phys));
            const K4v4Scales sc = k4v4_scales_load(Tb);
            const float norm = rsqrtf(static_cast<float>(D));
            for (int r = 0; r < RowsPerWarp; ++r) {
                const int g  = RowsPerWarp * warp + r;
                const float sr = k4v4_fp8_val(Tb + 512 + g, sc.e_srow_k);
                float x[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = 8 * lane + i;
                    const float code =
                        kvarn_unpack_code(qk + static_cast<std::size_t>(d) * ((G * k_bits) / 8),
                                          g, k_bits);
                    x[i] = (code * k4v4_fp8_val(Tb + d, sc.e_scol_k) +
                            k4v4_fp8_val(Tb + 256 + d, sc.e_zp_k)) * sr;
                }
                kvarn_mma_warp_fwht(x, lane);
                *reinterpret_cast<int4*>(&kd[g * D + 8 * lane]) = kvarn_mma_pack_bf16x8(x, norm);
            }
            for (int r = 0; r < RowsPerWarp; ++r) {
                const int g  = RowsPerWarp * warp + r;
                const float sr = k4v4_fp8_val(Tb + 896 + g, sc.e_srow_v);
                const float zp = k4v4_fp8_val(Tb + 832 + g, sc.e_zp_v);
                const std::uint8_t* vrow_p = qv + static_cast<std::size_t>(g) * ((D * v_bits) / 8);
                float x[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int d = 8 * lane + i;
                    x[i] = (kvarn_unpack_code(vrow_p, d, v_bits) * sr + zp) *
                           k4v4_fp8_val(Tb + 576 + d, sc.e_scol_v);
                }
                kvarn_mma_warp_fwht(x, lane);
                *reinterpret_cast<int4*>(&vd[g * D + 8 * lane]) = kvarn_mma_pack_bf16x8(x, norm);
            }
            return;
        }
        const __half* T             = reinterpret_cast<const __half*>(scales) + 1152 * (layer + n_layers * (h + n_heads_scale * phys));
        const int F     = 1;
        (void)n_pages_scale;
        const int warp  = tid >> 5;
        const int lane  = tid & 31;
        float kcol0[8], kcol1[8], krow[RowsPerWarp];
        float vcol[8], vzp[RowsPerWarp], vrow[RowsPerWarp];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kcol0[i] = __half2float(T[F * (8 * lane + i)]);
            kcol1[i] = __half2float(T[F * (256 + 8 * lane + i)]);
            vcol[i]  = __half2float(T[F * (576 + 8 * lane + i)]);
        }
#pragma unroll
        for (int i = 0; i < RowsPerWarp; ++i) {
            krow[i] = __half2float(T[F * (512 + RowsPerWarp * warp + i)]);
            vzp[i]  = __half2float(T[F * (832 + RowsPerWarp * warp + i)]);
            vrow[i] = __half2float(T[F * (1088 + RowsPerWarp * warp + i)]);
        }
        const float norm = rsqrtf(static_cast<float>(D));
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int g  = RowsPerWarp * warp + r;
            const float sr = krow[r];
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = 8 * lane + i;
                const float code =
                    kvarn_unpack_code(qk + static_cast<std::size_t>(d) * ((G * k_bits) / 8),
                                      g, k_bits);
                x[i] = (code * kcol0[i] + kcol1[i]) * sr;
            }
            kvarn_mma_warp_fwht(x, lane);
            *reinterpret_cast<int4*>(&kd[g * D + 8 * lane]) = kvarn_mma_pack_bf16x8(x, norm);
        }
        for (int r = 0; r < RowsPerWarp; ++r) {
            const int g  = RowsPerWarp * warp + r;
            const float sr = vrow[r];
            const float zp = vzp[r];
            const std::uint8_t* vrow_p = qv + static_cast<std::size_t>(g) * ((D * v_bits) / 8);
            float x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int d = 8 * lane + i;
                x[i] = (kvarn_unpack_code(vrow_p, d, v_bits) * sr + zp) * vcol[i];
            }
            kvarn_mma_warp_fwht(x, lane);
            *reinterpret_cast<int4*>(&vd[g * D + 8 * lane]) = kvarn_mma_pack_bf16x8(x, norm);
        }
        return;
    }

    for (int idx = tid; idx < G * D; idx += kKvarnFlashMatThreads) {
        const int d = idx % D;
        const int g = idx / D;
        if (g < tail_count) {
            kd[idx] = tail_k[g + G * (d + D * h)];
            vd[idx] = tail_v[d + D * (g + G * h)];
        } else {
            kd[idx] = __float2bfloat16(0.0f);
            vd[idx] = __float2bfloat16(0.0f);
        }
    }
}

}
