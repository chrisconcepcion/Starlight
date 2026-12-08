#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <math_constants.h>

#include "ops/kernel/gqa_attention_kvarn_mma.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"

namespace starlight::ops {

__device__ __forceinline__ int swz_stage_k(int d) {
    return (d >> 3) + 32 * (d & 7);
}

__device__ __forceinline__ void cp_async_16(void* smem_dst, const void* gmem_src) {
    __pipeline_memcpy_async(smem_dst, gmem_src, 16);
}
__device__ __forceinline__ void cp_async_commit() {
    __pipeline_commit();
}
__device__ __forceinline__ void cp_async_wait(int n) {
    __pipeline_wait_prior(n);
}

template <bool Int8QK>
__global__ void gqa_attention_kvarn_decode_packed_kernel(
    const __nv_bfloat16* q, const std::int32_t* positions, float scale,
    const std::uint8_t* k_codes, const std::uint8_t* v_codes, const float* scales,
    const std::int32_t* block_table, const __nv_bfloat16* tail_k, const __nv_bfloat16* tail_v,
    float* part_m, float* part_l, float* part_acc,
    int q_heads, int kv_heads, int tokens, int packed_pages, int tail_count, int layer,
    int n_layers, int n_heads_scale, int n_pages_scale, int physical_pages,
    int tokens_per_block) {
    constexpr int D       = kGqaPrefillHeadDim;
    constexpr int Bc      = kGqaPrefillBc;
    constexpr int Br      = kGqaPrefillBr;
    constexpr int QKNt    = Bc / 8;
    constexpr int QKKs    = D / 16;
    constexpr int PVNt    = D / 8;
    constexpr int PVKs    = Bc / 16;
    constexpr int PVHalf  = PVNt / 2;
    constexpr int QKNtW   = QKNt / 2;
    constexpr int PVKsW   = PVKs / 2;
    constexpr int PVLoads = PVKsW * PVHalf;
    constexpr int PVLoadsFull = PVKs * PVHalf;
    constexpr int kKeysPerMMA = Bc / 2;
    constexpr float Log2E  = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;
#ifndef KVARN_DBG_SKIP
#define KVARN_DBG_SKIP 0
#endif
    constexpr int kDbgSkip = KVARN_DBG_SKIP;

    const int kv_head = static_cast<int>(blockIdx.x);
    const int tok0    = static_cast<int>(blockIdx.y) * tokens_per_block;
    const int sp      = static_cast<int>(blockIdx.z);
    if (kv_head >= kv_heads || sp >= kKvarnDecodeSplits) return;

    const int group = q_heads / kv_heads;
    if (group > kKvarnDecodeGroupMax) return;
    const int ltokens = min(tokens_per_block, tokens - tok0);
    if (ltokens <= 0) return;
    const int rows = group * ltokens;
    if (rows > kKvarnTileRows) return;

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool is_attn = (warp < 2);
    const bool is_deq  = (warp >= 2);
    const int mwarpslot = warp;
    const int dqw = warp - 2;

    alignas(16) extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* q_s  = smem;
    __nv_bfloat16* k_s  = q_s + 16 * D;
    __nv_bfloat16* v_s  = k_s + Bc * D;
    constexpr int kKCodePaddedRow = 32;
    std::uint8_t* stage_k = reinterpret_cast<std::uint8_t*>(v_s + Bc * D);
    std::uint8_t* v_stage = stage_k + 2 * 256 * kKCodePaddedRow;

    const int q_head0 = kv_head * group;

    {
        const float qnorm = 1.0f / 16.0f;
        for (int row = warp; row < 16; row += 8) {
            const int tq_r = row / group;
            const int g_r  = row - tq_r * group;
            const int q_head = q_head0 + g_r;
            float x[8];
            if (row < rows) {
                const __nv_bfloat16* qb = q + static_cast<std::int64_t>(D) * (q_head + q_heads * (tok0 + tq_r));
                for (int i = 0; i < 8; ++i) x[i] = __bfloat162float(qb[8 * lane + i]);
                kvarn_mma_warp_fwht(x, lane);
            } else {
                for (int i = 0; i < 8; ++i) x[i] = 0.0f;
            }
            store_vec(&q_s[row * D + gqa_prefill_swz(row, 8 * lane)], kvarn_mma_pack_bf16x8(x, qnorm));
        }
    }
    __syncthreads();

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    const auto q_sbase = STARLIGHT_LDM_ADDR(q_s);
    const auto k_sbase = STARLIGHT_LDM_ADDR(k_s);
    const auto v_sbase = STARLIGHT_LDM_ADDR(v_s);
    const auto q_lane_base = q_sbase + static_cast<unsigned>(a_rowoff * 512);
    const unsigned q_as     = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r      = static_cast<unsigned>(a_rin << 4);
    const unsigned k_lane_off = static_cast<unsigned>(b_rin * 512) +
                                (static_cast<unsigned>(lane >> 4) << 12);
    const unsigned k_as     = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r      = static_cast<unsigned>(b_rin << 4);
    const unsigned v_lane_off = static_cast<unsigned>(((lane >> 3) & 1) * 4096) +
                                static_cast<unsigned>(b_rin * 512);
    const unsigned v_as     = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r      = static_cast<unsigned>(b_rin << 4);

    int pos_of_row[kKvarnTileRows];
    for (int r = 0; r < kKvarnTileRows; ++r) {
        const int tq = r / group;
        pos_of_row[r] = (r < rows) ? positions[tok0 + tq] : -1;
    }

    const int pages_per_split = (packed_pages + kKvarnDecodeSplits - 1) / kKvarnDecodeSplits;
    const int lp0 = sp * pages_per_split;
    const int lp1 = min(packed_pages, lp0 + pages_per_split);

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0f, l1 = 0.0f;
    float acc[PVNt][4];
    for (int n = 0; n < PVNt; ++n)
        acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    unsigned p_frag[PVKsW][4];
    const float kvnorm = 1.0f;
    const float vvnorm = 1.0f / 16.0f;

    const int g_start = (dqw * Bc) / 6;
    const int g_end   = ((dqw + 1) * Bc) / 6;

    auto dequant_k_page = [&](int lp) {
        if (lp >= lp1) return;
        const int phys = block_table[lp];
        if (phys < 0 || phys >= physical_pages) return;
        const __half* T = reinterpret_cast<const __half*>(scales) + 1152 * (layer + n_layers * (kv_head + n_heads_scale * phys));
        float kc0[8], kzp[8];
        for (int i = 0; i < 8; ++i) {
            kc0[i] = T[8 * lane + i];
            kzp[i] = T[256 + 8 * lane + i];
        }
        const std::uint8_t* sk = stage_k + (lp & 1) * 256 * kKCodePaddedRow;
        #pragma unroll 8
        for (int g = g_start; g < g_end; ++g) {
            const float sr = T[512 + g];
            float x[8];
            for (int i = 0; i < 8; ++i) {
                const int d = 8 * lane + i;
                const std::uint8_t b = sk[swz_stage_k(d) * kKCodePaddedRow + (g >> 1)];
                const float code = (g & 1) ? static_cast<float>((b >> 4) & 0x0F)
                                           : static_cast<float>(b & 0x0F);
                x[i] = (code * kc0[i] + kzp[i]) * sr;
            }
            store_vec(&k_s[g * D + gqa_prefill_swz(g, 8 * lane)],
                      kvarn_mma_pack_bf16x8(x, kvnorm));
        }
    };

    auto dequant_v_page = [&](int lp) {
        if (lp >= lp1) return;
        const int phys = block_table[lp];
        if (phys < 0 || phys >= physical_pages) return;
        const __half* T = reinterpret_cast<const __half*>(scales) + 1152 * (layer + n_layers * (kv_head + n_heads_scale * phys));
        float vc[8];
        for (int i = 0; i < 8; ++i) vc[i] = T[576 + 8 * lane + i];
        const std::uint16_t* qv = reinterpret_cast<const std::uint16_t*>(v_stage + (lp & 1) * kKvarnVCodeBytes);
        #pragma unroll 8
        for (int g = g_start; g < g_end; ++g) {
            const std::uint16_t codes = qv[g * (D / 8) + lane];
            const float sr = T[1088 + g];
            const float zp = T[832 + g];
            float x[8];
            for (int i = 0; i < 8; ++i) {
                const float code = static_cast<float>((codes >> (2 * i)) & 0x03);
                x[i] = (code * sr + zp) * vc[i];
            }
            store_vec(&v_s[g * D + gqa_prefill_swz(g, 8 * lane)],
                      kvarn_mma_pack_bf16x8(x, vvnorm));
        }
    };

    auto prefetch_page = [&](int lp) {
        if (lp >= lp1) return;
        const int phys = block_table[lp];
        if (phys < 0 || phys >= physical_pages) return;
        const std::size_t kco = (static_cast<std::size_t>(kv_head) +
            static_cast<std::size_t>(phys) * static_cast<std::size_t>(kv_heads)) * kKvarnKCodeBytes;
        const std::uint8_t* src = k_codes + kco;
        std::uint8_t* dst = stage_k + (lp & 1) * 256 * kKCodePaddedRow;
        const std::size_t vco = (static_cast<std::size_t>(kv_head) +
            static_cast<std::size_t>(phys) * static_cast<std::size_t>(kv_heads)) * kKvarnVCodeBytes;
        const std::uint8_t* vsrc = v_codes + vco;
        std::uint8_t* vdst = v_stage + (lp & 1) * kKvarnVCodeBytes;
        const int t  = tid - 64;
        constexpr int kActive = 192;
        for (int off = t * 4; off < 8192; off += kActive * 4) {
            const int row = off / 32;
            const int col = (off % 32) / 4;
            std::uint8_t* rdst = dst + swz_stage_k(row) * kKCodePaddedRow + col * 4;
            const std::uint8_t* rsrc = src + row * 32 + col * 4;
            __pipeline_memcpy_async(rdst, rsrc, 4);
        }
        {
            const auto* v4  = reinterpret_cast<const uint4*>(vsrc);
            auto* vdst4 = reinterpret_cast<uint4*>(vdst);
            for (int idx = t; idx < 256; idx += kActive)
                __pipeline_memcpy_async(&vdst4[idx], &v4[idx], 16);
        }
        __pipeline_commit();
    };

    auto qk_softmax = [&](int lp) {
        if (!is_attn) return;
        const auto k_lane_base = k_sbase + k_lane_off +
            static_cast<unsigned>(mwarpslot * kKeysPerMMA * 512);
        float score[QKNtW][4];
        for (int nt = 0; nt < QKNtW; ++nt)
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        unsigned af[2][4];
        unsigned bf[2][QKNtW][2];
        {
            ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                        gqa_prefill_swz_addr(q_lane_base, 0u, q_as, q_r));
            for (int nt2 = 0; nt2 < QKNtW; nt2 += 2) {
                ldmatrix_x4(bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                            gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2 * 4096),
                                                 0u, k_as, k_r));
            }
        }
        for (int kdim = 0; kdim < QKKs; ++kdim) {
            const int cur_k = kdim & 1;
            const int nxt_k = cur_k ^ 1;
            if (kdim + 1 < QKKs) {
                const unsigned ck = static_cast<unsigned>((kdim + 1) << 5);
                ldmatrix_x4(af[nxt_k][0], af[nxt_k][1], af[nxt_k][2], af[nxt_k][3],
                            gqa_prefill_swz_addr(q_lane_base, ck, q_as, q_r));
                for (int nt2 = 0; nt2 < QKNtW; nt2 += 2) {
                    ldmatrix_x4(bf[nxt_k][nt2][0], bf[nxt_k][nt2][1], bf[nxt_k][nt2 + 1][0],
                                bf[nxt_k][nt2 + 1][1],
                                gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2 * 4096),
                                                     ck, k_as, k_r));
                }
            }
            for (int nt = 0; nt < QKNtW; ++nt) {
                mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur_k][0],
                         af[cur_k][1], af[cur_k][2], af[cur_k][3], bf[cur_k][nt][0], bf[cur_k][nt][1]);
            }
        }
        const int gid   = lane >> 2;
        const int lid   = lane & 3;
        const int row0  = gid;
        const int row1  = gid + 8;
        const int qabs0 = (row0 < kKvarnTileRows) ? pos_of_row[row0] : -1;
        const int qabs1 = (row1 < kKvarnTileRows) ? pos_of_row[row1] : -1;
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        for (int nt = 0; nt < QKNtW; ++nt) {
            const int key0 = lp * Bc + mwarpslot * kKeysPerMMA + nt * 8 + 2 * lid;
            const int key1 = key0 + 1;
            score[nt][0] = (row0 < rows && key0 <= qabs0) ? score[nt][0] * scale : -CUDART_INF_F;
            score[nt][1] = (row0 < rows && key1 <= qabs0) ? score[nt][1] * scale : -CUDART_INF_F;
            score[nt][2] = (row1 < rows && key0 <= qabs1) ? score[nt][2] * scale : -CUDART_INF_F;
            score[nt][3] = (row1 < rows && key1 <= qabs1) ? score[nt][3] * scale : -CUDART_INF_F;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);
        const float nm0        = fmaxf(m0, bm0);
        const float nm1        = fmaxf(m1, bm1);
        const float nm0_scaled = nm0 * Log2E;
        const float nm1_scaled = nm1 * Log2E;
        const float alpha0 = (m0 > -1.0e30f) ? exp2_approx(__fmaf_rn(m0, Log2E, -nm0_scaled)) : 0.0f;
        const float alpha1 = (m1 > -1.0e30f) ? exp2_approx(__fmaf_rn(m1, Log2E, -nm1_scaled)) : 0.0f;
        float bl0 = 0.0f, bl1 = 0.0f;
        for (int nt = 0; nt < QKNtW; ++nt) {
            const float p00 = (score[nt][0] > -CUDART_INF_F)
                ? exp2_approx(__fmaf_rn(score[nt][0], Log2E, -nm0_scaled)) : 0.0f;
            const float p01 = (score[nt][1] > -CUDART_INF_F)
                ? exp2_approx(__fmaf_rn(score[nt][1], Log2E, -nm0_scaled)) : 0.0f;
            const float p10 = (score[nt][2] > -CUDART_INF_F)
                ? exp2_approx(__fmaf_rn(score[nt][2], Log2E, -nm1_scaled)) : 0.0f;
            const float p11 = (score[nt][3] > -CUDART_INF_F)
                ? exp2_approx(__fmaf_rn(score[nt][3], Log2E, -nm1_scaled)) : 0.0f;
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            const int pk = nt >> 1;
            if ((nt & 1) == 0) {
                p_frag[pk][0] = pack_bf16x2(p00, p01);
                p_frag[pk][1] = pack_bf16x2(p10, p11);
            } else {
                p_frag[pk][2] = pack_bf16x2(p00, p01);
                p_frag[pk][3] = pack_bf16x2(p10, p11);
            }
        }
        l0 = __fmaf_rn(l0, alpha0, bl0);
        l1 = __fmaf_rn(l1, alpha1, bl1);
        m0 = nm0;
        m1 = nm1;
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }
    };

    auto pv_mma = [&](int lp) {
        if (!is_attn) return;
        const auto v_lane_base = v_sbase + v_lane_off +
            static_cast<unsigned>(mwarpslot * kKeysPerMMA * 512);
        unsigned vf[2][4];
        {
            ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                          gqa_prefill_swz_addr(v_lane_base, 0u, v_as, v_r));
        }
        for (int li = 0; li < PVLoads; ++li) {
            const int k   = li / PVHalf;
            const int n2  = (li % PVHalf) * 2;
            const int cur_v = li & 1;
            const int nxt_v = cur_v ^ 1;
            if (li + 1 < PVLoads) {
                const int k2       = (li + 1) / PVHalf;
                const int n2b      = ((li + 1) % PVHalf) * 2;
                const unsigned ckv = static_cast<unsigned>(n2b << 4);
                ldmatrix_x4_t(vf[nxt_v][0], vf[nxt_v][1], vf[nxt_v][2], vf[nxt_v][3],
                              gqa_prefill_swz_addr(v_lane_base + static_cast<unsigned>(k2 * 8192),
                                                   ckv, v_as, v_r));
            }
            mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0], p_frag[k][1],
                     p_frag[k][2], p_frag[k][3], vf[cur_v][0], vf[cur_v][1]);
            mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3], p_frag[k][0],
                     p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur_v][2], vf[cur_v][3]);
        }
    };

    if (is_deq) {
        prefetch_page(lp0);
        prefetch_page(lp0 + 1);
        cp_async_wait(0);
    }
    __syncthreads();
    if (is_deq) {
        dequant_k_page(lp0);
    }
    __syncthreads();

    for (int lp = lp0; lp < lp1; ++lp) {
        if (!(kDbgSkip & 4)) qk_softmax(lp);
        if (!is_attn && !(kDbgSkip & 1)) dequant_v_page(lp);
        __syncthreads();

        if (!(kDbgSkip & 8)) pv_mma(lp);
        if (!is_attn && !(kDbgSkip & 2) && !(kDbgSkip & 16)) cp_async_wait(0);
        __syncthreads();
        if (!is_attn && !(kDbgSkip & 2)) {
            if (!(kDbgSkip & 64)) dequant_k_page(lp + 1);
            if (!(kDbgSkip & 16)) prefetch_page(lp + 2);
        }
        __syncthreads();
    }
    if (sp == kKvarnDecodeSplits - 1 && tail_count > 0 && tail_k != nullptr && tail_v != nullptr) {
        kvarn_mma_stage_tail_k(tail_k, k_s, kv_head, tail_count);
        kvarn_mma_stage_tail_v_rotated(tail_v, v_s, kv_head, tail_count);
        const int k0 = packed_pages * Bc;
        __syncthreads();

        const auto k_lane_base = k_sbase + k_lane_off;
        const auto v_lane_base = v_sbase + v_lane_off;

        if (mwarpslot == 0) {
            float score[QKNt][4];
            for (int nt = 0; nt < QKNt; ++nt)
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            unsigned af[2][4];
            unsigned bf[2][QKNt][2];
            {
                ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                            gqa_prefill_swz_addr(q_lane_base, 0u, q_as, q_r));
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    ldmatrix_x4(bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                                gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2 * 4096),
                                                     0u, k_as, k_r));
                }
            }
            for (int kdim = 0; kdim < QKKs; ++kdim) {
                const int cur_k = kdim & 1;
                const int nxt_k = cur_k ^ 1;
                if (kdim + 1 < QKKs) {
                    const unsigned ck = static_cast<unsigned>((kdim + 1) << 5);
                    ldmatrix_x4(af[nxt_k][0], af[nxt_k][1], af[nxt_k][2], af[nxt_k][3],
                                gqa_prefill_swz_addr(q_lane_base, ck, q_as, q_r));
                    for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                        ldmatrix_x4(bf[nxt_k][nt2][0], bf[nxt_k][nt2][1], bf[nxt_k][nt2 + 1][0],
                                    bf[nxt_k][nt2 + 1][1],
                                    gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2 * 4096),
                                                         ck, k_as, k_r));
                    }
                }
                for (int nt = 0; nt < QKNt; ++nt) {
                    mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur_k][0],
                             af[cur_k][1], af[cur_k][2], af[cur_k][3], bf[cur_k][nt][0], bf[cur_k][nt][1]);
                }
            }

            const int gid = lane >> 2;
            const int lid = lane & 3;
            const int row0 = gid, row1 = gid + 8;
            const int qabs0 = (row0 < kKvarnTileRows) ? pos_of_row[row0] : -1;
            const int qabs1 = (row1 < kKvarnTileRows) ? pos_of_row[row1] : -1;

            float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
            for (int nt = 0; nt < QKNt; ++nt) {
                const int key0 = k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                const bool v0 = (row0 < rows) && (key0 <= qabs0) && (key0 < k0 + tail_count);
                const bool v1 = (row0 < rows) && (key1 <= qabs0) && (key1 < k0 + tail_count);
                const bool v2 = (row1 < rows) && (key0 <= qabs1) && (key0 < k0 + tail_count);
                const bool v3 = (row1 < rows) && (key1 <= qabs1) && (key1 < k0 + tail_count);
                score[nt][0] = v0 ? score[nt][0] * scale : -CUDART_INF_F;
                score[nt][1] = v1 ? score[nt][1] * scale : -CUDART_INF_F;
                score[nt][2] = v2 ? score[nt][2] * scale : -CUDART_INF_F;
                score[nt][3] = v3 ? score[nt][3] * scale : -CUDART_INF_F;
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
            bm0 = warp_max<4>(bm0, FullMask);
            bm1 = warp_max<4>(bm1, FullMask);

            const float nm0        = fmaxf(m0, bm0);
            const float nm1        = fmaxf(m1, bm1);
            const float nm0_scaled = nm0 * Log2E;
            const float nm1_scaled = nm1 * Log2E;
            const float alpha0 = (m0 > -1.0e30f) ? exp2_approx(__fmaf_rn(m0, Log2E, -nm0_scaled)) : 0.0f;
            const float alpha1 = (m1 > -1.0e30f) ? exp2_approx(__fmaf_rn(m1, Log2E, -nm1_scaled)) : 0.0f;

            float bl0 = 0.0f, bl1 = 0.0f;
            unsigned p_frag[PVKs][4];
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = (score[nt][0] > -CUDART_INF_F)
                    ? exp2_approx(__fmaf_rn(score[nt][0], Log2E, -nm0_scaled)) : 0.0f;
                const float p01 = (score[nt][1] > -CUDART_INF_F)
                    ? exp2_approx(__fmaf_rn(score[nt][1], Log2E, -nm0_scaled)) : 0.0f;
                const float p10 = (score[nt][2] > -CUDART_INF_F)
                    ? exp2_approx(__fmaf_rn(score[nt][2], Log2E, -nm1_scaled)) : 0.0f;
                const float p11 = (score[nt][3] > -CUDART_INF_F)
                    ? exp2_approx(__fmaf_rn(score[nt][3], Log2E, -nm1_scaled)) : 0.0f;
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                const int pk = nt >> 1;
                if ((nt & 1) == 0) {
                    p_frag[pk][0] = pack_bf16x2(p00, p01);
                    p_frag[pk][1] = pack_bf16x2(p10, p11);
                } else {
                    p_frag[pk][2] = pack_bf16x2(p00, p01);
                    p_frag[pk][3] = pack_bf16x2(p10, p11);
                }
            }
            l0 = __fmaf_rn(l0, alpha0, bl0);
            l1 = __fmaf_rn(l1, alpha1, bl1);
            m0 = nm0;
            m1 = nm1;
            for (int n = 0; n < PVNt; ++n) {
                acc[n][0] *= alpha0;
                acc[n][1] *= alpha0;
                acc[n][2] *= alpha1;
                acc[n][3] *= alpha1;
            }

            unsigned vf[2][4];
            {
                ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                              gqa_prefill_swz_addr(v_lane_base, 0u, v_as, v_r));
            }
            for (int li = 0; li < PVLoadsFull; ++li) {
                const int k   = li / PVHalf;
                const int n2  = (li % PVHalf) * 2;
                const int cur_v = li & 1;
                const int nxt_v = cur_v ^ 1;
                if (li + 1 < PVLoadsFull) {
                    const int k2       = (li + 1) / PVHalf;
                    const int n2b      = ((li + 1) % PVHalf) * 2;
                    const unsigned ckv = static_cast<unsigned>(n2b << 4);
                    ldmatrix_x4_t(vf[nxt_v][0], vf[nxt_v][1], vf[nxt_v][2], vf[nxt_v][3],
                                  gqa_prefill_swz_addr(v_lane_base + static_cast<unsigned>(k2 * 8192),
                                                       ckv, v_as, v_r));
                }
                mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0], p_frag[k][1],
                         p_frag[k][2], p_frag[k][3], vf[cur_v][0], vf[cur_v][1]);
                mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3], p_frag[k][0],
                         p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur_v][2], vf[cur_v][3]);
            }
        }
        __syncthreads();
    }

    float* merge_acc = reinterpret_cast<float*>(k_s);
    float* merge_ml  = reinterpret_cast<float*>(v_s);
    if (is_attn && mwarpslot == 0) {
        float* ma = merge_acc + lane * (PVNt * 4);
        #pragma unroll
        for (int n = 0; n < PVNt; ++n)
            #pragma unroll
            for (int j = 0; j < 4; ++j) ma[n * 4 + j] = acc[n][j];
        float* mm = merge_ml + lane * 4;
        mm[0] = m0; mm[1] = m1; mm[2] = l0; mm[3] = l1;
    }
    __syncthreads();
    if (is_attn && mwarpslot == 1) {
        const float* ma = merge_acc + lane * (PVNt * 4);
        const float* mm = merge_ml + lane * 4;
        const float m0a = mm[0], m1a = mm[1], l0a = mm[2], l1a = mm[3];
        const float mf0 = fmaxf(m0, m0a);
        const float mf1 = fmaxf(m1, m1a);
        const float ea0 = (m0a > -1.0e30f) ? exp2_approx(__fmaf_rn(m0a, Log2E, -mf0 * Log2E)) : 0.0f;
        const float eb0 = (m0  > -1.0e30f) ? exp2_approx(__fmaf_rn(m0,  Log2E, -mf0 * Log2E)) : 0.0f;
        const float ea1 = (m1a > -1.0e30f) ? exp2_approx(__fmaf_rn(m1a, Log2E, -mf1 * Log2E)) : 0.0f;
        const float eb1 = (m1  > -1.0e30f) ? exp2_approx(__fmaf_rn(m1,  Log2E, -mf1 * Log2E)) : 0.0f;
        l0 = __fmaf_rn(l0a, ea0, l0 * eb0);
        l1 = __fmaf_rn(l1a, ea1, l1 * eb1);
        m0 = mf0; m1 = mf1;
        #pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] = __fmaf_rn(ma[n * 4 + 0], ea0, acc[n][0] * eb0);
            acc[n][1] = __fmaf_rn(ma[n * 4 + 1], ea0, acc[n][1] * eb0);
            acc[n][2] = __fmaf_rn(ma[n * 4 + 2], ea1, acc[n][2] * eb1);
            acc[n][3] = __fmaf_rn(ma[n * 4 + 3], ea1, acc[n][3] * eb1);
        }
    }

    if (is_attn && mwarpslot == 1) {
        kvarn_mma_acc_fwht(acc, lane);
        const float l0_sum = warp_sum<4>(l0, FullMask);
        const float l1_sum = warp_sum<4>(l1, FullMask);
        const int gid = lane >> 2;
        const int lid = lane & 3;
        const int r0 = gid, r1 = gid + 8;

        if (r0 < rows) {
            const int tq0 = r0 / group;
            const int g0  = r0 % group;
            const std::size_t slot0 =
                (static_cast<std::size_t>(sp) * kv_heads + kv_head) * tokens + (tok0 + tq0);
            const std::size_t ml_idx0 = slot0 * kKvarnQBlockGroup;
            part_m[ml_idx0 + g0] = m0;
            part_l[ml_idx0 + g0] = l0_sum;
            const std::size_t abase = slot0 * kKvarnQBlockGroup * D + static_cast<std::size_t>(g0) * D;
            for (int n = 0; n < PVNt; ++n) {
                const int d0 = n * 8 + 2 * lid;
                part_acc[abase + d0]     = acc[n][0];
                part_acc[abase + d0 + 1] = acc[n][1];
            }
        }
        if (r1 < rows) {
            const int tq1 = r1 / group;
            const int g1  = r1 % group;
            const std::size_t slot1 =
                (static_cast<std::size_t>(sp) * kv_heads + kv_head) * tokens + (tok0 + tq1);
            const std::size_t ml_idx1 = slot1 * kKvarnQBlockGroup;
            part_m[ml_idx1 + g1] = m1;
            part_l[ml_idx1 + g1] = l1_sum;
            const std::size_t abase = slot1 * kKvarnQBlockGroup * D + static_cast<std::size_t>(g1) * D;
            for (int n = 0; n < PVNt; ++n) {
                const int d0 = n * 8 + 2 * lid;
                part_acc[abase + d0]     = acc[n][2];
                part_acc[abase + d0 + 1] = acc[n][3];
            }
        }
    }
}

}
