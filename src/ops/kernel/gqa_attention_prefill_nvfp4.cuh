#pragma once

#include <math_constants.h>

#include <cuda.h>

#include <cstdint>
#include <stdexcept>

#include "ops/kernel/gqa_attention_prefill_bf16.cuh"
#include "ops/kernel/gqa_attention_kv_quant_nvfp4.cuh"
#include "ops/kernel/nvfp4_hadamard_d256.cuh"

namespace starlight::ops {

inline constexpr int kNvfp4PrefillBc = kGqaPrefillBc;
static_assert(kNvfp4PrefillBc == kGqaPrefillBc, "NVFP4 tile growth is GPU-gated; keep 64 until probed");

inline constexpr int kNvfp4PrefillBankCodes  = kNvfp4PrefillBc * kNvfp4KvCodeBytes;
inline constexpr int kNvfp4PrefillBankScales = kNvfp4PrefillBc * kNvfp4KvScaleBytes;
inline constexpr int kNvfp4PrefillBankBytes  = kNvfp4PrefillBankCodes + kNvfp4PrefillBankScales;
inline constexpr int kNvfp4PrefillUsedBytes =
    (kGqaPrefillBr + kNvfp4PrefillBc) * kGqaPrefillHeadDim * 2 + 2 * kNvfp4PrefillBankBytes +
    8;
static_assert(kNvfp4PrefillUsedBytes <= kGqaPrefillSmemBytes,
              "NVFP4 smem layout must fit the launched dynamic budget");

struct Nvfp4PrefillTmaDescriptors {
    CUtensorMap k_codes;
    CUtensorMap k_scales;
    CUtensorMap v_codes;
    CUtensorMap v_scales;
};

constexpr bool kUseNvfp4PrefillTMA = true;

inline CUtensorMap nvfp4_prefill_tma_map_plane(void* base, std::uint64_t rows,
                                               std::uint32_t box_cols, const char* what) {
    const std::uint64_t global_dim[]     = {box_cols, rows};
    const std::uint64_t global_stride[]  = {box_cols};
    const std::uint32_t box_dim[]        = {box_cols, 64};
    const std::uint32_t element_stride[] = {1, 1};
    CUtensorMap map{};
    CUresult status = cuTensorMapEncodeTiled(
        &map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, global_dim, global_stride, box_dim,
        element_stride, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_NONE,
        CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (status != CUDA_SUCCESS) { throw std::runtime_error(what); }
    return map;
}

__host__ __device__ __forceinline__ std::int64_t
nvfp4_prefill_tma_row_base(std::int32_t kv_heads, std::int32_t physical_page,
                           std::int32_t kv_head) {
    return (static_cast<std::int64_t>(kv_head) +
            static_cast<std::int64_t>(kv_heads) * physical_page) *
           64;
}

__device__ __forceinline__ void nvfp4_prefill_mbarrier_init(std::uint64_t* barrier,
                                                             std::uint32_t arrivals) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :
                 : "r"(smem_addr(barrier)), "r"(arrivals)
                 : "memory");
}

__device__ __forceinline__ void nvfp4_prefill_mbarrier_wait(std::uint64_t* barrier,
                                                            std::uint32_t phase) {
    constexpr std::uint32_t kSuspendTicks = 0x989680;
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_loop:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1, %2;\n"
                 "@done bra wait_done;\n"
                 "bra wait_loop;\n"
                 "wait_done:\n"
                 "}\n"
                 :
                 : "r"(smem_addr(barrier)), "r"(phase), "r"(kSuspendTicks)
                 : "memory");
}

__device__ __forceinline__ void nvfp4_prefill_mbarrier_arrive_expect_tx(std::uint64_t* barrier,
                                                                        std::uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :
                 : "r"(smem_addr(barrier)), "r"(bytes)
                 : "memory");
}

__device__ __forceinline__ void nvfp4_prefill_tma_bulk_2d(void* destination,
                                                          const CUtensorMap* descriptor,
                                                          std::int32_t coordinate0,
                                                          std::int32_t coordinate1,
                                                          std::uint64_t* barrier) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :
                 : "r"(smem_addr(destination)), "l"(descriptor), "r"(coordinate0),
                   "r"(coordinate1), "r"(smem_addr(barrier))
                 : "memory");
}

__device__ __forceinline__ void nvfp4_prefill_tma_issue_tile(
    std::uint8_t* bank_codes, std::uint8_t* bank_scales, const CUtensorMap* desc_codes,
    const CUtensorMap* desc_scales, std::int32_t row_base, std::uint64_t* barrier) {
    nvfp4_prefill_mbarrier_arrive_expect_tx(barrier, kNvfp4PrefillBankBytes);
    nvfp4_prefill_tma_bulk_2d(bank_codes, desc_codes, 0, row_base, barrier);
    nvfp4_prefill_tma_bulk_2d(bank_scales, desc_scales, 0, row_base, barrier);
}

template <typename Geometry>
__device__ __forceinline__ void gqa_prefill_issue_packed_nvfp4(
    std::uint8_t* bank_codes, std::uint8_t* bank_scales, const std::uint8_t* codes,
    const std::uint8_t* scales, int kv_head, int k0, int max_query_abs, int physical_page,
    int tid) {
    constexpr int D         = kGqaPrefillHeadDim;
    constexpr int Bc        = kNvfp4PrefillBc;
    constexpr int Threads   = kGqaPrefillThreads;
    constexpr int CodeRow   = D / 2;
    constexpr int OpsPerRow = CodeRow / 16;
    const std::size_t block_base =
        paged_kv_element_offset<kNvfp4KvCodeBytes, Geometry::KVHeads>(
            physical_page, kv_head, k0 & kPagedKVPageMask, 0);
    const std::size_t scale_base =
        paged_kv_element_offset<kNvfp4KvScaleBytes, Geometry::KVHeads>(
            physical_page, kv_head, k0 & kPagedKVPageMask, 0);
#pragma unroll 1
    for (int chunk = tid; chunk < Bc * OpsPerRow; chunk += Threads) {
        const int key_l = chunk / OpsPerRow;
        const int cb    = chunk - key_l * OpsPerRow;
        std::uint8_t* dst =
            bank_codes + static_cast<std::size_t>(key_l) * CodeRow + static_cast<std::size_t>(cb) * 16;
        if (k0 + key_l <= max_query_abs) {
            const std::size_t off = block_base + static_cast<std::size_t>(key_l) * CodeRow +
                                    static_cast<std::size_t>(cb) * 16;
            cp_async<16>(dst, codes + off);
        } else {
            store_vec(dst, make_int4(0, 0, 0, 0));
        }
    }
    for (int key_l = tid; key_l < Bc; key_l += Threads) {
        std::uint8_t* dst = bank_scales + static_cast<std::size_t>(key_l) * kNvfp4KvGroups;
        if (k0 + key_l <= max_query_abs) {
            const std::size_t off =
                scale_base + static_cast<std::size_t>(key_l) * kNvfp4KvGroups;
            cp_async<16>(dst, scales + off);
        } else {
            store_vec(dst, make_int4(0, 0, 0, 0));
        }
    }
    cp_commit();
}

template <typename Geometry>
__device__ __forceinline__ void gqa_prefill_dequant_packed_nvfp4(
    __nv_bfloat16* dst, const std::uint8_t* bank_codes, const std::uint8_t* bank_scales,
    int tid) {
    constexpr int D         = kGqaPrefillHeadDim;
    constexpr int Bc        = kNvfp4PrefillBc;
    constexpr int Threads   = kGqaPrefillThreads;
    constexpr int VecPerRow = D / 8;
    constexpr int Total     = Bc * VecPerRow;
    constexpr int PerThread = (Total + Threads - 1) / Threads;
    std::uint32_t code4[PerThread];
    std::uint8_t sbyte[PerThread];
#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        const int chunk = tid + i * Threads;
        if (chunk >= Total) {
            code4[i] = 0;
            sbyte[i] = 0;
            continue;
        }
        const int key_l = chunk >> 5;
        const int d     = (chunk & 31) << 3;
        code4[i]  = load_vec<std::uint32_t>(
            bank_codes + static_cast<std::size_t>(key_l) * 128 + static_cast<std::size_t>(d >> 1));
        sbyte[i] = bank_scales[static_cast<std::size_t>(key_l) * 16 +
                               static_cast<std::size_t>(d >> 4)];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < PerThread; ++i) {
        const int chunk = tid + i * Threads;
        if (chunk >= Total) { continue; }
        const int key_l         = chunk >> 5;
        const int d             = (chunk & 31) << 3;
        __nv_bfloat16* p = &dst[key_l * D + gqa_prefill_swz(key_l, d)];
        store_vec(p, nvfp4_dequant_e2m1x8_from_u32(code4[i], sbyte[i]));
    }
}

template <typename Geometry, typename Metadata>
__device__ __forceinline__
    void gqa_attention_prefill_nvfp4_kernel_impl(const __nv_bfloat16* __restrict__ q,
                                                const std::uint8_t* __restrict__ cache_k,
                                                const std::uint8_t* __restrict__ cache_v,
                                                const std::uint8_t* __restrict__ cache_ks,
                                                const std::uint8_t* __restrict__ cache_vs,
                                                Metadata metadata,
                                                const std::int32_t* __restrict__ positions, float scale,
                                                __nv_bfloat16* __restrict__ out, std::int32_t width,
                                                GqaPrefillTileDump* __restrict__ dump,
                                                const Nvfp4PrefillTmaDescriptors* tma) {
    constexpr int D             = kGqaPrefillHeadDim;
    constexpr int Br            = kGqaPrefillBr;
    constexpr int Bc            = kNvfp4PrefillBc;
    constexpr int Threads       = kGqaPrefillThreads;
    constexpr int QKNt          = Bc / 8;
    constexpr int QKKs          = D / 16;
    constexpr int PVNt          = D / 8;
    constexpr int PVKs          = Bc / 16;
    constexpr float Log2E       = 1.4426950408889634074f;
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(Threads == 128);

    extern __shared__ __align__(16) __nv_bfloat16 gqa_smem[];
    __nv_bfloat16* q_s = gqa_smem;
    __nv_bfloat16* kv_s = q_s + Br * D;
    std::uint8_t* bank = reinterpret_cast<std::uint8_t*>(kv_s + Bc * D);
    std::uint8_t* bank_scales = bank + kNvfp4PrefillBankCodes;
    std::uint8_t* bank1 = bank + kNvfp4PrefillBankBytes;
    std::uint8_t* bank1_scales = bank1 + kNvfp4PrefillBankCodes;
    std::uint64_t* tma_barrier =
        reinterpret_cast<std::uint64_t*>(bank1_scales + kNvfp4PrefillBankScales);

    const int q_block = static_cast<int>(blockIdx.x);
    const int q_head  = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int q0      = q_block * Br;
    const int kv_head = q_head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);

    if (q_head >= Geometry::QHeads || q0 >= width) { return; }
    if (q0 >= tokens) {
        gqa_prefill_zero_output_rows<Geometry>(out, q_head, q0, min(q0 + Br, width), tid, Threads);
        return;
    }
    const int base_pos              = positions[0];
    const std::int32_t* block_table = metadata.block_table();

    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int a_mat     = lane >> 3;
    const int a_rin     = lane & 7;
    const int a_rowoff  = a_rin + ((a_mat & 1) << 3);
    const int b_rin     = lane & 7;
    const int b_koff    = ((lane >> 3) & 1) << 3;
    const int warp_row0 = warp * 16;

    const auto q_sbase = STARLIGHT_LDM_ADDR(q_s);
    const auto kv_sbase = STARLIGHT_LDM_ADDR(kv_s);
    const auto q_lane_base = q_sbase + static_cast<unsigned>((warp_row0 + a_rowoff) * 512);
    const unsigned q_as        = static_cast<unsigned>((a_mat >> 1) << 4);
    const unsigned q_r         = static_cast<unsigned>(a_rin << 4);
    const auto k_lane_base =
        kv_sbase + static_cast<unsigned>(b_rin * 512) + (static_cast<unsigned>(lane >> 4) << 12);
    const unsigned k_as = static_cast<unsigned>((b_koff >> 3) << 4);
    const unsigned k_r  = static_cast<unsigned>(b_rin << 4);
    const auto v_lane_base = kv_sbase + static_cast<unsigned>(((lane >> 3) & 1) * 4096) +
                            static_cast<unsigned>(b_rin * 512);
    const unsigned v_as = static_cast<unsigned>((lane >> 4) << 4);
    const unsigned v_r  = static_cast<unsigned>(b_rin << 4);

    {
        constexpr int VecPerRow      = D / 8;
        constexpr int QRowStride     = D * Geometry::QHeads;
        const __nv_bfloat16* q_block = q + gqa_prefill_q_index<Geometry>(q_head, 0, q0);
        if (q0 + Br <= tokens) {
#pragma unroll
            for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
                const int row    = chunk >> 5;
                const int d      = (chunk & 31) << 3;
                __nv_bfloat16* p = &q_s[row * D + gqa_prefill_swz(row, d)];
                cp_async<16, Cache::cg>(p, &q_block[row * QRowStride + d]);
            }
        } else {
#pragma unroll
            for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
                const int row    = chunk >> 5;
                const int d      = (chunk & 31) << 3;
                __nv_bfloat16* p = &q_s[row * D + gqa_prefill_swz(row, d)];
                if (q0 + row < tokens) {
                    cp_async<16, Cache::cg>(p, &q_block[row * QRowStride + d]);
                } else {
                    store_vec(p, make_int4(0, 0, 0, 0));
                }
            }
        }
    }

    float acc[PVNt][4];
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }
    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F, l0 = 0.0f, l1 = 0.0f;

    const int tile_rows     = min(Br, tokens - q0);
    const int max_query_abs = base_pos + q0 + tile_rows - 1;
    const int n_block_max   = (max_query_abs / Bc) + 1;

    const float scale_l2 = scale * Log2E;
    int physical_page    = block_table[0];

    unsigned tma_phase = 0;
    bool tma_live      = false;
    if (tma != nullptr) {
        if (tid == 0) { nvfp4_prefill_mbarrier_init(tma_barrier, 1); }
        __syncthreads();
    }
    auto tma_issue = [&](std::uint8_t* b, std::uint8_t* bs, bool is_k, int k0t,
                         int page) -> bool {
        if (tma == nullptr || k0t + Bc - 1 > max_query_abs) { return false; }
        if (tid == 0) {
            const CUtensorMap* dc = is_k ? &tma->k_codes : &tma->v_codes;
            const CUtensorMap* ds = is_k ? &tma->k_scales : &tma->v_scales;
            const std::int32_t rb = static_cast<std::int32_t>(
                nvfp4_prefill_tma_row_base(Geometry::KVHeads, page, kv_head));
            nvfp4_prefill_tma_issue_tile(b, bs, dc, ds, rb, tma_barrier);
        }
        return true;
    };
    auto tma_wait = [&]() {
        nvfp4_prefill_mbarrier_wait(tma_barrier, tma_phase);
        tma_phase ^= 1u;
    };

    starlight::ops::cp_commit();
    tma_live = tma_issue(bank, bank_scales, true, 0, physical_page);
    if (!tma_live) {
        gqa_prefill_issue_packed_nvfp4<Geometry>(bank, bank_scales,
                                                 cache_k, cache_ks, kv_head, 0, max_query_abs,
                                                 physical_page, tid);
    }

    {
        constexpr int QVecPerRow = D / 8;
        starlight::ops::cp_wait<0>();
        if (tma_live) {
            tma_wait();
            tma_live = false;
        }
        __syncthreads();
#pragma unroll 1
        for (int row = warp; row < Br; row += Threads / 32) {
            float vals[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                vals[r] = __bfloat162float(
                    q_s[row * D + gqa_prefill_swz(row, lane + 32 * r)]);
            }
            nvfp4_hadamard_d256_inplace(vals, lane);
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                q_s[row * D + gqa_prefill_swz(row, lane + 32 * r)] =
                    __float2bfloat16(vals[r]);
            }
            (void)QVecPerRow;
        }
        __syncthreads();
        gqa_prefill_dequant_packed_nvfp4<Geometry>(kv_s, bank,
                                                   bank_scales, tid);
        __syncthreads();
    }

    for (int kb = 0; kb < n_block_max; ++kb) {
        const int k0                 = kb * Bc;
        const int next_physical_page = (kb + 1 < n_block_max) ? block_table[kb + 1] : physical_page;
        const int p                 = kb & 1;
        std::uint8_t* vbank         = (p == 0) ? bank : bank1;
        std::uint8_t* vbank_scales  = (p == 0) ? bank_scales : bank1_scales;
        std::uint8_t* kbank         = (p == 0) ? bank1 : bank;
        std::uint8_t* kbank_scales  = (p == 0) ? bank1_scales : bank_scales;

        tma_live = tma_issue(vbank, vbank_scales, false, k0, physical_page);
        if (!tma_live) {
            gqa_prefill_issue_packed_nvfp4<Geometry>(vbank, vbank_scales,
                                                     cache_v, cache_vs, kv_head, k0,
                                                     max_query_abs, physical_page, tid);
        }

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        }
        unsigned af[2][4];
        unsigned bf[2][QKNt][2];
        {
            ldmatrix_x4(af[0][0], af[0][1], af[0][2], af[0][3],
                        gqa_prefill_swz_addr(q_lane_base, 0u, q_as, q_r));
#pragma unroll
            for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                ldmatrix_x4(bf[0][nt2][0], bf[0][nt2][1], bf[0][nt2 + 1][0], bf[0][nt2 + 1][1],
                            gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2 * 4096),
                                                 0u, k_as, k_r));
            }
        }
#pragma unroll
        for (int k = 0; k < QKKs; ++k) {
            const int cur = k & 1;
            const int nxt = cur ^ 1;
            if (k + 1 < QKKs) {
                const unsigned ck = static_cast<unsigned>((k + 1) << 5);
                ldmatrix_x4(af[nxt][0], af[nxt][1], af[nxt][2], af[nxt][3],
                            gqa_prefill_swz_addr(q_lane_base, ck, q_as, q_r));
#pragma unroll
                for (int nt2 = 0; nt2 < QKNt; nt2 += 2) {
                    ldmatrix_x4(
                        bf[nxt][nt2][0], bf[nxt][nt2][1], bf[nxt][nt2 + 1][0], bf[nxt][nt2 + 1][1],
                        gqa_prefill_swz_addr(k_lane_base + static_cast<unsigned>(nt2 * 4096), ck,
                                             k_as, k_r));
                }
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[cur][0],
                         af[cur][1], af[cur][2], af[cur][3], bf[cur][nt][0], bf[cur][nt][1]);
            }
        }

        const int row0             = warp_row0 + gid;
        const int row1             = warp_row0 + gid + 8;
        const int qrow0            = q0 + row0;
        const int qrow1            = q0 + row1;
        const int qabs0            = (qrow0 < tokens) ? base_pos + qrow0 : -1;
        const int qabs1            = (qrow1 < tokens) ? base_pos + qrow1 : -1;
        const bool full_score_tile = (q0 + Br <= tokens) && ((k0 + Bc - 1) <= (base_pos + q0));

        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
        if (full_score_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const int key0 = k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                score[nt][0]   = (qrow0 < tokens && key0 <= qabs0) ? score[nt][0] : -CUDART_INF_F;
                score[nt][1]   = (qrow0 < tokens && key1 <= qabs0) ? score[nt][1] : -CUDART_INF_F;
                score[nt][2]   = (qrow1 < tokens && key0 <= qabs1) ? score[nt][2] : -CUDART_INF_F;
                score[nt][3]   = (qrow1 < tokens && key1 <= qabs1) ? score[nt][3] : -CUDART_INF_F;
                bm0            = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
                bm1            = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
            }
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);

        const float nm0        = fmaxf(m0, bm0);
        const float nm1        = fmaxf(m1, bm1);
        const float nm0_scaled = nm0 * scale_l2;
        const float nm1_scaled = nm1 * scale_l2;
        const float alpha0     = exp2_approx(__fmaf_rn(m0, scale_l2, -nm0_scaled));
        const float alpha1     = exp2_approx(__fmaf_rn(m1, scale_l2, -nm1_scaled));

        float bl0 = 0.0f, bl1 = 0.0f;
        unsigned p_frag[PVKs][4];
        if (full_score_tile) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled));
                const float p01 = exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled));
                const float p10 = exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled));
                const float p11 = exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled));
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
        } else {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                const float p00 = (score[nt][0] > -CUDART_INF_F)
                                      ? exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled))
                                      : 0.0f;
                const float p01 = (score[nt][1] > -CUDART_INF_F)
                                      ? exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled))
                                      : 0.0f;
                const float p10 = (score[nt][2] > -CUDART_INF_F)
                                      ? exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled))
                                      : 0.0f;
                const float p11 = (score[nt][3] > -CUDART_INF_F)
                                      ? exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled))
                                      : 0.0f;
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
        }

        l0 = __fmaf_rn(l0, alpha0, bl0);
        l1 = __fmaf_rn(l1, alpha1, bl1);
        m0 = nm0;
        m1 = nm1;
#pragma unroll
        for (int n = 0; n < PVNt; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }

        if (__builtin_expect(dump != nullptr, 0)) {
            for (int s = 0; s < dump->num_slots; ++s) {
                if (q_head == dump->slot_qh[s] && kb < GqaPrefillTileDump::kMaxTiles) {
                    const int tok = dump->slot_token[s];
                    if (qrow0 == tok) {
                        const int base_b = (s * GqaPrefillTileDump::kMaxTiles + kb) * Bc;
#pragma unroll
                        for (int nt = 0; nt < QKNt; ++nt) {
                            const int key0 = nt * 8 + 2 * lid;
                            dump->qk_scores[base_b + key0] = score[nt][0];
                            dump->qk_scores[base_b + key0 + 1] = score[nt][1];
                            const float p0 = (score[nt][0] > -CUDART_INF_F)
                                                 ? exp2_approx(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled))
                                                 : 0.0f;
                            const float p1 = (score[nt][1] > -CUDART_INF_F)
                                                 ? exp2_approx(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled))
                                                 : 0.0f;
                            dump->p_t[base_b + key0] = p0;
                            dump->p_t[base_b + key0 + 1] = p1;
                        }
                        const unsigned quad_mask = 0x0fu << (gid * 4);
                        float cur_tile_l = bl0;
                        cur_tile_l += __shfl_xor_sync(quad_mask, cur_tile_l, 1);
                        cur_tile_l += __shfl_xor_sync(quad_mask, cur_tile_l, 2);
                        if (lid == 0) {
                            const int t_idx = s * GqaPrefillTileDump::kMaxTiles + kb;
                            dump->m_t[t_idx] = nm0;
                            dump->alpha_t[t_idx] = alpha0;
                            const float prev_l = (kb > 0) ? dump->l_t[t_idx - 1] : 0.0f;
                            dump->l_t[t_idx] = prev_l * alpha0 + cur_tile_l;
                        }
                    }
                    if (qrow1 == tok) {
                        const int base_b = (s * GqaPrefillTileDump::kMaxTiles + kb) * Bc;
#pragma unroll
                        for (int nt = 0; nt < QKNt; ++nt) {
                            const int key0 = nt * 8 + 2 * lid;
                            dump->qk_scores[base_b + key0] = score[nt][2];
                            dump->qk_scores[base_b + key0 + 1] = score[nt][3];
                            const float p0 = (score[nt][2] > -CUDART_INF_F)
                                                 ? exp2_approx(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled))
                                                 : 0.0f;
                            const float p1 = (score[nt][3] > -CUDART_INF_F)
                                                 ? exp2_approx(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled))
                                                 : 0.0f;
                            dump->p_t[base_b + key0] = p0;
                            dump->p_t[base_b + key0 + 1] = p1;
                        }
                        const unsigned quad_mask = 0x0fu << (gid * 4);
                        float cur_tile_l = bl1;
                        cur_tile_l += __shfl_xor_sync(quad_mask, cur_tile_l, 1);
                        cur_tile_l += __shfl_xor_sync(quad_mask, cur_tile_l, 2);
                        if (lid == 0) {
                            const int t_idx = s * GqaPrefillTileDump::kMaxTiles + kb;
                            dump->m_t[t_idx] = nm1;
                            dump->alpha_t[t_idx] = alpha1;
                            const float prev_l = (kb > 0) ? dump->l_t[t_idx - 1] : 0.0f;
                            dump->l_t[t_idx] = prev_l * alpha1 + cur_tile_l;
                        }
                    }
                }
            }
        }

        if (tma_live) {
            tma_wait();
            tma_live = false;
        } else {
            starlight::ops::cp_wait<0>();
        }
        __syncthreads();

        if (kb + 1 < n_block_max) {
            physical_page = next_physical_page;
            tma_live      = tma_issue(kbank, kbank_scales, true, (kb + 1) * Bc, physical_page);
            if (!tma_live) {
                gqa_prefill_issue_packed_nvfp4<Geometry>(kbank, kbank_scales,
                                                         cache_k, cache_ks, kv_head,
                                                         (kb + 1) * Bc, max_query_abs,
                                                         physical_page, tid);
            }
        }

        gqa_prefill_dequant_packed_nvfp4<Geometry>(kv_s, vbank,
                                                   vbank_scales, tid);
        __syncthreads();

        constexpr int PVHalf  = PVNt / 2;
        constexpr int PVLoads = PVKs * PVHalf;
        unsigned vf[2][4];
        {
            ldmatrix_x4_t(vf[0][0], vf[0][1], vf[0][2], vf[0][3],
                          gqa_prefill_swz_addr(v_lane_base, 0u, v_as, v_r));
        }
#pragma unroll
        for (int li = 0; li < PVLoads; ++li) {
            const int k   = li / PVHalf;
            const int n2  = (li % PVHalf) * 2;
            const int cur = li & 1;
            const int nxt = cur ^ 1;
            if (li + 1 < PVLoads) {
                const int k2       = (li + 1) / PVHalf;
                const int n2b      = ((li + 1) % PVHalf) * 2;
                const unsigned ckv = static_cast<unsigned>(n2b << 4);
                ldmatrix_x4_t(vf[nxt][0], vf[nxt][1], vf[nxt][2], vf[nxt][3],
                              gqa_prefill_swz_addr(v_lane_base + static_cast<unsigned>(k2 * 8192),
                                                   ckv, v_as, v_r));
            }
            mma_bf16(acc[n2][0], acc[n2][1], acc[n2][2], acc[n2][3], p_frag[k][0], p_frag[k][1],
                     p_frag[k][2], p_frag[k][3], vf[cur][0], vf[cur][1]);
            mma_bf16(acc[n2 + 1][0], acc[n2 + 1][1], acc[n2 + 1][2], acc[n2 + 1][3], p_frag[k][0],
                     p_frag[k][1], p_frag[k][2], p_frag[k][3], vf[cur][2], vf[cur][3]);
        }

        if (__builtin_expect(dump != nullptr, 0)) {
            for (int s = 0; s < dump->num_slots; ++s) {
                if (q_head == dump->slot_qh[s] && kb < GqaPrefillTileDump::kMaxTiles) {
                    const int tok = dump->slot_token[s];
                    if (qrow0 == tok) {
                        const int base_o = (s * GqaPrefillTileDump::kMaxTiles + kb) * D;
#pragma unroll
                        for (int n = 0; n < PVNt; ++n) {
                            const int d0 = n * 8 + 2 * lid;
                            dump->o_t[base_o + d0] = acc[n][0];
                            dump->o_t[base_o + d0 + 1] = acc[n][1];
                        }
                    }
                    if (qrow1 == tok) {
                        const int base_o = (s * GqaPrefillTileDump::kMaxTiles + kb) * D;
#pragma unroll
                        for (int n = 0; n < PVNt; ++n) {
                            const int d0 = n * 8 + 2 * lid;
                            dump->o_t[base_o + d0] = acc[n][2];
                            dump->o_t[base_o + d0 + 1] = acc[n][3];
                        }
                    }
                }
            }
        }

        if (tma_live) {
            tma_wait();
            tma_live = false;
        } else {
            starlight::ops::cp_wait<0>();
        }
        __syncthreads();
        if (kb + 1 < n_block_max) {
            gqa_prefill_dequant_packed_nvfp4<Geometry>(kv_s, kbank,
                                                       kbank_scales, tid);
            __syncthreads();
        }
    }

    l0 = warp_sum<4>(l0, FullMask);
    l1 = warp_sum<4>(l1, FullMask);

    const float inv_l0 = (l0 > 0.0f) ? __frcp_rn(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? __frcp_rn(l1) : 0.0f;
#pragma unroll
    for (int n = 0; n < PVNt; ++n) {
        const int d0    = n * 8 + 2 * lid;
        const int qrow0 = q0 + warp_row0 + gid;
        const int qrow1 = q0 + warp_row0 + gid + 8;
        if (qrow0 < tokens) {
            *reinterpret_cast<unsigned*>(&out[gqa_prefill_q_index<Geometry>(q_head, d0, qrow0)]) =
                pack_bf16x2(acc[n][0] * inv_l0, acc[n][1] * inv_l0);
        }
        if (qrow1 < tokens) {
            *reinterpret_cast<unsigned*>(&out[gqa_prefill_q_index<Geometry>(q_head, d0, qrow1)]) =
                pack_bf16x2(acc[n][2] * inv_l1, acc[n][3] * inv_l1);
        }
    }

    if (__builtin_expect(dump != nullptr, 0)) {
        for (int s = 0; s < dump->num_slots; ++s) {
            if (q_head == dump->slot_qh[s]) {
                const int tok = dump->slot_token[s];
                if (q0 + warp_row0 + gid == tok) {
                    if (lid == 0) {
                        dump->l_t[s] = l0;
                    }
#pragma unroll
                    for (int n = 0; n < PVNt; ++n) {
                        const int d0 = n * 8 + 2 * lid;
                        dump->final_o[s * D + d0] = acc[n][0] * inv_l0;
                        dump->final_o[s * D + d0 + 1] = acc[n][1] * inv_l0;
                    }
                }
                if (q0 + warp_row0 + gid + 8 == tok) {
                    if (lid == 0) {
                        dump->l_t[s] = l1;
                    }
#pragma unroll
                    for (int n = 0; n < PVNt; ++n) {
                        const int d0 = n * 8 + 2 * lid;
                        dump->final_o[s * D + d0] = acc[n][2] * inv_l1;
                        dump->final_o[s * D + d0 + 1] = acc[n][3] * inv_l1;
                    }
                }
            }
        }
    }
    gqa_prefill_zero_output_rows<Geometry>(out, q_head, tokens, min(q0 + Br, width), tid, Threads);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(kGqaPrefillThreads, 1) __global__
    void gqa_attention_prefill_nvfp4_kernel(const __nv_bfloat16* __restrict__ q,
                                           const std::uint8_t* __restrict__ cache_k,
                                           const std::uint8_t* __restrict__ cache_v,
                                           const std::uint8_t* __restrict__ cache_ks,
                                           const std::uint8_t* __restrict__ cache_vs,
                                           Metadata metadata,
                                           const std::int32_t* __restrict__ positions, float scale,
                                           __nv_bfloat16* __restrict__ out, std::int32_t width,
                                           const Nvfp4PrefillTmaDescriptors* tma) {
    gqa_attention_prefill_nvfp4_kernel_impl<Geometry, Metadata>(
        q, cache_k, cache_v, cache_ks, cache_vs, metadata, positions, scale, out, width, nullptr,
        tma);
}

template <typename Geometry, typename Metadata>
__launch_bounds__(kGqaPrefillThreads, 1) __global__
    void gqa_attention_prefill_nvfp4_dump_kernel(const __nv_bfloat16* __restrict__ q,
                                                 const std::uint8_t* __restrict__ cache_k,
                                                 const std::uint8_t* __restrict__ cache_v,
                                                 const std::uint8_t* __restrict__ cache_ks,
                                                 const std::uint8_t* __restrict__ cache_vs,
                                                 Metadata metadata,
                                                 const std::int32_t* __restrict__ positions, float scale,
                                                 __nv_bfloat16* __restrict__ out, std::int32_t width,
                                                 GqaPrefillTileDump* __restrict__ dump,
                                                 const Nvfp4PrefillTmaDescriptors* tma) {
    gqa_attention_prefill_nvfp4_kernel_impl<Geometry, Metadata>(
        q, cache_k, cache_v, cache_ks, cache_vs, metadata, positions, scale, out, width, dump,
        tma);
}

}
