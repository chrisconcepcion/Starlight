#include "ops/launcher/gqa_attention.h"
#include "ops/kernel/gqa_attention_kvarn_mma.cuh"
#include "ops/kernel/gqa_attention_kvarn.cuh"
#include "ops/kernel/gqa_attention_kvarn_flash.cuh"
#include "ops/kernel/gqa_attention_prefill_bf16.cuh"

#include "ops/kernel/gqa_decode_slice4_kvarn.cuh"
#include "ops/kernel/gqa_decode_slice6_kvarn_k5v4.cuh"
#include "ops/kernel/gqa_decode_slice6_kvarn_k3v3_pair.cuh"
#include "ops/kernel/gqa_attention_kvarn_decode_packed.inc"

#include "core/arena.h"
#include "core/device.h"
#include "core/sku_launch_config.h"

#include <atomic>
#include <pthread.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cstdio>
#include <array>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::ops::detail {

std::size_t kvarn_ws_peak_begin(WorkspaceArena& workspace);
void kvarn_ws_peak_report(const char* route, std::int32_t tokens, std::int32_t q_heads,
                          std::int32_t kv_heads, std::int32_t batch,
                          const GqaExecutionEnvelope& envelope, const WorkspaceArena& workspace,
                          std::size_t base);


template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, int KSide = 0>
void launch_tc_partial_unified_kvarn(const Tensor& q, const Tensor& pos, float scale,
                                     PagedKVBatchLayerView cache,
                                     const GqaSmallTInvocation& invocation,
                                     std::int32_t logical_capacity, std::int32_t splits,
                                     GqaKvarnTail tail, Tensor& partial_acc, Tensor& partial_m,
                                     Tensor& partial_l, cudaStream_t stream);

constexpr int kK3v3WarpsPerCta = 4;

std::int32_t gqa_k3v3_resident_slots() {
#if defined(__HIP__)
    throw std::runtime_error("kvarn k3v3 wave capacity: CUDA-only route");
#else
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    static std::mutex mutex;
    static std::array<std::int32_t, 64> cache{};
    std::lock_guard<std::mutex> lock(mutex);
    const bool cacheable = device >= 0 && device < static_cast<int>(cache.size());
    if (cacheable && cache[device] != 0) { return cache[device]; }
    int blocks = std::numeric_limits<int>::max();
    const auto probe = [&](auto kernel, int warps, int dyn_smem) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem));
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, warps * 32, dyn_smem));
        blocks = std::min(blocks, per_sm);
    };
    probe(&gqa_decode_slice6_kvarn_k5v4_kernel<Gqa27Geometry, 1, kK3v3WarpsPerCta, false, false, 0, 3, 3>, kK3v3WarpsPerCta, kKvarnK3V3StageSmemBytes);
    probe(&gqa_decode_slice6_kvarn_k5v4_kernel<Gqa27Geometry, 8, kK3v3WarpsPerCta, false, false, 0, 3, 3>, kK3v3WarpsPerCta, kKvarnK3V3StageSmemBytes);
    probe(&gqa_decode_slice6_kvarn_k3v3_pair_kernel<Gqa27Geometry, 1, kK3WarpsOf<Gqa27Geometry, 1, kK3ServedOpt<Gqa27Geometry, 1>>, false, false, kK3ServedOpt<Gqa27Geometry, 1>>,
          kK3WarpsOf<Gqa27Geometry, 1, kK3ServedOpt<Gqa27Geometry, 1>>, kK3PairSmemBytes<Gqa27Geometry, 1, 4, kK3ServedOpt<Gqa27Geometry, 1>>);
    probe(&gqa_decode_slice6_kvarn_k3v3_pair_kernel<Gqa27Geometry, 8, kK3WarpsOf<Gqa27Geometry, 8, kK3ServedOpt<Gqa27Geometry, 8>>, false, false, kK3ServedOpt<Gqa27Geometry, 8>>,
          kK3WarpsOf<Gqa27Geometry, 8, kK3ServedOpt<Gqa27Geometry, 8>>, kK3PairSmemBytes<Gqa27Geometry, 8, 4, kK3ServedOpt<Gqa27Geometry, 8>>);
    const std::int32_t slots = std::max(blocks, 1) * static_cast<std::int32_t>(effective_sm_count(device));
    if (cacheable) { cache[device] = slots; }
    return slots;
#endif
}

inline bool kvarn_is_k3v3_tp1_27b(std::int32_t q_heads, std::int32_t kv_heads, std::int32_t k_bits,
                                  std::int32_t v_bits) {
    return k_bits == kKvarnK3V3BitsK && v_bits == kKvarnK3V3BitsV && q_heads == Gqa27Geometry::QHeads &&
           kv_heads == Gqa27Geometry::KVHeads;
}

std::int32_t gqa_attention_kvarn_small_t_max_width(std::int32_t q_heads, std::int32_t kv_heads,
                                                   std::int32_t k_bits, std::int32_t v_bits) {
    return kvarn_is_k3v3_tp1_27b(q_heads, kv_heads, k_bits, v_bits) ? 8 : 6;
}

std::int32_t gqa_attention_kvarn_split_capacity(std::int32_t q_heads, std::int32_t kv_heads, std::int32_t tokens,
                                                std::int32_t k_bits, std::int32_t v_bits,
                                                GqaExecutionEnvelope envelope) {
    if (tokens < 1 || tokens > gqa_attention_kvarn_small_t_max_width(q_heads, kv_heads, k_bits, v_bits) ||
        envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys) {
        throw std::invalid_argument("gqa_attention kvarn split capacity: invalid profile");
    }
    if (kvarn_is_k3v3_tp1_27b(q_heads, kv_heads, k_bits, v_bits)) {
        return gqa_wave_split_capacity<Gqa27Geometry>(envelope.max_visible_keys, gqa_k3v3_resident_slots());
    }
    return gqa_attention_split_capacity(q_heads, tokens, DType::BF16, envelope);
}

template <typename Geometry, int TokenTile>
static void kvarn_small_t_unified_launch(const Tensor& q, const Tensor& positions, float scale,
                                         const PagedKVLayerView& cache,
                                         const GqaExecutionEnvelope& envelope, int tokens,
                                         GqaKvarnTail tail, int splits, Tensor& acc, Tensor& m,
                                         Tensor& l, Tensor& out, cudaStream_t stream,
                                         const void* lane_valid_columns = nullptr,
                                         const void* lane_table_rows    = nullptr,
                                         int batch                 = 1) {
    const int width = tokens;
    const bool multi = batch > 1 || tail.lane_packed_pages != nullptr;
    Tensor vc_t, tr_t;
    if (multi) {
        vc_t = Tensor(const_cast<void*>(lane_valid_columns), DType::I32, {batch});
        tr_t = Tensor(const_cast<void*>(lane_table_rows), DType::I32, {batch});
    }
    const GqaSmallTInvocation invocation{
        .valid_columns = multi ? &vc_t : nullptr,
        .table_rows    = multi ? &tr_t : nullptr,
        .full_width    = width,
        .column_begin  = 0,
        .width         = width,
        .batch_size    = batch,
    };
    const PagedKVBatchLayerView bcache{
        .k_pages           = cache.k_pages,
        .v_pages           = cache.v_pages,
        .k_scale_pages     = cache.k_scale_pages,
        .v_scale_pages     = cache.v_scale_pages,
        .kvarn_scale_pages = cache.kvarn_scale_pages,
        .kvarn_k_bits      = cache.kvarn_k_bits,
        .kvarn_v_bits      = cache.kvarn_v_bits,
        .block_tables      = multi ? cache.block_table : cache.block_table.view({cache.block_table.ne[0], 1}),
        .head_dim          = cache.head_dim,
        .num_kv_heads      = cache.num_kv_heads,
        .dtype             = cache.dtype,
        .quant_group       = cache.quant_group,
        .kvarn_layer       = cache.kvarn_layer,
    };
    const int kb = cache.kvarn_k_bits <= 0 ? kKvarnBitsK : cache.kvarn_k_bits;
    const int vb = cache.kvarn_v_bits <= 0 ? kKvarnBitsV : cache.kvarn_v_bits;
    const bool k5v4 = (kb == kKvarnK5V4BitsK && vb == kKvarnK5V4BitsV);
    const bool k4v2 = (kb == kKvarnBitsK && vb == kKvarnBitsV);
    const bool k4v4 = (kb == kKvarnK4V4BitsK && vb == kKvarnK4V4BitsV);
    const bool k3v3 = (kb == kKvarnK3V3BitsK && vb == kKvarnK3V3BitsV);
    if (!k4v2 && !k5v4 && !k4v4 && !k3v3) {
        throw std::invalid_argument(
            "kvarn unified decode: cache widths k" + std::to_string(kb) + "/v" +
            std::to_string(vb) +
            " match no decode prologue (slice4 serves k4v2; slice6 serves k5v4, k4v4 and k3v3)");
    }
    if (multi) {
        if (k5v4) {
            launch_tc_partial_unified_kvarn<Geometry, TokenTile, true, true, 5>(
                q, positions, scale, bcache, invocation,
                static_cast<std::int32_t>(envelope.max_visible_keys), splits, tail, acc, m, l, stream);
        } else if (k4v4) {
            launch_tc_partial_unified_kvarn<Geometry, TokenTile, true, true, 4>(
                q, positions, scale, bcache, invocation,
                static_cast<std::int32_t>(envelope.max_visible_keys), splits, tail, acc, m, l, stream);
        } else if (k3v3) {
            launch_tc_partial_unified_kvarn<Geometry, TokenTile, true, true, 3>(
                q, positions, scale, bcache, invocation,
                static_cast<std::int32_t>(envelope.max_visible_keys), splits, tail, acc, m, l, stream);
        } else {
            launch_tc_partial_unified_kvarn<Geometry, TokenTile, true, true, 0>(
                q, positions, scale, bcache, invocation,
                static_cast<std::int32_t>(envelope.max_visible_keys), splits, tail, acc, m, l, stream);
        }
    } else if (k5v4) {
        launch_tc_partial_unified_kvarn<Geometry, TokenTile, false, false, 5>(
            q, positions, scale, bcache, invocation,
            static_cast<std::int32_t>(envelope.max_visible_keys), splits, tail, acc, m, l, stream);
    } else if (k4v4) {
        launch_tc_partial_unified_kvarn<Geometry, TokenTile, false, false, 4>(
            q, positions, scale, bcache, invocation,
            static_cast<std::int32_t>(envelope.max_visible_keys), splits, tail, acc, m, l, stream);
    } else if (k3v3) {
        launch_tc_partial_unified_kvarn<Geometry, TokenTile, false, false, 3>(
            q, positions, scale, bcache, invocation,
            static_cast<std::int32_t>(envelope.max_visible_keys), splits, tail, acc, m, l, stream);
    } else {
        launch_tc_partial_unified_kvarn<Geometry, TokenTile, false, false, 0>(
            q, positions, scale, bcache, invocation,
            static_cast<std::int32_t>(envelope.max_visible_keys), splits, tail, acc, m, l, stream);
    }

    constexpr int kReduceBlock = 256;
    constexpr int kDChunk      = 64;
    const dim3 reduce_grid(Geometry::QHeads, div_up(kGqaHeadDim, kDChunk),
                           static_cast<unsigned>(invocation.width * invocation.batch_size));
    const auto reduce_launch = [&]<bool MB, bool MK, GqaSplitPolicy Policy>() {
        static_assert(kReduceBlock == 256, "gqa_launch_small_t_reduce launches 256-thread CTAs");
        gqa_launch_small_t_reduce<Geometry, kDChunk, false, MB, MK, false, Policy>(
            reduce_grid, stream, static_cast<const __nv_bfloat16*>(acc.data),
            static_cast<const float*>(m.data), static_cast<const float*>(l.data),
            static_cast<const std::int32_t*>(positions.data),
            MK ? static_cast<const std::int32_t*>(vc_t.data) : nullptr, width, width, 0, batch, splits,
            static_cast<__nv_bfloat16*>(out.data));
    };
    constexpr GqaSplitPolicy kK3v3Policy = kGqaKvarnSplitPolicy<Geometry, kKvarnK3V3BitsK, kKvarnK3V3BitsV>;
    if (multi) {
        if (k3v3) reduce_launch.template operator()<true, true, kK3v3Policy>();
        else      reduce_launch.template operator()<true, true, GqaSplitPolicy::Default>();
    } else {
        if (k3v3) reduce_launch.template operator()<false, false, kK3v3Policy>();
        else      reduce_launch.template operator()<false, false, GqaSplitPolicy::Default>();
    }
    CUDA_CHECK(cudaGetLastError());
    if (std::getenv("STARLIGHT_KVARN_VERIFYDUMP") != nullptr && invocation.width >= 2 &&
        invocation.width <= 6) {
        static std::atomic<unsigned> od_seq{0};
        const unsigned od_my = od_seq.fetch_add(1);
        if (od_my < 200) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::size_t od_b = 2;
            for (int d = 0; d < 4; ++d) { od_b *= static_cast<std::size_t>(out.ne[d] > 0 ? out.ne[d] : 1); }
            std::vector<char> ob(od_b);
            CUDA_CHECK(cudaMemcpy(ob.data(), out.data, od_b, cudaMemcpyDeviceToHost));
            std::string op = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/o" +
                             std::to_string(od_my) + "_out.bin";
            if (FILE* f = std::fopen(op.c_str(), "wb")) {
                std::fwrite(ob.data(), 1, od_b, f);
                std::fclose(f);
            }
        }
    }
}

#define STARLIGHT_KVARN_UNIFIED_DISPATCH(GEOM)                                                        \
    do {                                                                                           \
        const auto launch_tt = [&]<int TT>() {                                                     \
            kvarn_small_t_unified_launch<GEOM, TT>(                                                \
                q, positions, scale, cache, envelope, tokens, tail, splits_eff, st_acc, st_m, st_l,    \
                out, stream, st_vc, st_tr, q_batch);                                               \
        };                                                                                         \
        switch (tokens) {                                                                          \
        case 1: launch_tt.template operator()<1>(); break;                                         \
        case 2: launch_tt.template operator()<2>(); break;                                         \
        case 3: launch_tt.template operator()<3>(); break;                                         \
        case 4: launch_tt.template operator()<4>(); break;                                         \
        case 5: launch_tt.template operator()<5>(); break;                                         \
        case 6: launch_tt.template operator()<6>(); break;                                         \
                           \
                      \
                      \
                                                            \
        case 7: launch_tt.template operator()<7>(); break;                                         \
        case 8: launch_tt.template operator()<8>(); break;                                         \
        default: throw std::invalid_argument(                                                      \
            "gqa_attention_kvarn_cached: width " + std::to_string(tokens) +                        \
            " exceeds the TokenTile dispatch (<=8)");                                              \
        }                                                                                          \
    } while (0)

void gqa_attention_kvarn_cached_launch(const Tensor& q, const Tensor& positions, float scale,
                                       const PagedKVLayerView& cache, GqaExecutionEnvelope envelope,
                                       WorkspaceArena& workspace, Tensor& out, GqaKvarnTail tail,
                                       cudaStream_t stream) {
    const int q_heads  = q.ne[1];
    const int tokens   = q.ne[2];
    const int kv_heads = cache.num_kv_heads;
    if (q_heads <= 0 || tokens <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0) {
        throw std::invalid_argument("gqa_attention_kvarn: invalid head geometry");
    }
    const int kvarn_kb = cache.kvarn_k_bits <= 0 ? kKvarnBitsK : cache.kvarn_k_bits;
    const int kvarn_vb = cache.kvarn_v_bits <= 0 ? kKvarnBitsV : cache.kvarn_v_bits;
    const bool k5v4    = (kvarn_kb == kKvarnK5V4BitsK && kvarn_vb == kKvarnK5V4BitsV);
    const bool k4v4    = (kvarn_kb == kKvarnK4V4BitsK && kvarn_vb == kKvarnK4V4BitsV);
    const bool k3v3    = (kvarn_kb == kKvarnK3V3BitsK && kvarn_vb == kKvarnK3V3BitsV);
    if (!(kvarn_kb == kKvarnBitsK && kvarn_vb == kKvarnBitsV) && !k5v4 && !k4v4 && !k3v3) {
        throw std::invalid_argument(
            "gqa_attention_kvarn: cache widths k" + std::to_string(kvarn_kb) + "/v" +
            std::to_string(kvarn_vb) + " match no decode prologue (k4v2, k5v4, k4v4, k3v3)");
    }
    int packed_pages = tail.packed_pages;
    if (packed_pages < 0) {
        packed_pages = static_cast<int>(envelope.max_visible_keys / 64U);
        tail.packed_pages = packed_pages;
    }
    const int n_layers      = cache.kvarn_scale_pages.ne[0];
    const int n_heads_scale = cache.kvarn_scale_pages.ne[1];
    const int n_pages_scale = cache.kvarn_scale_pages.ne[2];
    const int physical      = cache.k_pages.ne[3];

    constexpr int kKvarnSmallTMax = 1;
    enum class KvarnPrefillRoute { Materialize, Direct };
    KvarnPrefillRoute prefill_route = KvarnPrefillRoute::Materialize;
    {
        const char* prefill_env = std::getenv("STARLIGHT_KVARN_PREFILL");
        if (prefill_env != nullptr && prefill_env[0] != '\0') {
            const std::string v(prefill_env);
            if (v == "materialize") {
                prefill_route = KvarnPrefillRoute::Materialize;
            } else if (v == "direct") {
                prefill_route = KvarnPrefillRoute::Direct;
            } else {
                throw std::invalid_argument(
                    "STARLIGHT_KVARN_PREFILL must be 'materialize' or 'direct' (got '" + v + "')");
            }
        }
    }

    const char* verify_env = std::getenv("STARLIGHT_KVARN_VERIFY");
    const bool force_materialize =
        (verify_env != nullptr && std::string(verify_env) == "materialize");
    const bool slice6_verify =
        tokens >= 2 && tokens <= 6 && !force_materialize && (k4v4 || k5v4);
    const int kvarn_small_t_max = gqa_attention_kvarn_small_t_max_width(q_heads, kv_heads, kvarn_kb, kvarn_vb);
    const bool k3v3_small_t_verify =
        k3v3 && tokens >= 2 && tokens <= kvarn_small_t_max && !force_materialize;
    const bool k4v2_packed_verify =
        tokens >= 2 && tokens <= 6 && !force_materialize && !k5v4 && !k4v4 && !k3v3;
    if (std::getenv("STARLIGHT_KVARN_ROUTE_DBG") != nullptr) {
        static std::atomic<unsigned> rl_seq{0};
        const unsigned rl_my = rl_seq.fetch_add(1);
        const int rl_ntiles = packed_pages + (tail.tail_count > 0 ? 1 : 0);
        std::fprintf(stderr,
            "[RTLAUNCH] seq=%u L=%d T=%d kb=%d/vb=%d fm=%d pp=%d tc=%d sp=%d nt=%d maxvk=%d br=%s\n",
            rl_my, cache.kvarn_layer, tokens, kvarn_kb, kvarn_vb, (int)force_materialize,
            packed_pages, tail.tail_count, tail.staged_pages, rl_ntiles,
            (int)envelope.max_visible_keys,
            (tokens > kKvarnSmallTMax && !k4v2_packed_verify && !k3v3_small_t_verify && !slice6_verify)
                ? "CHUNKED-MAT" : "SMALL-T");
        std::fflush(stderr);
    }
    if (tokens > kKvarnSmallTMax && !k4v2_packed_verify && !k3v3_small_t_verify &&
        !slice6_verify) {
        const int n_tiles = packed_pages + (tail.tail_count > 0 ? 1 : 0);
        if (n_tiles <= 0) { return; }
        const std::size_t ws_base = kvarn_ws_peak_begin(workspace);
        if (tail.staged_pages > 0 || prefill_route == KvarnPrefillRoute::Direct) {
            throw std::invalid_argument(
                "kvarn chunked two-pass requires staged_pages=0 and "
                "STARLIGHT_KVARN_PREFILL=materialize (direct lacks tail support, B2)");
        }
        constexpr int kBatchTiles = 16;
        const int batch_tiles     = n_tiles < kBatchTiles ? n_tiles : kBatchTiles;
        auto scope                = workspace.scope();
        Tensor k_temp = workspace.alloc(DType::BF16,
                                        {kKvarnAttnD, kKvarnAttnG, kv_heads, batch_tiles});
        Tensor v_temp = workspace.alloc(DType::BF16,
                                        {kKvarnAttnD, kKvarnAttnG, kv_heads, batch_tiles});
        Tensor bt     = workspace.alloc(DType::I32, {batch_tiles});
        const int rows   = q_heads * tokens;
        Tensor run_acc   = workspace.alloc(DType::FP32, {rows, kKvarnAttnD});
        Tensor b_acc     = workspace.alloc(DType::FP32, {rows, kKvarnAttnD});
        Tensor run_m     = workspace.alloc(DType::FP32, {rows});
        Tensor run_l     = workspace.alloc(DType::FP32, {rows});
        Tensor b_m       = workspace.alloc(DType::FP32, {rows});
        Tensor b_l       = workspace.alloc(DType::FP32, {rows});
        for (Tensor* z : {&run_acc, &b_acc}) {
            CUDA_CHECK(cudaMemsetAsync(z->data, 0, z->bytes(), stream));
        }
        for (Tensor* z : {&run_m, &run_l, &b_m, &b_l}) {
            CUDA_CHECK(cudaMemsetAsync(z->data, 0, z->bytes(), stream));
        }
        starlight::ops::GqaPrefillPartial partial{static_cast<float*>(b_acc.data),
                                               static_cast<float*>(b_m.data),
                                               static_cast<float*>(b_l.data)};
        if (getenv("STARLIGHT_KVARN_CHUNK_DBG") != nullptr) {
            std::fprintf(stderr,
                         "[KCHUNK] n_tiles=%d batch_tiles=%d rows=%d q_heads=%d tokens=%d "
                         "b_acc=%p b_m=%p b_l=%p ws_cap=%zu\n",
                         n_tiles, batch_tiles, rows, q_heads, tokens,
                         partial.acc, partial.m, partial.l, workspace.capacity());
        }
        const float scale_l2 = scale * 1.4426950408889634074f;
        const bool legacy_tier =
            (cache.kvarn_k_bits <= 0 || cache.kvarn_k_bits == kKvarnBitsK) &&
            (cache.kvarn_v_bits <= 0 || cache.kvarn_v_bits == kKvarnBitsV);
        const int threads = 256;
        const int elems   = rows * kKvarnAttnD;
        for (int first = 0; first < n_tiles; first += kBatchTiles) {
            const int count = (n_tiles - first) < kBatchTiles ? (n_tiles - first) : kBatchTiles;
            const int packed_local = (packed_pages - first) < 0 ? 0
                                     : ((packed_pages - first) < count ? (packed_pages - first)
                                                                       : count);
            const int tail_local =
                (tail.tail_count > 0 && first + count > packed_pages) ? tail.tail_count : 0;
            dim3 mat_grid(static_cast<unsigned>(count), static_cast<unsigned>(kv_heads), 1u);
            if (legacy_tier) {
                gqa_attention_kvarn_materialize_kernel<<<mat_grid, kKvarnFlashMatThreads, 0, stream>>>(
                    static_cast<const std::uint8_t*>(cache.k_pages.data),
                    static_cast<const std::uint8_t*>(cache.v_pages.data),
                    static_cast<const float*>(cache.kvarn_scale_pages.data),
                    static_cast<const std::int32_t*>(cache.block_table.data) + first,
                    static_cast<const __nv_bfloat16*>(tail.k_tile),
                    static_cast<const __nv_bfloat16*>(tail.v_tile),
                    static_cast<const __nv_bfloat16*>(tail.staged_k),
                    static_cast<const __nv_bfloat16*>(tail.staged_v),
                    static_cast<__nv_bfloat16*>(k_temp.data), static_cast<__nv_bfloat16*>(v_temp.data),
                    static_cast<std::int32_t*>(bt.data), 0, packed_local, tail_local, kv_heads,
                    cache.kvarn_layer, n_layers, n_heads_scale, n_pages_scale);
            } else {
                gqa_attention_kvarn_materialize_kernel_w<<<mat_grid, kKvarnFlashMatThreads, 0, stream>>>(
                    static_cast<const std::uint8_t*>(cache.k_pages.data),
                    static_cast<const std::uint8_t*>(cache.v_pages.data),
                    static_cast<const float*>(cache.kvarn_scale_pages.data),
                    static_cast<const std::int32_t*>(cache.block_table.data) + first,
                    static_cast<const __nv_bfloat16*>(tail.k_tile),
                    static_cast<const __nv_bfloat16*>(tail.v_tile),
                    static_cast<const __nv_bfloat16*>(tail.staged_k),
                    static_cast<const __nv_bfloat16*>(tail.staged_v),
                    static_cast<__nv_bfloat16*>(k_temp.data), static_cast<__nv_bfloat16*>(v_temp.data),
                    static_cast<std::int32_t*>(bt.data), 0, packed_local, tail_local, kv_heads,
                    cache.kvarn_layer, n_layers, n_heads_scale, n_pages_scale,
                    cache.kvarn_k_bits, cache.kvarn_v_bits,
                    cache.kvarn_scale_pages.dtype == DType::U8);
            }
            CUDA_CHECK(cudaGetLastError());
            const bool first_batch = (first == 0);
            const bool last_batch  = (first + count >= n_tiles);
            static const bool kvarn_batch_hash =
                std::getenv("STARLIGHT_KVARN_BATCHHASH") != nullptr;
            if (kvarn_batch_hash) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                auto hash_dev = [&](const void* p, std::size_t bytes) {
                    static thread_local std::vector<std::uint8_t> buf;
                    buf.resize(bytes);
                    CUDA_CHECK(cudaMemcpy(buf.data(), p, bytes, cudaMemcpyDeviceToHost));
                    std::uint64_t h = 0xcbf29ce484222325ULL;
                    for (std::uint8_t x : buf) { h ^= x; h *= 1099511628211ULL; }
                    return h;
                };
                const std::size_t ktb =
                    static_cast<std::size_t>(count) * kv_heads * kKvarnAttnG * kKvarnAttnD * 2;
                const std::size_t qb2 = static_cast<std::size_t>(q_heads) * tokens * kKvarnAttnD * 2;
                static std::atomic<unsigned> kbh_call{0};
                const unsigned kbh_idx = kbh_call.fetch_add(1);
                static thread_local void* pos_snap = nullptr;
                static thread_local void* q_snap = nullptr;
                if (pos_snap == nullptr) { CUDA_CHECK(cudaMalloc(&pos_snap, 1 << 20)); }
                if (q_snap == nullptr) { CUDA_CHECK(cudaMalloc(&q_snap, 64u << 20)); }
                CUDA_CHECK(cudaMemcpyAsync(pos_snap, positions.data,
                                           static_cast<std::size_t>(tokens) * 4,
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(q_snap, q.data, qb2, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::fprintf(stderr,
                             "[KBATCHHASH] call=%u mat L=%d tiles=[%d,%d) kt=%p vt=%p ktemp=%016llx vtemp=%016llx q=%016llx pos=%016llx\n",
                             kbh_idx, cache.kvarn_layer, first, first + count, k_temp.data, v_temp.data,
                             (unsigned long long)hash_dev(k_temp.data, ktb),
                             (unsigned long long)hash_dev(v_temp.data, ktb),
                             (unsigned long long)hash_dev(q.data, qb2),
                             (unsigned long long)hash_dev(positions.data,
                                                          static_cast<std::size_t>(tokens) * 4));
                const unsigned long long q_snap_h = hash_dev(q_snap, qb2);
                const unsigned long long pos_snap_h =
                    hash_dev(pos_snap, static_cast<std::size_t>(tokens) * 4);
                std::fprintf(stderr,
                             "[KBATCHHASH] snap call=%u qsnap=%016llx qdiff=%s possnap=%016llx posdiff=%s\n",
                             kbh_idx, q_snap_h,
                             q_snap_h == hash_dev(q.data, qb2) ? "no" : "YES",
                             pos_snap_h,
                             pos_snap_h == hash_dev(positions.data,
                                                    static_cast<std::size_t>(tokens) * 4)
                                 ? "no" : "YES");
                std::fflush(stderr);
            }
            gqa_attention_prompt_attention_launch_partial(
                q, positions, scale, k_temp.data, v_temp.data,
                static_cast<const std::int32_t*>(bt.data), out, stream, first, first + count,
                partial);
            static const bool kvarn_tile_dump =
                std::getenv("STARLIGHT_KVARN_TILE_DUMP") != nullptr;
            if (kvarn_tile_dump) {
                static thread_local GqaPrefillTileDump* dump_dev = nullptr;
                static thread_local GqaPrefillTileDump* dump_h = nullptr;
                if (dump_dev == nullptr) {
                    CUDA_CHECK(cudaMalloc(&dump_dev, sizeof(GqaPrefillTileDump)));
                    CUDA_CHECK(cudaMallocHost(&dump_h, sizeof(GqaPrefillTileDump)));
                }
                GqaPrefillTileDump hdr{};
                hdr.num_slots = 1;
                hdr.slot_token[0] = tokens - 1;
                hdr.slot_qh[0]    = 0;
                CUDA_CHECK(cudaMemsetAsync(dump_dev, 0, sizeof(GqaPrefillTileDump), stream));
                CUDA_CHECK(cudaMemcpyAsync(dump_dev, &hdr, 3 * sizeof(int),
                                           cudaMemcpyHostToDevice, stream));
                gqa_attention_prompt_attention_launch_range_dump(
                    q, positions, scale, k_temp.data, v_temp.data,
                    static_cast<const std::int32_t*>(bt.data), out, stream, first, first + count,
                    dump_dev);
                CUDA_CHECK(cudaStreamSynchronize(stream));
                CUDA_CHECK(cudaMemcpy(dump_h, dump_dev, sizeof(GqaPrefillTileDump),
                                      cudaMemcpyDeviceToHost));
                static thread_local std::atomic<unsigned> dump_call{0};
                const unsigned di = dump_call.fetch_add(1);
                auto fh = [](const void* p, std::size_t n) {
                    std::uint64_t h = 0xcbf29ce484222325ULL;
                    const auto* b = reinterpret_cast<const unsigned char*>(p);
                    for (std::size_t i = 0; i < n * 4; ++i) { h ^= b[i]; h *= 1099511628211ULL; }
                    return h;
                };
                static thread_local FILE* td_log = nullptr;
                if (td_log == nullptr) {
                    char path[96];
                    std::snprintf(path, sizeof(path), "/tmp/act303c_td_%lx.log",
                                  (unsigned long)pthread_self());
                    td_log = std::fopen(path, "w");
                }
                {
                    const std::size_t ktb2 =
                        static_cast<std::size_t>(count) * kv_heads * kKvarnAttnG * kKvarnAttnD * 2;
                    static thread_local unsigned char* inbuf = nullptr;
                    static thread_local std::size_t inbuf_cap = 0;
                    if (inbuf_cap < ktb2) {
                        if (inbuf != nullptr) { cudaFreeHost(inbuf); }
                        CUDA_CHECK(cudaMallocHost(&inbuf, ktb2));
                        inbuf_cap = ktb2;
                    }
                    CUDA_CHECK(cudaMemcpy(inbuf, k_temp.data, ktb2, cudaMemcpyDeviceToHost));
                    std::uint64_t hk = 1469598103934665603ull, hv = hk;
                    for (std::size_t i = 0; i < ktb2; ++i) {
                        hk ^= inbuf[i]; hk *= 1099511628211ULL;
                        hv ^= inbuf[i] ^ 0x5B; hv *= 1099511628211ULL;
                    }
                    std::fprintf(td_log, "[TDIN] call=%u tiles=[%d,%d) ktempr=%016llx vtempr=%016llx\n",
                                 di, first, first + count,
                                 (unsigned long long)hk, (unsigned long long)hv);
                    std::fflush(td_log);
                }
                for (int t = 0; t < count; ++t) {
                    const int kb = first + t;
                    const int base = kb;
                    std::fprintf(td_log,
                                 "[TILEDUMP] call=%u kb=%d m=%.6e alpha=%.6e l=%.6e "
                                 "qkh=%016llx ph=%016llx oh=%016llx\n",
                                 di, kb, dump_h->m_t[base], dump_h->alpha_t[base],
                                 dump_h->l_t[base],
                                 fh(dump_h->qk_scores + base * 64, 64),
                                 fh(dump_h->p_t + base * 64, 64),
                                 fh(dump_h->o_t + base * 256, 256));
                }
                std::fflush(td_log);
            }
            const int merge_mode = first_batch ? (last_batch ? 3 : 0) : (last_batch ? 2 : 1);
            gqa_attention_kvarn_flash_merge_kernel<<<(elems + threads - 1) / threads, threads, 0,
                                                      stream>>>(
                static_cast<const float*>(b_acc.data), static_cast<const float*>(b_m.data),
                static_cast<const float*>(b_l.data), static_cast<float*>(run_acc.data),
                static_cast<float*>(run_m.data), static_cast<float*>(run_l.data), rows,
                kKvarnAttnD, scale_l2, merge_mode, tokens, q_heads,
                static_cast<__nv_bfloat16*>(out.data));
            CUDA_CHECK(cudaGetLastError());
            if (kvarn_batch_hash) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
                auto hash_dev2 = [&](const void* p, std::size_t bytes) {
                    static thread_local std::vector<std::uint8_t> buf2;
                    buf2.resize(bytes);
                    CUDA_CHECK(cudaMemcpy(buf2.data(), p, bytes, cudaMemcpyDeviceToHost));
                    std::uint64_t h = 0xcbf29ce484222325ULL;
                    for (std::uint8_t x : buf2) { h ^= x; h *= 1099511628211ULL; }
                    return h;
                };
                const std::size_t rb2 = static_cast<std::size_t>(rows);
                const std::size_t ob2 =
                    static_cast<std::size_t>(rows) * kKvarnAttnD * 2;
                std::fprintf(stderr,
                             "[KBATCHHASH] post L=%d tiles=[%d,%d) mode=%d kt=%p bm=%016llx bl=%016llx "
                             "runm=%016llx runl=%016llx out=%016llx\n",
                             cache.kvarn_layer, first, first + count, merge_mode, k_temp.data,
                             (unsigned long long)hash_dev2(b_m.data, rb2 * 4),
                             (unsigned long long)hash_dev2(b_l.data, rb2 * 4),
                             (unsigned long long)hash_dev2(run_m.data, rb2 * 4),
                             (unsigned long long)hash_dev2(run_l.data, rb2 * 4),
                             (unsigned long long)hash_dev2(out.data, ob2));
                std::fflush(stderr);
            }
        }
        kvarn_ws_peak_report("kvarn_materialize_prompt_chunked", tokens, q_heads, kv_heads, 1,
                             envelope, workspace, ws_base);

    if (std::getenv("STARLIGHT_KVARN_VERIFYDUMP") != nullptr && tokens >= 2 && tokens <= 6) {
        static std::atomic<unsigned> cd_seq{0};
        const unsigned cd_my = cd_seq.fetch_add(1);
        if (cd_my < 256) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::size_t cb = 2;
            for (int d = 0; d < 4; ++d) { cb *= static_cast<std::size_t>(out.ne[d] > 0 ? out.ne[d] : 1); }
            std::vector<char> ob(cb);
            CUDA_CHECK(cudaMemcpy(ob.data(), out.data, cb, cudaMemcpyDeviceToHost));
            std::string cp = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/c" +
                             std::to_string(cd_my) + "_L" + std::to_string(cache.kvarn_layer) +
                             "_out.bin";
            if (FILE* f = std::fopen(cp.c_str(), "wb")) { std::fwrite(ob.data(), 1, cb, f); std::fclose(f); }
            std::size_t tb = static_cast<std::size_t>(kKvarnAttnG) * kKvarnAttnD *
                             static_cast<std::size_t>(kv_heads) * 2;
            std::vector<char> kb_(tb), vb_(tb);
            CUDA_CHECK(cudaMemcpy(kb_.data(), tail.k_tile, tb, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vb_.data(), tail.v_tile, tb, cudaMemcpyDeviceToHost));
            std::string kp = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/c" +
                             std::to_string(cd_my) + "_L" + std::to_string(cache.kvarn_layer) + "_tk.bin";
            std::string vp = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/c" +
                             std::to_string(cd_my) + "_L" + std::to_string(cache.kvarn_layer) + "_tv.bin";
            if (FILE* f = std::fopen(kp.c_str(), "wb")) { std::fwrite(kb_.data(), 1, tb, f); std::fclose(f); }
            if (FILE* f = std::fopen(vp.c_str(), "wb")) { std::fwrite(vb_.data(), 1, tb, f); std::fclose(f); }
            if (std::getenv("STARLIGHT_KVARN_VERIFYDUMP_FULL") != nullptr) {
                auto cput = [&](const char* nm, const void* pp, std::size_t by) {
                    if (pp == nullptr || by == 0) return;
                    std::vector<char> b2(by);
                    CUDA_CHECK(cudaMemcpy(b2.data(), pp, by, cudaMemcpyDeviceToHost));
                    std::string p2 = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/c" +
                                     std::to_string(cd_my) + "_L" + std::to_string(cache.kvarn_layer) + "_" + nm;
                    if (FILE* f = std::fopen(p2.c_str(), "wb")) { std::fwrite(b2.data(), 1, by, f); std::fclose(f); }
                };
                auto pd = [](const Tensor& t) { std::size_t n = 1;
                    for (int d = 0; d < 4; ++d) n *= static_cast<std::size_t>(t.ne[d] > 0 ? t.ne[d] : 1);
                    return n; };
                cput("q.bin", q.data, pd(q) * 2);
                cput("pos.bin", positions.data, pd(positions) * 4);
                cput("k_pages.bin", cache.k_pages.data, pd(cache.k_pages));
                cput("v_pages.bin", cache.v_pages.data, pd(cache.v_pages));
                cput("scales.bin", cache.kvarn_scale_pages.data, pd(cache.kvarn_scale_pages) * 2);
                cput("block_table.bin", cache.block_table.data, pd(cache.block_table) * 4);
            }
            if (tail.staged_k != nullptr && tail.staged_pages > 0) {
                std::size_t sb = static_cast<std::size_t>(kKvarnAttnD) * kKvarnAttnG *
                                 static_cast<std::size_t>(kv_heads) *
                                 static_cast<std::size_t>(tail.staged_pages) * 2;
                std::vector<char> skb(sb), svb(sb);
                CUDA_CHECK(cudaMemcpy(skb.data(), tail.staged_k, sb, cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(svb.data(), tail.staged_v, sb, cudaMemcpyDeviceToHost));
                std::string skp = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/c" +
                                  std::to_string(cd_my) + "_L" + std::to_string(cache.kvarn_layer) +
                                  "_sk.bin";
                std::string svp = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/c" +
                                  std::to_string(cd_my) + "_L" + std::to_string(cache.kvarn_layer) +
                                  "_sv.bin";
                if (FILE* f = std::fopen(skp.c_str(), "wb")) { std::fwrite(skb.data(), 1, sb, f); std::fclose(f); }
                if (FILE* f = std::fopen(svp.c_str(), "wb")) { std::fwrite(svb.data(), 1, sb, f); std::fclose(f); }
            }
        }
    }
        return;
    }

    {
        auto scope = workspace.scope();
        const std::size_t ws_base = kvarn_ws_peak_begin(workspace);
        const int kvarn_decode_splits = sku_launch_config().kvarn_decode_splits;
        const char* decode_env = std::getenv("STARLIGHT_KVARN_DECODE");
        const bool use_packed =
            (decode_env != nullptr && std::string(decode_env) == "packed");
        const bool use_split =
            (decode_env != nullptr && std::string(decode_env) == "split");
        if ((k5v4 || k3v3 || k4v4) && (use_packed || use_split)) {
            throw std::invalid_argument(
                std::string("STARLIGHT_KVARN_DECODE=") + (use_packed ? "packed" : "split") +
                " is not available for the k" +
                std::to_string(k3v3 ? kKvarnK3V3BitsK : (k4v4 ? 4 : kKvarnK5V4BitsK)) + "v" +
                std::to_string(k3v3 ? kKvarnK3V3BitsV : (k4v4 ? 4 : kKvarnK5V4BitsV)) +
                " tier: both routes read the k4v2 code footprints. Unset it to use slice6.");
        }
        {
            static bool route_logged = false;
            if (!route_logged) {
                route_logged = true;
                const char* route_name =
                    use_split   ? "legacy-split"
                    : use_packed ? "packed"
                                 : (decode_env ? "UNIFIED (explicit)" : "UNIFIED (default)");
                std::fprintf(stderr, "[kvarn-decode-route] %s (STARLIGHT_KVARN_DECODE=%s)\n",
                             route_name, decode_env ? decode_env : "<unset>");
            }
        }
        const int group = q_heads / kv_heads;
        if (group > kKvarnDecodeGroupMax) { return; }
        if (!use_packed && !use_split &&
            (gqa_attention_uses_small_t(tokens) || (k3v3 && tokens <= kvarn_small_t_max))) {
            const int q_batch = q.ne[3];
            const int st_slots = tokens * q_batch;
            const int splits =
                gqa_attention_kvarn_split_capacity(q_heads, kv_heads, tokens, kvarn_kb, kvarn_vb, envelope);
            const int splits_cap = [] {
                const char* e = std::getenv("STARLIGHT_KVARN_SPLITS");
                return e != nullptr ? atoi(e) : 0;
            }();
            const int splits_eff = (splits_cap > 0 && splits_cap < splits) ? splits_cap : splits;
            Tensor st_acc = workspace.alloc(DType::BF16, {kGqaHeadDim, q_heads, st_slots, splits_eff});
            Tensor st_m   = workspace.alloc(DType::FP32, {q_heads, st_slots, splits_eff});
            Tensor st_l   = workspace.alloc(DType::FP32, {q_heads, st_slots, splits_eff});
            const void* st_tr = tail.lane_table_rows;
            const void* st_vc = tail.lane_valid_columns;
            if (q_heads == Gqa27Geometry::QHeads) {
                STARLIGHT_KVARN_UNIFIED_DISPATCH(Gqa27Geometry);
            } else if (q_heads == Gqa27TpGeometry::QHeads) {
                STARLIGHT_KVARN_UNIFIED_DISPATCH(Gqa27TpGeometry);
            } else if (q_heads == Gqa27Tp4Geometry::QHeads) {
                STARLIGHT_KVARN_UNIFIED_DISPATCH(Gqa27Tp4Geometry);
            } else if (q_heads == Gqa35Geometry::QHeads) {
                STARLIGHT_KVARN_UNIFIED_DISPATCH(Gqa35Geometry);
            } else {
                throw std::invalid_argument("kvarn unified dispatch: q_heads=" +
                                            std::to_string(q_heads) +
                                            " matches no served geometry — no catch-all routing");
            }
#undef STARLIGHT_KVARN_UNIFIED_DISPATCH
            CUDA_CHECK(cudaGetLastError());
            kvarn_ws_peak_report("kvarn_unified", tokens, q_heads, kv_heads, q_batch, envelope,
                                 workspace, ws_base);

    if (std::getenv("STARLIGHT_KVARN_VERIFYDUMP") != nullptr && tokens >= 2 && tokens <= 6) {
        static std::atomic<unsigned> cd_seq{0};
        const unsigned cd_my = cd_seq.fetch_add(1);
        if (cd_my < 256) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::size_t cb = 2;
            for (int d = 0; d < 4; ++d) { cb *= static_cast<std::size_t>(out.ne[d] > 0 ? out.ne[d] : 1); }
            std::vector<char> ob(cb);
            CUDA_CHECK(cudaMemcpy(ob.data(), out.data, cb, cudaMemcpyDeviceToHost));
            std::string cp = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/c" +
                             std::to_string(cd_my) + "_L" + std::to_string(cache.kvarn_layer) +
                             "_out.bin";
            if (FILE* f = std::fopen(cp.c_str(), "wb")) { std::fwrite(ob.data(), 1, cb, f); std::fclose(f); }
            std::size_t tb = static_cast<std::size_t>(kKvarnAttnG) * kKvarnAttnD *
                             static_cast<std::size_t>(kv_heads) * 2;
            std::vector<char> kb_(tb), vb_(tb);
            CUDA_CHECK(cudaMemcpy(kb_.data(), tail.k_tile, tb, cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(vb_.data(), tail.v_tile, tb, cudaMemcpyDeviceToHost));
            std::string kp = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/c" +
                             std::to_string(cd_my) + "_L" + std::to_string(cache.kvarn_layer) + "_tk.bin";
            std::string vp = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/c" +
                             std::to_string(cd_my) + "_L" + std::to_string(cache.kvarn_layer) + "_tv.bin";
            if (FILE* f = std::fopen(kp.c_str(), "wb")) { std::fwrite(kb_.data(), 1, tb, f); std::fclose(f); }
            if (FILE* f = std::fopen(vp.c_str(), "wb")) { std::fwrite(vb_.data(), 1, tb, f); std::fclose(f); }
        }
    }
            return;
        }
        const std::int64_t slots =
            static_cast<std::int64_t>(kvarn_decode_splits) * kv_heads * tokens *
            kKvarnQBlockGroup;
        Tensor pm = workspace.alloc(DType::FP32,
                                    {static_cast<std::int32_t>(slots)});
        Tensor pl = workspace.alloc(DType::FP32,
                                    {static_cast<std::int32_t>(slots)});
        Tensor pa = workspace.alloc(DType::FP32,
                                    {static_cast<std::int32_t>(slots * kKvarnAttnD)});
        const int tpb = group > 0 ? std::max(1, 16 / group) : 1;
        const int token_blocks = (tokens + tpb - 1) / tpb;
        dim3 grid(static_cast<unsigned>(kv_heads), static_cast<unsigned>(token_blocks),
                  static_cast<unsigned>(kvarn_decode_splits));
        if (!use_split) {
            constexpr int kPackedSmem =
                (16 + 2 * 64) * kGqaPrefillHeadDim * static_cast<int>(sizeof(__nv_bfloat16)) +
                2 * 256 * 32 + 2 * kKvarnVCodeBytes;
            {
                auto* packed_kernel = gqa_attention_kvarn_decode_packed_kernel<false>;
                CUDA_CHECK(cudaFuncSetAttribute(
                    packed_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kPackedSmem));
                packed_kernel<<<grid, kKvarnPackedThreads, kPackedSmem, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const std::int32_t*>(positions.data), scale,
                static_cast<const std::uint8_t*>(cache.k_pages.data),
                static_cast<const std::uint8_t*>(cache.v_pages.data),
                static_cast<const float*>(cache.kvarn_scale_pages.data),
                static_cast<const std::int32_t*>(cache.block_table.data),
                static_cast<const __nv_bfloat16*>(tail.k_tile),
                static_cast<const __nv_bfloat16*>(tail.v_tile),
                static_cast<float*>(pm.data), static_cast<float*>(pl.data),
                static_cast<float*>(pa.data), q_heads, kv_heads, tokens, packed_pages,
                tail.tail_count, cache.kvarn_layer, n_layers, n_heads_scale, n_pages_scale,
                physical, tpb);
                CUDA_CHECK(cudaGetLastError());
            }
        } else {
            auto* split_kernel = gqa_attention_kvarn_decode_split_kernel;
            const int smem = static_cast<int>(sizeof(KvarnDecodeShared));
            CUDA_CHECK(cudaFuncSetAttribute(split_kernel,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
            split_kernel<<<grid, kKvarnAttnThreads, smem, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const std::int32_t*>(positions.data), scale,
                static_cast<const std::uint8_t*>(cache.k_pages.data),
                static_cast<const std::uint8_t*>(cache.v_pages.data),
                static_cast<const float*>(cache.kvarn_scale_pages.data),
                static_cast<const std::int32_t*>(cache.block_table.data),
                static_cast<const __nv_bfloat16*>(tail.k_tile),
                static_cast<const __nv_bfloat16*>(tail.v_tile),
                static_cast<float*>(pm.data), static_cast<float*>(pl.data),
                static_cast<float*>(pa.data), q_heads, kv_heads, tokens, packed_pages,
                tail.tail_count, cache.kvarn_layer, n_layers, n_heads_scale, n_pages_scale,
                physical);
            CUDA_CHECK(cudaGetLastError());
        }
        gqa_attention_kvarn_decode_merge_kernel<<<dim3(static_cast<unsigned>(kv_heads),
                                                       static_cast<unsigned>(tokens), 1u),
                                                  kKvarnAttnThreads, 0, stream>>>(
            static_cast<const float*>(pm.data), static_cast<const float*>(pl.data),
            static_cast<const float*>(pa.data), static_cast<__nv_bfloat16*>(out.data),
            q_heads, kv_heads, tokens);
        CUDA_CHECK(cudaGetLastError());
        kvarn_ws_peak_report("kvarn_decode_merge", tokens, q_heads, kv_heads, 1, envelope,
                             workspace, ws_base);
    }
    if (std::getenv("STARLIGHT_KVARN_VERIFYDUMP") != nullptr && tokens >= 2 && tokens <= 6) {
        static std::atomic<unsigned> cd_seq{0};
        const unsigned cd_my = cd_seq.fetch_add(1);
        if (cd_my < 256) {
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::size_t cb = 2;
            for (int d = 0; d < 4; ++d) { cb *= static_cast<std::size_t>(out.ne[d] > 0 ? out.ne[d] : 1); }
            std::vector<char> ob(cb);
            CUDA_CHECK(cudaMemcpy(ob.data(), out.data, cb, cudaMemcpyDeviceToHost));
            std::string cp = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/c" +
                             std::to_string(cd_my) + "_L" + std::to_string(cache.kvarn_layer) +
                             "_out.bin";
            if (FILE* f = std::fopen(cp.c_str(), "wb")) {
                std::fwrite(ob.data(), 1, cb, f);
                std::fclose(f);
            }
        }
    }
}


template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, int KSide>
void launch_tc_partial_unified_kvarn(const Tensor& q, const Tensor& pos, float scale,
                                     PagedKVBatchLayerView cache, const GqaSmallTInvocation& invocation,
                                     std::int32_t logical_capacity, std::int32_t splits,
                                     GqaKvarnTail tail, Tensor& partial_acc, Tensor& partial_m,
                                     Tensor& partial_l, cudaStream_t stream) {
    constexpr bool single_buf = (KSide != 0);
    constexpr int WarpsPerCta = (single_buf && KSide != 3) ? (TokenTile == 1 ? 2 : 4) : 4;
    static_assert(KSide != 3 || WarpsPerCta == kK3v3WarpsPerCta, "capacity probe must describe the launched kernel");
    static const std::int32_t s6_db =
        [] { const char* e = std::getenv("STARLIGHT_KVARN_S6_DB"); return e != nullptr && e[0] == '1'; }();
    constexpr int kStageSmem1x =
        KSide == 5 ? kKvarnK5V4StageSmemBytes
                   : (KSide == 4 ? kKvarnK4V4StageSmemBytes
                                 : (KSide == 3 ? kKvarnK3V3StageSmemBytes : kKvarnStageSmemBytes));
    const std::int32_t dbanks = (KSide != 0) ? s6_db : 0;
    const int kStageSmemBytes = dbanks ? 2 * kStageSmem1x : kStageSmem1x;
    const dim3 grid(Geometry::KVHeads, splits, invocation.batch_size);
    Tensor& k_codes   = cache.k_pages;
    Tensor& v_codes   = cache.v_pages;
    Tensor& scales    = cache.kvarn_scale_pages;
    const bool k4v4_fp8_scales =
        (KSide == 4) && (cache.kvarn_scale_pages.dtype == DType::U8);
    const std::int32_t k4v4_tile_bytes = 972;
    const std::int32_t scale_page_stride =
        k4v4_fp8_scales
            ? k4v4_tile_bytes * static_cast<std::int32_t>(cache.kvarn_scale_pages.ne[0])
            : 1152 * static_cast<std::int32_t>(cache.kvarn_scale_pages.ne[0]);
    auto* kernel_fn = [&] {
        if constexpr (KSide == 5) {
            return gqa_decode_slice6_kvarn_k5v4_kernel<Geometry, TokenTile, WarpsPerCta,
                                                       MultiBatch, Masked>;
        } else if constexpr (KSide == 4) {
            return gqa_decode_slice6_kvarn_k5v4_kernel<Geometry, TokenTile, WarpsPerCta,
                                                       MultiBatch, Masked, 0, 4>;
        } else if constexpr (KSide == 3) {
            return gqa_decode_slice6_kvarn_k5v4_kernel<Geometry, TokenTile, WarpsPerCta,
                                                       MultiBatch, Masked, 0, 3, 3>;
        } else {
            return gqa_decode_slice4_kvarn_kernel<Geometry, TokenTile, WarpsPerCta, MultiBatch,
                                                  Masked>;
        }
    }();
    static thread_local bool smem_configured = false;
    if (!smem_configured) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel_fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kStageSmemBytes));
        smem_configured = true;
    }
    if (MultiBatch && getenv("STARLIGHT_MB_DBG")) {
        std::fprintf(stderr,
                     "[MB-DBG] geom qh=%d kvh=%d tt=%d grid=(%u,%u,%u) thr=%d smem=%d "
                     "width=%d fullw=%d splits=%d cap=%d packedpages_ptr=%p stride=%d "
                     "acc=%p m=%p l=%p kpages_ne=(%d,%d,%d,%d) bt_ne=(%d,%d)\n",
                     Geometry::QHeads, Geometry::KVHeads, TokenTile, grid.x, grid.y, grid.z,
                     WarpsPerCta * 32, kStageSmemBytes, invocation.width,
                     invocation.full_width, splits, logical_capacity, (const void*)tail.lane_packed_pages,
                     tail.tail_batch_elems, partial_acc.data, partial_m.data, partial_l.data,
                     cache.k_pages.ne[0], cache.k_pages.ne[1], cache.k_pages.ne[2], cache.k_pages.ne[3],
                     cache.block_tables.ne[0], cache.block_tables.ne[1]);
    }
    bool vd_active = false;
    std::string vd_pfx;
    float *vd_scores_d = nullptr, *vd_probs_d = nullptr;
    __nv_bfloat16 *vd_qrot_d = nullptr, *vd_ks_d = nullptr;
    std::uint8_t *vd_kbuf_d = nullptr;
    std::size_t vd_scores_bytes = 0, vd_kbuf_bytes = 0;
    {
        static const char* vd_dir = std::getenv("STARLIGHT_KVARN_VERIFYDUMP");
        if (vd_dir != nullptr && invocation.width >= 2 && invocation.width <= 6) {
            static std::atomic<unsigned> vd_seq{0};
            const unsigned vd_my = vd_seq.fetch_add(1);
            unsigned vd_cap = 24;
            unsigned vd_from = 0;
            if (const char* c = std::getenv("STARLIGHT_KVARN_VERIFYDUMP_SEQ")) {
                vd_cap = static_cast<unsigned>(std::atoi(c));
            }
            if (const char* c = std::getenv("STARLIGHT_KVARN_VERIFYDUMP_FROM")) {
                vd_from = static_cast<unsigned>(std::atoi(c));
            }
            static const bool vd_lite = std::getenv("STARLIGHT_KVARN_VERIFYDUMP_LITE") != nullptr;
            if (vd_my >= vd_from && vd_my < vd_from + vd_cap) {
                vd_active = true;
                vd_pfx = "s" + std::to_string(vd_my) + "_L" +
                         std::to_string(cache.kvarn_layer) + "_";
                CUDA_CHECK(cudaStreamSynchronize(stream));
                auto vd_put = [&](const char* name, const void* p, std::size_t bytes) {
                    if (p == nullptr || bytes == 0) { return; }
                    std::vector<std::uint8_t> buf(bytes);
                    CUDA_CHECK(cudaMemcpy(buf.data(), p, bytes, cudaMemcpyDeviceToHost));
                    std::string path = std::string(vd_dir) + "/" + vd_pfx + name;
                    if (FILE* f = std::fopen(path.c_str(), "wb")) {
                        std::fwrite(buf.data(), 1, bytes, f);
                        std::fclose(f);
                    }
                };
                auto vd_prod = [](const Tensor& t) -> std::size_t {
                    std::size_t n = 1;
                    for (int d = 0; d < 4; ++d) { n *= static_cast<std::size_t>(t.ne[d] > 0 ? t.ne[d] : 1); }
                    return n;
                };
                const std::int32_t vd_qh = static_cast<std::int32_t>(q.ne[1]);
                (void)vd_qh;
                vd_put("q.bin",        q.data,  vd_prod(q) * 2);
                vd_put("pos.bin",      pos.data, vd_prod(pos) * 4);
                if (!vd_lite) {
                    vd_put("k_pages.bin",  k_codes.data, vd_prod(k_codes));
                    vd_put("v_pages.bin",  v_codes.data, vd_prod(v_codes));
                    vd_put("scales.bin",   scales.data, vd_prod(scales) * 2);
                }
                vd_put("block_tables.bin", cache.block_tables.data, vd_prod(cache.block_tables) * 4);
                if (invocation.valid_columns != nullptr) {
                    vd_put("valid_columns.bin", invocation.valid_columns->data,
                           vd_prod(*invocation.valid_columns) * 4);
                }
                if (invocation.table_rows != nullptr) {
                    vd_put("table_rows.bin", invocation.table_rows->data,
                           vd_prod(*invocation.table_rows) * 4);
                }
                const std::size_t vd_tile_b =
                    static_cast<std::size_t>(kKvarnAttnG) * kKvarnAttnD *
                    static_cast<std::size_t>(Geometry::KVHeads) * 2;
                vd_put("tail_ktile.bin", tail.k_tile, vd_tile_b);
                vd_put("tail_vtile.bin", tail.v_tile, vd_tile_b);
                {
                    const std::size_t vd_rows = static_cast<std::size_t>(invocation.width) *
                                                static_cast<std::size_t>(Geometry::GroupSize);
                    vd_scores_bytes = vd_rows * static_cast<std::size_t>(logical_capacity) * 4;
                    CUDA_CHECK(cudaMalloc(&vd_scores_d, vd_scores_bytes));
                    CUDA_CHECK(cudaMalloc(&vd_probs_d, vd_scores_bytes));
                    CUDA_CHECK(cudaMalloc(&vd_qrot_d, vd_rows * 256 * 2));
                    CUDA_CHECK(cudaMalloc(&vd_ks_d, 2 * 32 * 256 * 2));
                    vd_kbuf_bytes = KSide == 5 ? static_cast<std::size_t>(kKvarnK5TileBytes)
                                                : (KSide == 4 ? static_cast<std::size_t>(kKvarnK4TileBytes)
                                                              : static_cast<std::size_t>(kKvarnK3TileBytes));
                    CUDA_CHECK(cudaMalloc(&vd_kbuf_d, vd_kbuf_bytes));
                }
                const std::string meta = std::string(vd_dir) + "/" + vd_pfx + "meta.txt";
                if (FILE* f = std::fopen(meta.c_str(), "w")) {
                    std::fprintf(f,
                        "geom Q=%d KV=%d TokenTile=%d Warps=%d KSide=%d MultiBatch=%d Masked=%d dbanks=%d\n"
                        "grid %u %u %u scale %.9e logical_capacity %d splits %d\n"
                        "width %d full_width %d column_begin %d batch_size %d\n"
                        "tail_count %d packed_pages %d tail_batch_elems %d tail_batch %d\n"
                        "kvarn_layer %d scale_page_stride %d\n"
                        "q_ne %d %d %d %d\npos_ne %d %d %d %d\n"
                        "k_ne %d %d %d %d\nv_ne %d %d %d %d\nscales_ne %d %d %d %d\n"
                        "bt_ne %d %d\n"
                        "staged_k_ptr %p staged_pages %d (shadow unused by this route)\n"
                        "ptrs scales=%p k_pages=%p v_pages=%p bt=%p\n"
                        "devs cur=%d scales_ptr_dev=%d kpages_ptr_dev=%d\n",
                        (int)Geometry::QHeads, (int)Geometry::KVHeads, (int)TokenTile,
                        (int)WarpsPerCta, (int)KSide, (int)MultiBatch, (int)Masked, (int)dbanks,
                        grid.x, grid.y, grid.z, scale, logical_capacity, splits,
                        (int)invocation.width, (int)invocation.full_width,
                        (int)invocation.column_begin, (int)invocation.batch_size,
                        tail.tail_count, tail.packed_pages, tail.tail_batch_elems,
                        tail.batch_size, cache.kvarn_layer, scale_page_stride,
                        q.ne[0], q.ne[1], q.ne[2], q.ne[3],
                        pos.ne[0], pos.ne[1], pos.ne[2], pos.ne[3],
                        k_codes.ne[0], k_codes.ne[1], k_codes.ne[2], k_codes.ne[3],
                        v_codes.ne[0], v_codes.ne[1], v_codes.ne[2], v_codes.ne[3],
                        scales.ne[0], scales.ne[1], scales.ne[2], scales.ne[3],
                        cache.block_tables.ne[0], cache.block_tables.ne[1],
                        tail.staged_k, tail.staged_pages,
                        (const void*)scales.data, (const void*)k_codes.data,
                        (const void*)v_codes.data, (const void*)cache.block_tables.data,
                        [&] { int d_ = -2; cudaGetDevice(&d_); return d_; }(),
                        [&] { int pd_ = -2; cudaPointerAttributes pa_{};
                              if (cudaPointerGetAttributes(&pa_, scales.data) == cudaSuccess)
                                  pd_ = pa_.device;
                              return pd_; }(),
                        [&] { int pd_ = -2; cudaPointerAttributes pa_{};
                              if (cudaPointerGetAttributes(&pa_, k_codes.data) == cudaSuccess)
                                  pd_ = pa_.device;
                              return pd_; }());
                    std::fclose(f);
                }
                std::fprintf(stderr,
                             "[VERIFYDUMP] dumped T=%d KSide=%d layer=%d grid=(%u,%u,%u) "
                             "ktile=%p vtile=%p seq=%u -> %s\n",
                             (int)invocation.width, (int)KSide, cache.kvarn_layer,
                             grid.x, grid.y, grid.z, tail.k_tile, tail.v_tile, vd_my, vd_dir);
            }
        }
    }
    auto* run_fn = kernel_fn;
    int run_warps = WarpsPerCta;
    int run_smem  = kStageSmemBytes;
    if constexpr (KSide == 3) {
        static const bool pair_enabled = [] { const char* e = std::getenv("STARLIGHT_K3V3_PAIR"); return e == nullptr || e[0] != '0'; }();
        const bool scales_aligned = ((reinterpret_cast<std::uintptr_t>(scales.data) + static_cast<std::uintptr_t>(cache.kvarn_layer) * 2304u) & 15u) == 0u && (scale_page_stride & 7) == 0;
        if (pair_enabled && !vd_active && dbanks == 0 && scales_aligned) {
            constexpr int kPairOpt   = kK3ServedOpt<Geometry, TokenTile>;
            constexpr int kPairWarps = kK3WarpsOf<Geometry, TokenTile, kPairOpt>;
            static_assert(kPairWarps == 4, "every served shape is a 4-warp CTA: the fast dequant maps one 8-key chunk per warp");
            constexpr int kPairSmem  = kK3PairSmemBytes<Geometry, TokenTile, kPairWarps, kPairOpt>;
            auto* pair_fn = gqa_decode_slice6_kvarn_k3v3_pair_kernel<Geometry, TokenTile, kPairWarps, MultiBatch, Masked, kPairOpt>;
            static thread_local bool pair_smem_configured = false;
            if (!pair_smem_configured) {
                CUDA_CHECK(cudaFuncSetAttribute(pair_fn, cudaFuncAttributeMaxDynamicSharedMemorySize, kPairSmem));
                pair_smem_configured = true;
            }
            run_fn    = pair_fn;
            run_warps = kPairWarps;
            run_smem  = kPairSmem;
        }
    }
    run_fn<<<grid, run_warps * 32, run_smem, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data),
            static_cast<const std::int32_t*>(pos.data),
            static_cast<const std::uint8_t*>(k_codes.data),
            static_cast<const std::uint8_t*>(v_codes.data),
            reinterpret_cast<const float*>(reinterpret_cast<const std::uint8_t*>(scales.data) +
                static_cast<std::int64_t>(cache.kvarn_layer) *
                    (k4v4_fp8_scales ? k4v4_tile_bytes : 1152 * 2)),
            scale_page_stride,
            static_cast<std::int32_t>(cache.k_pages.ne[3]),
            static_cast<const std::int32_t*>(cache.block_tables.data),
            invocation.valid_columns == nullptr
                ? nullptr
                : static_cast<const std::int32_t*>(invocation.valid_columns->data),
            invocation.table_rows == nullptr
                ? nullptr
                : static_cast<const std::int32_t*>(invocation.table_rows->data),
            cache.block_tables.ne[0],
            static_cast<std::int32_t>(invocation.width),
            static_cast<std::int32_t>(invocation.full_width),
            invocation.column_begin, logical_capacity, scale,
            static_cast<const __nv_bfloat16*>(tail.k_tile),
            static_cast<const __nv_bfloat16*>(tail.v_tile),
            tail.packed_pages, tail.tail_count,
            MultiBatch ? tail.lane_packed_pages : nullptr,
            MultiBatch ? tail.lane_tail_counts : nullptr,
            MultiBatch ? tail.tail_batch_elems : 0,
            static_cast<__nv_bfloat16*>(partial_acc.data),
            static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
            vd_scores_d, vd_probs_d, vd_qrot_d,
            vd_kbuf_d, vd_ks_d, dbanks,
            k4v4_fp8_scales);
    CUDA_CHECK(cudaGetLastError());
    if (vd_active) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
auto vd_put2 = [&](const char* name, const void* p, std::size_t bytes) {
            if (p == nullptr || bytes == 0) { return; }
            std::vector<std::uint8_t> buf(bytes);
            CUDA_CHECK(cudaMemcpy(buf.data(), p, bytes, cudaMemcpyDeviceToHost));
            std::string path = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/" + vd_pfx + "post_" + name;
            if (FILE* f = std::fopen(path.c_str(), "wb")) {
                std::fwrite(buf.data(), 1, bytes, f);
                std::fclose(f);
            }
        };
        auto vd_prod2 = [](const Tensor& t) -> std::size_t {
            std::size_t n = 1;
            for (int d = 0; d < 4; ++d) { n *= static_cast<std::size_t>(t.ne[d] > 0 ? t.ne[d] : 1); }
            return n;
        };
        vd_put2("partial_acc.bin", partial_acc.data, vd_prod2(partial_acc) * 2);
        vd_put2("partial_m.bin",   partial_m.data,   vd_prod2(partial_m) * 4);
        vd_put2("partial_l.bin",   partial_l.data,   vd_prod2(partial_l) * 4);
        std::fprintf(stderr, "[VERIFYDUMP] partials dumped (acc %zu B m %zu B l %zu B)\n",
                     vd_prod2(partial_acc) * 2, vd_prod2(partial_m) * 4, vd_prod2(partial_l) * 4);
        if (vd_scores_d != nullptr) {
            auto vd_get = [&](const char* name, const void* p, std::size_t bytes) {
                if (p == nullptr || bytes == 0) { return; }
                std::vector<std::uint8_t> buf(bytes);
                CUDA_CHECK(cudaMemcpy(buf.data(), p, bytes, cudaMemcpyDeviceToHost));
                std::string path = std::string(std::getenv("STARLIGHT_KVARN_VERIFYDUMP")) + "/" + vd_pfx + name;
                if (FILE* f = std::fopen(path.c_str(), "wb")) {
                    std::fwrite(buf.data(), 1, bytes, f);
                    std::fclose(f);
                }
            };
            vd_get("scores.bin", vd_scores_d, vd_scores_bytes);
            vd_get("probs.bin",  vd_probs_d,  vd_scores_bytes);
            vd_put2("k_pages.bin",  k_codes.data, vd_prod2(k_codes));
            vd_put2("v_pages.bin",  v_codes.data, vd_prod2(v_codes));
            vd_put2("scales.bin",   scales.data,  vd_prod2(scales) * 2);
            vd_put2("block_tables.bin", cache.block_tables.data, vd_prod2(cache.block_tables) * 4);
            const std::size_t vd_rows2 = static_cast<std::size_t>(invocation.width) *
                                         static_cast<std::size_t>(Geometry::GroupSize);
            vd_get("qrot.bin", vd_qrot_d, vd_rows2 * 256 * 2);
            vd_get("ks.bin",   vd_ks_d,   2 * 32 * 256 * 2);
            vd_get("kbuf.bin", vd_kbuf_d, vd_kbuf_bytes);
            CUDA_CHECK(cudaFree(vd_scores_d));
            CUDA_CHECK(cudaFree(vd_probs_d));
            CUDA_CHECK(cudaFree(vd_qrot_d));
            CUDA_CHECK(cudaFree(vd_ks_d));
            CUDA_CHECK(cudaFree(vd_kbuf_d));
            vd_scores_d = nullptr;
        }
    }
}


void gqa_attention_kvarn_cached_batched_launch(
    const Tensor& q, const Tensor& positions, float scale, const Tensor& valid_columns,
    const Tensor& kv_table_rows, const PagedKVBatchLayerView& cache,
    GqaExecutionEnvelope envelope, WorkspaceArena& workspace, Tensor& out, GqaKvarnTail tail,
    cudaStream_t stream) {
    const int q_heads  = q.ne[1];
    const int tokens   = q.ne[2];
    const int q_batch  = q.ne[3];
    const int kv_heads = cache.num_kv_heads;
    if (q_heads <= 0 || tokens <= 0 || q_batch <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0) {
        throw std::invalid_argument("gqa_attention_kvarn_batched: invalid head geometry");
    }
    if (tokens > 6 && !(getenv("STARLIGHT_DFLASH2_ALLOW_K7") != nullptr &&
                        getenv("STARLIGHT_DFLASH2_ALLOW_K7")[0] == '1')) {
        throw std::invalid_argument(
            "gqa_attention_kvarn_batched: batched prefill (width>6) is not wired; prefill per lane");
    }
    if (tokens > 8) {
        throw std::invalid_argument(
            "gqa_attention_kvarn_batched: width>8 has no TokenTile instantiation "
            "(K=7 diagnostic cell extends coverage to 8 only)");
    }
    const int group = q_heads / kv_heads;
    if (group > kKvarnDecodeGroupMax) { return; }

    auto scope = workspace.scope();
    const std::size_t ws_base = kvarn_ws_peak_begin(workspace);
    const int splits = gqa_attention_split_capacity(q_heads, tokens, DType::BF16, envelope);
    const int st_slots = tokens * q_batch;
    Tensor st_acc = workspace.alloc(DType::BF16, {kGqaHeadDim, q_heads, st_slots, splits});
    Tensor st_m   = workspace.alloc(DType::FP32, {q_heads, st_slots, splits});
    Tensor st_l   = workspace.alloc(DType::FP32, {q_heads, st_slots, splits});

    PagedKVLayerView view;
    view.k_pages           = cache.k_pages;
    view.v_pages           = cache.v_pages;
    view.k_scale_pages     = cache.k_scale_pages;
    view.v_scale_pages     = cache.v_scale_pages;
    view.kvarn_scale_pages = cache.kvarn_scale_pages;
    view.kvarn_k_bits      = cache.kvarn_k_bits;
    view.kvarn_v_bits      = cache.kvarn_v_bits;
    view.block_table       = cache.block_tables;
    view.head_dim          = cache.head_dim;
    view.num_kv_heads      = cache.num_kv_heads;
    view.dtype             = cache.dtype;
    view.quant_group       = cache.quant_group;
    view.kvarn_layer       = cache.kvarn_layer;

    tail.lane_valid_columns = valid_columns.data;
    tail.lane_table_rows    = kv_table_rows.data;
    tail.batch_size         = q_batch;

    const void* st_vc = valid_columns.data;
    const void* st_tr = kv_table_rows.data;
    if (q_heads != Gqa27TpGeometry::QHeads) {
        throw std::invalid_argument(
            "kvarn batched launcher: only TP2 27B geometry is instantiated here (q_heads=" +
            std::to_string(q_heads) + "); a world=4 batched boot needs the heads ladder — "
            "do NOT silently route (path is dflash2/mtp, do-not-spend list)");
    }
    const auto launch_tt = [&]<int TT>() {
        kvarn_small_t_unified_launch<Gqa27TpGeometry, TT>(
            q, positions, scale, view, envelope, tokens, tail, splits, st_acc, st_m, st_l, out,
            stream, st_vc, st_tr, q_batch);
    };
    switch (tokens) {
    case 1: launch_tt.template operator()<1>(); break;
    case 2: launch_tt.template operator()<2>(); break;
    case 3: launch_tt.template operator()<3>(); break;
    case 4: launch_tt.template operator()<4>(); break;
    case 5: launch_tt.template operator()<5>(); break;
    case 6: launch_tt.template operator()<6>(); break;
    case 7: launch_tt.template operator()<7>(); break;
    case 8: launch_tt.template operator()<8>(); break;
    default: throw std::invalid_argument(
        "gqa_attention_kvarn_batched: width " + std::to_string(tokens) +
        " exceeds the TokenTile dispatch (<=8)");
    }
    CUDA_CHECK(cudaGetLastError());
    kvarn_ws_peak_report("kvarn_batched_unified", tokens, q_heads, kv_heads, q_batch, envelope,
                         workspace, ws_base);
}

void kvarn_ws_peak_report(const char* route, std::int32_t tokens, std::int32_t q_heads,
                          std::int32_t kv_heads, std::int32_t batch,
                          const GqaExecutionEnvelope& envelope, const WorkspaceArena& workspace,
                          std::size_t base) {
    const char* env = std::getenv("STARLIGHT_WS_PEAK");
    if (env == nullptr || std::string(env) == "0") { return; }
    const std::size_t peak = workspace.peak_used();
    const std::size_t route_peak = peak > base ? peak - base : 0;
    const std::size_t bound =
        gqa_attention_kvarn_capacity_bytes(q_heads, kv_heads, envelope, batch, tokens, tokens);
    std::fprintf(stderr,
                 "[WS-PEAK] route=%s tokens=%d base=%zu peak=%zu route_peak=%zu bound=%zu %s\n",
                 route, tokens, base, peak, route_peak, bound,
                 bound >= route_peak ? "ok" : "UNDER");
}

std::size_t kvarn_ws_peak_begin(WorkspaceArena& workspace) {
    const char* env = std::getenv("STARLIGHT_WS_PEAK");
    if (env == nullptr || std::string(env) == "0") { return 0; }
    const std::size_t base = workspace.used();
    workspace.reset_peak();
    return base;
}

std::size_t gqa_attention_kvarn_capacity_bytes(std::int32_t q_heads, std::int32_t kv_heads,
                                               GqaExecutionEnvelope envelope,
                                               std::int32_t batch_size, std::int32_t min_width,
                                               std::int32_t max_width) {
    if (q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0 || batch_size <= 0 ||
        min_width <= 0 || max_width < min_width || (batch_size > 1 && max_width > 6) ||
        envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys ||
        envelope.max_visible_keys > kGqaAttentionMaximumVisibleKeys ||
        envelope.max_visible_keys < static_cast<std::uint32_t>(max_width)) {
        throw std::invalid_argument("gqa_attention kvarn workspace: invalid profile or interval");
    }
    constexpr std::size_t kAlign = 256;
    const auto align256 = [](std::size_t x) { return (x + kAlign - 1) / kAlign * kAlign; };
    const std::int32_t t_small = std::min(max_width, 6);
    const std::int32_t t_wide =
        std::min(max_width, gqa_attention_kvarn_small_t_max_width(q_heads, kv_heads, kKvarnK3V3BitsK,
                                                                  kKvarnK3V3BitsV));
    std::int32_t splits = gqa_attention_split_capacity(q_heads, t_small, DType::BF16, envelope);
    if (q_heads == Gqa27Geometry::QHeads && kv_heads == Gqa27Geometry::KVHeads) {
        splits = std::max(splits, gqa_attention_kvarn_split_capacity(q_heads, kv_heads, t_wide, kKvarnK3V3BitsK,
                                                                     kKvarnK3V3BitsV, envelope));
    }
    const std::int64_t st_cols = static_cast<std::int64_t>(t_wide) * batch_size;
    const std::size_t st_term =
        align256(static_cast<std::size_t>(kGqaHeadDim) * static_cast<std::size_t>(q_heads) *
                 static_cast<std::size_t>(st_cols) * static_cast<std::size_t>(splits) * 2u) +
        align256(2u * static_cast<std::size_t>(q_heads) * static_cast<std::size_t>(st_cols) *
                 static_cast<std::size_t>(splits) * 4u) +
        align256(2u * static_cast<std::size_t>(q_heads) * static_cast<std::size_t>(st_cols) *
                 static_cast<std::size_t>(splits) * 4u);
    const std::int64_t slots = static_cast<std::int64_t>(sku_launch_config().kvarn_decode_splits) *
                               kv_heads * t_small * kKvarnQBlockGroup;
    const std::size_t decode_term =
        align256(static_cast<std::size_t>(slots) * 4u) +
        align256(static_cast<std::size_t>(slots) * 4u) +
        align256(static_cast<std::size_t>(slots) * kKvarnAttnD * 4u);
    const std::uint32_t n_tiles_max =
        (envelope.max_visible_keys + 63u) / 64u + 1u;
    constexpr std::uint32_t kMatBatchTiles = 16;
    const std::uint32_t mat_tiles = n_tiles_max < kMatBatchTiles ? n_tiles_max : kMatBatchTiles;
    const std::size_t rows_max =
        static_cast<std::size_t>(q_heads) * static_cast<std::size_t>(max_width);
    const std::size_t materialize_term =
        align256(static_cast<std::size_t>(kKvarnAttnD) * kKvarnAttnG *
                 static_cast<std::size_t>(kv_heads) * mat_tiles * 2u) +
        align256(static_cast<std::size_t>(kKvarnAttnD) * kKvarnAttnG *
                 static_cast<std::size_t>(kv_heads) * mat_tiles * 2u) +
        align256(static_cast<std::size_t>(mat_tiles) * 4u) +
        2u * align256(rows_max * static_cast<std::size_t>(kKvarnAttnD) * 4u) +
        4u * align256(rows_max * 4u);
    return std::max(decode_term, materialize_term) + st_term;
}

}
