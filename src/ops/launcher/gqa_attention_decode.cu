#include "ops/launcher/gqa_attention.h"

#include "ops/common/math.h"
#include "ops/kernel/gqa_attention_decode.cuh"
#include "ops/kernel/gqa_attention_decode_bf16.cuh"
#if !defined(__HIP__)
#include "ops/kernel/gqa_decode_slice3_i8.cuh"
#endif
#if !defined(__HIP__)
#include "ops/kernel/gqa_decode_slice3_i8_v2.cuh"
#endif
#if !defined(__HIP__)
#include "ops/kernel/gqa_decode_slice5_i4.cuh"
#endif
#if !defined(__HIP__)
#include "ops/kernel/gqa_decode_slice7_nvfp4.cuh"
#endif
#if !defined(__HIP__)
#include "ops/kernel/gqa_decode_slice4_kvarn.cuh"
#endif
#if !defined(__HIP__)
#include "ops/kernel/gqa_attention_decode_i8.cuh"
#endif
#include "core/device.h"
#include "starlight/ops/gqa_attention.h"

#include <algorithm>
#include <array>
#include <limits>
#include <mutex>
#include <type_traits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace starlight::ops::detail {
namespace {

enum class I8Route { kUnified, kShipped };
I8Route i8_decode_route() {
    static const I8Route route = [] {
        const char* e = std::getenv("STARLIGHT_I8_DECODE");
        const I8Route r =
            (e != nullptr && std::string(e) == "shipped") ? I8Route::kShipped
                                                         : I8Route::kUnified;
        std::fprintf(stderr, "[i8-decode-route] %s (STARLIGHT_I8_DECODE=%s)\n",
                     r == I8Route::kShipped ? "shipped" : "unified",
                     e ? e : "<unset>");
        return r;
    }();
    return route;
}

template <typename Geometry>
std::int32_t gqa_small_t_split_upper_bound(std::int32_t window) {
    if (window <= 0) { return Geometry::DecodeSplits; }

    constexpr std::int32_t kMinSplits = 4 * Geometry::DecodeSplitScale;
    std::int32_t splits               = kMinSplits;

    const auto include_tier = [&](std::int32_t window_limit, std::int32_t target_keys_per_split) {
        const std::int32_t tier_window = (window < window_limit) ? window : window_limit;
        if (tier_window > 0) {
            const std::int32_t tier_splits = div_up(tier_window, target_keys_per_split);
            splits                         = (splits > tier_splits) ? splits : tier_splits;
        }
    };

    include_tier(4096, 64 / Geometry::DecodeSplitScale);
    if (window > 4096) { include_tier(8198, 128 / Geometry::DecodeSplitScale); }
    if (window > 8198) { include_tier(16390, 256 / Geometry::DecodeSplitScale); }
    if (window > 16390) { include_tier(window, 480 / Geometry::DecodeSplitScale); }

    return (splits < Geometry::DecodeSplits) ? splits : Geometry::DecodeSplits;
}

template <typename Geometry>
std::int32_t gqa_small_t_split_count(std::int32_t window, std::int32_t tokens, DType kv_dtype) {
    if (kv_dtype == DType::I8 && tokens == 5 && window > 128 && window <= 512) {
        return div_up(window, 32 / Geometry::DecodeSplitScale);
    }
    if (kv_dtype == DType::I8 && tokens == 6 && window > 128 && window <= 160) {
        return div_up(window, 24 / Geometry::DecodeSplitScale);
    }
    if (kv_dtype == DType::I8 && tokens == 6 && window > 5000 && window <= 8198) {
        const std::int32_t splits   = div_up(window, 192 / Geometry::DecodeSplitScale);
        constexpr std::int32_t kMin = 4 * Geometry::DecodeSplitScale;
        constexpr std::int32_t kMax = 42 * Geometry::DecodeSplitScale;
        const std::int32_t clamped  = (splits > kMin) ? splits : kMin;
        return (clamped < kMax) ? clamped : kMax;
    }
    return gqa_small_t_split_upper_bound<Geometry>(window);
}

#if !defined(__HIP__)
inline constexpr int kI4TileKeys = 32;

std::int32_t gqa_i4_resident_slots() {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    static std::mutex mutex;
    static std::array<std::int32_t, 64> cache{};
    std::lock_guard<std::mutex> lock(mutex);
    const bool cacheable = device >= 0 && device < static_cast<int>(cache.size());
    if (cacheable && cache[device] != 0) { return cache[device]; }
    int blocks = std::numeric_limits<int>::max();
    const auto probe = [&](auto kernel, int warps, int smem_bytes) {
        CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
        int per_sm = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, warps * 32, smem_bytes));
        blocks = std::min(blocks, per_sm);
    };
    constexpr int kW1 = kI4Warps<Gqa27Geometry, 1>, kW8 = kI4Warps<Gqa27Geometry, 8>;
    constexpr int kS1 = kI4SmemBytes<Gqa27Geometry, 1, kW1>, kS8 = kI4SmemBytes<Gqa27Geometry, 8, kW8>;
    probe(&gqa_decode_slice5_i4_kernel<Gqa27Geometry, 1, kW1, false, true, GqaAppendInput>, kW1, kS1);
    probe(&gqa_decode_slice5_i4_kernel<Gqa27Geometry, 8, kW8, false, true, GqaAppendInput>, kW8, kS8);
    probe(&gqa_decode_slice5_i4_kernel<Gqa27Geometry, 1, kW1, false, false, GqaCachedInput>, kW1, kS1);
    probe(&gqa_decode_slice5_i4_kernel<Gqa27Geometry, 8, kW8, false, false, GqaCachedInput>, kW8, kS8);
    const std::int32_t slots = std::max(blocks, 1) * static_cast<std::int32_t>(effective_sm_count(device));
    if (cacheable) { cache[device] = slots; }
    return slots;
}

template <typename Geometry>
std::int32_t gqa_wave_capacity(GqaExecutionEnvelope envelope, std::int32_t resident_slots) {
    return gqa_wave_split_capacity<Geometry>(envelope.max_visible_keys, resident_slots);
}
#endif

template <typename Geometry>
std::int32_t gqa_small_t_launch_capacity(GqaExecutionEnvelope envelope, std::int32_t tokens,
                                         DType dtype) {
#if !defined(__HIP__)
    if constexpr (kGqaI4SplitPolicy<Geometry> == GqaSplitPolicy::Wave) {
        if (dtype == DType::I4) { return gqa_wave_capacity<Geometry>(envelope, gqa_i4_resident_slots()); }
    }
#endif
    std::int32_t capacity = 0;
    const auto include    = [&](std::uint32_t window) {
        if (window < envelope.min_visible_keys || window > envelope.max_visible_keys) { return; }
        const auto splits =
            gqa_small_t_split_count<Geometry>(static_cast<std::int32_t>(window), tokens, dtype);
        capacity = capacity > splits ? capacity : splits;
    };
    include(envelope.min_visible_keys);
    include(envelope.max_visible_keys);
    constexpr std::uint32_t ends[] = {128, 160, 512, 4096, 5000, 8198, 16390};
    for (const std::uint32_t end : ends) { include(end); }
    return capacity;
}

template <typename Geometry, int TokenTile, int WarpsPerCta, bool MultiBatch, bool Masked,
          typename CacheInput>
void launch_tc_partial_bf16(const Tensor& q, CacheInput input, const Tensor& pos, float scale,
                            PagedKVBatchLayerView cache, const GqaSmallTInvocation& invocation,
                            std::int32_t logical_capacity, std::int32_t splits, Tensor& partial_acc,
                            Tensor& partial_m, Tensor& partial_l, cudaStream_t stream) {
    constexpr int kBlock = 32 * WarpsPerCta;
    const dim3 grid(Geometry::KVHeads, splits, invocation.batch_size);
    Tensor& cache_k = cache.k_pages;
    Tensor& cache_v = cache.v_pages;
#if defined(__HIP__)
    gqa_attention_small_t_simt_partial_bf16_kernel<Geometry, TokenTile, WarpsPerCta, MultiBatch,
                                                   Masked, CacheInput><<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), input,
        static_cast<const std::int32_t*>(pos.data), static_cast<__nv_bfloat16*>(cache_k.data),
        static_cast<__half*>(cache_v.data),
#else
    gqa_attention_small_t_tc_partial_bf16_kernel<Geometry, TokenTile, WarpsPerCta, MultiBatch,
                                                 Masked, CacheInput><<<grid, kBlock, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(q.data), input,
        static_cast<const std::int32_t*>(pos.data), static_cast<__nv_bfloat16*>(cache_k.data),
        static_cast<__nv_bfloat16*>(cache_v.data),
#endif

        static_cast<const std::int32_t*>(cache.block_tables.data),
        invocation.valid_columns == nullptr
            ? nullptr
            : static_cast<const std::int32_t*>(invocation.valid_columns->data),
        invocation.table_rows == nullptr
            ? nullptr
            : static_cast<const std::int32_t*>(invocation.table_rows->data),
        cache.block_tables.ne[0], invocation.width, invocation.full_width, invocation.column_begin,
        logical_capacity, scale, static_cast<__nv_bfloat16*>(partial_acc.data),
        static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
    CUDA_CHECK(cudaGetLastError());
}

#if !defined(__HIP__)
template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, typename CacheInput>
void launch_tc_partial_i8(const Tensor& q, CacheInput input, const Tensor& pos, float scale,
                          PagedKVBatchLayerView cache, const GqaSmallTInvocation& invocation,
                          std::int32_t logical_capacity, std::int32_t implementation_window,
                          std::int32_t splits, Tensor& partial_acc, Tensor& partial_m,
                          Tensor& partial_l, cudaStream_t stream) {
    Tensor& cache_k       = cache.k_pages;
    Tensor& cache_v       = cache.v_pages;
    Tensor& cache_k_scale = cache.k_scale_pages;
    Tensor& cache_v_scale = cache.v_scale_pages;
    auto launch = [&]<int WarpsPerCta, int MinBlocksPerSm, int KeyBlock, bool DynamicArena>() {
        const dim3 grid(Geometry::KVHeads, splits, invocation.batch_size);
        constexpr std::size_t kDynamicBytes =
            DynamicArena ? static_cast<std::size_t>(4 * KeyBlock * kGqaHeadDim) : 0u;
        if constexpr (DynamicArena) {
            CUDA_CHECK(cudaFuncSetAttribute(
                gqa_attention_decode_i8_tiled_kernel<Geometry, TokenTile, WarpsPerCta,
                                                     MinBlocksPerSm, KeyBlock, DynamicArena,
                                                     MultiBatch, Masked, CacheInput>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kDynamicBytes)));
        }
        gqa_attention_decode_i8_tiled_kernel<Geometry, TokenTile, WarpsPerCta, MinBlocksPerSm,
                                             KeyBlock, DynamicArena, MultiBatch, Masked, CacheInput>
            <<<grid, WarpsPerCta * 32, kDynamicBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data), input,
                static_cast<const std::int32_t*>(pos.data), static_cast<std::int8_t*>(cache_k.data),
                static_cast<std::int8_t*>(cache_v.data), static_cast<__half*>(cache_k_scale.data),
                static_cast<__half*>(cache_v_scale.data),
                static_cast<const std::int32_t*>(cache.block_tables.data),
                invocation.valid_columns == nullptr
                    ? nullptr
                    : static_cast<const std::int32_t*>(invocation.valid_columns->data),
                invocation.table_rows == nullptr
                    ? nullptr
                    : static_cast<const std::int32_t*>(invocation.table_rows->data),
                cache.block_tables.ne[0], invocation.full_width, invocation.column_begin,
                logical_capacity, scale, static_cast<__nv_bfloat16*>(partial_acc.data),
                static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
    };
    if constexpr (TokenTile == 6) {
        if (implementation_window > 128 && implementation_window <= 160) {
            launch.template operator()<24, 1, 32, false>();
        } else if (implementation_window <= 2054) {
            launch.template operator()<12, 1, 32, false>();
        } else if (implementation_window <= 8198) {
            launch.template operator()<12, 1, 64, true>();
        } else {
            launch.template operator()<6, 2, 32, false>();
        }
    } else if constexpr (TokenTile == 5) {
        if constexpr (Geometry::GroupSize == 6) {
            if (implementation_window > 128 && implementation_window <= 512) {
                launch.template operator()<32, 1, 32, false>();
            } else if (implementation_window <= 1029) {
                launch.template operator()<16, 1, 32, false>();
            } else {
                launch.template operator()<8, 2, 32, false>();
            }
        } else {
            if (implementation_window > 128 && implementation_window <= 512) {
                launch.template operator()<24, 1, 32, false>();
            } else if (implementation_window <= 1029) {
                launch.template operator()<24, 1, 32, false>();
            } else if (implementation_window <= 4096) {
                launch.template operator()<12, 1, 32, false>();
            } else {
                launch.template operator()<6, 2, 32, false>();
            }
        }
    } else if constexpr (TokenTile == 4) {
        if (implementation_window <= 1029) {
            launch.template operator()<16, 1, 32, false>();
        } else {
            launch.template operator()<8, 2, 32, false>();
        }
    } else {
        launch.template operator()<8, 2, 32, false>();
    }
    CUDA_CHECK(cudaGetLastError());
}
#else
template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, typename CacheInput>
void launch_tc_partial_i8(const Tensor&, CacheInput, const Tensor&, float, PagedKVBatchLayerView,
                          const GqaSmallTInvocation&, std::int32_t, std::int32_t, std::int32_t,
                          Tensor&, Tensor&, Tensor&, cudaStream_t) {
    throw std::runtime_error("gqa decode: non-bf16 cache route not supported on HIP (T3 = bf16-KV)");
}
#endif

PagedKVBatchLayerView single_row_batch_view(const PagedKVLayerView& cache) {
    return {
        .k_pages       = cache.k_pages,
        .v_pages       = cache.v_pages,
        .k_scale_pages = cache.k_scale_pages,
        .v_scale_pages = cache.v_scale_pages,
        .kvarn_scale_pages = cache.kvarn_scale_pages,
        .block_tables  = cache.block_table.view({cache.block_table.ne[0], 1}),
        .head_dim      = cache.head_dim,
        .num_kv_heads  = cache.num_kv_heads,
        .dtype         = cache.dtype,
        .quant_group   = cache.quant_group,
        .kvarn_layer   = cache.kvarn_layer,
    };
}

}

bool gqa_attention_uses_small_t(std::int32_t tokens) { return tokens >= 1 && tokens <= 6; }

std::int32_t gqa_attention_small_t_max_width(std::int32_t q_heads, DType cache_dtype) {
    if (cache_dtype == DType::I4 && (q_heads == Gqa27Geometry::QHeads || q_heads == Gqa27TpGeometry::QHeads)) {
        return 8;
    }
    return 6;
}

std::int32_t gqa_attention_split_capacity(std::int32_t q_heads, std::int32_t tokens,
                                          DType cache_dtype, GqaExecutionEnvelope envelope) {
    static const bool kAllowK7 = getenv("STARLIGHT_DFLASH2_ALLOW_K7") != nullptr &&
                                 getenv("STARLIGHT_DFLASH2_ALLOW_K7")[0] == '1';
    const std::int32_t max_width =
        std::max<std::int32_t>(gqa_attention_small_t_max_width(q_heads, cache_dtype), kAllowK7 ? 8 : 6);
    if (tokens < 1 || tokens > max_width ||
(cache_dtype != DType::BF16 && cache_dtype != DType::I8 && cache_dtype != DType::I4 &&
        cache_dtype != DType::NVFP4_G16) ||
        envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys) {
        throw std::invalid_argument("gqa_attention split capacity: invalid profile");
    }
    if (q_heads == Gqa27Geometry::QHeads) {
        return gqa_small_t_launch_capacity<Gqa27Geometry>(envelope, tokens, cache_dtype);
    }
    if (q_heads == Gqa27TpGeometry::QHeads) {
        return gqa_small_t_launch_capacity<Gqa27TpGeometry>(envelope, tokens, cache_dtype);
    }
    if (q_heads == Gqa27Tp4Geometry::QHeads) {
        return gqa_small_t_launch_capacity<Gqa27Tp4Geometry>(envelope, tokens, cache_dtype);
    }
    if (q_heads == Gqa35Geometry::QHeads) {
        return gqa_small_t_launch_capacity<Gqa35Geometry>(envelope, tokens, cache_dtype);
    }
    throw std::invalid_argument("gqa_attention split capacity: unsupported head geometry");
}

template <typename Geometry, typename CacheInput>
void gqa_attention_small_t_launch_for(const Tensor& q, CacheInput input, const Tensor& pos,
                                      float scale, PagedKVBatchLayerView cache,
                                      const GqaSmallTInvocation& invocation,
                                      GqaExecutionEnvelope envelope, Tensor& partial_acc,
                                      Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                      cudaStream_t stream) {
    const auto logical_capacity      = static_cast<std::int32_t>(envelope.max_visible_keys);
    const auto implementation_window = static_cast<std::int32_t>(envelope.max_visible_keys);
    const auto splits =
        gqa_small_t_launch_capacity<Geometry>(envelope, invocation.width, cache.dtype);

    if (getenv("STARLIGHT_NVFP4_ROUTE")) {
        std::fprintf(stderr, "[NVFP4ROUTE] dtype=%d T=%d batch=%d\n", (int)cache.dtype,
                     (int)invocation.width, (int)invocation.batch_size);
    }
#define STARLIGHT_GQA_SMALL_T_DISPATCH(TOKENS, WARPS)                                                 \
    do {                                                                                           \
        const auto launch_profile = [&]<bool MultiBatch, bool Masked>() {                          \
            if (cache.dtype == DType::I8) {                                                        \
                if (i8_decode_route() == I8Route::kShipped) {                                      \
                    launch_tc_partial_i8<Geometry, (TOKENS), MultiBatch, Masked>(                  \
                        q, input, pos, scale, cache, invocation, logical_capacity,                 \
                        implementation_window, splits, partial_acc, partial_m, partial_l,         \
                        stream);                                                                   \
                } else {                                                                           \
                    launch_tc_partial_unified_i8<Geometry, (TOKENS), MultiBatch, Masked>(          \
                        q, input, pos, scale, cache, invocation, logical_capacity, splits,         \
                        partial_acc, partial_m, partial_l, stream);                                \
                }                                                                                  \
            } else if (cache.dtype == DType::I4) {                                                 \
                \
                \
                \
                \
                launch_tc_partial_unified_i4<Geometry, (TOKENS), MultiBatch, Masked>(              \
                    q, input, pos, scale, cache, invocation, logical_capacity, splits,             \
                    partial_acc, partial_m, partial_l, stream);                                    \
            } else if (cache.dtype == DType::NVFP4_G16) {                                      \
                \
                \
                \
                launch_tc_partial_unified_nvfp4<Geometry, (TOKENS), MultiBatch, Masked>(           \
                    q, input, pos, scale, cache, invocation, logical_capacity, splits,             \
                    partial_acc, partial_m, partial_l, stream);                                    \
            } else {                                                                               \
                launch_tc_partial_bf16<Geometry, (TOKENS), (WARPS), MultiBatch, Masked>(           \
                    q, input, pos, scale, cache, invocation, logical_capacity, splits,             \
                    partial_acc, partial_m, partial_l, stream);                                    \
            }                                                                                      \
        };                                                                                         \
        const bool masked = invocation.valid_columns != nullptr;                                   \
        if (invocation.batch_size == 1) {                                                          \
            if (masked) {                                                                          \
                launch_profile.template operator()<false, true>();                                 \
            } else {                                                                               \
                launch_profile.template operator()<false, false>();                                \
            }                                                                                      \
        } else if (masked) {                                                                       \
            launch_profile.template operator()<true, true>();                                      \
        } else {                                                                                   \
            launch_profile.template operator()<true, false>();                                     \
        }                                                                                          \
    } while (0)

#define STARLIGHT_GQA_SMALL_T_DISPATCH_WIDE_I4(TOKENS)                                                \
    do {                                                                                           \
        if constexpr (std::is_same_v<Geometry, Gqa27Geometry> ||                                   \
                      std::is_same_v<Geometry, Gqa27TpGeometry>) {                                 \
            if (cache.dtype != DType::I4 || invocation.batch_size != 1) {                          \
                throw std::invalid_argument(                                                       \
                    "gqa_attention_small_t_launch: width " #TOKENS                                 \
                    " is served for single-sequence INT4 only");                                   \
            }                                                                                      \
            if (invocation.valid_columns != nullptr) {                                             \
                launch_tc_partial_unified_i4<Geometry, (TOKENS), false, true>(                     \
                    q, input, pos, scale, cache, invocation, logical_capacity, splits,             \
                    partial_acc, partial_m, partial_l, stream);                                    \
            } else {                                                                               \
                launch_tc_partial_unified_i4<Geometry, (TOKENS), false, false>(                    \
                    q, input, pos, scale, cache, invocation, logical_capacity, splits,             \
                    partial_acc, partial_m, partial_l, stream);                                    \
            }                                                                                      \
        } else {                                                                                   \
            throw std::invalid_argument("gqa_attention_small_t_launch: width " #TOKENS             \
                                        " has no kernel for this head geometry");                  \
        }                                                                                          \
    } while (0)

    switch (invocation.width) {
    case 1:
        STARLIGHT_GQA_SMALL_T_DISPATCH(1, 2);
        break;
    case 2:
        STARLIGHT_GQA_SMALL_T_DISPATCH(2, 4);
        break;
    case 3:
        STARLIGHT_GQA_SMALL_T_DISPATCH(3, 4);
        break;
    case 4:
        STARLIGHT_GQA_SMALL_T_DISPATCH(4, 4);
        break;
    case 5:
        STARLIGHT_GQA_SMALL_T_DISPATCH(5, 4);
        break;
    case 6:
        STARLIGHT_GQA_SMALL_T_DISPATCH(6, 4);
        break;
    case 7:
        STARLIGHT_GQA_SMALL_T_DISPATCH_WIDE_I4(7);
        break;
    case 8:
        STARLIGHT_GQA_SMALL_T_DISPATCH_WIDE_I4(8);
        break;
    default:
        throw std::invalid_argument("gqa_attention_small_t_launch: unsupported T");
    }
#undef STARLIGHT_GQA_SMALL_T_DISPATCH_WIDE_I4
#undef STARLIGHT_GQA_SMALL_T_DISPATCH

    constexpr int kReduceBlock = 256;
    constexpr int kDChunk      = 64;
    const dim3 reduce_grid(Geometry::QHeads, div_up(kGqaHeadDim, kDChunk),
                           invocation.width * invocation.batch_size);
    const bool wave_policy =
        kGqaI4SplitPolicy<Geometry> == GqaSplitPolicy::Wave && cache.dtype == DType::I4;
    const auto launch_reduce = [&]<bool Int8, bool MultiBatch, bool Masked, bool Offset,
                                   GqaSplitPolicy Policy>() {
        static_assert(kReduceBlock == 256, "gqa_launch_small_t_reduce launches 256-thread CTAs");
        gqa_launch_small_t_reduce<Geometry, kDChunk, Int8, MultiBatch, Masked, Offset, Policy>(
            reduce_grid, stream, static_cast<const __nv_bfloat16*>(partial_acc.data),
            static_cast<const float*>(partial_m.data), static_cast<const float*>(partial_l.data),
            static_cast<const std::int32_t*>(pos.data),
            invocation.valid_columns == nullptr
                ? nullptr
                : static_cast<const std::int32_t*>(invocation.valid_columns->data),
            invocation.width, invocation.full_width, invocation.column_begin, invocation.batch_size,
            splits, static_cast<__nv_bfloat16*>(out.data));
    };
    const bool masked         = invocation.valid_columns != nullptr;
    const auto launch_profile = [&]<bool Int8, bool MultiBatch, bool Masked>() {
        const auto by_offset = [&]<GqaSplitPolicy Policy>() {
            if (invocation.column_begin == 0) {
                launch_reduce.template operator()<Int8, MultiBatch, Masked, false, Policy>();
            } else {
                launch_reduce.template operator()<Int8, MultiBatch, Masked, true, Policy>();
            }
        };
        if (wave_policy) {
            by_offset.template operator()<GqaSplitPolicy::Wave>();
        } else {
            by_offset.template operator()<GqaSplitPolicy::Default>();
        }
    };
    const auto launch_for_dtype = [&]<bool Int8>() {
        if (invocation.batch_size == 1) {
            if (masked) {
                launch_profile.template operator()<Int8, false, true>();
            } else {
                launch_profile.template operator()<Int8, false, false>();
            }
        } else if (masked) {
            launch_profile.template operator()<Int8, true, true>();
        } else {
            launch_profile.template operator()<Int8, true, false>();
        }
    };
    if (cache.dtype == DType::I8) {
        launch_for_dtype.template operator()<true>();
    } else {
        launch_for_dtype.template operator()<false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

void gqa_attention_small_t_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                  const Tensor& pos, const Tensor& valid_columns,
                                  const Tensor& table_rows, float scale,
                                  PagedKVBatchLayerView cache, GqaExecutionEnvelope envelope,
                                  std::int32_t column_begin, std::int32_t width,
                                  Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
                                  Tensor& out, cudaStream_t stream) {
    const GqaAppendInput input{static_cast<const __nv_bfloat16*>(k.data),
                               static_cast<const __nv_bfloat16*>(v.data)};
    const GqaSmallTInvocation invocation{
        .valid_columns = valid_columns.data == nullptr ? nullptr : &valid_columns,
        .table_rows    = &table_rows,
        .full_width    = q.ne[2],
        .column_begin  = column_begin,
        .width         = width,
        .batch_size    = q.ne[3],
    };
    if (q.ne[1] == Gqa27Geometry::QHeads) {
        gqa_attention_small_t_launch_for<Gqa27Geometry>(q, input, pos, scale, cache, invocation,
                                                        envelope, partial_acc, partial_m, partial_l,
                                                        out, stream);
        return;
    }
    if (q.ne[1] == Gqa27TpGeometry::QHeads) {
        gqa_attention_small_t_launch_for<Gqa27TpGeometry>(q, input, pos, scale, cache, invocation,
                                                          envelope, partial_acc, partial_m,
                                                          partial_l, out, stream);
        return;
    }
    if (q.ne[1] == Gqa27Tp4Geometry::QHeads) {
        gqa_attention_small_t_launch_for<Gqa27Tp4Geometry>(q, input, pos, scale, cache, invocation,
                                                           envelope, partial_acc, partial_m,
                                                           partial_l, out, stream);
        return;
    }
    if (q.ne[1] == Gqa35Geometry::QHeads) {
        gqa_attention_small_t_launch_for<Gqa35Geometry>(q, input, pos, scale, cache, invocation,
                                                        envelope, partial_acc, partial_m, partial_l,
                                                        out, stream);
        return;
    }
    throw std::invalid_argument("gqa_attention small-t launch: q_heads=" +
                                std::to_string(q.ne[1]) +
                                " matches no served geometry — no catch-all routing");
}

#if !defined(__HIP__)
template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, typename CacheInput>
void launch_tc_partial_unified_i8(const Tensor& q, CacheInput input, const Tensor& pos, float scale,
                                  PagedKVBatchLayerView cache, const GqaSmallTInvocation& invocation,
                                  std::int32_t logical_capacity, std::int32_t splits,
                                  Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
                                  cudaStream_t stream) {
    constexpr int CapRows = TokenTile * Geometry::GroupSize;
    constexpr int RowTiles = (CapRows + 15) / 16;
    constexpr int WarpsPerCta =
        (RowTiles == 1) ? 8 : (RowTiles == 2) ? 8 : 12;
    static_assert(WarpsPerCta % RowTiles == 0, "Wc must be a multiple of RowTiles");
    constexpr int Bc  = 32;
    constexpr int smem_bytes = kI8V2SmemBytes<Geometry, TokenTile, Bc, 64>;
    const dim3 grid(Geometry::KVHeads, splits, invocation.batch_size);
    Tensor& cache_k       = cache.k_pages;
    Tensor& cache_v       = cache.v_pages;
    Tensor& cache_k_scale = cache.k_scale_pages;
    Tensor& cache_v_scale = cache.v_scale_pages;
    if (getenv("STARLIGHT_I8_DBG")) {
        std::fprintf(stderr,
            "[I8DBG] T=%d MB=%d Masked=%d width=%d col_beg=%d full_w=%d splits=%d batch=%d "
            "Wc=%d RowTiles=%d smem=%d stride=%d cap=%d trows=%p vcol=%p\n",
            TokenTile, (int)MultiBatch, (int)Masked, (int)invocation.width,
            (int)invocation.column_begin, (int)invocation.full_width, (int)splits,
            (int)invocation.batch_size, WarpsPerCta, RowTiles, smem_bytes,
            (int)cache.block_tables.ne[0], (int)logical_capacity,
            (void*)invocation.table_rows, (void*)invocation.valid_columns);
        std::fflush(stderr);
    }
    CUDA_CHECK(cudaFuncSetAttribute(
        &gqa_decode_slice3_i8_v2_kernel<Geometry, TokenTile, WarpsPerCta, MultiBatch, Masked, CacheInput>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    gqa_decode_slice3_i8_v2_kernel<Geometry, TokenTile, WarpsPerCta, MultiBatch, Masked, CacheInput>
        <<<grid, WarpsPerCta * 32, smem_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), input,
            static_cast<const std::int32_t*>(pos.data),
            static_cast<std::int8_t*>(cache_k.data),
            static_cast<std::int8_t*>(cache_v.data), static_cast<__half*>(cache_k_scale.data),
            static_cast<__half*>(cache_v_scale.data),
            static_cast<const std::int32_t*>(cache.block_tables.data),
            invocation.valid_columns == nullptr
                ? nullptr
                : static_cast<const std::int32_t*>(invocation.valid_columns->data),
            invocation.table_rows == nullptr
                ? nullptr
                : static_cast<const std::int32_t*>(invocation.table_rows->data),
            cache.block_tables.ne[0],
            static_cast<std::int32_t>(invocation.width), static_cast<std::int32_t>(invocation.full_width),
            invocation.column_begin, logical_capacity, scale, static_cast<__nv_bfloat16*>(partial_acc.data),
            static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
    CUDA_CHECK(cudaGetLastError());
}
#else
template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, typename CacheInput>
void launch_tc_partial_unified_i8(const Tensor&, CacheInput, const Tensor&, float, PagedKVBatchLayerView,
                          const GqaSmallTInvocation&, std::int32_t, std::int32_t,
                          Tensor&, Tensor&, Tensor&, cudaStream_t) {
    throw std::runtime_error("gqa decode: non-bf16 cache route not supported on HIP (T3 = bf16-KV)");
}
#endif

#if !defined(__HIP__)
template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, typename CacheInput>
void launch_tc_partial_unified_i4(const Tensor& q, CacheInput input, const Tensor& pos, float scale,
                                  PagedKVBatchLayerView cache, const GqaSmallTInvocation& invocation,
                                  std::int32_t logical_capacity, std::int32_t splits,
                                  Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
                                  cudaStream_t stream) {
    constexpr int CapRows = TokenTile * Geometry::GroupSize;
    constexpr int WarpsPerCta = kI4Warps<Geometry, TokenTile>;
    static_assert(kI4RowTiles<Geometry, TokenTile> * 16 >= CapRows, "int4 body needs Br rows >= TokenTile*GroupSize");
    static_assert(kI4RowTiles<Geometry, TokenTile> * 16 <= 2 * kI4TileKeys, "int4 body stages Q across qkv_s (2*Bc rows)");
    constexpr int smem_bytes = kI4SmemBytes<Geometry, TokenTile, WarpsPerCta>;
    const dim3 grid(Geometry::KVHeads, splits, invocation.batch_size);
    Tensor& cache_k       = cache.k_pages;
    Tensor& cache_v       = cache.v_pages;
    Tensor& cache_k_scale = cache.k_scale_pages;
    Tensor& cache_v_scale = cache.v_scale_pages;
    if (getenv("STARLIGHT_I4_DBG")) {
        std::fprintf(stderr,
            "[I4DBG] T=%d MB=%d Masked=%d width=%d col_beg=%d full_w=%d splits=%d batch=%d "
            "Wc=%d smem=%d stride=%d cap=%d\n",
            TokenTile, (int)MultiBatch, (int)Masked, (int)invocation.width,
            (int)invocation.column_begin, (int)invocation.full_width, (int)splits,
            (int)invocation.batch_size, WarpsPerCta, smem_bytes,
            (int)cache.block_tables.ne[0], (int)logical_capacity);
        std::fflush(stderr);
    }
    CUDA_CHECK(cudaFuncSetAttribute(
        &gqa_decode_slice5_i4_kernel<Geometry, TokenTile, WarpsPerCta, MultiBatch, Masked,
                                     CacheInput>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    gqa_set_kv_e4m3_emu_once(stream);
    gqa_decode_slice5_i4_kernel<Geometry, TokenTile, WarpsPerCta, MultiBatch, Masked, CacheInput>
        <<<grid, WarpsPerCta * 32, smem_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), input,
            static_cast<const std::int32_t*>(pos.data),
            static_cast<std::uint8_t*>(cache_k.data), static_cast<std::uint8_t*>(cache_v.data),
            static_cast<__half*>(cache_k_scale.data), static_cast<__half*>(cache_v_scale.data),
            static_cast<const std::int32_t*>(cache.block_tables.data),
            invocation.valid_columns == nullptr
                ? nullptr
                : static_cast<const std::int32_t*>(invocation.valid_columns->data),
            invocation.table_rows == nullptr
                ? nullptr
                : static_cast<const std::int32_t*>(invocation.table_rows->data),
            cache.block_tables.ne[0], static_cast<std::int32_t>(invocation.width),
            static_cast<std::int32_t>(invocation.full_width), invocation.column_begin,
            logical_capacity, scale, static_cast<__nv_bfloat16*>(partial_acc.data),
            static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
    CUDA_CHECK(cudaGetLastError());
}
#else
template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, typename CacheInput>
void launch_tc_partial_unified_i4(const Tensor&, CacheInput, const Tensor&, float, PagedKVBatchLayerView,
                          const GqaSmallTInvocation&, std::int32_t, std::int32_t,
                          Tensor&, Tensor&, Tensor&, cudaStream_t) {
    throw std::runtime_error("gqa decode: non-bf16 cache route not supported on HIP (T3 = bf16-KV)");
}
#endif

#if !defined(__HIP__)
template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, typename CacheInput>
void launch_tc_partial_unified_nvfp4(const Tensor& q, CacheInput input, const Tensor& pos, float scale,
                                  PagedKVBatchLayerView cache, const GqaSmallTInvocation& invocation,
                                  std::int32_t logical_capacity, std::int32_t splits,
                                  Tensor& partial_acc, Tensor& partial_m, Tensor& partial_l,
                                  cudaStream_t stream) {
    constexpr int CapRows = TokenTile * Geometry::GroupSize;
    constexpr int WarpsPerCta = (CapRows <= 32) ? 2 : 4;
    static_assert(WarpsPerCta * 16 >= CapRows, "nvfp4 body needs Br rows >= TokenTile*GroupSize");
    static_assert(WarpsPerCta <= 4, "nvfp4 body stages Q across qkv_s (2*Bc rows)");
    constexpr int Bc = 32;
    constexpr int smem_bytes = kUseNvfp4Fp4QK
                                   ? kNvfp4DecodeFp4SmemBytes<WarpsPerCta * 16, Bc, WarpsPerCta, 64>
                                   : kNvfp4UnifiedSmemBytes<WarpsPerCta * 16, Bc, WarpsPerCta, 64>;
    const dim3 grid(Geometry::KVHeads, splits, invocation.batch_size);
    Tensor& cache_k       = cache.k_pages;
    Tensor& cache_v       = cache.v_pages;
    Tensor& cache_k_scale = cache.k_scale_pages;
    Tensor& cache_v_scale = cache.v_scale_pages;
    if (getenv("STARLIGHT_NVFP4_DBG") || getenv("STARLIGHT_I4_DBG")) {
        std::fprintf(stderr,
            "[NVFP4DBG] T=%d MB=%d Masked=%d width=%d col_beg=%d full_w=%d splits=%d batch=%d "
            "Wc=%d smem=%d stride=%d cap=%d\n",
            TokenTile, (int)MultiBatch, (int)Masked, (int)invocation.width,
            (int)invocation.column_begin, (int)invocation.full_width, (int)splits,
            (int)invocation.batch_size, WarpsPerCta, smem_bytes,
            (int)cache.block_tables.ne[0], (int)logical_capacity);
        std::fflush(stderr);
    }
    CUDA_CHECK(cudaFuncSetAttribute(
        &gqa_decode_slice7_nvfp4_kernel<Geometry, TokenTile, WarpsPerCta, MultiBatch, Masked,
                                     CacheInput>,
        cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
    gqa_decode_slice7_nvfp4_kernel<Geometry, TokenTile, WarpsPerCta, MultiBatch, Masked, CacheInput>
        <<<grid, WarpsPerCta * 32, smem_bytes, stream>>>(
            static_cast<const __nv_bfloat16*>(q.data), input,
            static_cast<const std::int32_t*>(pos.data),
            static_cast<std::uint8_t*>(cache_k.data), static_cast<std::uint8_t*>(cache_v.data),
            static_cast<std::uint8_t*>(cache_k_scale.data),
            static_cast<std::uint8_t*>(cache_v_scale.data),
            static_cast<const std::int32_t*>(cache.block_tables.data),
            invocation.valid_columns == nullptr
                ? nullptr
                : static_cast<const std::int32_t*>(invocation.valid_columns->data),
            invocation.table_rows == nullptr
                ? nullptr
                : static_cast<const std::int32_t*>(invocation.table_rows->data),
            cache.block_tables.ne[0], static_cast<std::int32_t>(invocation.width),
            static_cast<std::int32_t>(invocation.full_width), invocation.column_begin,
            logical_capacity, scale, static_cast<__nv_bfloat16*>(partial_acc.data),
            static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data));
    CUDA_CHECK(cudaGetLastError());
}
#else
template <typename Geometry, int TokenTile, bool MultiBatch, bool Masked, typename CacheInput>
void launch_tc_partial_unified_nvfp4(const Tensor&, CacheInput, const Tensor&, float,
                                      PagedKVBatchLayerView, const GqaSmallTInvocation&,
                                      std::int32_t, std::int32_t, Tensor&, Tensor&, Tensor&,
                                      cudaStream_t) {
    throw std::runtime_error(
        "gqa decode: NVFP4_G16 cache not supported on HIP (T3 = bf16-KV)");
}
#endif

void gqa_attention_cached_small_t_launch(const Tensor& q, const Tensor& pos, float scale,
                                         const PagedKVLayerView& cache,
                                         GqaExecutionEnvelope envelope, Tensor& partial_acc,
                                         Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                         cudaStream_t stream) {
    const GqaCachedInput input{};
    const GqaSmallTInvocation invocation{
        .valid_columns = nullptr,
        .table_rows    = nullptr,
        .full_width    = q.ne[2],
        .column_begin  = 0,
        .width         = q.ne[2],
        .batch_size    = 1,
    };
    const PagedKVBatchLayerView batch_cache = single_row_batch_view(cache);

    if (q.ne[1] == Gqa27Geometry::QHeads) {
        gqa_attention_small_t_launch_for<Gqa27Geometry>(q, input, pos, scale, batch_cache,
                                                        invocation, envelope, partial_acc,
                                                        partial_m, partial_l, out, stream);
        return;
    }
    if (q.ne[1] == Gqa27TpGeometry::QHeads) {
        gqa_attention_small_t_launch_for<Gqa27TpGeometry>(q, input, pos, scale, batch_cache,
                                                          invocation, envelope, partial_acc,
                                                          partial_m, partial_l, out, stream);
        return;
    }
    if (q.ne[1] == Gqa27Tp4Geometry::QHeads) {
        gqa_attention_small_t_launch_for<Gqa27Tp4Geometry>(q, input, pos, scale, batch_cache,
                                                           invocation, envelope, partial_acc,
                                                           partial_m, partial_l, out, stream);
        return;
    }
    if (q.ne[1] == Gqa35Geometry::QHeads) {
        gqa_attention_small_t_launch_for<Gqa35Geometry>(q, input, pos, scale, batch_cache, invocation,
                                                        envelope, partial_acc, partial_m, partial_l,
                                                        out, stream);
        return;
    }
    throw std::invalid_argument("gqa_attention batched small-t launch: q_heads=" +
                                std::to_string(q.ne[1]) +
                                " matches no served geometry — no catch-all routing");
}

}
