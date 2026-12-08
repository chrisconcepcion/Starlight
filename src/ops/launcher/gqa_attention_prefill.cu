#include "ops/launcher/gqa_attention.h"

#include "ops/common/math.h"
#include "ops/kernel/gqa_attention_prefill_bf16.cuh"
#if !defined(__HIP__)
#include "ops/kernel/gqa_attention_kv_quant_nvfp4.cuh"
#include "ops/kernel/gqa_attention_prefill_nvfp4.cuh"
#endif
#if !defined(__HIP__)
#include "ops/kernel/gqa_attention_prefill_i8.cuh"
#include "ops/kernel/gqa_attention_prefill_i4.cuh"
#endif
#include "core/device.h"

#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

constexpr int kQInt8EmuRowDim = 256;
__global__ void q_int8_emu_kernel(__nv_bfloat16* __restrict__ q) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int smax_bits;
    if (tid == 0) { smax_bits = 0; }
    __syncthreads();
    const float v = __bfloat162float(q[static_cast<std::size_t>(row) * kQInt8EmuRowDim + tid]);
    atomicMax(&smax_bits, __float_as_int(fabsf(v)));
    __syncthreads();
    const float amax = __int_as_float(smax_bits);
    const float s = amax > 0.0f ? amax / 127.0f : 1.0f;
    q[static_cast<std::size_t>(row) * kQInt8EmuRowDim + tid] =
        __float2bfloat16_rn(roundf(v / s) * s);
}

void gqa_probe_q_int8_emu(const Tensor& q, int q_heads, std::int32_t tokens,
                          cudaStream_t stream) {
    static const bool enabled = std::getenv("STARLIGHT_ATTN_Q_INT8_EMU") != nullptr;
    if (!enabled) { return; }
    const int rows = static_cast<int>(tokens) * q_heads;
    q_int8_emu_kernel<<<rows, kQInt8EmuRowDim, 0, stream>>>(
        static_cast<__nv_bfloat16*>(q.data));
}

template <typename Geometry, typename CacheView, typename Metadata>
void gqa_attention_prompt_attention_launch_for(const Tensor& q, const Tensor& positions,
                                               float scale, const CacheView& cache,
                                               Metadata metadata, Tensor& out,
                                               cudaStream_t stream) {
    const Tensor& cache_k = cache.k_pages;
    const Tensor& cache_v = cache.v_pages;
    static const int kDeviceCount = []() {
        int n = 0;
        cudaGetDeviceCount(&n);
        return n > 0 ? n : 1;
    }();
    {
        int saved = 0;
        CUDA_CHECK(cudaGetDevice(&saved));
        for (int dev = 0; dev < kDeviceCount; ++dev) {
            CUDA_CHECK(cudaSetDevice(dev));
#if !defined(__HIP__)
            CUDA_CHECK(cudaFuncSetAttribute(gqa_attention_prefill_bf16_kernel<Geometry, Metadata>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kGqaPrefillSmemBytes));
#endif
#if !defined(__HIP__)
            CUDA_CHECK(cudaFuncSetAttribute(gqa_attention_prefill_i8_kernel<Geometry, Metadata>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kGqaPrefillI8SmemBytes));
            CUDA_CHECK(cudaFuncSetAttribute(gqa_attention_prefill_i4_kernel<Geometry, Metadata>,
                                            cudaFuncAttributeMaxDynamicSharedMemorySize,
                                            kGqaPrefillSmemBytes));
#endif
        }
        CUDA_CHECK(cudaSetDevice(saved));
    }

    const auto tokens = static_cast<std::int32_t>(q.ne[2]);
    if (cache.dtype == DType::I8) {
#if defined(__HIP__)
        throw std::runtime_error(
            "gqa prefill: I8_KV cache deferred on HIP (T3 = bf16-KV; i8 is T3b)");
#else
        const dim3 attention_grid(static_cast<unsigned>(div_up(tokens, kGqaPrefillI8Br)),
                                  static_cast<unsigned>(Geometry::QHeads), 1u);
        const Tensor& cache_k_scale = cache.k_scale_pages;
        const Tensor& cache_v_scale = cache.v_scale_pages;
        gqa_attention_prefill_i8_kernel<Geometry, Metadata>
            <<<attention_grid, kGqaPrefillI8Threads, kGqaPrefillI8SmemBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const std::int8_t*>(cache_k.data),
                static_cast<const std::int8_t*>(cache_v.data),
                static_cast<const __half*>(cache_k_scale.data),
                static_cast<const __half*>(cache_v_scale.data), metadata,
                static_cast<const std::int32_t*>(positions.data), scale,
                static_cast<__nv_bfloat16*>(out.data), tokens);
#endif
    } else if (cache.dtype == DType::I4) {
#if defined(__HIP__)
        throw std::runtime_error(
            "gqa prefill: I4_KV cache deferred on HIP (T3 = bf16-KV; i4 is T3b)");
#else
        const dim3 attention_grid(static_cast<unsigned>(div_up(tokens, kGqaPrefillBr)),
                                  static_cast<unsigned>(Geometry::QHeads), 1u);
        const Tensor& cache_k_scale = cache.k_scale_pages;
        const Tensor& cache_v_scale = cache.v_scale_pages;
        gqa_set_kv_e4m3_emu_once(stream);
        gqa_probe_q_int8_emu(q, Geometry::QHeads, tokens, stream);
        gqa_attention_prefill_i4_kernel<Geometry, Metadata>
            <<<attention_grid, kGqaPrefillThreads, kGqaPrefillSmemBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const std::uint8_t*>(cache_k.data),
                static_cast<const std::uint8_t*>(cache_v.data),
                static_cast<const __half*>(cache_k_scale.data),
                static_cast<const __half*>(cache_v_scale.data), metadata,
                static_cast<const std::int32_t*>(positions.data), scale,
                static_cast<__nv_bfloat16*>(out.data), tokens);
#endif
    } else if (cache.dtype == DType::NVFP4_G16) {
#if defined(__HIP__)
        throw std::runtime_error(
            "gqa prefill: NVFP4_G16 cache not supported on HIP (T3 = bf16-KV)");
#else
        constexpr int kNvfp4SmemBytes = kGqaPrefillSmemBytes;
        CUDA_CHECK(cudaFuncSetAttribute(gqa_attention_prefill_nvfp4_kernel<Geometry, Metadata>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        kNvfp4SmemBytes));
        const dim3 attention_grid(static_cast<unsigned>(div_up(tokens, kGqaPrefillBr)),
                                  static_cast<unsigned>(Geometry::QHeads), 1u);
        void* desc_dev = nullptr;
        if (kUseNvfp4PrefillTMA) {
            alignas(64) Nvfp4PrefillTmaDescriptors desc_host{};
            desc_host.k_codes = nvfp4_prefill_tma_map_plane(
                cache.k_pages.data, cache.k_pages.bytes() / kNvfp4KvCodeBytes, kNvfp4KvCodeBytes,
                "nvfp4 prefill: k_codes descriptor");
            desc_host.k_scales = nvfp4_prefill_tma_map_plane(
                cache.k_scale_pages.data, cache.k_scale_pages.bytes() / kNvfp4KvScaleBytes,
                kNvfp4KvScaleBytes, "nvfp4 prefill: k_scales descriptor");
            desc_host.v_codes = nvfp4_prefill_tma_map_plane(
                cache.v_pages.data, cache.v_pages.bytes() / kNvfp4KvCodeBytes, kNvfp4KvCodeBytes,
                "nvfp4 prefill: v_codes descriptor");
            desc_host.v_scales = nvfp4_prefill_tma_map_plane(
                cache.v_scale_pages.data, cache.v_scale_pages.bytes() / kNvfp4KvScaleBytes,
                kNvfp4KvScaleBytes, "nvfp4 prefill: v_scales descriptor");
            CUDA_CHECK(cudaMallocAsync(&desc_dev, sizeof(Nvfp4PrefillTmaDescriptors), stream));
            CUDA_CHECK(cudaMemcpyAsync(desc_dev, &desc_host, sizeof(Nvfp4PrefillTmaDescriptors),
                                       cudaMemcpyHostToDevice, stream));
        }
        gqa_attention_prefill_nvfp4_kernel<Geometry, Metadata>
            <<<attention_grid, kGqaPrefillThreads, kNvfp4SmemBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const std::uint8_t*>(cache_k.data),
                static_cast<const std::uint8_t*>(cache_v.data),
                static_cast<const std::uint8_t*>(cache.k_scale_pages.data),
                static_cast<const std::uint8_t*>(cache.v_scale_pages.data), metadata,
                static_cast<const std::int32_t*>(positions.data), scale,
                static_cast<__nv_bfloat16*>(out.data), tokens,
                static_cast<const Nvfp4PrefillTmaDescriptors*>(desc_dev));
        if (desc_dev != nullptr) { CUDA_CHECK(cudaFreeAsync(desc_dev, stream)); }
#endif
#if defined(__HIP__)
    } else {
        const dim3 attention_grid(static_cast<unsigned>(div_up(tokens, kGqaPrefillSimtBr)),
                                  static_cast<unsigned>(Geometry::QHeads), 1u);
        gqa_attention_prefill_simt_bf16_kernel<Geometry, Metadata>
            <<<attention_grid, kGqaPrefillSimtThreads, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(cache_k.data),
                static_cast<const __half*>(cache_v.data), metadata,
                static_cast<const std::int32_t*>(positions.data), scale,
                static_cast<__nv_bfloat16*>(out.data), tokens);
        CUDA_CHECK(cudaGetLastError());
    }
#else
    } else {
        const dim3 attention_grid(static_cast<unsigned>(div_up(tokens, kGqaPrefillBr)),
                                  static_cast<unsigned>(Geometry::QHeads), 1u);
        gqa_attention_prefill_bf16_kernel<Geometry, Metadata>
            <<<attention_grid, kGqaPrefillThreads, kGqaPrefillSmemBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(cache_k.data),
                static_cast<const __nv_bfloat16*>(cache_v.data), metadata,
                static_cast<const std::int32_t*>(positions.data), scale,
                static_cast<__nv_bfloat16*>(out.data), tokens);
    }
    CUDA_CHECK(cudaGetLastError());
#endif
}

template <typename Geometry, typename CacheView, typename Metadata>
void gqa_kv_append_launch_for(const Tensor& k, const Tensor& v, const Tensor& positions,
                              CacheView cache, Metadata metadata, cudaStream_t stream) {
    const auto tokens = static_cast<std::int32_t>(k.ne[2]);
    Tensor& cache_k   = cache.k_pages;
    Tensor& cache_v   = cache.v_pages;
    if (cache.dtype == DType::I8) {
#if defined(__HIP__)
        throw std::runtime_error(
            "gqa kv fill: I8_KV cache deferred on HIP (T3 = bf16-KV; i8 is T3b)");
#else
        Tensor& cache_k_scale    = cache.k_scale_pages;
        Tensor& cache_v_scale    = cache.v_scale_pages;
        constexpr int kFillBlock = 256;
        if (tokens >= 128 && Geometry::KVHeads == 2) {
            constexpr int kPageBlock     = 256;
            constexpr int kTokensPerTile = 8;
            const int max_tiles          = div_up(tokens + kTokensPerTile - 1, kTokensPerTile);
            const dim3 fill_grid(static_cast<unsigned>(max_tiles),
                                 static_cast<unsigned>(Geometry::KVHeads),
                                 static_cast<unsigned>(kGqaKvQuantGroups));
            gqa_attention_prefill_fill_i8_page_kernel<Geometry, Metadata>
                <<<fill_grid, kPageBlock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k.data),
                    static_cast<const __nv_bfloat16*>(v.data),
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<std::int8_t*>(cache_k.data),
                    static_cast<std::int8_t*>(cache_v.data),
                    static_cast<__half*>(cache_k_scale.data),
                    static_cast<__half*>(cache_v_scale.data), tokens);
        } else {
            constexpr int kFillWarps = kFillBlock / 32;
            const std::int64_t fill_units =
                static_cast<std::int64_t>(tokens) * Geometry::KVHeads * kGqaKvQuantGroups;
            const int fill_grid =
                static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(kFillWarps)));
            gqa_attention_prefill_fill_i8_kernel<Geometry, Metadata>
                <<<fill_grid, kFillBlock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k.data),
                    static_cast<const __nv_bfloat16*>(v.data),
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<std::int8_t*>(cache_k.data),
                    static_cast<std::int8_t*>(cache_v.data),
                    static_cast<__half*>(cache_k_scale.data),
                    static_cast<__half*>(cache_v_scale.data), tokens);
        }
        CUDA_CHECK(cudaGetLastError());
#endif
    } else if (cache.dtype == DType::I4) {
#if defined(__HIP__)
        throw std::runtime_error(
            "gqa kv fill: I4_KV cache deferred on HIP (T3 = bf16-KV; i4 is T3b)");
#else
        Tensor& cache_k_scale    = cache.k_scale_pages;
        Tensor& cache_v_scale    = cache.v_scale_pages;
        constexpr int kFillBlock = 256;
        if (tokens >= 128 && Geometry::KVHeads == 2) {
            constexpr int kPageBlock     = 256;
            constexpr int kTokensPerTile = 8;
            const int max_tiles          = div_up(tokens + kTokensPerTile - 1, kTokensPerTile);
            const dim3 fill_grid(static_cast<unsigned>(max_tiles),
                                 static_cast<unsigned>(Geometry::KVHeads),
                                 static_cast<unsigned>(kGqaKvQuantGroups));
            gqa_attention_prefill_fill_i4_page_kernel<Geometry, Metadata>
                <<<fill_grid, kPageBlock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k.data),
                    static_cast<const __nv_bfloat16*>(v.data),
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<std::uint8_t*>(cache_k.data),
                    static_cast<std::uint8_t*>(cache_v.data),
                    static_cast<__half*>(cache_k_scale.data),
                    static_cast<__half*>(cache_v_scale.data), tokens);
        } else {
            constexpr int kFillWarps = kFillBlock / 32;
            const std::int64_t fill_units =
                static_cast<std::int64_t>(tokens) * Geometry::KVHeads * kGqaKvQuantGroups;
            const int fill_grid =
                static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(kFillWarps)));
            gqa_attention_prefill_fill_i4_kernel<Geometry, Metadata>
                <<<fill_grid, kFillBlock, 0, stream>>>(
                    static_cast<const __nv_bfloat16*>(k.data),
                    static_cast<const __nv_bfloat16*>(v.data),
                    static_cast<const std::int32_t*>(positions.data), metadata,
                    static_cast<std::uint8_t*>(cache_k.data),
                    static_cast<std::uint8_t*>(cache_v.data),
                    static_cast<__half*>(cache_k_scale.data),
                    static_cast<__half*>(cache_v_scale.data), tokens);
        }
        CUDA_CHECK(cudaGetLastError());
#endif
    } else if (cache.dtype == DType::NVFP4_G16) {
#if defined(__HIP__)
        throw std::runtime_error(
            "gqa prefill fill: NVFP4_G16 cache not supported on HIP (T3 = bf16-KV)");
#else
        Tensor& cache_k_scale = cache.k_scale_pages;
        Tensor& cache_v_scale = cache.v_scale_pages;
        constexpr int kFillWarps    = 8;
        const std::int64_t fill_units =
            static_cast<std::int64_t>(tokens) * Geometry::KVHeads;
        const int fill_grid =
            static_cast<int>(div_up(fill_units, static_cast<std::int64_t>(kFillWarps)));
        gqa_attention_prefill_fill_nvfp4_kernel<Geometry, Metadata>
            <<<fill_grid, 256, 0, stream>>>(
                static_cast<const __nv_bfloat16*>(k.data),
                static_cast<const __nv_bfloat16*>(v.data),
                static_cast<const std::int32_t*>(positions.data), metadata,
                static_cast<std::uint8_t*>(cache_k.data),
                static_cast<std::uint8_t*>(cache_v.data),
                static_cast<std::uint8_t*>(cache_k_scale.data),
                static_cast<std::uint8_t*>(cache_v_scale.data), tokens);
        CUDA_CHECK(cudaGetLastError());
#endif
    } else {
        constexpr int kBlock           = Geometry::KVHeads == 4 ? 128 : 96;
        constexpr int kFillVecElems    = 8;
        const std::int64_t kv_elements = static_cast<std::int64_t>(tokens) * Geometry::KVHeads *
                                         (kGqaPrefillHeadDim / kFillVecElems);
        const int fill_grid =
            static_cast<int>(div_up(kv_elements, static_cast<std::int64_t>(kBlock)));
        gqa_attention_prefill_fill_bf16_kernel<Geometry, Metadata>
            <<<fill_grid, kBlock, 0, stream>>>(static_cast<const __nv_bfloat16*>(k.data),
                                               static_cast<const __nv_bfloat16*>(v.data),
                                               static_cast<const std::int32_t*>(positions.data),
                                               metadata, static_cast<__nv_bfloat16*>(cache_k.data),
                                               static_cast<__nv_bfloat16*>(cache_v.data), tokens);
        CUDA_CHECK(cudaGetLastError());
    }
}

}

void gqa_attention_prompt_attention_launch_partial(
    const Tensor& q, const Tensor& positions, float scale, const void* cache_k_bf16,
    const void* cache_v_bf16, const std::int32_t* batch_block_table, Tensor& out,
    cudaStream_t stream, int key_block_begin, int key_block_end,
    starlight::ops::GqaPrefillPartial partial) {
    const GqaPrefillDirectMetadata metadata{batch_block_table};
    static const int kPartialDeviceCount = []() {
        int n = 0;
        cudaGetDeviceCount(&n);
        return n > 0 ? n : 1;
    }();
    {
        int saved = 0;
        CUDA_CHECK(cudaGetDevice(&saved));
        for (int dev = 0; dev < kPartialDeviceCount; ++dev) {
            CUDA_CHECK(cudaSetDevice(dev));
            CUDA_CHECK(cudaFuncSetAttribute(
                gqa_attention_prefill_bf16_partial_kernel<Gqa27Geometry, GqaPrefillDirectMetadata>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes));
            CUDA_CHECK(cudaFuncSetAttribute(
                gqa_attention_prefill_bf16_partial_kernel<Gqa27TpGeometry,
                                                          GqaPrefillDirectMetadata>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes));
            CUDA_CHECK(cudaFuncSetAttribute(
                gqa_attention_prefill_bf16_partial_kernel<Gqa27Tp4Geometry,
                                                          GqaPrefillDirectMetadata>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes));
            CUDA_CHECK(cudaFuncSetAttribute(
                gqa_attention_prefill_bf16_partial_kernel<Gqa35Geometry, GqaPrefillDirectMetadata>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes));
            CUDA_CHECK(cudaFuncSetAttribute(
                gqa_attention_prefill_bf16_range_dump_kernel<Gqa27Geometry, GqaPrefillDirectMetadata>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes));
            CUDA_CHECK(cudaFuncSetAttribute(
                gqa_attention_prefill_bf16_range_dump_kernel<Gqa27TpGeometry, GqaPrefillDirectMetadata>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes));
            CUDA_CHECK(cudaFuncSetAttribute(
                gqa_attention_prefill_bf16_range_dump_kernel<Gqa27Tp4Geometry, GqaPrefillDirectMetadata>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes));
            CUDA_CHECK(cudaFuncSetAttribute(
                gqa_attention_prefill_bf16_range_dump_kernel<Gqa35Geometry, GqaPrefillDirectMetadata>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, kGqaPrefillSmemBytes));
        }
        CUDA_CHECK(cudaSetDevice(saved));
    }

    const auto tokens = static_cast<std::int32_t>(q.ne[2]);
    const dim3 attention_grid(static_cast<unsigned>(div_up(tokens, kGqaPrefillBr)),
                              static_cast<unsigned>(q.ne[1]), 1u);
    const auto launch = [&](auto geometry_tag) {
        using Geometry = decltype(geometry_tag);
        gqa_attention_prefill_bf16_partial_kernel<Geometry, GqaPrefillDirectMetadata>
            <<<attention_grid, kGqaPrefillThreads, kGqaPrefillSmemBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(cache_k_bf16),
                static_cast<const __nv_bfloat16*>(cache_v_bf16), metadata,
                static_cast<const std::int32_t*>(positions.data), scale,
                static_cast<__nv_bfloat16*>(out.data), tokens, key_block_begin, key_block_end,
                partial);
    };
    if (q.ne[1] == Gqa27Geometry::QHeads) {
        launch(Gqa27Geometry{});
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (q.ne[1] == Gqa27TpGeometry::QHeads) {
        launch(Gqa27TpGeometry{});
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (q.ne[1] == Gqa27Tp4Geometry::QHeads) {
        launch(Gqa27Tp4Geometry{});
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (q.ne[1] == Gqa35Geometry::QHeads) {
        launch(Gqa35Geometry{});
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    throw std::invalid_argument("gqa prefill partial: q_heads=" + std::to_string(q.ne[1]) +
                                " matches no served geometry — no catch-all routing");
}

void gqa_attention_prompt_attention_launch_range_dump(
    const Tensor& q, const Tensor& positions, float scale, const void* cache_k_bf16,
    const void* cache_v_bf16, const std::int32_t* batch_block_table, Tensor& out,
    cudaStream_t stream, int key_block_begin, int key_block_end, GqaPrefillTileDump* dump) {
    const GqaPrefillDirectMetadata metadata{batch_block_table};
    const auto tokens = static_cast<std::int32_t>(q.ne[2]);
    const dim3 attention_grid(static_cast<unsigned>(div_up(tokens, kGqaPrefillBr)),
                              static_cast<unsigned>(q.ne[1]), 1u);
    const auto launch = [&](auto geometry_tag) {
        using Geometry = decltype(geometry_tag);
        gqa_attention_prefill_bf16_range_dump_kernel<Geometry, GqaPrefillDirectMetadata>
            <<<attention_grid, kGqaPrefillThreads, kGqaPrefillSmemBytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(cache_k_bf16),
                static_cast<const __nv_bfloat16*>(cache_v_bf16), metadata,
                static_cast<const std::int32_t*>(positions.data), scale,
                static_cast<__nv_bfloat16*>(out.data), tokens, key_block_begin, key_block_end,
                dump);
    };
    if (q.ne[1] == Gqa27Geometry::QHeads) { launch(Gqa27Geometry{}); }
    else if (q.ne[1] == Gqa27TpGeometry::QHeads) { launch(Gqa27TpGeometry{}); }
    else if (q.ne[1] == Gqa27Tp4Geometry::QHeads) { launch(Gqa27Tp4Geometry{}); }
    else if (q.ne[1] == Gqa35Geometry::QHeads) { launch(Gqa35Geometry{}); }
    else { throw std::invalid_argument("range dump: q_heads matches no geometry"); }
    CUDA_CHECK(cudaGetLastError());
}

void gqa_attention_prompt_attention_launch(const Tensor& q, const Tensor& positions, float scale,
                                           const PagedKVLayerView& cache, Tensor& out,
                                           cudaStream_t stream) {
    const GqaPrefillDirectMetadata metadata{
        static_cast<const std::int32_t*>(cache.block_table.data)};
    if (q.ne[1] == Gqa27Geometry::QHeads) {
        gqa_attention_prompt_attention_launch_for<Gqa27Geometry>(q, positions, scale, cache,
                                                                 metadata, out, stream);
        return;
    }
    if (q.ne[1] == Gqa27TpGeometry::QHeads) {
        gqa_attention_prompt_attention_launch_for<Gqa27TpGeometry>(q, positions, scale, cache,
                                                                   metadata, out, stream);
        return;
    }
    if (q.ne[1] == Gqa27Tp4Geometry::QHeads) {
        gqa_attention_prompt_attention_launch_for<Gqa27Tp4Geometry>(q, positions, scale, cache,
                                                                    metadata, out, stream);
        return;
    }
    if (q.ne[1] == Gqa35Geometry::QHeads) {
        gqa_attention_prompt_attention_launch_for<Gqa35Geometry>(q, positions, scale, cache, metadata,
                                                                 out, stream);
        return;
    }
    throw std::invalid_argument("gqa prefill direct: q_heads=" + std::to_string(q.ne[1]) +
                                " matches no served geometry — no catch-all routing");
}

void gqa_kv_append_launch(const Tensor& k, const Tensor& v, const Tensor& positions,
                          PagedKVLayerView cache, cudaStream_t stream) {
    const GqaPrefillDirectMetadata metadata{
        static_cast<const std::int32_t*>(cache.block_table.data)};
    if (k.ne[1] == Gqa27Geometry::KVHeads) {
        gqa_kv_append_launch_for<Gqa27Geometry>(k, v, positions, cache, metadata, stream);
        return;
    }
    if (k.ne[1] == Gqa27TpGeometry::KVHeads) {
        gqa_kv_append_launch_for<Gqa27TpGeometry>(k, v, positions, cache, metadata, stream);
        return;
    }
    if (k.ne[1] == Gqa27Tp4Geometry::KVHeads) {
        gqa_kv_append_launch_for<Gqa27Tp4Geometry>(k, v, positions, cache, metadata, stream);
        return;
    }
    if (k.ne[1] == Gqa35Geometry::KVHeads) {
        gqa_kv_append_launch_for<Gqa35Geometry>(k, v, positions, cache, metadata, stream);
        return;
    }
    throw std::invalid_argument("gqa_kv_append: kv_heads=" + std::to_string(k.ne[1]) +
                                " matches no served geometry — no catch-all routing");
}

void gqa_attention_prompt_launch(const Tensor& q, const Tensor& k, const Tensor& v,
                                 const Tensor& positions, const Tensor& valid_columns,
                                 const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                                 Tensor& out, cudaStream_t stream) {
    const auto launch = [&]<bool Masked>() {
        const GqaPrefillBatchMetadata<Masked> metadata{
            .tables = static_cast<const std::int32_t*>(cache.block_tables.data),
            .valid_columns =
                Masked ? static_cast<const std::int32_t*>(valid_columns.data) : nullptr,
            .table_rows   = static_cast<const std::int32_t*>(table_rows.data),
            .table_stride = cache.block_tables.ne[0],
        };
        if (q.ne[1] == Gqa27Geometry::QHeads) {
            gqa_kv_append_launch_for<Gqa27Geometry>(k, v, positions, cache, metadata, stream);
            gqa_attention_prompt_attention_launch_for<Gqa27Geometry>(q, positions, scale, cache,
                                                                     metadata, out, stream);
            return;
        }
        if (q.ne[1] == Gqa27TpGeometry::QHeads) {
            gqa_kv_append_launch_for<Gqa27TpGeometry>(k, v, positions, cache, metadata, stream);
            gqa_attention_prompt_attention_launch_for<Gqa27TpGeometry>(q, positions, scale, cache,
                                                                       metadata, out, stream);
            return;
        }
        if (q.ne[1] == Gqa27Tp4Geometry::QHeads) {
            gqa_kv_append_launch_for<Gqa27Tp4Geometry>(k, v, positions, cache, metadata, stream);
            gqa_attention_prompt_attention_launch_for<Gqa27Tp4Geometry>(q, positions, scale, cache,
                                                                        metadata, out, stream);
            return;
        }
        if (q.ne[1] == Gqa35Geometry::QHeads) {
            gqa_kv_append_launch_for<Gqa35Geometry>(k, v, positions, cache, metadata, stream);
            gqa_attention_prompt_attention_launch_for<Gqa35Geometry>(q, positions, scale, cache,
                                                                     metadata, out, stream);
            return;
        }
        throw std::invalid_argument("gqa prefill batched: q_heads=" + std::to_string(q.ne[1]) +
                                    " matches no served geometry — no catch-all routing");
    };
    if (valid_columns.data == nullptr) {
        launch.template operator()<false>();
    } else {
        launch.template operator()<true>();
    }
}

}
