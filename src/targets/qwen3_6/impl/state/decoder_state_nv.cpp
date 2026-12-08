#include <starlight/targets/qwen3_6/decoder_state.h>

#include "runtime/tp2/tp2_budget.h"

#include <starlight/types.h>

#include <limits>
#include <stdexcept>
#include <string>

namespace starlight::targets::qwen3_6 {
namespace {

std::uint32_t page_count(std::uint32_t capacity) {
    if (capacity == 0) { throw std::invalid_argument("Paged KV capacity must be positive"); }
    return 1U + (capacity - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

constexpr std::size_t kHostTierGranule = std::size_t{2} << 20;

PagedKVCacheLayout plan_cache(LayoutBuilder& builder, std::uint32_t layers, std::uint32_t capacity,
                              std::int32_t kv_heads, std::int32_t head_dim, DType dtype,
                              std::int32_t quant_group, std::int32_t table_rows,
                              std::uint32_t physical_page_groups, std::int32_t kvarn_k_bits = 4,
                              std::int32_t kvarn_v_bits = 2, std::uint32_t host_page_groups = 0,
                              std::vector<LayoutRegion>* host_ranges = nullptr) {
    if (layers == 0 ||
        layers > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        kv_heads <= 0 || head_dim <= 0 || table_rows <= 0) {
        throw std::invalid_argument("Paged KV cache geometry is invalid");
    }
    const bool quantized = dtype == DType::I8;
    const bool is_i4     = dtype == DType::I4;
    const bool is_kvarn  = dtype == DType::KVARN_K4V2;
    const bool is_nvfp4  = dtype == DType::NVFP4_G16;
    if ((!quantized && !is_kvarn && !is_i4 && !is_nvfp4 &&
         (dtype != DType::BF16 || quant_group != 0)) ||
        (quantized && (quant_group != kKvQuantGroup || head_dim % quant_group != 0)) ||
        (is_i4 && (quant_group != kKvQuantGroup || head_dim % quant_group != 0)) ||
        (is_nvfp4 && (quant_group != 16 || head_dim % 16 != 0)) ||
        (is_kvarn && (head_dim != 256 || quant_group != kKvQuantGroup))) {
        throw std::invalid_argument("Paged KV cache dtype or quantization is invalid");
    }
    if (is_kvarn && !is_registered_kvarn_widths(kvarn_k_bits, kvarn_v_bits)) {
        throw std::invalid_argument("KVarN KV cache planned at unregistered widths k" +
                                    std::to_string(kvarn_k_bits) + "/v" +
                                    std::to_string(kvarn_v_bits) +
                                    " (registered tiers: k4v2, k5v4, k4v4, k3v3)");
    }

    const std::uint32_t logical_pages = page_count(capacity);
    if (physical_page_groups < logical_pages) {
        throw std::invalid_argument("Paged KV physical pages are below logical capacity");
    }
    if (host_page_groups != 0) {
        if (!is_i4) {
            throw std::invalid_argument("--kv-host-tier supports the Q4G64 KV tier (--kv-dtype q4_0) only");
        }
        if (host_page_groups % 64 != 0 || physical_page_groups % 64 != 0 || host_page_groups >= physical_page_groups ||
            host_ranges == nullptr) {
            throw std::invalid_argument("KV host tier page groups must be a multiple of 64 and leave a device part (host " +
                                        std::to_string(host_page_groups) + " of " +
                                        std::to_string(physical_page_groups) + ")");
        }
    }

    PagedKVPoolSpec pool_spec;
    pool_spec.page_group_count      = physical_page_groups;
    pool_spec.logical_page_capacity = logical_pages;
    pool_spec.table_rows            = table_rows;
    const std::uint32_t planes_per_layer =
        (is_kvarn) ? 2U : ((quantized || is_i4 || is_nvfp4) ? 4U : 2U);
    pool_spec.planes.reserve(static_cast<std::size_t>(layers) * planes_per_layer);
    for (std::uint32_t layer = 0; layer < layers; ++layer) {
        if (is_kvarn) {
            const int kb = kvarn_k_bits > 0 ? kvarn_k_bits : 4;
            const int vb = kvarn_v_bits > 0 ? kvarn_v_bits : 2;
            pool_spec.planes.push_back({DType::U8, head_dim * kb / 8, kv_heads, 256});
            pool_spec.planes.push_back({DType::U8, head_dim * vb / 8, kv_heads, 256});
        } else if (is_nvfp4) {
            pool_spec.planes.push_back({DType::U8, head_dim / 2, kv_heads, 256});
            pool_spec.planes.push_back({DType::U8, head_dim / 2, kv_heads, 256});
            pool_spec.planes.push_back({DType::U8, head_dim / 16, kv_heads, 256});
            pool_spec.planes.push_back({DType::U8, head_dim / 16, kv_heads, 256});
        } else if (is_i4) {
            const std::size_t code_align = host_page_groups != 0 ? kHostTierGranule : 256;
            pool_spec.planes.push_back({DType::U8, head_dim / 2, kv_heads, code_align});
            pool_spec.planes.push_back({DType::U8, head_dim / 2, kv_heads, code_align});
            pool_spec.planes.push_back({DType::FP16, head_dim / quant_group, kv_heads, 256});
            pool_spec.planes.push_back({DType::FP16, head_dim / quant_group, kv_heads, 256});
        } else {
            pool_spec.planes.push_back({dtype, head_dim, kv_heads, 256});
            pool_spec.planes.push_back({dtype, head_dim, kv_heads, 256});
            if (quantized) {
                pool_spec.planes.push_back({DType::FP16, head_dim / quant_group, kv_heads, 256});
                pool_spec.planes.push_back({DType::FP16, head_dim / quant_group, kv_heads, 256});
            }
        }
    }
    PagedKVCacheLayout layout{
        .pool        = plan_paged_kv_pool(builder, pool_spec),
        .layers      = layers,
        .max_context = capacity,
        .kv_heads    = kv_heads,
        .head_dim    = head_dim,
        .dtype       = dtype,
        .quant_group = quant_group,
        .kvarn_k_bits = kvarn_k_bits,
        .kvarn_v_bits = kvarn_v_bits,
    };
    if (host_page_groups != 0) {
        for (std::uint32_t layer = 0; layer < layers; ++layer) {
            for (std::uint32_t side = 0; side < 2; ++side) {
                const LayoutRegion& region = layout.pool.planes[layer * 4U + side].storage.region;
                const std::size_t slab     = region.bytes / physical_page_groups;
                const std::size_t tail     = slab * host_page_groups;
                const std::size_t start    = region.offset + region.bytes - tail;
                if (region.bytes % physical_page_groups != 0 || start % kHostTierGranule != 0 ||
                    tail % kHostTierGranule != 0) {
                    throw std::logic_error("KV host tier tail of layer " + std::to_string(layer) + " plane " +
                                           std::to_string(side) + " is not granule-aligned (start " +
                                           std::to_string(start) + ", bytes " + std::to_string(tail) + ")");
                }
                host_ranges->push_back(LayoutRegion{start, tail, kHostTierGranule});
            }
        }
    }
    if (is_kvarn) {
        const bool k4v4_fp8 = kvarn_k_bits == 4 && kvarn_v_bits == 4 &&
                              starlight::runtime::tp2::Budget::kvarn_k4v4_fp8_on();
        const std::int32_t kScalesPerTile = k4v4_fp8 ? 972 : 1152;
        layout.kvarn_scales = builder.add_tensor(
            k4v4_fp8 ? DType::U8 : DType::FP16,
            {static_cast<std::int32_t>(layers), kv_heads, static_cast<std::int32_t>(physical_page_groups),
             kScalesPerTile},
            256, "KVarN per-tile scales");
    }
    return layout;
}

}

DecoderStateLayout plan_decoder_state(LayoutBuilder& builder, const DecoderStateSpec& spec) {
    DecoderStateLayout layout;
    layout.text_kv = plan_cache(builder, spec.full_attention_layers, spec.capacity, spec.kv_heads,
                                spec.attention_head_dim, spec.kv_dtype, spec.kv_quant_group,
                                spec.kv_table_rows, spec.text_physical_page_groups,
                                spec.kvarn_k_bits, spec.kvarn_v_bits, spec.text_host_page_groups,
                                &layout.text_host_ranges);
    if (spec.enable_mtp) {
        layout.mtp_kv = plan_cache(builder, spec.mtp_layers, spec.capacity,
                                   spec.mtp_kv_heads != 0 ? spec.mtp_kv_heads : spec.kv_heads,
                                   spec.attention_head_dim, spec.kv_dtype, spec.kv_quant_group,
                                   spec.kv_table_rows, spec.mtp_physical_page_groups,
                                   spec.kvarn_k_bits, spec.kvarn_v_bits);
    }
    layout.linear_attention = plan_linear_attention_state_pool(builder, spec.linear_attention);
    return layout;
}

PagedKVCache::PagedKVCache(DeviceSpan backing, const PagedKVCacheLayout& layout)
    : pool_(backing, layout.pool), layers_(layout.layers), max_context_(layout.max_context),
      kv_heads_(layout.kv_heads), head_dim_(layout.head_dim), dtype_(layout.dtype),
      quant_group_(layout.quant_group), kvarn_k_bits_(layout.kvarn_k_bits),
      kvarn_v_bits_(layout.kvarn_v_bits) {
    if (layout.kvarn_scales) { kvarn_scales_ = layout.kvarn_scales->bind(backing); }
}

PagedKVCacheView::PagedKVCacheView(const PagedKVCache& cache, Tensor block_table,
                                   const PagedKVAllocation* allocation) noexcept
    : cache_(&cache), block_table_(block_table), allocation_(allocation) {}

std::uint32_t PagedKVCacheView::max_context() const noexcept {
    return cache_ == nullptr ? 0 : cache_->max_context();
}

PagedKVLayerView PagedKVCacheView::layer_view(std::uint32_t layer) const {
    if (cache_ == nullptr) { throw std::logic_error("Paged KV execution view is empty"); }
    if (allocation_ != nullptr && !allocation_->valid()) {
        throw std::logic_error(
            "Paged KV execution view outlives its allocation (released or moved-from); "
            "storage holding the allocation moved or the allocation was released");
    }
    auto v = cache_->layer_view(layer, block_table_);
    v.host_block_table = allocation_ != nullptr ? allocation_->page_ids().data() : nullptr;
    return v;
}

PagedKVCacheView PagedKVCache::execution_view(const PagedKVAllocation& allocation) const {
    if (!allocation.belongs_to(pool_)) {
        throw std::invalid_argument("Paged KV allocation belongs to another cache pool");
    }
    return PagedKVCacheView(*this, allocation.block_table(), &allocation);
}

PagedKVLayerView PagedKVCache::layer_view(std::uint32_t layer, Tensor block_table) const {
    if (layer >= layers_) { throw std::out_of_range("Paged KV layer is out of range"); }
    const bool quantized =
        dtype_ == DType::I8 || dtype_ == DType::I4 || dtype_ == DType::NVFP4_G16;
    const bool is_kvarn  = dtype_ == DType::KVARN_K4V2;
    const std::size_t stride = quantized ? 4ULL : 2ULL;
    const std::size_t base   = static_cast<std::size_t>(layer) * stride;
    return PagedKVLayerView{
        .k_pages             = pool_.plane(base),
        .v_pages             = pool_.plane(base + 1),
        .k_scale_pages       = quantized ? pool_.plane(base + 2) : Tensor(),
        .v_scale_pages       = quantized ? pool_.plane(base + 3) : Tensor(),
        .kvarn_scale_pages   = is_kvarn ? kvarn_scales_ : Tensor(),
        .kvarn_k_bits        = kvarn_k_bits_,
        .kvarn_v_bits        = kvarn_v_bits_,
        .block_table         = block_table,
        .head_dim            = head_dim_,
        .num_kv_heads        = kv_heads_,
        .dtype               = dtype_,
        .quant_group         = quant_group_,
        .kvarn_layer         = static_cast<std::int32_t>(layer),
    };
}

PagedKVBatchLayerView PagedKVCache::batch_layer_view(std::uint32_t layer) const {
    if (layer >= layers_) { throw std::out_of_range("Paged KV layer is out of range"); }
    const bool quantized =
        dtype_ == DType::I8 || dtype_ == DType::I4 || dtype_ == DType::NVFP4_G16;
    const bool is_kvarn  = dtype_ == DType::KVARN_K4V2;
    const std::size_t stride = quantized ? 4ULL : 2ULL;
    const std::size_t base   = static_cast<std::size_t>(layer) * stride;
    return PagedKVBatchLayerView{
        .k_pages             = pool_.plane(base),
        .v_pages             = pool_.plane(base + 1),
        .k_scale_pages       = quantized ? pool_.plane(base + 2) : Tensor(),
        .v_scale_pages       = quantized ? pool_.plane(base + 3) : Tensor(),
        .kvarn_scale_pages   = is_kvarn ? kvarn_scales_ : Tensor(),
        .kvarn_k_bits        = kvarn_k_bits_,
        .kvarn_v_bits        = kvarn_v_bits_,
        .block_tables        = pool_.block_tables(),
        .head_dim            = head_dim_,
        .num_kv_heads        = kv_heads_,
        .dtype               = dtype_,
        .quant_group         = quant_group_,
        .kvarn_layer         = static_cast<std::int32_t>(layer),
    };
}

std::size_t DecoderStateLayout::kv_payload_bytes() const noexcept {
    return text_kv.payload_bytes() + (mtp_kv ? mtp_kv->payload_bytes() : 0);
}

DecoderState::DecoderState(DeviceSpan backing, const DecoderStateLayout& layout)
    : text_kv(backing, layout.text_kv), linear_attention(backing, layout.linear_attention) {
    if (layout.mtp_kv) { mtp_kv.emplace(backing, *layout.mtp_kv); }
}

PagedKVCache* DecoderState::mtp_cache() noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

const PagedKVCache* DecoderState::mtp_cache() const noexcept { return mtp_kv ? &*mtp_kv : nullptr; }

}
