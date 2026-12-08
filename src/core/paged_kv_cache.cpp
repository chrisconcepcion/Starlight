#include <cstdio>
#include "core/gpu_runtime.h"
#include "core/buffer_refusal.h"
#include "core/paged_kv_cache.h"

#include "core/device.h"

#include <algorithm>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

namespace starlight {
namespace {

std::int32_t checked_i32(std::uint32_t value, const char* label) {
    if (value == 0 ||
        value > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(std::string(label) + " must fit positive int32");
    }
    return static_cast<std::int32_t>(value);
}

std::uint32_t pages_for_tokens(std::uint32_t tokens) noexcept {
    if (tokens == 0) { return 0; }
    return 1U + (tokens - 1U) / static_cast<std::uint32_t>(kPagedKVPageSize);
}

void validate_distinct_pools(std::span<const PagedKVReservation> reservations) {
    for (std::size_t i = 0; i < reservations.size(); ++i) {
        if (reservations[i].pool == nullptr || reservations[i].page_entitlement == 0) {
            throw std::invalid_argument("Paged KV reservation must name a pool and pages");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (reservations[i].pool == reservations[j].pool) {
                throw std::invalid_argument("Paged KV bundle contains the same pool twice");
            }
        }
    }
}

}

PagedKVPoolLayout plan_paged_kv_pool(LayoutBuilder& builder, const PagedKVPoolSpec& spec) {
    const std::int32_t physical_pages = checked_i32(spec.page_group_count, "Paged KV page count");
    const std::int32_t logical_pages =
        checked_i32(spec.logical_page_capacity, "Paged KV logical page capacity");
    if (spec.table_rows <= 0) {
        throw std::invalid_argument("Paged KV table row count must be positive");
    }
    if (spec.planes.empty()) { throw std::invalid_argument("Paged KV pool must contain planes"); }

    PagedKVPoolLayout layout;
    layout.spec = spec;
    layout.planes.reserve(spec.planes.size());
    for (std::size_t index = 0; index < spec.planes.size(); ++index) {
        const PagedKVPlaneSpec& plane = spec.planes[index];
        if (plane.leading_extent <= 0 || plane.head_extent <= 0) {
            throw std::invalid_argument("Paged KV plane extents must be positive");
        }
        const std::string label = "Paged KV plane " + std::to_string(index);
        PagedKVPlaneLayout planned;
        planned.spec = plane;
        if (spec.plane_order == PagedKVPlaneOrder::PageMajor) {
            planned.storage = builder.add_tensor(
                plane.dtype,
                {plane.leading_extent, kPagedKVPageSize, plane.head_extent, physical_pages},
                plane.alignment, label);
        } else {
            planned.storage = builder.add_tensor(
                plane.dtype,
                {plane.leading_extent, kPagedKVPageSize, physical_pages, plane.head_extent},
                plane.alignment, label);
        }
        layout.planes.push_back(planned);
    }
    layout.block_tables = builder.add_tensor(DType::I32, {logical_pages, spec.table_rows}, 256,
                                             "Paged KV block tables");
    return layout;
}

std::size_t PagedKVPoolLayout::payload_bytes() const noexcept {
    std::size_t total = 0;
    for (const PagedKVPlaneLayout& plane : planes) { total += plane.storage.region.bytes; }
    return total;
}

std::size_t PagedKVPoolLayout::metadata_bytes() const noexcept { return block_tables.region.bytes; }

std::size_t PagedKVPoolLayout::layer_payload_bytes(std::size_t layer,
                                                   std::size_t layer_count) const {
    if (planes.empty() || layer_count == 0 || planes.size() % layer_count != 0 ||
        layer >= layer_count) {
        throw std::out_of_range("Paged KV layer payload is out of range");
    }
    const std::size_t planes_per_layer = planes.size() / layer_count;
    const std::size_t first = layer * planes_per_layer;
    const std::size_t base = planes[first].storage.region.offset;
    std::size_t end = base;
    for (std::size_t index = first; index < first + planes_per_layer; ++index) {
        end = std::max(end, planes[index].storage.region.offset +
                              planes[index].storage.region.bytes);
    }
    return end - base;
}

PagedKVPool::PagedKVPool(DeviceSpan backing, const PagedKVPoolLayout& layout)
    : spec_(layout.spec), block_tables_(layout.block_tables.bind(backing)),
      row_in_use_(static_cast<std::size_t>(layout.spec.table_rows), false) {
    if (layout.planes.size() != spec_.planes.size() || layout.planes.empty()) {
        throw std::invalid_argument("Paged KV layout plane inventory is inconsistent");
    }
    if (block_tables_.dtype != DType::I32 ||
        block_tables_.ne[0] !=
            checked_i32(spec_.logical_page_capacity, "Paged KV logical page capacity") ||
        block_tables_.ne[1] != spec_.table_rows) {
        throw std::logic_error("Paged KV block-table layout is inconsistent");
    }

    planes_.reserve(layout.planes.size());
    for (std::size_t index = 0; index < layout.planes.size(); ++index) {
        const PagedKVPlaneLayout& plane = layout.planes[index];
        if (plane.spec.dtype != spec_.planes[index].dtype ||
            plane.spec.leading_extent != spec_.planes[index].leading_extent ||
            plane.spec.head_extent != spec_.planes[index].head_extent) {
            throw std::logic_error("Paged KV plane layout does not match its spec");
        }
        planes_.push_back(plane.storage.bind(backing));
    }

    free_page_ids_.reserve(spec_.page_group_count);
    for (std::uint32_t page = 0; page < spec_.page_group_count; ++page) {
        free_page_ids_.push_back(static_cast<std::int32_t>(page));
    }
}

PagedKVPool::PagedKVPool(std::span<const DeviceSpan> layer_backings, DeviceSpan metadata,
                         DeviceSpan suffix_metadata, const PagedKVPoolLayout& layout)
    : spec_(layout.spec), row_in_use_(static_cast<std::size_t>(layout.spec.table_rows), false) {
    if (layout.planes.size() != spec_.planes.size() || layout.planes.empty() ||
        layer_backings.empty() || layout.planes.size() % layer_backings.size() != 0) {
        throw std::invalid_argument("split Paged KV layout plane inventory is inconsistent");
    }
    if (metadata.data == nullptr || metadata.bytes != layout.block_tables.region.bytes ||
        layout.block_tables.dtype != DType::I32) {
        throw std::invalid_argument("split Paged KV metadata backing is inconsistent");
    }
    block_tables_ = Tensor(metadata.data, DType::I32,
                           {static_cast<std::int32_t>(spec_.logical_page_capacity),
                            spec_.table_rows});
    if (suffix_metadata.data != nullptr) {
        if (suffix_metadata.bytes != layout.block_tables.region.bytes) {
            throw std::invalid_argument("split Paged KV suffix metadata backing is inconsistent");
        }
        suffix_block_tables_ = Tensor(suffix_metadata.data, DType::I32,
                                      {static_cast<std::int32_t>(spec_.logical_page_capacity),
                                       spec_.table_rows});
    }

    const std::size_t planes_per_layer = layout.planes.size() / layer_backings.size();
    planes_.reserve(layout.planes.size());
    for (std::size_t index = 0; index < layout.planes.size(); ++index) {
        const PagedKVPlaneLayout& plane = layout.planes[index];
        if (plane.spec.dtype != spec_.planes[index].dtype ||
            plane.spec.leading_extent != spec_.planes[index].leading_extent ||
            plane.spec.head_extent != spec_.planes[index].head_extent) {
            throw std::logic_error("Paged KV split plane layout does not match its spec");
        }
        const std::size_t layer = index / planes_per_layer;
        const std::size_t base = layout.planes[layer * planes_per_layer].storage.region.offset;
        LayoutRegion region = plane.storage.region;
        if (region.offset < base) { throw std::logic_error("Paged KV split layer offset underflow"); }
        region.offset -= base;
        TensorRegion local{region, plane.storage.dtype, plane.storage.shape};
        planes_.push_back(local.bind(layer_backings[layer]));
    }

    free_page_ids_.reserve(spec_.page_group_count);
    for (std::uint32_t i = spec_.page_group_count; i > 0; --i) {
        free_page_ids_.push_back(static_cast<std::int32_t>(i - 1));
    }
}

std::uint32_t PagedKVPool::page_group_count() const noexcept { return spec_.page_group_count; }

std::uint32_t PagedKVPool::logical_page_capacity() const noexcept {
    return spec_.logical_page_capacity;
}

std::int32_t PagedKVPool::table_row_count() const noexcept { return spec_.table_rows; }

std::size_t PagedKVPool::plane_count() const noexcept { return planes_.size(); }

const Tensor& PagedKVPool::plane(std::size_t index) const { return planes_.at(index); }

const Tensor& PagedKVPool::block_tables() const noexcept { return block_tables_; }

Tensor PagedKVPool::block_table_row(std::int32_t row) const {
    if (row < 0 || row >= table_row_count()) {
        throw std::out_of_range("Paged KV block-table row out of range");
    }
    return block_tables_.slice(1, row, 1).view(
        {static_cast<std::int32_t>(logical_page_capacity())});
}

std::uint32_t PagedKVPool::entitled_pages() const noexcept { return entitled_pages_; }

std::uint32_t PagedKVPool::mapped_pages() const noexcept { return mapped_pages_; }

std::uint32_t PagedKVPool::free_pages() const noexcept {
    return static_cast<std::uint32_t>(free_page_ids_.size());
}

bool PagedKVPool::can_reserve(std::uint32_t page_entitlement) const noexcept {
    return page_entitlement != 0 && page_entitlement <= logical_page_capacity() &&
           page_entitlement <= page_group_count() - entitled_pages_;
}

bool PagedKVPool::can_replace_entitlement(std::uint32_t old_pages,
                                          std::uint32_t new_pages) const noexcept {
    return old_pages <= entitled_pages_ && new_pages <= logical_page_capacity() &&
           new_pages <= page_group_count() - (entitled_pages_ - old_pages);
}

PagedKVAllocation PagedKVPool::reserve(std::uint32_t page_entitlement) {
    if (!can_reserve(page_entitlement)) {
        const std::uint64_t free_groups =
            static_cast<std::uint64_t>(page_group_count()) - entitled_pages_;
        throw BufferRefusal(
            "kv_pool.reserve", page_entitlement, free_groups,
            (static_cast<std::uint64_t>(logical_page_capacity()) << 32U) |
                static_cast<std::uint32_t>(spec_.table_rows));
    }
    PagedKVAllocation allocation(*this, page_entitlement);
    add_entitlement(page_entitlement);
    return allocation;
}

void PagedKVPool::zero_pages(std::span<const std::int32_t> page_ids, GpuStream stream) {
    if (page_ids.empty()) { return; }

    std::vector<std::int32_t> sorted(page_ids.begin(), page_ids.end());
    std::sort(sorted.begin(), sorted.end());
    if (sorted.front() < 0 || sorted.back() >= static_cast<std::int32_t>(page_group_count())) {
        throw std::out_of_range("Paged KV physical page is out of range");
    }
    if (std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end()) {
        throw std::invalid_argument("Paged KV physical pages must be distinct");
    }

    const auto zero_run = [&](std::int32_t first, std::int32_t count) {
        for (const Tensor& plane : planes_) {
            auto* base = static_cast<unsigned char*>(plane.data);
            if (spec_.plane_order == PagedKVPlaneOrder::PageMajor) {
                STARLIGHT_GPU_CHECK(gpu_memset_async(base + static_cast<std::int64_t>(first) * plane.nb[3], 0,
                                           static_cast<std::size_t>(count) * plane.nb[3], stream));
            } else {
                STARLIGHT_GPU_CHECK(gpu_memset2d_async(base + static_cast<std::int64_t>(first) * plane.nb[2],
                                             plane.nb[3], 0,
                                             static_cast<std::size_t>(count) * plane.nb[2],
                                             static_cast<std::size_t>(plane.ne[3]), stream));
            }
        }
    };

    std::size_t begin = 0;
    while (begin < sorted.size()) {
        std::size_t end = begin + 1;
        while (end < sorted.size() && sorted[end] == sorted[end - 1] + 1) { ++end; }
        zero_run(sorted[begin], static_cast<std::int32_t>(end - begin));
        begin = end;
    }
}

PagedKVPool::HostPageLayout PagedKVPool::host_page_layout() const {
    if (spec_.plane_order != PagedKVPlaneOrder::PageMajor) {
        throw std::invalid_argument("Paged KV host mirror supports PageMajor pools only");
    }
    HostPageLayout out;
    out.plane_page_bytes.reserve(planes_.size());
    for (const Tensor& plane : planes_) {
        const std::size_t page_bytes = static_cast<std::size_t>(plane.nb[3]);
        out.plane_page_bytes.push_back(page_bytes);
        out.page_stride += page_bytes;
    }
    if (out.page_stride == 0) {
        throw std::invalid_argument("Paged KV pool has empty planes");
    }
    return out;
}

void PagedKVPool::copy_pages_to_host(std::span<const std::int32_t> page_ids, std::byte* host_base,
                                     const HostPageLayout& layout, GpuStream stream) const {
    if (page_ids.empty()) { return; }
    if (layout.plane_page_bytes.size() != planes_.size()) {
        throw std::invalid_argument("Paged KV host page layout does not match the pool planes");
    }
    for (std::size_t k = 0; k < page_ids.size(); ++k) {
        const std::int32_t page = page_ids[k];
        if (page < 0 || page >= static_cast<std::int32_t>(page_group_count())) {
            throw std::out_of_range("Paged KV physical page is out of range");
        }
        std::size_t plane_offset = 0;
        for (std::size_t i = 0; i < planes_.size(); ++i) {
            const std::size_t page_bytes = layout.plane_page_bytes[i];
            if (page_bytes != 0) {
                STARLIGHT_GPU_CHECK(gpu_memcpy_async(host_base + k * layout.page_stride + plane_offset,
                                           static_cast<const unsigned char*>(planes_[i].data) +
                                               static_cast<std::int64_t>(page) * planes_[i].nb[3],
                                           page_bytes, GpuMemcpyDeviceToHost, stream));
            }
            plane_offset += page_bytes;
        }
    }
}

void PagedKVPool::copy_pages_from_host(std::span<const std::int32_t> page_ids,
                                       const std::byte* host_base, const HostPageLayout& layout,
                                       GpuStream stream) {
    if (page_ids.empty()) { return; }
    if (layout.plane_page_bytes.size() != planes_.size()) {
        throw std::invalid_argument("Paged KV host page layout does not match the pool planes");
    }
    for (std::size_t k = 0; k < page_ids.size(); ++k) {
        const std::int32_t page = page_ids[k];
        if (page < 0 || page >= static_cast<std::int32_t>(page_group_count())) {
            throw std::out_of_range("Paged KV physical page is out of range");
        }
        std::size_t plane_offset = 0;
        for (std::size_t i = 0; i < planes_.size(); ++i) {
            const std::size_t page_bytes = layout.plane_page_bytes[i];
            if (page_bytes != 0) {
                STARLIGHT_GPU_CHECK(gpu_memcpy_async(static_cast<unsigned char*>(planes_[i].data) +
                                               static_cast<std::int64_t>(page) * planes_[i].nb[3],
                                           host_base + k * layout.page_stride + plane_offset,
                                           page_bytes, GpuMemcpyHostToDevice, stream));
            }
            plane_offset += page_bytes;
        }
    }
}

std::vector<std::int32_t> PagedKVPool::take_pages(std::uint32_t count,
                                                  std::int32_t preferred_first) {
    if (count == 0) { return {}; }
    if (count > free_page_ids_.size()) {
        throw std::logic_error("Paged KV entitlement could not be materialized");
    }

    const auto run_at = [&](std::size_t begin) {
        if (begin + count > free_page_ids_.size()) { return false; }
        for (std::uint32_t offset = 1; offset < count; ++offset) {
            if (free_page_ids_[begin + offset] !=
                free_page_ids_[begin] + static_cast<std::int32_t>(offset)) {
                return false;
            }
        }
        return true;
    };

    std::size_t selected = free_page_ids_.size();
    if (preferred_first >= 0) {
        const auto it =
            std::lower_bound(free_page_ids_.begin(), free_page_ids_.end(), preferred_first);
        if (it != free_page_ids_.end() && *it == preferred_first) {
            const auto begin = static_cast<std::size_t>(it - free_page_ids_.begin());
            if (run_at(begin)) { selected = begin; }
        }
    }
    if (selected == free_page_ids_.size()) {
        for (std::size_t begin = 0; begin + count <= free_page_ids_.size(); ++begin) {
            if (run_at(begin)) {
                selected = begin;
                break;
            }
        }
    }

    std::vector<std::int32_t> out;
    out.reserve(count);
    if (selected != free_page_ids_.size()) {
        const auto first = free_page_ids_.begin() + static_cast<std::ptrdiff_t>(selected);
        const auto last  = first + static_cast<std::ptrdiff_t>(count);
        out.insert(out.end(), first, last);
        free_page_ids_.erase(first, last);
    } else {
        const auto last = free_page_ids_.begin() + static_cast<std::ptrdiff_t>(count);
        out.insert(out.end(), free_page_ids_.begin(), last);
        free_page_ids_.erase(free_page_ids_.begin(), last);
    }
    mapped_pages_ += count;
    return out;
}

void PagedKVPool::return_pages(std::span<const std::int32_t> pages) noexcept {
    if (pages.empty()) { return; }
    if (std::getenv("STARLIGHT_KVARN_TRACE") != nullptr) {
        std::string ids;
        for (std::size_t i = 0; i < pages.size(); ++i) {
            ids += (i ? "," : "") + std::to_string(pages[i]);
            if (std::find(free_page_ids_.begin(), free_page_ids_.end(), pages[i]) !=
                free_page_ids_.end()) {
                ids += "(DUP!)";
            }
        }
        std::fprintf(stderr, "[KVALLOC] return_pages n=%zu ids=[%s]\n", pages.size(),
                     ids.c_str());
    }
    free_page_ids_.insert(free_page_ids_.end(), pages.begin(), pages.end());
    std::sort(free_page_ids_.begin(), free_page_ids_.end());
    mapped_pages_ -= static_cast<std::uint32_t>(pages.size());
}

void PagedKVPool::add_entitlement(std::uint32_t pages) noexcept { entitled_pages_ += pages; }

void PagedKVPool::replace_entitlement(std::uint32_t old_pages, std::uint32_t new_pages) noexcept {
    entitled_pages_ = entitled_pages_ - old_pages + new_pages;
}

void PagedKVPool::acquire_row(std::int32_t row) {
    if (row < 0 || row >= table_row_count()) {
        throw std::out_of_range("Paged KV block-table row out of range");
    }
    if (row_in_use_[static_cast<std::size_t>(row)]) {
        throw std::logic_error("Paged KV block-table row is already bound");
    }
    row_in_use_[static_cast<std::size_t>(row)] = true;
}

void PagedKVPool::release_row(std::int32_t row) noexcept {
    row_in_use_[static_cast<std::size_t>(row)] = false;
}

PagedKVAllocation::PagedKVAllocation(PagedKVPool& pool, std::uint32_t page_entitlement)
    : pool_(&pool), page_entitlement_(page_entitlement) {
    page_ids_.reserve(page_entitlement);
}

PagedKVAllocation::~PagedKVAllocation() { release(); }

PagedKVAllocation::PagedKVAllocation(PagedKVAllocation&& other) noexcept
    : pool_(other.pool_), page_ids_(std::move(other.page_ids_)),
      page_entitlement_(other.page_entitlement_), bound_row_(other.bound_row_) {
    if (std::getenv("STARLIGHT_KVARN_MOVE_DBG") != nullptr) {
        std::fprintf(stderr,
                     "[KVMOVE] move-ctor this=%p from=%p mapped=%u bound_row=%d\n",
                     static_cast<const void*>(this), static_cast<const void*>(&other),
                     static_cast<unsigned>(page_ids_.size()), bound_row_);
    }
    other.pool_             = nullptr;
    other.page_entitlement_ = 0;
    other.bound_row_        = -1;
}

PagedKVAllocation& PagedKVAllocation::operator=(PagedKVAllocation&& other) noexcept {
    if (this == &other) { return *this; }
    if (std::getenv("STARLIGHT_KVARN_MOVE_DBG") != nullptr) {
        std::fprintf(stderr, "[KVMOVE] move-assign this=%p from=%p mapped=%u bound_row=%d\n",
                     static_cast<const void*>(this), static_cast<const void*>(&other),
                     static_cast<unsigned>(other.page_ids_.size()), other.bound_row_);
    }
    release();
    pool_                   = other.pool_;
    page_ids_               = std::move(other.page_ids_);
    page_entitlement_       = other.page_entitlement_;
    bound_row_              = other.bound_row_;
    other.pool_             = nullptr;
    other.page_entitlement_ = 0;
    other.bound_row_        = -1;
    return *this;
}

bool PagedKVAllocation::valid() const noexcept { return pool_ != nullptr; }

std::uint32_t PagedKVAllocation::page_entitlement() const noexcept { return page_entitlement_; }

std::uint32_t PagedKVAllocation::mapped_page_count() const noexcept {
    return static_cast<std::uint32_t>(page_ids_.size());
}

std::uint32_t PagedKVAllocation::mapped_token_capacity() const noexcept {
    return mapped_page_count() * static_cast<std::uint32_t>(kPagedKVPageSize);
}

std::int32_t PagedKVAllocation::bound_row() const noexcept { return bound_row_; }


std::span<const std::int32_t> PagedKVAllocation::page_ids() const noexcept { return page_ids_; }

bool PagedKVAllocation::belongs_to(const PagedKVPool& pool) const noexcept {
    return pool_ == &pool;
}

void PagedKVAllocation::set_page_entitlement(std::uint32_t pages) {
    if (!valid() || pages < mapped_page_count()) {
        throw std::invalid_argument("Paged KV entitlement is smaller than mapped pages");
    }
    if (!pool_->can_replace_entitlement(page_entitlement_, pages)) {
        const std::uint64_t free_after_release =
            static_cast<std::uint64_t>(pool_->page_group_count()) -
            (pool_->entitled_pages_ - page_entitlement_);
        throw BufferRefusal(
            "kv_pool.replace_entitlement", pages, free_after_release,
            (static_cast<std::uint64_t>(pool_->logical_page_capacity()) << 32U) |
                static_cast<std::uint32_t>(pool_->spec_.table_rows));
    }
    page_ids_.reserve(pages);
    pool_->replace_entitlement(page_entitlement_, pages);
    page_entitlement_ = pages;
}

void PagedKVAllocation::cancel_unmapped_entitlement() noexcept {
    if (!valid()) { return; }
    const std::uint32_t mapped = mapped_page_count();
    pool_->replace_entitlement(page_entitlement_, mapped);
    page_entitlement_ = mapped;
}

void PagedKVAllocation::materialize_pages(std::uint32_t pages, GpuStream stream) {
    if (!valid() || pages < mapped_page_count() || pages > page_entitlement_) {
        throw std::invalid_argument("Paged KV materialize extent is outside entitlement");
    }
    const std::uint32_t old_count = mapped_page_count();
    const std::uint32_t count     = pages - old_count;
    if (count == 0) { return; }
    const std::int32_t preferred =
        page_ids_.empty() ? -1 : static_cast<std::int32_t>(page_ids_.back() + 1);
    std::vector<std::int32_t> acquired = pool_->take_pages(count, preferred);
    if (std::getenv("STARLIGHT_KVARN_TRACE") != nullptr) {
        std::string ids;
        for (std::size_t i = 0; i < acquired.size(); ++i) {
            ids += (i ? "," : "") + std::to_string(acquired[i]);
        }
        std::fprintf(stderr, "[KVALLOC] materialize preferred=%d count=%u mapped=%u ids=[%s]\n",
                     preferred, count, static_cast<unsigned>(old_count), ids.c_str());
    }
    page_ids_.insert(page_ids_.end(), acquired.begin(), acquired.end());
    if (bound_row_ >= 0) { publish_range(old_count, count, stream); }
}

void PagedKVAllocation::materialize_tokens(std::uint32_t tokens, GpuStream stream) {
    materialize_pages(pages_for_tokens(tokens), stream);
}

void PagedKVAllocation::trim_pages(std::uint32_t pages) {
    if (std::getenv("STARLIGHT_KVARN_TRACE") != nullptr) {
        std::fprintf(stderr, "[KVALLOC] trim to=%u (mapped was=%u)\n", pages,
                     static_cast<unsigned>(mapped_page_count()));
    }
    if (!valid()) { throw std::logic_error("Cannot trim an empty Paged KV allocation"); }
    if (pages > mapped_page_count()) {
        throw std::invalid_argument("Paged KV trim extent exceeds mapped pages");
    }
    if (pages == mapped_page_count()) { return; }
    pool_->return_pages(std::span<const std::int32_t>(
        page_ids_.data() + pages, static_cast<std::size_t>(mapped_page_count() - pages)));
    page_ids_.resize(pages);
}

void PagedKVAllocation::trim_tokens(std::uint32_t tokens) { trim_pages(pages_for_tokens(tokens)); }

void PagedKVAllocation::bind_row(std::int32_t row, GpuStream stream) {
    if (!valid()) { throw std::logic_error("Cannot bind an empty Paged KV allocation"); }
    if (bound_row_ >= 0) { throw std::logic_error("Paged KV allocation is already bound"); }
    pool_->acquire_row(row);
    bound_row_ = row;
    publish_mapping(stream);
}

void PagedKVAllocation::publish_mapping(GpuStream stream) const {
    if (bound_row_ < 0) { throw std::logic_error("Paged KV allocation is not bound"); }
    publish_range(0, mapped_page_count(), stream);
}

void PagedKVAllocation::publish_range(std::uint32_t first_page, std::uint32_t page_count,
                                      GpuStream stream) const {
    if (page_count == 0) { return; }
    Tensor row         = pool_->block_table_row(bound_row_);
    auto* destination  = static_cast<std::int32_t*>(row.data) + first_page;
    const auto* source = page_ids_.data() + first_page;
    STARLIGHT_GPU_CHECK(gpu_memcpy_async(destination, source,
                               static_cast<std::size_t>(page_count) * sizeof(std::int32_t),
                               GpuMemcpyHostToDevice, stream));
}

void PagedKVAllocation::unbind_row() noexcept {
    if (bound_row_ < 0) { return; }
    pool_->release_row(bound_row_);
    bound_row_ = -1;
}

Tensor PagedKVAllocation::block_table() const {
    if (bound_row_ < 0) { throw std::logic_error("Paged KV allocation is not bound"); }
    return pool_->block_table_row(bound_row_);
}

void PagedKVAllocation::release() noexcept {
    if (!valid()) { return; }
    unbind_row();
    pool_->return_pages(page_ids_);
    pool_->replace_entitlement(page_entitlement_, 0);
    page_ids_.clear();
    page_entitlement_ = 0;
    pool_             = nullptr;
}

std::vector<PagedKVAllocation>
reserve_paged_kv_bundle(std::span<const PagedKVReservation> reservations) {
    validate_distinct_pools(reservations);
    for (const PagedKVReservation& reservation : reservations) {
        if (!reservation.pool->can_reserve(reservation.page_entitlement)) {
            const PagedKVPool& pool = *reservation.pool;
            const std::uint64_t free_groups =
                static_cast<std::uint64_t>(pool.page_group_count()) -
                pool.entitled_pages();
            throw BufferRefusal(
                "kv_pool.reserve", reservation.page_entitlement, free_groups,
                (static_cast<std::uint64_t>(pool.logical_page_capacity()) << 32U) |
                    static_cast<std::uint32_t>(pool.table_row_count()));
        }
    }

    std::vector<PagedKVAllocation> allocations;
    allocations.reserve(reservations.size());
    for (const PagedKVReservation& reservation : reservations) {
        allocations.push_back(reservation.pool->reserve(reservation.page_entitlement));
    }
    return allocations;
}

void resize_paged_kv_bundle(std::span<const PagedKVResize> changes) {
    for (std::size_t i = 0; i < changes.size(); ++i) {
        const PagedKVResize& change = changes[i];
        if (change.allocation == nullptr || !change.allocation->valid()) {
            throw std::invalid_argument("Paged KV resize must name a live allocation");
        }
        if (change.mapped_pages > change.allocation->mapped_page_count() ||
            change.mapped_pages > change.page_entitlement) {
            throw std::invalid_argument("Paged KV resize extents are inconsistent");
        }
        for (std::size_t j = 0; j < i; ++j) {
            if (change.allocation == changes[j].allocation ||
                change.allocation->pool_ == changes[j].allocation->pool_) {
                throw std::invalid_argument("Paged KV resize contains the same pool twice");
            }
        }
        if (!change.allocation->pool_->can_replace_entitlement(change.allocation->page_entitlement_,
                                                               change.page_entitlement)) {
            const PagedKVPool& pool = *change.allocation->pool_;
            const std::uint64_t free_after_release =
                static_cast<std::uint64_t>(pool.page_group_count()) -
                (pool.entitled_pages_ - change.allocation->page_entitlement_);
            throw BufferRefusal(
                "kv_pool.replace_entitlement", change.page_entitlement, free_after_release,
                (static_cast<std::uint64_t>(pool.logical_page_capacity()) << 32U) |
                    static_cast<std::uint32_t>(pool.spec_.table_rows));
        }
    }
    for (const PagedKVResize& change : changes) {
        change.allocation->page_ids_.reserve(change.page_entitlement);
    }
    for (const PagedKVResize& change : changes) {
        change.allocation->trim_pages(change.mapped_pages);
        change.allocation->set_page_entitlement(change.page_entitlement);
    }
}

}
