#include "core/host_kv_arena.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

#ifdef STARLIGHT_HAS_CUDA
#include <cuda_runtime.h>
#endif

namespace starlight {

namespace {
constexpr std::size_t kMinExtent = 4096;
}

HostKVArena HostKVArena::make_pageable(std::size_t bytes) {
    void* p = std::aligned_alloc(256, ((bytes + 255) / 256) * 256);
    if (p == nullptr) { throw std::bad_alloc(); }
    return HostKVArena(static_cast<std::byte*>(p), ((bytes + 255) / 256) * 256, false);
}

HostKVArena HostKVArena::make_pinned(std::size_t bytes) {
#ifdef STARLIGHT_HAS_CUDA
    void* p = nullptr;
    const cudaError_t e = cudaHostAlloc(&p, bytes, cudaHostAllocDefault);
    if (e != cudaSuccess || p == nullptr) { throw std::bad_alloc(); }
    return HostKVArena(static_cast<std::byte*>(p), bytes, true);
#else
    return make_pageable(bytes);
#endif
}

HostKVArena::HostKVArena(std::byte* base, std::size_t bytes, bool pinned_mem) noexcept
    : base_(base), capacity_(bytes), pinned_mem_(pinned_mem) {
    if (bytes > 0) {
        Extent free_span;
        free_span.offset = 0;
        free_span.bytes  = bytes;
        extents_.push_back(free_span);
    }
}

HostKVArena::HostKVArena(HostKVArena&& other) noexcept { *this = std::move(other); }

HostKVArena& HostKVArena::operator=(HostKVArena&& other) noexcept {
    if (this != &other) {
        this->~HostKVArena();
        base_         = std::exchange(other.base_, nullptr);
        capacity_     = std::exchange(other.capacity_, 0);
        occupied_     = std::exchange(other.occupied_, 0);
        pinned_mem_   = std::exchange(other.pinned_mem_, false);
        clock_        = std::exchange(other.clock_, 0);
        extents_      = std::move(other.extents_);
    }
    return *this;
}

HostKVArena::~HostKVArena() {
    if (base_ == nullptr) { return; }
#ifdef STARLIGHT_HAS_CUDA
    if (pinned_mem_) { cudaFreeHost(base_); return; }
#endif
    std::free(base_);
}

std::list<HostKVArena::Extent>::iterator HostKVArena::find_(std::size_t offset) {
    for (auto it = extents_.begin(); it != extents_.end(); ++it) {
        if (it->offset == offset) { return it; }
    }
    return extents_.end();
}

void HostKVArena::coalesce_() {
    for (auto it = extents_.begin(); it != extents_.end();) {
        auto next = std::next(it);
        if (next != extents_.end() && !it->used && !next->used &&
            it->offset + it->bytes == next->offset) {
            it->bytes += next->bytes;
            extents_.erase(next);
        } else {
            ++it;
        }
    }
}

std::size_t HostKVArena::alloc(std::size_t bytes, std::uint64_t tag) {
    if (bytes == 0) { return npos; }
    bytes = std::max(bytes, kMinExtent);
    for (auto it = extents_.begin(); it != extents_.end(); ++it) {
        if (it->used || it->bytes < bytes) { continue; }
        return carve_(it->offset, bytes, tag);
    }
    return npos;
}

std::size_t HostKVArena::carve_(std::size_t offset, std::size_t bytes, std::uint64_t tag) {
    auto it = find_(offset);
    if (it == extents_.end() || it->used || it->bytes < bytes) {
        throw std::invalid_argument("host_kv_arena: carve of unusable span");
    }
    const std::size_t off = it->offset;
    Extent used;
    used.offset = off;
    used.bytes  = bytes;
    used.tag    = tag;
    used.stamp  = ++clock_;
    used.used   = true;
    if (it->bytes == bytes) {
        *it = used;
    } else {
        Extent tail;
        tail.offset = off + bytes;
        tail.bytes  = it->bytes - bytes;
        extents_.insert(it, used);
        it->offset += bytes;
        it->bytes -= bytes;
    }
    occupied_ += bytes;
    return off;
}

HostKVArena::HostKVPageRunAllocation HostKVArena::allocate_pages(std::size_t page_stride,
                                                    std::uint32_t pages,
                                                    std::uint64_t tag) {
    HostKVPageRunAllocation out;
    out.page_stride = page_stride;
    out.page_count  = pages;
    out.tag         = tag;
    if (pages == 0 || page_stride == 0) { return out; }
    const std::size_t off = alloc(static_cast<std::size_t>(pages) * page_stride, tag);
    if (off == npos) { return out; }
    out.runs.push_back(HostKVPageRun{off, pages});
    return out;
}

HostKVArena::HostKVPageRunAllocation HostKVArena::allocate_multi_pages(std::size_t page_stride,
                                                          std::uint32_t pages,
                                                          std::uint64_t tag) {
    HostKVPageRunAllocation out;
    out.page_stride = page_stride;
    out.page_count  = pages;
    out.tag         = tag;
    if (pages == 0 || page_stride == 0) { return out; }
    const std::size_t run_bytes = page_stride;
    std::uint32_t remaining = pages;
    std::vector<std::size_t> spans;
    for (const auto& e : extents_) {
        if (!e.used && e.bytes >= run_bytes) { spans.push_back(e.offset); }
    }
    std::sort(spans.begin(), spans.end(), [&](std::size_t a, std::size_t b) {
        return find_(a)->bytes > find_(b)->bytes;
    });
    for (const std::size_t span : spans) {
        auto it = find_(span);
        if (it == extents_.end() || it->used || it->bytes < run_bytes) { continue; }
        const std::uint32_t fit = static_cast<std::uint32_t>(
            std::min<std::size_t>(it->bytes / run_bytes, remaining));
        if (fit == 0) { continue; }
        const std::size_t off = carve_(span, static_cast<std::size_t>(fit) * run_bytes, tag);
        out.runs.push_back(HostKVPageRun{off, fit});
        remaining -= fit;
        if (remaining == 0) { break; }
    }
    if (remaining != 0) {
        for (const auto& run : out.runs) { free(run.offset); }
        out.runs.clear();
        out.page_count = 0;
    }
    return out;
}

void HostKVArena::free_pages(const HostKVPageRunAllocation& allocation) {
    for (const auto& run : allocation.runs) { free(run.offset); }
}

std::byte* HostKVArena::page_view(const HostKVPageRunAllocation& allocation,
                                  std::uint32_t page) noexcept {
    return byte_view(allocation, static_cast<std::size_t>(page) * allocation.page_stride);
}

std::byte* HostKVArena::byte_view(const HostKVPageRunAllocation& allocation,
                                  std::size_t byte_index) noexcept {
    std::size_t walked = 0;
    for (const auto& run : allocation.runs) {
        const std::size_t bytes = static_cast<std::size_t>(run.pages) * allocation.page_stride;
        if (byte_index < walked + bytes) {
            return base_ + run.offset + (byte_index - walked);
        }
        walked += bytes;
    }
    return nullptr;
}

void HostKVArena::touch_allocation(const HostKVPageRunAllocation& allocation) noexcept {
    for (const auto& run : allocation.runs) { touch(run.offset); }
}

void HostKVArena::pin_allocation(const HostKVPageRunAllocation& allocation) noexcept {
    for (const auto& run : allocation.runs) { pin(run.offset); }
}

void HostKVArena::unpin_allocation(const HostKVPageRunAllocation& allocation) noexcept {
    for (const auto& run : allocation.runs) { unpin(run.offset); }
}

void HostKVArena::free(std::size_t offset) {
    auto it = find_(offset);
    if (it == extents_.end() || !it->used) {
        throw std::invalid_argument("host_kv_arena: free of unknown extent");
    }
    it->used = false;
    occupied_ -= it->bytes;
    coalesce_();
}

void HostKVArena::touch(std::size_t offset) {
    auto it = find_(offset);
    if (it != extents_.end() && it->used) { it->stamp = ++clock_; }
}

void HostKVArena::pin(std::size_t offset) {
    auto it = find_(offset);
    if (it == extents_.end() || !it->used) {
        throw std::invalid_argument("host_kv_arena: pin of unknown extent");
    }
    it->pinned = true;
}

void HostKVArena::unpin(std::size_t offset) {
    auto it = find_(offset);
    if (it == extents_.end() || !it->used) {
        throw std::invalid_argument("host_kv_arena: unpin of unknown extent");
    }
    it->pinned = false;
}

bool HostKVArena::is_used(std::size_t offset) const {
    for (const auto& e : extents_) {
        if (e.offset == offset) { return e.used; }
    }
    return false;
}

bool HostKVArena::is_pinned(std::size_t offset) const {
    for (const auto& e : extents_) {
        if (e.offset == offset) { return e.used && e.pinned; }
    }
    return false;
}

std::vector<std::uint64_t> HostKVArena::evict_for(std::size_t bytes) {
    std::vector<std::uint64_t> evicted;
    if (free_bytes() >= bytes) { return evicted; }
    std::vector<std::list<Extent>::iterator> cands;
    for (auto it = extents_.begin(); it != extents_.end(); ++it) {
        if (it->used && !it->pinned) { cands.push_back(it); }
    }
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        if (a->bytes != b->bytes) { return a->bytes < b->bytes; }
        return a->stamp < b->stamp;
    });
    for (auto it : cands) {
        if (free_bytes() >= bytes) { break; }
        evicted.push_back(it->tag);
        free(it->offset);
    }
    return evicted;
}

}
