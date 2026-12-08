#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <list>
#include <new>
#include <vector>

namespace starlight {

class HostKVArena {
public:
    static constexpr std::size_t npos = static_cast<std::size_t>(-1);

    static HostKVArena make_pageable(std::size_t bytes);
    static HostKVArena make_pinned(std::size_t bytes);

    HostKVArena(HostKVArena&& other) noexcept;
    HostKVArena& operator=(HostKVArena&& other) noexcept;
    HostKVArena(const HostKVArena&)            = delete;
    HostKVArena& operator=(const HostKVArena&) = delete;
    ~HostKVArena();

    [[nodiscard]] bool pinned() const noexcept { return pinned_mem_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }
    [[nodiscard]] std::size_t occupied() const noexcept { return occupied_; }
    [[nodiscard]] std::size_t free_bytes() const noexcept { return capacity_ - occupied_; }
    [[nodiscard]] std::size_t extent_count() const noexcept { return extents_.size(); }

    [[nodiscard]] std::size_t alloc(std::size_t bytes, std::uint64_t tag);

    void free(std::size_t offset);

    void touch(std::size_t offset);

    void pin(std::size_t offset);
    void unpin(std::size_t offset);
    [[nodiscard]] bool is_pinned(std::size_t offset) const;
    [[nodiscard]] bool is_used(std::size_t offset) const;

    struct HostKVPageRun {
        std::size_t offset = npos;
        std::uint32_t pages = 0;
    };
    struct HostKVPageRunAllocation {
        std::vector<HostKVPageRun> runs;
        std::uint32_t page_count = 0;
        std::size_t page_stride = 0;
        std::uint64_t tag = 0;
        [[nodiscard]] bool valid() const noexcept { return page_count != 0 && !runs.empty(); }
    };

    [[nodiscard]] HostKVPageRunAllocation allocate_pages(std::size_t page_stride,
                                                         std::uint32_t pages,
                                                         std::uint64_t tag);
    [[nodiscard]] HostKVPageRunAllocation allocate_multi_pages(std::size_t page_stride,
                                                               std::uint32_t pages,
                                                               std::uint64_t tag);
    void free_pages(const HostKVPageRunAllocation& allocation);
    [[nodiscard]] std::byte* page_view(const HostKVPageRunAllocation& allocation,
                                       std::uint32_t page) noexcept;
    [[nodiscard]] std::byte* byte_view(const HostKVPageRunAllocation& allocation,
                                       std::size_t byte_index) noexcept;
    template <typename F>
    std::size_t for_each_span(const HostKVPageRunAllocation& allocation,
                              std::size_t byte_index, std::size_t bytes, F&& f) const {
        std::size_t walked = 0;
        std::size_t done   = 0;
        const std::size_t end = byte_index + bytes;
        for (const auto& run : allocation.runs) {
            const std::size_t run_bytes =
                static_cast<std::size_t>(run.pages) * allocation.page_stride;
            const std::size_t s = std::max(byte_index, walked);
            const std::size_t e = std::min(end, walked + run_bytes);
            if (s < e) {
                f(base_ + run.offset + (s - walked), e - s);
                done += e - s;
            }
            walked += run_bytes;
            if (walked >= end) { break; }
        }
        return done;
    }
    void touch_allocation(const HostKVPageRunAllocation& allocation) noexcept;
    void pin_allocation(const HostKVPageRunAllocation& allocation) noexcept;
    void unpin_allocation(const HostKVPageRunAllocation& allocation) noexcept;

    [[nodiscard]] std::vector<std::uint64_t> evict_for(std::size_t bytes);

    [[nodiscard]] std::byte* at(std::size_t offset) noexcept { return base_ + offset; }
    [[nodiscard]] const std::byte* at(std::size_t offset) const noexcept {
        return base_ + offset;
    }

private:
    HostKVArena(std::byte* base, std::size_t bytes, bool pinned_mem) noexcept;

    [[nodiscard]] std::size_t carve_(std::size_t offset, std::size_t bytes, std::uint64_t tag);

    struct Extent {
        std::size_t offset  = 0;
        std::size_t bytes   = 0;
        std::uint64_t tag   = 0;
        std::uint64_t stamp = 0;
        bool pinned         = false;
        bool used           = false;
    };

    std::list<Extent>::iterator find_(std::size_t offset);
    void coalesce_();

    std::byte* base_               = nullptr;
    std::size_t capacity_          = 0;
    std::size_t occupied_          = 0;
    bool pinned_mem_               = false;
    std::uint64_t clock_           = 0;
    std::list<Extent> extents_;
};

}
