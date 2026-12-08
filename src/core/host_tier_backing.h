#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace starlight {

struct HostBackedRange {
    std::size_t offset = 0;
    std::size_t bytes  = 0;
};

class HostTierBacking {
public:
    [[nodiscard]] static std::size_t granularity();

    HostTierBacking(std::size_t bytes, std::span<const HostBackedRange> host_ranges);
    ~HostTierBacking();

    HostTierBacking(const HostTierBacking&)            = delete;
    HostTierBacking& operator=(const HostTierBacking&) = delete;
    HostTierBacking(HostTierBacking&& other) noexcept;
    HostTierBacking& operator=(HostTierBacking&& other) noexcept;

    [[nodiscard]] void* base() const noexcept { return reinterpret_cast<void*>(va_); }
    [[nodiscard]] std::size_t bytes() const noexcept { return total_; }
    [[nodiscard]] std::size_t host_bytes() const noexcept { return host_bytes_; }
    [[nodiscard]] std::size_t device_bytes() const noexcept { return total_ - host_bytes_; }

private:
    void release() noexcept;

    std::uintptr_t va_         = 0;
    std::uintptr_t raw_va_     = 0;
    std::size_t total_         = 0;
    std::size_t host_bytes_    = 0;
    std::vector<std::pair<std::size_t, std::size_t>> segments_;
    std::vector<std::pair<std::size_t, std::size_t>> host_segments_;
};

}
