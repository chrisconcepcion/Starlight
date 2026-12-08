#pragma once

#include "core/dtype.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <vector>

namespace starlight {

struct ArenaTraceRecord {
    enum class Kind : std::uint8_t { Alloc, ScopeEnter, ScopeExit };
    Kind        kind;
    std::size_t offset_bytes;
    std::size_t size_bytes;
    std::uintptr_t caller_pc = 0;
};

bool wsplan_trace_env();

struct DeviceSpan {
    void* data        = nullptr;
    std::size_t bytes = 0;
};


class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    explicit DeviceBuffer(std::size_t size_bytes);
    ~DeviceBuffer();

    DeviceBuffer(const DeviceBuffer&)            = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    void fill(int byte_value = 0);
    void copy_from_host(const void* source, std::size_t count, std::size_t byte_offset = 0);
    void copy_to_host(void* destination, std::size_t count, std::size_t byte_offset = 0) const;

    void* p           = nullptr;
    std::size_t bytes = 0;

private:
    void require_range(std::size_t byte_offset, std::size_t count, const char* operation) const;
};

class DeviceArena {
public:
    class Scope {
    public:
        ~Scope() noexcept;

        Scope(const Scope&)            = delete;
        Scope& operator=(const Scope&) = delete;
        Scope(Scope&& other) noexcept;
        Scope& operator=(Scope&&) = delete;

    private:
        friend class DeviceArena;

        explicit Scope(DeviceArena& arena) noexcept;

        DeviceArena* arena_       = nullptr;
        std::size_t saved_offset_ = 0;
    };

    explicit DeviceArena(std::size_t capacity_bytes);
#if defined(STARLIGHT_USE_HIP)
    explicit DeviceArena(std::size_t capacity_bytes, int device_id, const char* label = nullptr);
#endif
    explicit DeviceArena(DeviceSpan storage);
    ~DeviceArena();

    DeviceArena(const DeviceArena&)            = delete;
    DeviceArena& operator=(const DeviceArena&) = delete;
    DeviceArena(DeviceArena&& other) noexcept;
    DeviceArena& operator=(DeviceArena&& other) noexcept;

    DeviceSpan alloc_bytes(std::size_t bytes, std::size_t align = 256);
    Tensor alloc(DType dtype, std::initializer_list<std::int32_t> shape, std::size_t align = 256);

private:
    DeviceSpan alloc_bytes_at(std::size_t bytes, std::size_t align, std::uintptr_t site);

public:
    [[nodiscard]] Scope scope() noexcept;
    void reset() noexcept;

    void* base() const noexcept;
    std::size_t used() const noexcept;
    std::size_t capacity() const noexcept;
    std::size_t peak_used() const noexcept;
    void reset_peak() noexcept;
#if defined(STARLIGHT_USE_HIP)
    int device() const noexcept { return device_; }
    const char* label() const noexcept { return label_; }
#endif

    [[nodiscard]] const std::vector<ArenaTraceRecord>& trace() const noexcept { return trace_; }

private:
    void*        base_       = nullptr;
    std::size_t  cap_        = 0;
    std::size_t  off_        = 0;
    std::size_t  peak_       = 0;
    bool         owns_       = true;
#if defined(STARLIGHT_USE_HIP)
    int          device_     = -1;
    const char*  label_      = nullptr;
#endif
    bool         trace_enabled_ = false;
    std::size_t  scope_depth_   = 0;
    std::vector<ArenaTraceRecord> trace_;
};

class PinnedHostBuffer {
public:
    explicit PinnedHostBuffer(std::size_t size_bytes);
    ~PinnedHostBuffer();

    PinnedHostBuffer(const PinnedHostBuffer&)            = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

    void* data() const noexcept;
    std::size_t size() const noexcept;

private:
    void* data_       = nullptr;
    std::size_t size_ = 0;
};

class MappedHostBuffer {
public:
    explicit MappedHostBuffer(std::size_t size_bytes);
    ~MappedHostBuffer();

    MappedHostBuffer(const MappedHostBuffer&)            = delete;
    MappedHostBuffer& operator=(const MappedHostBuffer&) = delete;
    MappedHostBuffer(MappedHostBuffer&& other) noexcept;
    MappedHostBuffer& operator=(MappedHostBuffer&& other) noexcept;

    void* data() const noexcept;
    void* device_data() const noexcept;
    std::size_t size() const noexcept;

private:
    void* data_        = nullptr;
    void* device_data_ = nullptr;
    std::size_t size_  = 0;
};

using WorkspaceArena = DeviceArena;

}
