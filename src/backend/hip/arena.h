#pragma once

#include <cstddef>
#include <cstdint>

namespace starlight::hip_backend {

struct DeviceSpan {
    void* data = nullptr;
    std::size_t bytes = 0;
};

class DeviceBuffer {
public:
    DeviceBuffer() noexcept = default;
    DeviceBuffer(int device_id, std::size_t size_bytes);
    ~DeviceBuffer();

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept;
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;

    void fill(int byte_value = 0);

    void copy_from_host(
        const void* source,
        std::size_t count,
        std::size_t byte_offset = 0);

    void copy_to_host(
        void* destination,
        std::size_t count,
        std::size_t byte_offset = 0) const;

    int device = 0;
    void* p = nullptr;
    std::size_t bytes = 0;

private:
    void require_range(
        std::size_t byte_offset,
        std::size_t count,
        const char* operation) const;
};

class PinnedHostBuffer {
public:
    explicit PinnedHostBuffer(std::size_t size_bytes);
    ~PinnedHostBuffer();

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept;
    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept;

    void* data() const noexcept;
    std::size_t size() const noexcept;

private:
    void* data_ = nullptr;
    std::size_t size_ = 0;
};

class StagedDeviceCopy {
public:
    explicit StagedDeviceCopy(std::size_t max_bytes);

    void copy(
        int source_device,
        const void* source,
        int destination_device,
        void* destination,
        std::size_t bytes);

    std::size_t capacity() const noexcept;

private:
    PinnedHostBuffer staging_;
};

}
