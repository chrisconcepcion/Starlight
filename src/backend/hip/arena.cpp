#include "backend/hip/arena.h"
#include "backend/hip/device.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace starlight::hip_backend {
namespace {

std::string error_message(const char* prefix, hipError_t err) {
    return std::string(prefix) + ": " +
           hipGetErrorName(err) + ": " +
           hipGetErrorString(err);
}

void check_throw(hipError_t err, const char* what) {
    if (err != hipSuccess)
        throw std::runtime_error(error_message(what, err));
}

void free_device(int device, void*& ptr) noexcept {
    if (ptr == nullptr)
        return;

    hipError_t e = hipSetDevice(device);

    if (e == hipSuccess)
        e = hipFree(ptr);

    if (e != hipSuccess) {
        std::fprintf(
            stderr,
            "HIP cleanup failed: %s: %s\n",
            hipGetErrorName(e),
            hipGetErrorString(e));
    }

    ptr = nullptr;
}

void free_pinned(void*& ptr) noexcept {
    if (ptr == nullptr)
        return;

    hipError_t e = hipHostFree(ptr);

    if (e != hipSuccess) {
        std::fprintf(
            stderr,
            "HIP pinned cleanup failed: %s: %s\n",
            hipGetErrorName(e),
            hipGetErrorString(e));
    }

    ptr = nullptr;
}

}

DeviceBuffer::DeviceBuffer(
    int device_id,
    std::size_t size_bytes)
    : device(device_id),
      bytes(size_bytes) {

    if (bytes == 0)
        return;

    check_throw(
        hipSetDevice(device),
        "hipSetDevice");

    check_throw(
        hipMalloc(&p, bytes),
        "hipMalloc");
}

DeviceBuffer::~DeviceBuffer() {
    free_device(device, p);
}

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept
    : device(other.device),
      p(other.p),
      bytes(other.bytes) {

    other.p = nullptr;
    other.bytes = 0;
}

DeviceBuffer&
DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this == &other)
        return *this;

    free_device(device, p);

    device = other.device;
    p = other.p;
    bytes = other.bytes;

    other.p = nullptr;
    other.bytes = 0;

    return *this;
}

void DeviceBuffer::require_range(
    std::size_t byte_offset,
    std::size_t count,
    const char* operation) const {

    if (byte_offset > bytes ||
        count > bytes - byte_offset) {
        throw std::out_of_range(
            std::string(operation) +
            " exceeds device buffer");
    }
}

void DeviceBuffer::fill(int byte_value) {
    if (bytes == 0)
        return;

    check_throw(
        hipSetDevice(device),
        "hipSetDevice");

    check_throw(
        hipMemset(p, byte_value, bytes),
        "hipMemset");
}

void DeviceBuffer::copy_from_host(
    const void* source,
    std::size_t count,
    std::size_t byte_offset) {

    require_range(
        byte_offset,
        count,
        "host-to-device copy");

    if (count == 0)
        return;

    check_throw(
        hipSetDevice(device),
        "hipSetDevice");

    void* destination =
        static_cast<std::uint8_t*>(p) +
        byte_offset;

    check_throw(
        hipMemcpy(
            destination,
            source,
            count,
            hipMemcpyHostToDevice),
        "hipMemcpy host-to-device");
}

void DeviceBuffer::copy_to_host(
    void* destination,
    std::size_t count,
    std::size_t byte_offset) const {

    require_range(
        byte_offset,
        count,
        "device-to-host copy");

    if (count == 0)
        return;

    check_throw(
        hipSetDevice(device),
        "hipSetDevice");

    const void* source =
        static_cast<const std::uint8_t*>(p) +
        byte_offset;

    check_throw(
        hipMemcpy(
            destination,
            source,
            count,
            hipMemcpyDeviceToHost),
        "hipMemcpy device-to-host");
}

PinnedHostBuffer::PinnedHostBuffer(
    std::size_t size_bytes)
    : size_(size_bytes) {

    if (size_ == 0)
        throw std::invalid_argument(
            "PinnedHostBuffer size must be nonzero");

    check_throw(
        hipHostMalloc(
            &data_,
            size_,
            hipHostMallocDefault),
        "hipHostMalloc");
}

PinnedHostBuffer::~PinnedHostBuffer() {
    free_pinned(data_);
}

PinnedHostBuffer::PinnedHostBuffer(
    PinnedHostBuffer&& other) noexcept
    : data_(other.data_),
      size_(other.size_) {

    other.data_ = nullptr;
    other.size_ = 0;
}

PinnedHostBuffer&
PinnedHostBuffer::operator=(
    PinnedHostBuffer&& other) noexcept {

    if (this == &other)
        return *this;

    free_pinned(data_);

    data_ = other.data_;
    size_ = other.size_;

    other.data_ = nullptr;
    other.size_ = 0;

    return *this;
}

void* PinnedHostBuffer::data() const noexcept {
    return data_;
}

std::size_t PinnedHostBuffer::size() const noexcept {
    return size_;
}

StagedDeviceCopy::StagedDeviceCopy(
    std::size_t max_bytes)
    : staging_(max_bytes) {}

std::size_t
StagedDeviceCopy::capacity() const noexcept {
    return staging_.size();
}

void StagedDeviceCopy::copy(
    int source_device,
    const void* source,
    int destination_device,
    void* destination,
    std::size_t bytes) {

    if (bytes > staging_.size())
        throw std::out_of_range(
            "staged cross-device copy exceeds staging capacity");

    if (bytes == 0)
        return;

    check_throw(
        hipSetDevice(source_device),
        "hipSetDevice(source)");

    check_throw(
        hipMemcpy(
            staging_.data(),
            source,
            bytes,
            hipMemcpyDeviceToHost),
        "hipMemcpy source-to-host");

    check_throw(
        hipSetDevice(destination_device),
        "hipSetDevice(destination)");

    check_throw(
        hipMemcpy(
            destination,
            staging_.data(),
            bytes,
            hipMemcpyHostToDevice),
        "hipMemcpy host-to-destination");
}

}
