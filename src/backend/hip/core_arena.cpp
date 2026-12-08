#include "core/arena.h"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#if defined(STARLIGHT_DIAGNOSTIC_ALLOCATIONS)
#include <array>
#include <map>
#endif
#include <limits>
#include <new>
#include <stdexcept>
#include <string>

namespace starlight {

bool wsplan_trace_env() {
    static const bool enabled = [] {
        const char* var = std::getenv("STARLIGHT_WSPLAN_TRACE");
        return var != nullptr && var[0] != '\0' && var[0] != '0';
    }();
    return enabled;
}

#if defined(STARLIGHT_DIAGNOSTIC_ALLOCATIONS)
namespace {
std::map<std::string, std::array<std::size_t, 2>> g_diagnostic_arenas;
}

void gpu_diagnostic_arena_alloc(const char* name, int device, std::size_t bytes) noexcept {
    const char* safe_name = name != nullptr ? name : "other";
    std::fprintf(stderr, "ARENA_ALLOC name=%s device=%d bytes=%zu\n", safe_name, device, bytes);
    if (device >= 0 && device < 2) {
        g_diagnostic_arenas[safe_name][static_cast<std::size_t>(device)] += bytes;
    }
}

void gpu_diagnostic_dump_arena_accounting() noexcept {
    std::array<std::size_t, 2> totals{};
    std::array<std::size_t, 2> weights{};
    std::array<std::size_t, 2> primary{};
    std::array<std::size_t, 2> split{};
    std::array<std::size_t, 2> workspace{};
    for (const auto& [name, bytes] : g_diagnostic_arenas) {
        for (int device = 0; device < 2; ++device) {
            totals[device] += bytes[device];
            if (name.find("weights") != std::string::npos) weights[device] += bytes[device];
            else if (name.find("primary persistent") != std::string::npos) primary[device] += bytes[device];
            else if (name.find("split state") != std::string::npos) split[device] += bytes[device];
            else if (name.find("workspace") != std::string::npos) workspace[device] += bytes[device];
        }
    }
    int previous = 0;
    (void)hipGetDevice(&previous);
    for (int device = 0; device < 2; ++device) {
        std::size_t free_bytes = 0;
        std::size_t total_bytes = 0;
        (void)hipSetDevice(device);
        (void)hipMemGetInfo(&free_bytes, &total_bytes);
        const std::size_t other = totals[device] - weights[device] - primary[device] - split[device] - workspace[device];
        std::fprintf(stderr, "GPU%d:\n  weights: %zu\n  primary persistent: %zu\n"
                             "  split state: %zu\n  workspace: %zu\n  other: %zu\n"
                             "  total accounted: %zu\n  hip used: %zu\n",
                     device, weights[device], primary[device], split[device], workspace[device],
                     other, totals[device], total_bytes - free_bytes);
    }
    (void)hipSetDevice(previous);
}
#endif

namespace {

std::string hip_error_message(const char* prefix, hipError_t err) {
    return std::string(prefix) + ": " + hipGetErrorName(err) + ": " + hipGetErrorString(err);
}

void log_hip_error(const char* op, hipError_t err) noexcept {
    if (err != hipSuccess) {
        std::fprintf(stderr, "HIP cleanup failed during %s: %s: %s\n", op, hipGetErrorName(err),
                     hipGetErrorString(err));
    }
}

bool is_power_of_two(std::size_t value) { return value != 0 && (value & (value - 1)) == 0; }

std::uintptr_t checked_add_uintptr(std::uintptr_t a, std::size_t b) {
    if (b > std::numeric_limits<std::uintptr_t>::max() - a) {
        throw std::overflow_error("arena address arithmetic overflow");
    }
    return a + b;
}

std::uintptr_t align_up_addr(std::uintptr_t addr, std::size_t align) {
    const std::size_t mask         = align - 1;
    const std::uintptr_t with_mask = checked_add_uintptr(addr, mask);
    return with_mask & ~static_cast<std::uintptr_t>(mask);
}

void free_device(void*& ptr) noexcept {
    if (ptr != nullptr) {
        log_hip_error("hipFree", hipFree(ptr));
        ptr = nullptr;
    }
}

void free_pinned(void*& ptr) noexcept {
    if (ptr != nullptr) {
        log_hip_error("hipHostFree", hipHostFree(ptr));
        ptr = nullptr;
    }
}

int alloc_poison_byte() noexcept {
    static const int byte = [] {
        const char* v = std::getenv("STARLIGHT_ALLOC_POISON");
        if (v == nullptr || v[0] == '\0') { return -1; }
        char* end    = nullptr;
        const long x = std::strtol(v, &end, 0);
        return (end != v && x >= 0 && x <= 255) ? static_cast<int>(x) : -1;
    }();
    return byte;
}

void poison_fresh_allocation(void* ptr, std::size_t bytes) noexcept {
    const int byte = alloc_poison_byte();
    if (byte < 0 || ptr == nullptr || bytes == 0) { return; }
    log_hip_error("hipMemset(STARLIGHT_ALLOC_POISON)", hipMemset(ptr, byte, bytes));
    log_hip_error("hipDeviceSynchronize(STARLIGHT_ALLOC_POISON)", hipDeviceSynchronize());
}

}

DeviceBuffer::DeviceBuffer(std::size_t size_bytes) : bytes(size_bytes) {
    if (bytes == 0) { return; }

    void* ptr             = nullptr;
    const hipError_t err = hipMalloc(&ptr, bytes);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipMalloc failed", err));
    }
    poison_fresh_allocation(ptr, bytes);
    p = ptr;
}

DeviceBuffer::~DeviceBuffer() { free_device(p); }

DeviceBuffer::DeviceBuffer(DeviceBuffer&& other) noexcept : p(other.p), bytes(other.bytes) {
    other.p     = nullptr;
    other.bytes = 0;
}

DeviceBuffer& DeviceBuffer::operator=(DeviceBuffer&& other) noexcept {
    if (this == &other) { return *this; }

    free_device(p);
    p     = other.p;
    bytes = other.bytes;

    other.p     = nullptr;
    other.bytes = 0;
    return *this;
}

void DeviceBuffer::fill(int byte_value) {
    if (bytes == 0) { return; }
    const hipError_t err = hipMemset(p, byte_value, bytes);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipMemset failed", err));
    }
}

void DeviceBuffer::copy_from_host(const void* source, std::size_t count, std::size_t byte_offset) {
    require_range(byte_offset, count, "host-to-device copy");
    if (count == 0) { return; }
    void* destination     = static_cast<std::uint8_t*>(p) + byte_offset;
    const hipError_t err = hipMemcpy(destination, source, count, hipMemcpyHostToDevice);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipMemcpy host-to-device failed", err));
    }
}

void DeviceBuffer::copy_to_host(void* destination, std::size_t count,
                                std::size_t byte_offset) const {
    require_range(byte_offset, count, "device-to-host copy");
    if (count == 0) { return; }
    const void* source    = static_cast<const std::uint8_t*>(p) + byte_offset;
    const hipError_t err = hipMemcpy(destination, source, count, hipMemcpyDeviceToHost);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipMemcpy device-to-host failed", err));
    }
}

void DeviceBuffer::require_range(std::size_t byte_offset, std::size_t count,
                                 const char* operation) const {
    if (byte_offset > bytes || count > bytes - byte_offset) {
        throw std::out_of_range(std::string(operation) + " exceeds device buffer");
    }
}

DeviceArena::Scope::Scope(DeviceArena& arena) noexcept
    : arena_(&arena), saved_offset_(arena.off_) {}

DeviceArena::Scope::~Scope() noexcept {
    if (arena_ != nullptr && saved_offset_ <= arena_->off_) { arena_->off_ = saved_offset_; }
}

DeviceArena::Scope::Scope(Scope&& other) noexcept
    : arena_(other.arena_), saved_offset_(other.saved_offset_) {
    other.arena_ = nullptr;
}

DeviceArena::DeviceArena(std::size_t capacity_bytes) {
    if (capacity_bytes == 0) {
        throw std::invalid_argument("DeviceArena capacity must be nonzero");
    }

    void* ptr             = nullptr;
    const hipError_t err = hipMalloc(&ptr, capacity_bytes);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipMalloc failed", err));
    }

    poison_fresh_allocation(ptr, capacity_bytes);
    base_ = ptr;
    cap_  = capacity_bytes;
    off_  = 0;
}

DeviceArena::DeviceArena(std::size_t capacity_bytes, int device_id, const char* label)
    : device_(device_id), label_(label) {
    if (capacity_bytes == 0) {
        throw std::invalid_argument("DeviceArena capacity must be nonzero");
    }

    if (device_id < 0) { throw std::invalid_argument("DeviceArena device id must be nonnegative"); }
    const hipError_t set_device = hipSetDevice(device_id);
    if (set_device != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipSetDevice failed", set_device));
    }

    void* ptr             = nullptr;
#if defined(STARLIGHT_DIAGNOSTIC_ALLOCATIONS)
    std::fprintf(stderr, "ARENA_REQUEST name=%s device=%d bytes=%zu\n",
                 label_ != nullptr ? label_ : "other", device_id, capacity_bytes);
#endif
    const hipError_t err = hipMalloc(&ptr, capacity_bytes);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipMalloc failed", err));
    }

    poison_fresh_allocation(ptr, capacity_bytes);
    base_ = ptr;
    cap_  = capacity_bytes;
    off_  = 0;
#if defined(STARLIGHT_DIAGNOSTIC_ALLOCATIONS)
    gpu_diagnostic_arena_alloc(label_, device_, capacity_bytes);
#endif
}

DeviceArena::DeviceArena(DeviceSpan storage)
    : base_(storage.data), cap_(storage.bytes), owns_(false) {
    if (base_ == nullptr || cap_ == 0) {
        throw std::invalid_argument("borrowed DeviceArena storage must be non-empty");
    }
}

DeviceArena::~DeviceArena() {
    if (owns_) {
        if (device_ >= 0) { (void)hipSetDevice(device_); }
        free_device(base_);
    }
}

DeviceArena::DeviceArena(DeviceArena&& other) noexcept
    : base_(other.base_), cap_(other.cap_), off_(other.off_), peak_(other.peak_),
      owns_(other.owns_), device_(other.device_), label_(other.label_) {
    other.base_ = nullptr;
    other.cap_  = 0;
    other.off_  = 0;
    other.peak_ = 0;
    other.owns_ = true;
    other.device_ = -1;
    other.label_ = nullptr;
}

DeviceArena& DeviceArena::operator=(DeviceArena&& other) noexcept {
    if (this == &other) { return *this; }

    if (owns_) {
        if (device_ >= 0) { (void)hipSetDevice(device_); }
        free_device(base_);
    }
    base_ = other.base_;
    cap_  = other.cap_;
    off_  = other.off_;
    peak_ = other.peak_;
    owns_ = other.owns_;
    device_ = other.device_;
    label_ = other.label_;

    other.base_ = nullptr;
    other.cap_  = 0;
    other.off_  = 0;
    other.peak_ = 0;
    other.owns_ = true;
    other.device_ = -1;
    other.label_ = nullptr;
    return *this;
}

DeviceSpan DeviceArena::alloc_bytes(std::size_t bytes, std::size_t align) {
    if (base_ == nullptr) { throw std::runtime_error("DeviceArena has no backing allocation"); }
    if (!is_power_of_two(align)) {
        throw std::invalid_argument("arena alignment must be a nonzero power of two");
    }
    if (bytes == 0) { throw std::invalid_argument("arena allocation must be nonzero"); }

    const std::uintptr_t base_addr           = reinterpret_cast<std::uintptr_t>(base_);
    const std::uintptr_t current_addr        = checked_add_uintptr(base_addr, off_);
    const std::uintptr_t aligned_addr        = align_up_addr(current_addr, align);
    const std::uintptr_t aligned_offset_addr = aligned_addr - base_addr;
    if (aligned_offset_addr > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("arena aligned offset overflows size_t");
    }
    const auto aligned_offset = static_cast<std::size_t>(aligned_offset_addr);
    if (bytes > std::numeric_limits<std::size_t>::max() - aligned_offset) {
        throw std::overflow_error("arena allocation end offset overflows size_t");
    }
    const std::size_t end = aligned_offset + bytes;
    if (end > cap_) { throw std::bad_alloc(); }

    auto* ptr = static_cast<unsigned char*>(base_) + aligned_offset;
    off_      = end;
    if (off_ > peak_) { peak_ = off_; }
    return DeviceSpan{ptr, bytes};
}

Tensor DeviceArena::alloc(DType dtype, std::initializer_list<std::int32_t> shape,
                          std::size_t align) {
    Tensor view(nullptr, dtype, shape);
    const DeviceSpan storage = alloc_bytes(view.bytes(), align);
    return Tensor(storage.data, dtype, shape);
}

DeviceArena::Scope DeviceArena::scope() noexcept { return Scope(*this); }

void DeviceArena::reset() noexcept { off_ = 0; }

void* DeviceArena::base() const noexcept { return base_; }

std::size_t DeviceArena::used() const noexcept { return off_; }

std::size_t DeviceArena::capacity() const noexcept { return cap_; }

std::size_t DeviceArena::peak_used() const noexcept { return peak_; }

void DeviceArena::reset_peak() noexcept { peak_ = off_; }

PinnedHostBuffer::PinnedHostBuffer(std::size_t size_bytes) {
    if (size_bytes == 0) { throw std::invalid_argument("PinnedHostBuffer size must be nonzero"); }

    void* ptr             = nullptr;
    const hipError_t err = hipHostMalloc(&ptr, size_bytes);
    if (err != hipSuccess) {
        throw std::runtime_error(hip_error_message("hipHostMalloc failed", err));
    }

    data_ = ptr;
    size_ = size_bytes;
}

PinnedHostBuffer::~PinnedHostBuffer() { free_pinned(data_); }

PinnedHostBuffer::PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
    : data_(other.data_), size_(other.size_) {
    other.data_ = nullptr;
    other.size_ = 0;
}

PinnedHostBuffer& PinnedHostBuffer::operator=(PinnedHostBuffer&& other) noexcept {
    if (this == &other) { return *this; }

    free_pinned(data_);
    data_ = other.data_;
    size_ = other.size_;

    other.data_ = nullptr;
    other.size_ = 0;
    return *this;
}

void* PinnedHostBuffer::data() const noexcept { return data_; }

std::size_t PinnedHostBuffer::size() const noexcept { return size_; }

MappedHostBuffer::MappedHostBuffer(std::size_t size_bytes) {
    if (size_bytes == 0) {
        throw std::invalid_argument("MappedHostBuffer size must be nonzero");
    }

    void* host = nullptr;
    const hipError_t alloc_error = hipHostMalloc(&host, size_bytes, hipHostMallocMapped);
    if (alloc_error != hipSuccess) {
        throw std::runtime_error(
            hip_error_message("hipHostMallocMapped failed", alloc_error));
    }

    void* device = nullptr;
    const hipError_t mapping_error = hipHostGetDevicePointer(&device, host, 0);
    if (mapping_error != hipSuccess) {
        free_pinned(host);
        throw std::runtime_error(
            hip_error_message("hipHostGetDevicePointer failed", mapping_error));
    }

    data_        = host;
    device_data_ = device;
    size_        = size_bytes;
}

MappedHostBuffer::~MappedHostBuffer() {
    free_pinned(data_);
    device_data_ = nullptr;
    size_        = 0;
}

MappedHostBuffer::MappedHostBuffer(MappedHostBuffer&& other) noexcept
    : data_(other.data_), device_data_(other.device_data_), size_(other.size_) {
    other.data_        = nullptr;
    other.device_data_ = nullptr;
    other.size_        = 0;
}

MappedHostBuffer& MappedHostBuffer::operator=(MappedHostBuffer&& other) noexcept {
    if (this == &other) { return *this; }

    free_pinned(data_);

    data_              = other.data_;
    device_data_       = other.device_data_;
    size_              = other.size_;
    other.data_        = nullptr;
    other.device_data_ = nullptr;
    other.size_        = 0;

    return *this;
}

void* MappedHostBuffer::data() const noexcept { return data_; }

void* MappedHostBuffer::device_data() const noexcept { return device_data_; }

std::size_t MappedHostBuffer::size() const noexcept { return size_; }

}