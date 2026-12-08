#include "core/host_tier_backing.h"

#include "core/vram_trace.h"

#if defined(STARLIGHT_USE_HIP)
#include <hip/hip_runtime.h>
#include <sys/mman.h>
#include <cerrno>
#include <cstring>
#else
#include <cuda.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>

namespace starlight {
#if defined(STARLIGHT_USE_HIP)
namespace {

constexpr std::size_t kGranule = std::size_t{2} << 20;

[[noreturn]] void fail(const std::string& what, hipError_t r) {
    throw std::runtime_error("HostTierBacking: " + what + ": " + hipGetErrorName(r) + ": " + hipGetErrorString(r));
}

void check(hipError_t r, const std::string& what) {
    if (r != hipSuccess) { fail(what, r); }
}

std::size_t round_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

int current_device() {
    int dev = 0;
    check(hipFree(nullptr), "HIP runtime init");
    check(hipGetDevice(&dev), "hipGetDevice");
    return dev;
}

hipMemAllocationProp device_prop(int dev) {
    hipMemAllocationProp p = {};
    p.type                 = hipMemAllocationTypePinned;
    p.location.type        = hipMemLocationTypeDevice;
    p.location.id          = dev;
    return p;
}

}

std::size_t HostTierBacking::granularity() {
    const int dev = current_device();
    std::size_t g = 0;
    const hipMemAllocationProp dp = device_prop(dev);
    check(hipMemGetAllocationGranularity(&g, &dp, hipMemAllocationGranularityMinimum), "device granularity");
    return std::max(g, kGranule);
}

HostTierBacking::HostTierBacking(std::size_t bytes, std::span<const HostBackedRange> host_ranges) {
    if (bytes == 0) { throw std::invalid_argument("HostTierBacking size must be nonzero"); }
    const int dev                   = current_device();
    const std::size_t gran          = granularity();
    const hipMemAllocationProp dprop = device_prop(dev);
    if (bytes > std::numeric_limits<std::size_t>::max() - (gran - 1)) {
        throw std::invalid_argument("HostTierBacking rounded size overflows size_t");
    }
    total_                          = round_up(bytes, gran);
    if (total_ > std::numeric_limits<std::size_t>::max() - gran) {
        throw std::invalid_argument("HostTierBacking guarded reservation overflows size_t");
    }

    std::size_t cursor = 0;
    for (const HostBackedRange& r : host_ranges) {
        if (r.bytes == 0 || r.offset % gran != 0 || r.bytes % gran != 0) {
            throw std::invalid_argument("HostTierBacking host range [" + std::to_string(r.offset) + ", +" +
                                        std::to_string(r.bytes) + ") is not a whole number of " + std::to_string(gran) +
                                        "-byte granules");
        }
        if (r.offset < cursor || r.offset > total_ || r.bytes > total_ - r.offset) {
            throw std::invalid_argument("HostTierBacking host ranges must be sorted, disjoint and inside the backing");
        }
        cursor = r.offset + r.bytes;
        host_bytes_ += r.bytes;
    }

    void* reserved = nullptr;
    check(hipMemAddressReserve(&reserved, total_ + gran, gran, nullptr, 0), "address reserve with virtual prefix");
    raw_va_ = reinterpret_cast<std::uintptr_t>(reserved);
    va_ = raw_va_ + gran;
    starlight::vram_trace_site("HostTierBacking.reserve", total_ - host_bytes_);
    char* const va = reinterpret_cast<char*>(va_);

    try {
        const auto map_device = [&](std::size_t offset, std::size_t size) {
            for (std::size_t done = 0; done < size; done += gran) {
                hipMemGenericAllocationHandle_t handle = nullptr;
                check(hipMemCreate(&handle, gran, &dprop, 0), "hipMemCreate device granule");
                const hipError_t r = hipMemMap(va + offset + done, gran, 0, handle, 0);
                (void)hipMemRelease(handle);
                if (r != hipSuccess) { fail("hipMemMap device granule", r); }
                segments_.emplace_back(offset + done, gran);
                hipMemAccessDesc acc = {};
                acc.location.type = hipMemLocationTypeDevice;
                acc.location.id = dev;
                acc.flags = hipMemAccessFlagsProtReadWrite;
                check(hipMemSetAccess(va + offset + done, gran, &acc, 1), "hipMemSetAccess device granule");
            }
        };
        const auto map_host = [&](std::size_t offset, std::size_t size) {
            char* const want = va + offset;
            void* const m    = mmap(want, size, PROT_READ | PROT_WRITE, MAP_FIXED | MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
            if (m == MAP_FAILED || m != want) {
                throw std::runtime_error("HostTierBacking: mmap(MAP_FIXED) of " + std::to_string(size) + " host bytes over the reservation failed: " +
                                         std::strerror(errno));
            }
            hipError_t r = hipHostRegister(m, size, hipHostRegisterMapped);
            void* dptr   = nullptr;
            if (r == hipSuccess) { r = hipHostGetDevicePointer(&dptr, m, 0); }
            if (r != hipSuccess || dptr != m) {
                if (r == hipSuccess) { (void)hipHostUnregister(m); }
                (void)mmap(want, size, PROT_NONE, MAP_FIXED | MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
                if (r != hipSuccess) { fail("hipHostRegister host segment " + std::to_string(size) + " bytes", r); }
                throw std::runtime_error("HostTierBacking: a registered host segment is at a different GPU address than its CPU address; one flat KV range cannot span it");
            }
            host_segments_.emplace_back(offset, size);
        };
        std::size_t at = 0;
        for (const HostBackedRange& r : host_ranges) {
            map_device(at, r.offset - at);
            map_host(r.offset, r.bytes);
            at = r.offset + r.bytes;
        }
        map_device(at, total_ - at);
    } catch (...) {
        release();
        throw;
    }
}

void HostTierBacking::release() noexcept {
    if (va_ == 0) { return; }
    char* const va = reinterpret_cast<char*>(va_);
    for (const auto& [offset, size] : host_segments_) {
        const hipError_t r = hipHostUnregister(va + offset);
        if (r != hipSuccess) { std::fprintf(stderr, "HostTierBacking: hipHostUnregister failed (%d)\n", static_cast<int>(r)); }
        (void)mmap(va + offset, size, PROT_NONE, MAP_FIXED | MAP_ANONYMOUS | MAP_PRIVATE | MAP_NORESERVE, -1, 0);
    }
    host_segments_.clear();
    for (const auto& [offset, size] : segments_) {
        const hipError_t r = hipMemUnmap(va + offset, size);
        if (r != hipSuccess) { std::fprintf(stderr, "HostTierBacking: hipMemUnmap failed (%d)\n", static_cast<int>(r)); }
    }
    segments_.clear();
    const hipError_t r = hipMemAddressFree(reinterpret_cast<void*>(raw_va_), total_ + (va_ - raw_va_));
    if (r != hipSuccess) { std::fprintf(stderr, "HostTierBacking: hipMemAddressFree failed (%d)\n", static_cast<int>(r)); }
    raw_va_     = 0;
    va_         = 0;
    total_      = 0;
    host_bytes_ = 0;
}

#else
namespace {

[[noreturn]] void fail(const std::string& what, CUresult r) {
    const char* name = nullptr;
    const char* msg  = nullptr;
    cuGetErrorName(r, &name);
    cuGetErrorString(r, &msg);
    throw std::runtime_error("HostTierBacking: " + what + ": " + (name != nullptr ? name : "?") + ": " +
                             (msg != nullptr ? msg : "?"));
}

void check(CUresult r, const std::string& what) {
    if (r != CUDA_SUCCESS) { fail(what, r); }
}

std::size_t round_up(std::size_t v, std::size_t a) { return (v + a - 1) / a * a; }

int current_device() {
    int dev = 0;
    const cudaError_t err = cudaFree(nullptr);
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("HostTierBacking: CUDA runtime init failed: ") + cudaGetErrorString(err));
    }
    if (cudaGetDevice(&dev) != cudaSuccess) { throw std::runtime_error("HostTierBacking: cudaGetDevice failed"); }
    return dev;
}

CUmemAllocationProp device_prop(int dev) {
    CUmemAllocationProp p = {};
    p.type                = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type       = CU_MEM_LOCATION_TYPE_DEVICE;
    p.location.id         = dev;
    return p;
}

CUmemAllocationProp host_prop(CUmemLocationType type) {
    CUmemAllocationProp p = {};
    p.type                = CU_MEM_ALLOCATION_TYPE_PINNED;
    p.location.type       = type;
    p.location.id         = 0;
    return p;
}

CUmemAllocationProp pick_host_prop(std::size_t* granularity) {
    for (CUmemLocationType type : {CU_MEM_LOCATION_TYPE_HOST, CU_MEM_LOCATION_TYPE_HOST_NUMA}) {
        CUmemAllocationProp p = host_prop(type);
        std::size_t g         = 0;
        if (cuMemGetAllocationGranularity(&g, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && g != 0) {
            *granularity = g;
            return p;
        }
    }
    throw std::runtime_error("HostTierBacking: this driver offers no host-located VMM allocation (cuMemCreate HOST / HOST_NUMA)");
}

}

std::size_t HostTierBacking::granularity() {
    const int dev = current_device();
    std::size_t gd = 0, gh = 0;
    CUmemAllocationProp dp = device_prop(dev);
    check(cuMemGetAllocationGranularity(&gd, &dp, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "device granularity");
    (void)pick_host_prop(&gh);
    return std::max(gd, gh);
}

HostTierBacking::HostTierBacking(std::size_t bytes, std::span<const HostBackedRange> host_ranges) {
    if (bytes == 0) { throw std::invalid_argument("HostTierBacking size must be nonzero"); }
    const int dev = current_device();

    std::size_t gd = 0, gh = 0;
    const CUmemAllocationProp dprop = device_prop(dev);
    check(cuMemGetAllocationGranularity(&gd, &dprop, CU_MEM_ALLOC_GRANULARITY_MINIMUM), "device granularity");
    const CUmemAllocationProp hprop = pick_host_prop(&gh);
    const std::size_t gran          = std::max(gd, gh);
    total_                          = round_up(bytes, gran);

    std::size_t cursor = 0;
    for (const HostBackedRange& r : host_ranges) {
        if (r.bytes == 0 || r.offset % gran != 0 || r.bytes % gran != 0) {
            throw std::invalid_argument("HostTierBacking host range [" + std::to_string(r.offset) + ", +" +
                                        std::to_string(r.bytes) + ") is not a whole number of " + std::to_string(gran) +
                                        "-byte granules");
        }
        if (r.offset < cursor || r.offset + r.bytes > total_) {
            throw std::invalid_argument("HostTierBacking host ranges must be sorted, disjoint and inside the backing");
        }
        cursor = r.offset + r.bytes;
        host_bytes_ += r.bytes;
    }

    CUdeviceptr va = 0;
    check(cuMemAddressReserve(&va, total_, gran, 0, 0), "address reserve " + std::to_string(total_) + " bytes");
    va_ = static_cast<std::uintptr_t>(va);
    starlight::vram_trace_site("HostTierBacking.reserve", total_ - host_bytes_);

    try {
        const auto map_segment = [&](std::size_t offset, std::size_t size, const CUmemAllocationProp& prop, const char* what) {
            if (size == 0) { return; }
            CUmemGenericAllocationHandle handle = 0;
            CUresult r = cuMemCreate(&handle, size, &prop, 0);
            if (r != CUDA_SUCCESS) {
                fail(std::string("cuMemCreate ") + what + " " + std::to_string(size) + " bytes", r);
            }
            r = cuMemMap(va + offset, size, 0, handle, 0);
            cuMemRelease(handle);
            if (r != CUDA_SUCCESS) { fail(std::string("cuMemMap ") + what, r); }
            segments_.emplace_back(offset, size);
        };
        std::size_t at = 0;
        for (const HostBackedRange& r : host_ranges) {
            map_segment(at, r.offset - at, dprop, "device segment");
            map_segment(r.offset, r.bytes, hprop, "host segment");
            at = r.offset + r.bytes;
        }
        map_segment(at, total_ - at, dprop, "device segment");

        CUmemAccessDesc acc = {};
        acc.location.type   = CU_MEM_LOCATION_TYPE_DEVICE;
        acc.location.id     = dev;
        acc.flags           = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        check(cuMemSetAccess(va, total_, &acc, 1), "set access");
    } catch (...) {
        release();
        throw;
    }
}

void HostTierBacking::release() noexcept {
    if (va_ == 0) { return; }
    for (const auto& [offset, size] : segments_) {
        const CUresult r = cuMemUnmap(static_cast<CUdeviceptr>(va_ + offset), size);
        if (r != CUDA_SUCCESS) { std::fprintf(stderr, "HostTierBacking: cuMemUnmap failed (%d)\n", static_cast<int>(r)); }
    }
    segments_.clear();
    const CUresult r = cuMemAddressFree(static_cast<CUdeviceptr>(va_), total_);
    if (r != CUDA_SUCCESS) { std::fprintf(stderr, "HostTierBacking: cuMemAddressFree failed (%d)\n", static_cast<int>(r)); }
    va_         = 0;
    total_      = 0;
    host_bytes_ = 0;
}

#endif

HostTierBacking::~HostTierBacking() { release(); }

HostTierBacking::HostTierBacking(HostTierBacking&& other) noexcept
    : va_(other.va_), raw_va_(other.raw_va_), total_(other.total_), host_bytes_(other.host_bytes_), segments_(std::move(other.segments_)),
      host_segments_(std::move(other.host_segments_)) {
    other.raw_va_     = 0;
    other.va_         = 0;
    other.total_      = 0;
    other.host_bytes_ = 0;
    other.segments_.clear();
    other.host_segments_.clear();
}

HostTierBacking& HostTierBacking::operator=(HostTierBacking&& other) noexcept {
    if (this == &other) { return *this; }
    release();
    va_               = other.va_;
    raw_va_           = other.raw_va_;
    total_            = other.total_;
    host_bytes_       = other.host_bytes_;
    segments_         = std::move(other.segments_);
    host_segments_    = std::move(other.host_segments_);
    other.raw_va_     = 0;
    other.va_         = 0;
    other.total_      = 0;
    other.host_bytes_ = 0;
    other.segments_.clear();
    other.host_segments_.clear();
    return *this;
}

}
