#pragma once

#include <cuda_runtime.h>

#include "host_probe.h"

#if defined(__HIP_PLATFORM_AMD__)
#include <mutex>
#include <sys/mman.h>
#include <unistd.h>
#include <unordered_map>

#ifndef hipHostMallocUncached
#define hipHostMallocUncached 0u
#endif

namespace starlight::flash_next::hostalloc {

inline std::mutex& mmap_mu() {
    static std::mutex* m = new std::mutex();
    return *m;
}

inline std::unordered_map<void*, std::size_t>& mmap_sizes() {
    static auto* m = new std::unordered_map<void*, std::size_t>();
    return *m;
}

inline hipError_t raw_hip_host_malloc(void** p, std::size_t n, unsigned int flags) {
    return hipHostMalloc(p, n, flags);
}

inline hipError_t raw_hip_host_free(void* p) {
    return hipHostFree(p);
}

template <class T>
inline hipError_t alloc(T** p, std::size_t n, unsigned int flags = hipHostMallocDefault) {
    if (!p) return hipErrorInvalidValue;
    if (n == 0) {
        *p = nullptr;
        return hipSuccess;
    }
    const bool need_coherent = (flags & (hipHostMallocCoherent | hipHostMallocUncached)) != 0;
    if (!need_coherent) {
        const long pg_raw = ::sysconf(_SC_PAGESIZE);
        const std::size_t page = pg_raw > 0 ? static_cast<std::size_t>(pg_raw) : 4096u;
        const std::size_t alloc_n = (n + page - 1) & ~(page - 1);
        void* buf = ::mmap(nullptr, alloc_n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (buf != MAP_FAILED) {
            for (std::size_t off = 0; off < alloc_n; off += page) {
                static_cast<volatile char*>(buf)[off] = 0;
            }
            hostprobe::track_block(buf, alloc_n);
            const hipError_t re = hipHostRegister(buf, alloc_n, hipHostRegisterPortable | hipHostRegisterMapped);
            if (re == hipSuccess) {
                {
                    std::lock_guard<std::mutex> g(mmap_mu());
                    mmap_sizes()[buf] = alloc_n;
                }
                *p = static_cast<T*>(buf);
                return hipSuccess;
            }
            (void)hipGetLastError();
            hostprobe::untrack_block(buf);
            (void)::munmap(buf, alloc_n);
        }
    }
    void* raw = nullptr;
    const hipError_t e = raw_hip_host_malloc(&raw, n, flags);
    if (e == hipSuccess && raw) {
        hostprobe::track_block(raw, n);
        *p = static_cast<T*>(raw);
    } else {
        *p = nullptr;
    }
    return e;
}

inline hipError_t free_host(void* p) {
    if (!p) return hipSuccess;
    std::size_t mmap_n = 0;
    {
        std::lock_guard<std::mutex> g(mmap_mu());
        auto& m = mmap_sizes();
        const auto it = m.find(p);
        if (it != m.end()) {
            mmap_n = it->second;
            m.erase(it);
        }
    }
    if (mmap_n > 0) {
        const hipError_t ue = hipHostUnregister(p);
        if (ue != hipSuccess) (void)hipGetLastError();
        hostprobe::untrack_block(p);
        (void)::munmap(p, mmap_n);
        return hipSuccess;
    }
    hostprobe::untrack_block(p);
    return raw_hip_host_free(p);
}

}
#undef cudaHostAlloc
#define cudaHostAlloc ::starlight::flash_next::hostalloc::alloc
#undef cudaFreeHost
#define cudaFreeHost ::starlight::flash_next::hostalloc::free_host
#undef hipHostMalloc
#define hipHostMalloc ::starlight::flash_next::hostalloc::alloc
#undef hipHostFree
#define hipHostFree ::starlight::flash_next::hostalloc::free_host
#endif
