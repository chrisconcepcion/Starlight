#pragma once

#include <cuda_runtime.h>

#include "host_alloc.h"

#include <cstddef>
#include <cstdlib>
#include <map>
#include <mutex>
#include <new>
#include <unordered_map>
#include <utility>
#include <vector>

namespace starlight::flash_next {

class HostPinPool {
public:
    static HostPinPool& instance() {
        static HostPinPool* p = new HostPinPool();
        return *p;
    }
    void* acquire(std::size_t n) {
        if (n == 0) return nullptr;
        {
            std::lock_guard<std::mutex> g(mu_);
            auto it = free_.find(n);
            if (it != free_.end() && !it->second.empty()) {
                const Blk b = it->second.back();
                it->second.pop_back();
                idle_ -= n;
                live_[b.p] = b.pinned;
                ++reused_;
                return b.p;
            }
        }
        void* p = nullptr;
        bool pinned = false, reserved = false;
        {
            std::lock_guard<std::mutex> g(mu_);
            if (pin_ && pinned_ + n <= pin_cap_) { pinned_ += n; reserved = true; }
        }
        if (reserved && cudaHostAlloc(&p, n, cudaHostAllocPortable) == cudaSuccess) {
            pinned = true;
        } else {
            if (reserved) {
                (void)cudaGetLastError();
                std::lock_guard<std::mutex> g(mu_);
                pinned_ -= n;
            }
            p = std::malloc(n);
            if (!p) throw std::bad_alloc();
        }
        std::lock_guard<std::mutex> g(mu_);
        live_[p] = pinned;
        ++made_;
        return p;
    }
    void release(void* p, std::size_t n) noexcept {
        if (!p) return;
        std::lock_guard<std::mutex> g(mu_);
        bool pinned = false;
        const auto it = live_.find(p);
        if (it != live_.end()) {
            pinned = it->second;
            live_.erase(it);
        }
        if (idle_ + n <= cap_) {
            free_[n].push_back(Blk{p, pinned});
            idle_ += n;
            return;
        }
        if (pinned) { (void)cudaFreeHost(p); pinned_ -= n; } else std::free(p);
    }
    std::size_t pinned_bytes() {
        std::lock_guard<std::mutex> g(mu_);
        return pinned_;
    }
    std::size_t idle_bytes() {
        std::lock_guard<std::mutex> g(mu_);
        return idle_;
    }
    unsigned long long made() {
        std::lock_guard<std::mutex> g(mu_);
        return made_;
    }
    unsigned long long reused() {
        std::lock_guard<std::mutex> g(mu_);
        return reused_;
    }

private:
    struct Blk {
        void* p;
        bool pinned;
    };
    HostPinPool() {
        if (const char* e = std::getenv("STARLIGHT_FN_SNAP_PIN")) pin_ = !(e[0] == '0');
        if (const char* e = std::getenv("STARLIGHT_FN_SNAP_POOL_MIB")) cap_ = static_cast<std::size_t>(std::strtoull(e, nullptr, 10)) << 20;
        if (const char* e = std::getenv("STARLIGHT_FN_SNAP_PIN_MIB")) pin_cap_ = static_cast<std::size_t>(std::strtoull(e, nullptr, 10)) << 20;
    }
    std::mutex mu_;
    std::map<std::size_t, std::vector<Blk>> free_;
    std::unordered_map<void*, bool> live_;
    std::size_t idle_ = 0, cap_ = std::size_t(1536) << 20, pinned_ = 0, pin_cap_ = std::size_t(1536) << 20;
    bool pin_ = true;
    unsigned long long made_ = 0, reused_ = 0;
};

template <class T>
struct PinAlloc {
    using value_type = T;
    PinAlloc() noexcept = default;
    template <class U>
    PinAlloc(const PinAlloc<U>&) noexcept {}
    T* allocate(std::size_t n) { return static_cast<T*>(HostPinPool::instance().acquire(n * sizeof(T))); }
    void deallocate(T* p, std::size_t n) noexcept { HostPinPool::instance().release(p, n * sizeof(T)); }
    template <class U>
    void construct(U* p) noexcept {
        ::new (static_cast<void*>(p)) U;
    }
    template <class U, class... A>
    void construct(U* p, A&&... a) {
        ::new (static_cast<void*>(p)) U(std::forward<A>(a)...);
    }
    template <class U>
    bool operator==(const PinAlloc<U>&) const noexcept { return true; }
    template <class U>
    bool operator!=(const PinAlloc<U>&) const noexcept { return false; }
};

}
