#pragma once


#include <linux/ioctl.h>
#include <linux/kfd_ioctl.h>
#if !defined(KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED) && !defined(HOST_PROBE_FALSIFIER_NO_KFD_FLAG_FALLBACK)
#define KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED 0x00000040
#elif defined(KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED)
static_assert(KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED == 0x00000040, "KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED ABI mismatch");
#endif
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "host_probe.h"

namespace starlight::flash_next::kfdpin {

enum class IoctlPlan { Ignore, PinUserptr, FreeUserptr, PinSvm };

struct IoctlAction {
    IoctlPlan plan = IoctlPlan::Ignore;
    std::uintptr_t lo = 0;
    std::uintptr_t hi = 0;
    std::uint64_t handle = 0;
};

inline std::uintptr_t page_size_bytes() {
    static const std::uintptr_t p = []() -> std::uintptr_t {
        const long r = ::sysconf(_SC_PAGESIZE);
        return r > 0 ? static_cast<std::uintptr_t>(r) : 4096u;
    }();
    return p;
}

inline void align_range(std::uint64_t addr, std::uint64_t size, std::uintptr_t* lo, std::uintptr_t* hi) {
    const std::uintptr_t pg = page_size_bytes();
    const std::uintptr_t a = static_cast<std::uintptr_t>(addr);
    const std::uintptr_t b = static_cast<std::uintptr_t>(addr + size);
    *lo = a & ~(pg - 1);
    *hi = (b >= a) ? ((b + pg - 1) & ~(pg - 1)) : 0;
}

inline bool is_anon_rw_maps(std::uintptr_t lo, std::uintptr_t hi, const std::string& maps_text) {
    if (lo >= hi) return false;
    std::uintptr_t covered = lo;
    std::size_t pos = 0;
    while (pos < maps_text.size()) {
        std::size_t nl = maps_text.find('\n', pos);
        if (nl == std::string::npos) nl = maps_text.size();
        const std::string line = maps_text.substr(pos, nl - pos);
        pos = nl + 1;
        unsigned long long a = 0, b = 0, off = 0, inode = 0;
        char perms[8] = {0}, dev[32] = {0};
        int n = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx %7s %llx %31s %llu %n", &a, &b, perms, &off, dev, &inode, &n) < 6) continue;
        const std::uintptr_t va = static_cast<std::uintptr_t>(a), vb = static_cast<std::uintptr_t>(b);
        if (vb <= covered) continue;
        if (va > covered) break;
        if (perms[0] != 'r' || perms[1] != 'w' || perms[3] != 'p' || inode != 0) return false;
        const char* path = line.c_str() + n;
        while (*path == ' ' || *path == '\t') ++path;
        if (*path != '\0' && std::strncmp(path, "[heap]", 6) != 0) return false;
        covered = vb;
        if (covered >= hi) return true;
    }
    return covered >= hi;
}

inline constexpr std::uint64_t kMaxUserptrPinBytes = std::uint64_t(8) << 20;

inline bool is_oversize_userptr(unsigned long request, const void* arg) {
#if defined(HOST_PROBE_FALSIFIER_KFD_NO_SIZE_CAP)
    (void)request;
    (void)arg;
    return false;
#else
    if (!arg || _IOC_TYPE(request) != 'K') return false;
    if (_IOC_NR(request) != _IOC_NR(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) || _IOC_SIZE(request) != sizeof(struct kfd_ioctl_alloc_memory_of_gpu_args)) return false;
    const auto* a = static_cast<const struct kfd_ioctl_alloc_memory_of_gpu_args*>(arg);
    return (a->flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) && a->size > kMaxUserptrPinBytes;
#endif
}

inline IoctlAction plan_ioctl(unsigned long request, const void* arg) {
    IoctlAction act{};
#if defined(HOST_PROBE_FALSIFIER_KFD_UNPINNED)
    (void)request;
    (void)arg;
    return act;
#else
    if (!arg || _IOC_TYPE(request) != 'K') return act;
    const unsigned nr = _IOC_NR(request), sz = _IOC_SIZE(request);
    if (nr == _IOC_NR(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) && sz == sizeof(struct kfd_ioctl_alloc_memory_of_gpu_args)) {
        const auto* a = static_cast<const struct kfd_ioctl_alloc_memory_of_gpu_args*>(arg);
        if (is_oversize_userptr(request, arg)) return act;
        if ((a->flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) && a->size > 0) {
            const std::uint64_t user = a->mmap_offset ? a->mmap_offset : a->va_addr;
            if (user != 0) {
                act.plan = IoctlPlan::PinUserptr;
                align_range(user, a->size, &act.lo, &act.hi);
                if (act.lo >= act.hi) act.plan = IoctlPlan::Ignore;
            }
        }
        return act;
    }
    if (nr == _IOC_NR(AMDKFD_IOC_FREE_MEMORY_OF_GPU) && sz == sizeof(struct kfd_ioctl_free_memory_of_gpu_args)) {
        const auto* a = static_cast<const struct kfd_ioctl_free_memory_of_gpu_args*>(arg);
        act.plan = IoctlPlan::FreeUserptr;
        act.handle = a->handle;
        return act;
    }
    if (nr == _IOC_NR(AMDKFD_IOC_SVM) && sz >= sizeof(struct kfd_ioctl_svm_args)) {
        const auto* a = static_cast<const struct kfd_ioctl_svm_args*>(arg);
        const bool size_ok = (sz == sizeof(struct kfd_ioctl_svm_args)) ||
                             (sz >= sizeof(struct kfd_ioctl_svm_args) + static_cast<unsigned>(a->nattr) * sizeof(struct kfd_ioctl_svm_attribute));
        if (size_ok && a->op == KFD_IOCTL_SVM_OP_SET_ATTR && a->size > 0 && a->nattr > 0 && a->nattr <= 64 && a->start_addr != 0) {
            bool always_mapped = false;
            for (std::uint32_t i = 0; i < a->nattr; ++i) {
                if (a->attrs[i].type == KFD_IOCTL_SVM_ATTR_SET_FLAGS &&
                    (a->attrs[i].value & KFD_IOCTL_SVM_FLAG_GPU_ALWAYS_MAPPED) != 0) {
                    always_mapped = true;
                    break;
                }
            }
            if (always_mapped) {
                act.plan = IoctlPlan::PinSvm;
                align_range(a->start_addr, a->size, &act.lo, &act.hi);
                if (act.lo >= act.hi) act.plan = IoctlPlan::Ignore;
            }
        }
        return act;
    }
    return act;
#endif
}

struct Stats {
    std::atomic<unsigned long long> userptr_pinned{0};
    std::atomic<unsigned long long> userptr_bytes{0};
    std::atomic<unsigned long long> userptr_freed{0};
    std::atomic<unsigned long long> svm_pinned{0};
    std::atomic<unsigned long long> svm_bytes{0};
    std::atomic<unsigned long long> skipped_locked{0};
    std::atomic<unsigned long long> skipped_non_anon{0};
    std::atomic<unsigned long long> skipped_oversize{0};
    std::atomic<unsigned long long> refused{0};
};

inline Stats& stats() {
    static Stats* s = new Stats();
    return *s;
}

inline bool enabled() {
    static const bool on = []() {
        const char* e = std::getenv("STARLIGHT_FN_KFD_PIN");
        return !(e && e[0] == '0');
    }();
    return on;
}

inline std::string summary() {
    if (!enabled()) return "kfd_pin: disabled (STARLIGHT_FN_KFD_PIN=0)";
    const auto& s = stats();
    const auto up = s.userptr_pinned.load(std::memory_order_relaxed);
    const auto uf = s.userptr_freed.load(std::memory_order_relaxed);
    const auto live = up >= uf ? (up - uf) : 0ULL;
    char buf[320];
    std::snprintf(buf, sizeof buf,
                  "kfd_pin: CWSR SVM %llu range(s) (%.1f MiB), USERPTR %llu live / %llu pinned (%.1f MiB total), skipped_locked %llu, skipped_oversize %llu (above %llu MiB), refused %llu",
                  s.svm_pinned.load(std::memory_order_relaxed),
                  double(s.svm_bytes.load(std::memory_order_relaxed)) / 1048576.0,
                  live,
                  up,
                  double(s.userptr_bytes.load(std::memory_order_relaxed)) / 1048576.0,
                  s.skipped_locked.load(std::memory_order_relaxed),
                  s.skipped_oversize.load(std::memory_order_relaxed),
                  static_cast<unsigned long long>(kMaxUserptrPinBytes >> 20),
                  s.refused.load(std::memory_order_relaxed));
    return std::string(buf);
}

namespace detail {

struct PinRec {
    std::uintptr_t lo = 0, hi = 0;
    int fd = -1;
    bool locked = false;
};

inline std::mutex& mu() {
    static std::mutex* m = new std::mutex();
    return *m;
}

inline std::unordered_map<std::uint64_t, PinRec>& userptr_pins() {
    static auto* m = new std::unordered_map<std::uint64_t, PinRec>();
    return *m;
}

inline std::vector<PinRec>& svm_pins() {
    static auto* v = new std::vector<PinRec>();
    return *v;
}

inline bool svm_already_pinned(std::uintptr_t lo, std::uintptr_t hi) {
    for (const auto& r : svm_pins()) {
        if (r.lo <= lo && hi <= r.hi) return true;
    }
    return false;
}

inline int lock_and_pin_anon(std::uintptr_t lo, std::uintptr_t hi, bool* locked_out) {
    if (locked_out) *locked_out = false;
    if (hostprobe::is_range_pinned(lo, hi)) {
        stats().skipped_locked.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    const std::string maps = hostprobe::read_text("/proc/self/maps", 4 << 20);
    if (!is_anon_rw_maps(lo, hi, maps)) {
        stats().skipped_non_anon.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    std::string why;
    if (!hostprobe::lock_range(reinterpret_cast<void*>(lo), hi - lo, &why)) {
        stats().refused.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    if (locked_out) *locked_out = true;
    int rfd = -1;
    if (!hostprobe::pin_range_fd(reinterpret_cast<void*>(lo), hi - lo, &why, &rfd) || rfd < 0) {
        hostprobe::unlock_range(reinterpret_cast<void*>(lo), hi - lo);
        if (locked_out) *locked_out = false;
        stats().refused.fetch_add(1, std::memory_order_relaxed);
        return -1;
    }
    return rfd;
}

}

template <class RealFn>
inline int handle_ioctl(int fd, unsigned long request, void* arg, RealFn real_ioctl) {
    if (!enabled() || !arg) return real_ioctl(fd, request, arg);
    const IoctlAction act = plan_ioctl(request, arg);
    if (act.plan == IoctlPlan::Ignore) {
        if (is_oversize_userptr(request, arg)) stats().skipped_oversize.fetch_add(1, std::memory_order_relaxed);
        return real_ioctl(fd, request, arg);
    }

    if (act.plan == IoctlPlan::PinUserptr) {
        int rfd = -1;
        bool did_lock = false;
        {
            std::lock_guard<std::mutex> g(detail::mu());
            rfd = detail::lock_and_pin_anon(act.lo, act.hi, &did_lock);
        }
        const int rc = real_ioctl(fd, request, arg);
        const int err = errno;
        if (rfd >= 0) {
            if (rc == 0) {
                const auto handle = static_cast<const struct kfd_ioctl_alloc_memory_of_gpu_args*>(arg)->handle;
                std::lock_guard<std::mutex> g(detail::mu());
                detail::userptr_pins()[handle] = detail::PinRec{act.lo, act.hi, rfd, did_lock};
                stats().userptr_pinned.fetch_add(1, std::memory_order_relaxed);
                stats().userptr_bytes.fetch_add(act.hi - act.lo, std::memory_order_relaxed);
            } else {
                hostprobe::unpin_fd(rfd);
                if (did_lock) hostprobe::unlock_range(reinterpret_cast<void*>(act.lo), act.hi - act.lo);
            }
        }
        errno = err;
        return rc;
    }

    if (act.plan == IoctlPlan::FreeUserptr) {
        const int rc = real_ioctl(fd, request, arg);
        const int err = errno;
        if (rc == 0) {
            int rfd = -1;
            detail::PinRec freed{};
            {
                std::lock_guard<std::mutex> g(detail::mu());
                auto& m = detail::userptr_pins();
                auto it = m.find(act.handle);
                if (it != m.end()) {
                    freed = it->second;
                    rfd = freed.fd;
                    m.erase(it);
                }
            }
            if (rfd >= 0) {
                hostprobe::unpin_fd(rfd);
                if (freed.locked) hostprobe::unlock_range(reinterpret_cast<void*>(freed.lo), freed.hi - freed.lo);
                stats().userptr_freed.fetch_add(1, std::memory_order_relaxed);
            }
        }
        errno = err;
        return rc;
    }

    int rfd = -1;
    bool did_lock = false;
    {
        std::lock_guard<std::mutex> g(detail::mu());
        if (!detail::svm_already_pinned(act.lo, act.hi)) {
            rfd = detail::lock_and_pin_anon(act.lo, act.hi, &did_lock);
        }
    }
    const int rc = real_ioctl(fd, request, arg);
    const int err = errno;
    if (rfd >= 0) {
        if (rc == 0) {
            std::lock_guard<std::mutex> g(detail::mu());
            detail::svm_pins().push_back(detail::PinRec{act.lo, act.hi, rfd, did_lock});
            stats().svm_pinned.fetch_add(1, std::memory_order_relaxed);
            stats().svm_bytes.fetch_add(act.hi - act.lo, std::memory_order_relaxed);
        } else {
            hostprobe::unpin_fd(rfd);
            if (did_lock) hostprobe::unlock_range(reinterpret_cast<void*>(act.lo), act.hi - act.lo);
        }
    }
    errno = err;
    return rc;
}

}
