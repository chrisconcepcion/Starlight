#pragma once

#include <dirent.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__linux__) && defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_register)
#define HOST_PROBE_HAVE_IO_URING 1
#endif
#endif
#endif

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace starlight::flash_next::hostprobe {

struct Snap {
    double t = 0;
    long long evicted_ms = -1;
    long long pswpin = 0, pswpout = 0, pgmajfault = 0;
    long long migrated_pages = 0, compact_stalls = 0;
    long long mem_total_kb = 0, mem_avail_kb = 0, swap_total_kb = 0, swap_free_kb = 0;
    long long rss_kb = 0, swap_kb = 0, locked_kb = 0, pinned_kb = 0;
    double psi_mem = -1, psi_io = -1;
};

struct Delta {
    double secs = 0;
    long long evicted_ms = -1;
    double swap_in_mib = 0, swap_out_mib = 0;
    long long major_faults = 0;
    long long migrated_pages = 0, compact_stalls = 0;
};

inline double page_mib() {
    static const double v = double(::sysconf(_SC_PAGESIZE) > 0 ? ::sysconf(_SC_PAGESIZE) : 4096) / 1048576.0;
    return v;
}

inline long long field_kb(const std::string& text, const char* key) {
    const std::size_t klen = std::strlen(key);
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        if (eol - pos > klen && text.compare(pos, klen, key) == 0) {
            const char* p = text.c_str() + pos + klen;
            while (*p == ' ' || *p == '\t') ++p;
            char* end = nullptr;
            const long long v = std::strtoll(p, &end, 10);
            return end == p ? -1 : v;
        }
        pos = eol + 1;
    }
    return -1;
}

inline long long counter_value(const std::string& text, const char* key) {
    const std::size_t klen = std::strlen(key);
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        if (eol - pos > klen + 1 && text.compare(pos, klen, key) == 0 && text[pos + klen] == ' ') {
            char* end = nullptr;
            const long long v = std::strtoll(text.c_str() + pos + klen + 1, &end, 10);
            return v;
        }
        pos = eol + 1;
    }
    return -1;
}

inline double psi_some_avg10(const std::string& text) {
    const std::size_t p = text.find("some avg10=");
    if (p == std::string::npos) return -1;
    return std::atof(text.c_str() + p + 11);
}

inline std::string read_text(const std::string& path, std::size_t cap = 1 << 20) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return std::string();
    std::string s;
    char buf[8192];
    while (f.read(buf, sizeof buf) || f.gcount() > 0) {
        s.append(buf, static_cast<std::size_t>(f.gcount()));
        if (s.size() >= cap) break;
    }
    return s;
}

inline long long kfd_evicted_ms(long pid, const std::string& root = "/sys/class/kfd/kfd/proc") {
    const std::string dir = root + "/" + std::to_string(pid);
    DIR* d = ::opendir(dir.c_str());
    if (!d) return -1;
    long long sum = 0;
    bool any = false;
    while (const dirent* e = ::readdir(d)) {
        if (std::strncmp(e->d_name, "stats_", 6) != 0) continue;
        const std::string t = read_text(dir + "/" + e->d_name + "/evicted_ms", 64);
        if (t.empty()) continue;
        sum += std::atoll(t.c_str());
        any = true;
    }
    ::closedir(d);
    return any ? sum : -1;
}

inline Snap take() {
    Snap s;
    s.t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    const std::string vm = read_text("/proc/vmstat");
    s.pswpin = std::max(0LL, counter_value(vm, "pswpin"));
    s.pswpout = std::max(0LL, counter_value(vm, "pswpout"));
    s.pgmajfault = std::max(0LL, counter_value(vm, "pgmajfault"));
    s.migrated_pages = std::max(0LL, counter_value(vm, "pgmigrate_success"));
    s.compact_stalls = std::max(0LL, counter_value(vm, "compact_stall"));
    const std::string mi = read_text("/proc/meminfo");
    s.mem_total_kb = std::max(0LL, field_kb(mi, "MemTotal:"));
    s.mem_avail_kb = std::max(0LL, field_kb(mi, "MemAvailable:"));
    s.swap_total_kb = std::max(0LL, field_kb(mi, "SwapTotal:"));
    s.swap_free_kb = std::max(0LL, field_kb(mi, "SwapFree:"));
    const std::string st = read_text("/proc/self/status");
    s.rss_kb = std::max(0LL, field_kb(st, "VmRSS:"));
    s.swap_kb = std::max(0LL, field_kb(st, "VmSwap:"));
    s.locked_kb = std::max(0LL, field_kb(st, "VmLck:"));
    s.pinned_kb = std::max(0LL, field_kb(st, "VmPin:"));
    s.psi_mem = psi_some_avg10(read_text("/proc/pressure/memory", 4096));
    s.psi_io = psi_some_avg10(read_text("/proc/pressure/io", 4096));
    s.evicted_ms = kfd_evicted_ms(static_cast<long>(::getpid()));
    return s;
}

inline Delta delta(const Snap& a, const Snap& b) {
    Delta d;
    d.secs = b.t - a.t;
    d.evicted_ms = (a.evicted_ms >= 0 && b.evicted_ms >= 0) ? b.evicted_ms - a.evicted_ms : -1;
    d.swap_in_mib = double(std::max(0LL, b.pswpin - a.pswpin)) * page_mib();
    d.swap_out_mib = double(std::max(0LL, b.pswpout - a.pswpout)) * page_mib();
    d.major_faults = std::max(0LL, b.pgmajfault - a.pgmajfault);
    d.migrated_pages = std::max(0LL, b.migrated_pages - a.migrated_pages);
    d.compact_stalls = std::max(0LL, b.compact_stalls - a.compact_stalls);
    return d;
}

inline bool window_is_stall(const Delta& d, const Snap& end) {
    if (d.evicted_ms >= 250) return true;
#ifdef HOST_PROBE_FALSIFIER_PRE_FIX
    (void)end;
    return false;
#else
    return d.swap_in_mib >= 128.0 && end.swap_kb >= 256 * 1024;
#endif
}

inline bool request_is_notable(const Delta& d) {
    return d.evicted_ms >= 250 || d.swap_in_mib >= 256.0 || d.swap_out_mib >= 512.0;
}

inline std::string with_commas(long long v) {
    std::string s = std::to_string(v < 0 ? -v : v), out;
    for (std::size_t i = 0; i < s.size(); ++i) {
        if (i && (s.size() - i) % 3 == 0) out += ',';
        out += s[i];
    }
    return v < 0 ? "-" + out : out;
}

inline std::string gib_text(long long kb) {
    char b[32];
    std::snprintf(b, sizeof b, "%.1f GiB", double(kb) / 1048576.0);
    return b;
}

struct TierState {
    std::atomic<long long> registered_bytes{0};
    std::atomic<long long> locked_bytes{0};
    std::atomic<long long> pinned_bytes{0};
    std::mutex mu;
    std::string why_not_locked, why_not_pinned;
};
inline TierState& tier() {
    static TierState* t = new TierState();
    return *t;
}
inline std::string tier_words() {
    TierState& t = tier();
    const long long reg = t.registered_bytes.load(), lck = t.locked_bytes.load(), pin = t.pinned_bytes.load();
    char b[260];
    if (reg <= 0) return "no pinned expert tier";
    if (lck >= reg) {
        if (pin >= reg) {
            std::snprintf(b, sizeof b, "the pinned expert tier (%.1f GiB) is locked in RAM and pinned: the kernel can neither swap it out nor move it", double(reg) / 1073741824.0);
        } else {
            std::snprintf(b, sizeof b, "the pinned expert tier (%.1f GiB) is locked in RAM (no swap-out) but %.1f GiB of it is not pinned: memory compaction can still move it", double(reg) / 1073741824.0, double(reg - pin) / 1073741824.0);
        }
        return b;
    }
    std::snprintf(b, sizeof b, "the pinned expert tier is NOT locked in RAM (%.1f of %.1f GiB): the kernel can swap it out", double(lck) / 1073741824.0, double(reg) / 1073741824.0);
    return b;
}

inline std::string facts(const Delta& d, const Snap& end) {
    std::string s;
    if (d.evicted_ms >= 0) s += "the driver stopped the card for " + with_commas(d.evicted_ms) + " ms, ";
    s += "the PC read " + with_commas((long long)(d.swap_in_mib + 0.5)) + " MiB back from swap and wrote " + with_commas((long long)(d.swap_out_mib + 0.5)) + " MiB out (" + with_commas(d.major_faults) + " major page faults)";
    if (d.migrated_pages >= 1000) s += "; the kernel moved " + with_commas(d.migrated_pages) + " pages of memory to other places (memory compaction" + (d.compact_stalls > 0 ? ", " + with_commas(d.compact_stalls) + " program(s) waited for it" : std::string()) + "): the driver stops the card whenever a page it reads is moved";
    s += "; " + gib_text(end.swap_kb) + " of this engine is in swap; the PC has " + gib_text(end.mem_avail_kb) + " RAM available and " + gib_text(end.swap_total_kb - end.swap_free_kb) + " of " + gib_text(end.swap_total_kb) + " swap used";
    if (end.psi_mem >= 0) {
        char b[48];
        std::snprintf(b, sizeof b, ", memory pressure %.0f %%", end.psi_mem);
        s += b;
    }
    return s;
}

inline void raise_memlock_soft_limit() {
    static std::once_flag once;
    std::call_once(once, [] {
        struct rlimit rl {};
        if (::getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY && (rl.rlim_max == RLIM_INFINITY || rl.rlim_cur < rl.rlim_max)) {
            rl.rlim_cur = rl.rlim_max;
            (void)::setrlimit(RLIMIT_MEMLOCK, &rl);
        }
    });
}

inline std::string memlock_words() {
    struct rlimit rl {};
    if (::getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return "unknown";
    auto one = [](rlim_t v) { return v == RLIM_INFINITY ? std::string("unlimited") : std::to_string(static_cast<unsigned long long>(v) >> 20) + " MiB"; };
    return "soft " + one(rl.rlim_cur) + ", hard " + one(rl.rlim_max);
}

inline std::atomic<long long>& nofile_raised_from() {
    static std::atomic<long long> v{-1};
    return v;
}
inline void raise_nofile_soft_limit() {
#ifdef HOST_PROBE_FALSIFIER_NO_NOFILE_RAISE
    return;
#else
    struct rlimit rl {};
    if (::getrlimit(RLIMIT_NOFILE, &rl) != 0 || rl.rlim_cur == RLIM_INFINITY) return;
    const rlim_t want = rl.rlim_max == RLIM_INFINITY ? (static_cast<rlim_t>(1) << 20) : rl.rlim_max;
    if (rl.rlim_cur >= want) return;
    const rlim_t was = rl.rlim_cur;
    rl.rlim_cur = want;
    if (::setrlimit(RLIMIT_NOFILE, &rl) == 0) {
        long long none = -1;
        nofile_raised_from().compare_exchange_strong(none, static_cast<long long>(was));
    }
#endif
}

inline long long open_file_count() {
    DIR* d = ::opendir("/proc/self/fd");
    if (!d) return -1;
    long long n = 0;
    while (const dirent* e = ::readdir(d)) {
        if (e->d_name[0] != '.') ++n;
    }
    ::closedir(d);
    return n > 0 ? n - 1 : 0;
}

inline std::string nofile_words() {
    struct rlimit rl {};
    if (::getrlimit(RLIMIT_NOFILE, &rl) != 0) return "unknown";
    const long long was = nofile_raised_from().load();
    std::string s = with_commas(open_file_count()) + " open of " + (rl.rlim_cur == RLIM_INFINITY ? std::string("unlimited") : with_commas(static_cast<long long>(rl.rlim_cur))) + " allowed";
    if (was >= 0) s += " (the engine raised the limit from " + with_commas(was) + ": every pinned range keeps one ring open)";
    return s;
}

inline bool lock_range(void* p, std::size_t n, std::string* why) {
#ifdef HOST_PROBE_FALSIFIER_PRE_FIX
    (void)p; (void)n; (void)why;
    return true;
#else
    raise_memlock_soft_limit();
    if (::mlock(p, n) == 0) return true;
    const int e = errno;
    if (why) *why = std::string(std::strerror(e)) + " (RLIMIT_MEMLOCK " + memlock_words() + "); raise it with `ulimit -l unlimited` or LimitMEMLOCK=infinity";
    return false;
#endif
}

inline void unlock_range(void* p, std::size_t n) {
#ifdef HOST_PROBE_FALSIFIER_PRE_FIX
    (void)p; (void)n;
#else
    if (p && n > 0) (void)::munlock(p, n);
#endif
}

inline bool pin_range_fd(void* p, std::size_t n, std::string* why, int* fd_out) {
    if (fd_out) *fd_out = -1;
#ifdef HOST_PROBE_FALSIFIER_PRE_FIX
    (void)p; (void)n; (void)why;
    return true;
#elif !defined(HOST_PROBE_HAVE_IO_URING)
    (void)p; (void)n;
    if (why) *why = "this build has no linux/io_uring.h";
    return false;
#else
    if (const char* v = std::getenv("STARLIGHT_FN_PIN_RING"); v && v[0] == '0') {
        if (why) *why = "STARLIGHT_FN_PIN_RING=0";
        return false;
    }
    raise_memlock_soft_limit();
    raise_nofile_soft_limit();
    struct io_uring_params prm;
    std::memset(&prm, 0, sizeof prm);
    const int fd = static_cast<int>(::syscall(SYS_io_uring_setup, 1, &prm));
    if (fd < 0) {
        const int e = errno;
        if (why) {
            *why = std::string("io_uring_setup: ") + std::strerror(e);
            *why += e == EMFILE ? " (this process's limit on open files: " + nofile_words() + "; `ulimit -n` raises it)" : " (kernel.io_uring_disabled? a container filter?)";
        }
        return false;
    }
    std::vector<struct iovec> v;
    const std::size_t chunk = std::size_t(512) << 20;
    for (std::size_t off = 0; off < n; off += chunk) v.push_back({static_cast<char*>(p) + off, std::min(chunk, n - off)});
    if (::syscall(SYS_io_uring_register, fd, IORING_REGISTER_BUFFERS, v.data(), static_cast<unsigned>(v.size())) < 0) {
        const int e = errno;
        ::close(fd);
        if (why) *why = std::string("pinning the pages (io_uring IORING_REGISTER_BUFFERS): ") + std::strerror(e) + " (RLIMIT_MEMLOCK " + memlock_words() + ")";
        return false;
    }
    if (fd_out) *fd_out = fd;
    return true;
#endif
}
inline void unpin_fd(int fd) {
    if (fd >= 0) (void)::close(fd);
}

struct BlockState {
    std::atomic<long long> live_bytes{0}, locked_bytes{0}, pinned_bytes{0}, blocks{0}, refused_locks{0}, refused_pins{0};
    std::mutex mu;
    std::unordered_map<const void*, std::pair<std::size_t, int>> ring;
    std::unordered_map<const void*, std::size_t> locked;
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> permanent_pins;
};
inline BlockState& blocks() {
    static BlockState* b = new BlockState();
    return *b;
}
inline bool pin_range(void* p, std::size_t n, std::string* why) {
    int fd = -1;
    if (!pin_range_fd(p, n, why, &fd)) return false;
    if (fd >= 0 && n > 0) {
        const auto lo = reinterpret_cast<std::uintptr_t>(p);
        BlockState& b = blocks();
        std::lock_guard<std::mutex> g(b.mu);
        b.permanent_pins.push_back({lo, lo + n});
    }
    return true;
}
inline bool is_range_pinned(std::uintptr_t lo, std::uintptr_t hi) {
    if (hi <= lo) return false;
    BlockState& b = blocks();
    std::lock_guard<std::mutex> g(b.mu);
    for (const auto& r : b.permanent_pins) {
        if (r.first <= lo && hi <= r.second) return true;
    }
    for (const auto& kv : b.ring) {
        if (kv.second.second < 0) continue;
        const auto blo = reinterpret_cast<std::uintptr_t>(kv.first);
        const auto bhi = blo + kv.second.first;
        if (blo <= lo && hi <= bhi) return true;
    }
    return false;
}
inline void track_block(void* p, std::size_t n) {
    BlockState& b = blocks();
    b.live_bytes += static_cast<long long>(n);
    ++b.blocks;
    std::string why;
    if (!lock_range(p, n, &why)) {
        ++b.refused_locks;
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "flash_next: WARNING: the engine's page-locked host buffers are NOT locked in RAM (%s): the kernel can swap them out and the card stops until they are read back\n", why.c_str());
        return;
    }
    b.locked_bytes += static_cast<long long>(n);
    int fd = -1;
    if (!pin_range_fd(p, n, &why, &fd)) {
        ++b.refused_pins;
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "flash_next: the engine's page-locked host buffers are locked in RAM but NOT pinned (%s): memory compaction can still move them and the card pauses for a moment each time\n", why.c_str());
        std::lock_guard<std::mutex> g(b.mu);
        b.locked[p] = n;
        return;
    }
    b.pinned_bytes += static_cast<long long>(n);
    std::lock_guard<std::mutex> g(b.mu);
    b.locked[p] = n;
    if (fd >= 0) b.ring[p] = {n, fd};
    else b.ring[p] = {n, -1};
}
inline void untrack_block(void* p) {
    BlockState& b = blocks();
    std::size_t n = 0;
    int fd = -1;
    bool was_locked = false, was_pinned = false;
    {
        std::lock_guard<std::mutex> g(b.mu);
        if (auto it = b.ring.find(p); it != b.ring.end()) {
            n = it->second.first;
            fd = it->second.second;
            was_pinned = true;
            b.ring.erase(it);
        }
        if (auto it = b.locked.find(p); it != b.locked.end()) {
            n = it->second;
            was_locked = true;
            b.locked.erase(it);
        }
    }
#ifndef HOST_PROBE_FALSIFIER_NO_UNPIN
    unpin_fd(fd);
#else
    (void)fd;
#endif
    if (was_pinned) b.pinned_bytes -= static_cast<long long>(n);
    if (was_locked) b.locked_bytes -= static_cast<long long>(n);
    if (was_locked || was_pinned) {
        b.live_bytes -= static_cast<long long>(n);
        --b.blocks;
    }
}
inline std::string blocks_words() {
    BlockState& b = blocks();
    const long long live = b.live_bytes.load(), lck = b.locked_bytes.load(), pin = b.pinned_bytes.load();
    char s[300];
    if (b.blocks.load() <= 0 && live <= 0) return "no page-locked host buffers yet";
    if (lck >= live && pin >= live) {
        std::snprintf(s, sizeof s, "the page-locked host buffers (%.2f GiB in %lld blocks) are locked in RAM and pinned", double(live) / 1073741824.0, b.blocks.load());
    } else if (lck >= live) {
        std::snprintf(s, sizeof s, "the page-locked host buffers (%.2f GiB) are locked in RAM but %.2f GiB of them are not pinned: memory compaction can still move them", double(live) / 1073741824.0, double(live - pin) / 1073741824.0);
    } else {
        std::snprintf(s, sizeof s, "the page-locked host buffers are NOT all locked in RAM (%.2f of %.2f GiB): the kernel can swap them out", double(lck) / 1073741824.0, double(live) / 1073741824.0);
    }
    return s;
}

inline std::string host_words() { return tier_words() + "; " + blocks_words(); }

class Watch {
public:
    Watch() = default;
    Watch(const Watch&) = delete;
    Watch& operator=(const Watch&) = delete;
    ~Watch() { stop(); }

    static bool disabled() {
        static const bool off = [] {
            const char* v = std::getenv("STARLIGHT_FN_HOST_WATCH");
            return v && v[0] == '0';
        }();
        return off;
    }

    Snap snap() const { return disabled() ? Snap() : take(); }

    void start() {
        if (th_.joinable() || disabled()) return;
        const Snap s = take();
        std::fprintf(stderr, "flash_next: host: RAM %s (%s available), swap %s (%s used), this engine %s resident, %s locked and %s pinned; %s; memory lock limit %s; open files %s; swap-out of the engine's memory is %s\n",
                     gib_text(s.mem_total_kb).c_str(), gib_text(s.mem_avail_kb).c_str(), gib_text(s.swap_total_kb).c_str(), gib_text(s.swap_total_kb - s.swap_free_kb).c_str(), gib_text(s.rss_kb).c_str(),
                     gib_text(s.locked_kb).c_str(), gib_text(s.pinned_kb).c_str(), host_words().c_str(), memlock_words().c_str(), nofile_words().c_str(), cgroup_no_swap() ? "switched off for this engine (its cgroup has memory.swap.max 0)" : "possible (the engine is not started in a no-swap cgroup)");
        prev_ = s;
        th_ = std::thread([this] { run(); });
    }
    void stop() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        if (th_.joinable()) th_.join();
    }

    void request_begin() { inflight_.fetch_add(1, std::memory_order_relaxed); }
    void request_end() { inflight_.fetch_sub(1, std::memory_order_relaxed); }

    void note(const char* what, const Snap& since, bool always = false) const {
        if (disabled()) return;
        const Snap now = take();
        const Delta d = delta(since, now);
        if (!always && !request_is_notable(d)) return;
        std::fprintf(stderr, "serve: host during this request (%s, %.1f s): %s; %s\n", what, d.secs, facts(d, now).c_str(), host_words().c_str());
    }

private:
    static bool cgroup_no_swap() {
        const std::string cg = read_text("/proc/self/cgroup", 4096);
        const std::size_t p = cg.find("0::");
        if (p == std::string::npos) return false;
        std::size_t e = cg.find('\n', p);
        std::string path = cg.substr(p + 3, e == std::string::npos ? std::string::npos : e - p - 3);
        const std::string v = read_text("/sys/fs/cgroup" + path + "/memory.swap.max", 64);
        return !v.empty() && std::atoll(v.c_str()) == 0 && v[0] == '0';
    }

    void run() {
        std::unique_lock<std::mutex> lk(mu_);
        while (!stop_) {
            cv_.wait_for(lk, std::chrono::seconds(1), [this] { return stop_; });
            if (stop_) break;
            lk.unlock();
            tick();
            lk.lock();
        }
    }

    void tick() {
        const Snap cur = take();
        const Delta d = delta(prev_, cur);
        const bool bad = window_is_stall(d, cur);
        const int in_flight = inflight_.load(std::memory_order_relaxed);
        if (bad) {
            calm_ = 0;
            if (!episode_) {
                episode_ = true;
                ep_start_ = prev_;
                last_line_t_ = cur.t;
                std::fprintf(stderr, "flash_next: HOST STALL begins (%s): %s; %s\n", in_flight > 0 ? "a request is running" : "no request is running", facts(d, cur).c_str(), host_words().c_str());
            } else if (cur.t - last_line_t_ >= 30.0) {
                last_line_t_ = cur.t;
                const Delta all = delta(ep_start_, cur);
                std::fprintf(stderr, "flash_next: HOST STALL goes on (%.0f s so far): %s\n", all.secs, facts(all, cur).c_str());
            }
        } else if (episode_ && ++calm_ >= 3) {
            const Delta all = delta(ep_start_, cur);
            std::fprintf(stderr, "flash_next: HOST STALL over after %.0f s: %s; %s\n", all.secs, facts(all, cur).c_str(), host_words().c_str());
            episode_ = false;
        }
        prev_ = cur;
    }

    std::thread th_;
    std::mutex mu_;
    std::condition_variable cv_;
    bool stop_ = false;
    std::atomic<int> inflight_{0};
    Snap prev_, ep_start_;
    bool episode_ = false;
    int calm_ = 0;
    double last_line_t_ = 0;
};

}
