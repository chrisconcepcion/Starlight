#pragma once


#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace starlight::flash_next::hostpressure {

struct Reading {
    double mem_available_gib;
    double psi_mem_some_avg10;
    double now_s;
};
using ReadFn = std::function<bool(Reading*)>;

inline double monotonic_now_s() {
    timespec ts{};
#ifdef CLOCK_MONOTONIC
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) / 1e9;
#else
    return static_cast<double>(std::time(nullptr));
#endif
}

static inline bool readings_from_proc(Reading* out) {
    out->now_s = monotonic_now_s();
    {
        FILE* f = std::fopen("/proc/meminfo", "r");
        if (!f) return false;
        char line[256];
        bool got = false;
        while (std::fgets(line, sizeof line, f))
            if (std::sscanf(line, "MemAvailable: %lf kB", &out->mem_available_gib) == 1) { out->mem_available_gib /= 1048576.0; got = true; break; }
        std::fclose(f);
        if (!got) return false;
    }
    {
        char line[256];
        FILE* f = std::fopen("/sys/fs/cgroup/memory.max", "r");
        if (f) {
            unsigned long long mx = 0;
            if (std::fgets(line, sizeof line, f) && line[0] != 'm' && std::sscanf(line, "%llu", &mx) == 1 && mx > 0) {
                std::fclose(f);
                double cur = 0.0;
                if ((f = std::fopen("/sys/fs/cgroup/memory.current", "r"))) {
                    unsigned long long v = 0;
                    if (std::fgets(line, sizeof line, f)) std::sscanf(line, "%llu", &v);
                    std::fclose(f);
                    cur = static_cast<double>(v) / 1048576.0;
                }
                const double cg_avail = static_cast<double>(mx) / 1048576.0 - cur;
                if (cg_avail < out->mem_available_gib) out->mem_available_gib = cg_avail;
            } else {
                std::fclose(f);
            }
        }
    }
    {
        out->psi_mem_some_avg10 = 0.0;
        FILE* f = std::fopen("/proc/pressure/memory", "r");
        if (f) {
            char line[256];
            while (std::fgets(line, sizeof line, f)) {
                float v = 0.f;
                if (std::sscanf(line, "some avg10=%f", &v) == 1) { out->psi_mem_some_avg10 = v; break; }
            }
            std::fclose(f);
        }
    }
    return true;
}

struct LockFns {
    std::function<bool(void*, std::size_t, std::string*)> lock;
    std::function<bool(void*, std::size_t, std::string*)> unlock;
};

enum : int { rank_none = 0, rank_arena = 1, rank_table = 2, rank_kv = 3, rank_slab = 4, rank_tier = 5 };
static const char* rank_name(int r) {
    switch (r) {
        case rank_arena: return "arena";
        case rank_table: return "table";
        case rank_kv:    return "kv";
        case rank_slab:  return "slab";
        case rank_tier:  return "tier";
        default:         return "?";
    }
}
static inline int rank_of_what(const char* what) {
    if (!what) return rank_tier;
    if (std::strstr(what, "arena")) return rank_arena;
    if (std::strstr(what, "per-layer table") || std::strstr(what, "table segment")) return rank_table;
    if (std::strstr(what, "KV") || std::strstr(what, "kv")) return rank_kv;
    if (std::strstr(what, "zero-copy")) return rank_slab;
    return rank_tier;
}

constexpr double kPsiShed = 2.0;
constexpr double kPsiRestore = 0.5;
constexpr double kShedCooldownS = 30.0;

constexpr std::size_t kRestoreSliceBytes = std::size_t(256) << 20;

constexpr double kAssignedWorkingSetGiB = 8.0;

struct LockLaw { bool ok = true; double room_gib = -1.0; };
inline LockLaw lock_law(double assignment_gib, double locked_gib, double need_gib, bool hot = false) {
    LockLaw l;
    if (assignment_gib <= 0.0) return l;
    l.room_gib = assignment_gib - (hot ? 0.0 : kAssignedWorkingSetGiB) - locked_gib;
    l.ok = need_gib <= l.room_gib;
    return l;
}

class Manager {
public:
    Manager(ReadFn read, LockFns fns, std::FILE* diag = stderr) : read_(std::move(read)), fns_(std::move(fns)), diag_(diag) {}

    void register_range(const char* what, void* p, std::size_t n) {
        if (!p || n == 0) return;
        std::lock_guard<SpinGuard> g(mu_);
        for (auto& r : ranges_)
            if (r.p == p && r.n == n) return;
        ranges_.push_back(Range{p, n, rank_of_what(what), true});
        ++generation_;
    }

    void set_assignment_gib(double gib) { std::lock_guard<SpinGuard> g(mu_); assignment_gib_ = gib < 0 ? 0.0 : gib; }
    double assignment_gib() const { std::lock_guard<SpinGuard> g(mu_); return assignment_gib_; }

    bool may_lock(std::size_t n, std::string* why, const char* what = nullptr) {
        Reading r{};
        if (!read_(&r)) return true;
        const bool hot = rank_of_what(what) == rank_tier;
        std::lock_guard<SpinGuard> g(mu_);
        (void)refresh_locked(r);
        if (state_ == State::shed || pressure_now(r)) {
            if (why) *why = "host lock budget exhausted (measured: MemAvailable " + gig(r.mem_available_gib) +
                            " GiB, PSI some " + pct(r.psi_mem_some_avg10) + "%, locked " + gig(locked_gib_) +
                            " GiB; the engine yields instead of fighting the host)";
            return false;
        }
#ifdef HOST_PRESSURE_FALSIFIER_NO_ASSIGNMENT_GATE
        (void)n;
#else
        const auto law = lock_law(assignment_gib_, locked_gib_, static_cast<double>(n) / 1073741824.0, hot);
        if (!law.ok) {
            if (why) *why = "the RAM assigned to this server is its lock ceiling (measured: assigned " + gig(assignment_gib_) +
                            " GiB, working set " + (hot ? gig(0.0) : gig(kAssignedWorkingSetGiB)) + " GiB charged to " +
                            (hot ? "the hot expert tier (inside the assignment the tier always gets its bytes; here the assignment itself is what is left)" : rank_name(rank_of_what(what))) +
                            ", already locked " + gig(locked_gib_) +
                            " GiB, this range " + gig(static_cast<double>(n) / 1073741824.0) + " GiB, room " + gig(law.room_gib) +
                            " GiB): this range stays unlocked and reads the page cache -- nothing above the assignment is locked, on any lane";
            return false;
        }
#endif
        (void)n;
        return true;
    }

    std::string tick() {
        Reading r{};
        if (!read_(&r)) return "";
        std::lock_guard<SpinGuard> g(mu_);
        return refresh_locked(r);
    }

    std::size_t locked_gib_x100() const { std::lock_guard<SpinGuard> g(mu_); return static_cast<std::size_t>(locked_gib_ * 100.0); }
    int state() const { std::lock_guard<SpinGuard> g(mu_); return static_cast<int>(state_); }

private:
    enum struct State : int { comfortable = 0, shed = 1 };
    struct Range { void* p; std::size_t n; int rank; bool locked; std::size_t restored = 0; bool refused = false; };
    struct SpinGuard {
        std::atomic_flag f = ATOMIC_FLAG_INIT;
        void lock() { while (f.test_and_set(std::memory_order_acquire)) {} }
        void unlock() { f.clear(std::memory_order_release); }
    };

    static std::string gig(double v) { char b[32]; std::snprintf(b, sizeof b, "%.2f", v); return b; }
    static std::string pct(double v) { char b[32]; std::snprintf(b, sizeof b, "%.1f", v); return b; }

    double locked_total() const {
        double s = 0;
        for (const auto& r : ranges_) s += static_cast<double>(r.locked ? r.n : r.restored) / 1073741824.0;
        return s;
    }
    bool pressure_now(const Reading& r) const {
        if (r.psi_mem_some_avg10 >= kPsiShed) return true;
        const double lt = locked_total();
        return lt > 0 && r.mem_available_gib < lt / 2.0;
    }

    std::string refresh_locked(const Reading& r) {
        locked_gib_ = locked_total();
        const double watermark = locked_gib_ / 2.0;
        const bool pressure = r.psi_mem_some_avg10 >= kPsiShed || (locked_gib_ > 0 && r.mem_available_gib < watermark);
        std::string acted;
        if (state_ == State::comfortable && pressure) {
            double shed_gib = 0;
            for (int rank = rank_arena; rank <= rank_tier && state_ == State::comfortable; ++rank) {
                for (auto& rg : ranges_) {
                    if (rg.rank != rank || !(rg.locked || rg.restored > 0)) continue;
                    std::string why;
                    (void)fns_.unlock(rg.p, rg.n, &why);
                    shed_gib += static_cast<double>(rg.locked ? rg.n : rg.restored) / 1073741824.0;
                    rg.locked = false;
                    rg.restored = 0;
                }
                if (rank == rank_arena || rank == rank_table) {
                    Reading r2{};
                    if (read_(&r2) && !pressure_now(r2)) break;
                }
            }
            state_ = State::shed;
            last_shed_s_ = r.now_s;
            char b[256];
            std::snprintf(b, sizeof b,
                          "flash_next: HOST PRESSURE: shed %.2f GiB of page locks (measured: MemAvailable %.2f GiB, PSI some %.1f%%, locked was %.2f GiB): the engine yields; "
                          "decode may stall on re-reads until the host is comfortable again\n",
                          shed_gib, r.mem_available_gib, r.psi_mem_some_avg10, locked_gib_);
            acted = b;
            if (diag_) std::fputs(b, diag_);
        } else if (state_ == State::shed && !pressure && r.now_s - last_shed_s_ >= kShedCooldownS) {
            std::size_t budget = kRestoreSliceBytes;
            for (int rank = rank_tier; rank >= rank_arena && budget > 0; --rank) {
                for (auto& rg : ranges_) {
                    if (rg.rank != rank || rg.locked || rg.refused || budget == 0) continue;
                    const std::size_t len = std::min(rg.n - rg.restored, budget);
                    std::string why;
                    if (fns_.lock(static_cast<char*>(rg.p) + rg.restored, len, &why)) {
                        rg.restored += len;
                        budget -= len;
                        restore_got_ += len;
                        if (rg.restored >= rg.n) { rg.locked = true; rg.restored = 0; }
                    } else {
                        rg.refused = true;
                    }
                }
            }
            ++restore_slices_;
            bool pending = false;
            for (const auto& rg : ranges_) if (!rg.locked && !rg.refused) pending = true;
            if (!pending) {
                if (restore_got_ > 0) {
                    state_ = State::comfortable;
                    char b[224];
                    std::snprintf(b, sizeof b, "flash_next: host comfortable again (MemAvailable %.2f GiB, PSI some %.1f%%): re-locked %.2f GiB in %d slices\n",
                                  r.mem_available_gib, r.psi_mem_some_avg10, static_cast<double>(restore_got_) / 1073741824.0, restore_slices_);
                    acted = b;
                    if (diag_) std::fputs(b, diag_);
                }
                for (auto& rg : ranges_) rg.refused = false;
                restore_got_ = 0;
                restore_slices_ = 0;
            }
        }
        locked_gib_ = locked_total();
        return acted;
    }

    ReadFn read_;
    LockFns fns_;
    std::FILE* diag_;
    mutable SpinGuard mu_;
    std::vector<Range> ranges_;
    State state_ = State::comfortable;
    double last_shed_s_ = 0;
    std::size_t restore_got_ = 0;
    int restore_slices_ = 0;
    double locked_gib_ = 0;
    double assignment_gib_ = 0;
    std::uint64_t generation_ = 0;
};

inline Manager*& engine_manager() {
    static Manager* m = nullptr;
    return m;
}

}
