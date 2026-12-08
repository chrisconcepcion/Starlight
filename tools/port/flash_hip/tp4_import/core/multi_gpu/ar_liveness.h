#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>

namespace starlight::multi_gpu {

inline constexpr int kArLivenessMaxWorld = 8;

inline std::uint64_t ar_deadline_ns() {
    static const std::uint64_t ns = []() {
        std::uint64_t v = 2000000000ull;
        if (const char* s = std::getenv("STARLIGHT_AR_DEADLINE_MS")) {
            const unsigned long long ms = std::strtoull(s, nullptr, 10);
            if (ms > 0) v = ms * 1000000ull;
        }
        return v;
    }();
    return ns;
}
inline constexpr std::uint64_t kArCallDeadlineNs = 2000000000ull;

inline constexpr int kDesyncWindow = 64;

inline constexpr std::uint32_t kArStatusStalePass = 4u;

inline constexpr int kArDiagAheadMark = -1;

inline constexpr std::uint64_t kArWatchdogPeriodMs = 250;

inline std::uint64_t ar_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (std::uint64_t)ts.tv_sec * 1000000000ull + (std::uint64_t)ts.tv_nsec;
}

inline std::uint64_t ar_age_ns(std::uint64_t now_ns, std::uint64_t stamp_ns) {
    return now_ns > stamp_ns ? now_ns - stamp_ns : 0ull;
}

struct ArProgress {
    volatile std::uint64_t inflight_since_ns;
    volatile int inflight_gen;
    volatile int inflight_slot;
};

struct ArDiagCell {
    volatile int flag;
    volatile int gen;
};
struct ArDiagMatrix {
    ArDiagCell cell[kArLivenessMaxWorld];
};

struct ArHeartbeat {
    volatile std::uint64_t seq;
    volatile std::uint64_t since_ns;
};

inline void ar_heartbeat_entry(ArHeartbeat* h) {
    h->since_ns = ar_now_ns();
    h->seq = h->seq + 1;
}
inline void ar_heartbeat_exit(ArHeartbeat* h) {
    h->seq = h->seq + 1;
    h->since_ns = 0;
}

struct ArWatchdogView {
    int world = 0;
    const ArProgress* progress[kArLivenessMaxWorld] = {};
    const ArDiagMatrix* diag[kArLivenessMaxWorld]   = {};
    const ArHeartbeat* heartbeat[kArLivenessMaxWorld] = {};
};

inline int ar_watchdog_scan(const ArWatchdogView& v, std::uint64_t now_ns,
                            std::uint64_t deadline_ns, int* out_kind = nullptr) {
    for (int r = 0; r < v.world; ++r) {
        if (const ArProgress* pr = v.progress[r]) {
            const std::uint64_t t = pr->inflight_since_ns;
            if (t != 0 && ar_age_ns(now_ns, t) > deadline_ns) {
                if (out_kind) *out_kind = 1;
                return r;
            }
        }
        if (const ArHeartbeat* hb = v.heartbeat[r]) {
            const std::uint64_t seq = hb->seq;
            const std::uint64_t t = hb->since_ns;
            if ((seq & 1ull) != 0 && t != 0 && ar_age_ns(now_ns, t) > deadline_ns) {
                if (out_kind) *out_kind = 2;
                return r;
            }
        }
    }
    return -1;
}

inline int ar_diag_max_ahead_delta(const ArDiagMatrix& m, int world, int self_rank,
                                   int self_gen, int* out_peer = nullptr) {
    int best = 0;
    int peer = -1;
    for (int p = 0; p < world; ++p) {
        if (p == self_rank) continue;
        const ArDiagCell& c = m.cell[p];
        if (c.flag == kArDiagAheadMark) {
            const int d = c.gen - self_gen;
            if (d > best) { best = d; peer = p; }
        }
    }
    if (out_peer) *out_peer = peer;
    return best;
}

inline int ar_watchdog_dump(std::FILE* out, const ArWatchdogView& v, int wedged_rank,
                            const char* tag, std::uint64_t now_ns) {
    std::uint64_t stamp = 0;
    if (0 <= wedged_rank && wedged_rank < v.world && v.progress[wedged_rank]) {
        stamp = v.progress[wedged_rank]->inflight_since_ns;
    }
    const char* clock_name = "inflight";
    if (stamp == 0 && 0 <= wedged_rank && wedged_rank < v.world && v.heartbeat[wedged_rank] &&
        v.heartbeat[wedged_rank]->since_ns != 0) {
        stamp = v.heartbeat[wedged_rank]->since_ns;
        clock_name = "crossing";
    }
    std::fprintf(out, "%s world=%d wedged_rank=%d t=+%llums since %s\n", tag, v.world,
                 wedged_rank, (unsigned long long)(stamp ? ar_age_ns(now_ns, stamp) / 1000000ull : 0ull),
                 clock_name);
    int lines = 1;
    for (int r = 0; r < v.world; ++r) {
        const ArProgress* pr = v.progress[r];
        const std::uint64_t since = pr ? pr->inflight_since_ns : 0;
        std::fprintf(out, "  rank%d gen=%d slot=%d inflight_ms=%llu", r,
                     pr ? pr->inflight_gen : 0, pr ? pr->inflight_slot : 0,
                     (unsigned long long)(since ? ar_age_ns(now_ns, since) / 1000000ull : 0ull));
        if (const ArHeartbeat* hb = v.heartbeat[r]) {
            const std::uint64_t cs = hb->since_ns;
            std::fprintf(out, " hb_seq=%llu hb_crossing_ms=%llu", (unsigned long long)hb->seq,
                         (unsigned long long)(cs ? ar_age_ns(now_ns, cs) / 1000000ull : 0ull));
        }
        if (const ArDiagMatrix* dm = v.diag[r]) {
            std::fprintf(out, " peers_last_seen={");
            for (int p = 0; p < v.world; ++p) {
                if (p == r) continue;
                std::fprintf(out, "%s%d:(f%d,g%d)", (p == (r == 0 ? 1 : 0)) ? "" : " ", p,
                             dm->cell[p].flag, dm->cell[p].gen);
            }
            std::fprintf(out, "}");
        }
        std::fprintf(out, "\n");
        ++lines;
    }
    return lines;
}

}
