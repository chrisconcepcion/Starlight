#include "runtime/tp2/tp_lane_reports.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

using namespace starlight;
using namespace starlight::runtime::tp2;

static int failures     = 0;
static long long checks = 0;
#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        ++checks;                                                              \
        if (!(cond)) {                                                         \
            ++failures;                                                        \
            std::printf("  FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);      \
            std::printf(__VA_ARGS__);                                          \
            std::printf("\n");                                                 \
        }                                                                      \
    } while (0)

struct Old {
    GenerationTimings timings;
    SpeculativeStats speculative;
};
static Old old_convert(const TpLaneNumbers& stats, int req_mtp_k, SpeculativeBackend options_backend) {
    Old res;
    res.timings.prefill_seconds = stats.prefill_ms / 1000.0;
    res.timings.decode_seconds = stats.decode_seconds;
    if (req_mtp_k > 0) {
        res.speculative.backend = options_backend != SpeculativeBackend::None ? options_backend : SpeculativeBackend::Mtp;
        res.speculative.enabled = true;
        res.speculative.draft_window = req_mtp_k;
        res.speculative.rounds = stats.rounds;
        res.speculative.drafted_tokens = stats.rounds * req_mtp_k + stats.extra_drafted_tokens;
        res.speculative.accepted_tokens = stats.accepted_drafts;
    }
    return res;
}

static bool same(const GenerationTimings& a, const GenerationTimings& b) {
    return a.prepare_seconds == b.prepare_seconds && a.first_token_seconds == b.first_token_seconds && a.vision_seconds == b.vision_seconds && a.prefill_seconds == b.prefill_seconds && a.decode_seconds == b.decode_seconds && a.total_seconds == b.total_seconds;
}
static bool same(const SpeculativeStats& a, const SpeculativeStats& b) {
    return a.backend == b.backend && a.enabled == b.enabled && a.draft_window == b.draft_window && a.rounds == b.rounds && a.drafted_tokens == b.drafted_tokens && a.accepted_tokens == b.accepted_tokens && a.fallback_steps == b.fallback_steps &&
           a.accepted_per_position == b.accepted_per_position;
}

static void test_parity() {
    long long cells = 0, differ = 0;
    for (const int k : {0, 1, 3, 7}) {
        for (const SpeculativeBackend be : {SpeculativeBackend::None, SpeculativeBackend::Mtp, SpeculativeBackend::DFlash2}) {
            for (const double pf : {0.0, 12.5, 4321.0}) {
                for (const double dec : {0.0, 0.75, 31.25}) {
                    for (const long rounds : {0L, 1L, 40L}) {
                        for (const long acc : {0L, 17L}) {
                            for (const long extra : {0L, 5L}) {
                                TpLaneReports r(3, k, be);
                                const TpLaneNumbers n{pf, dec, rounds, acc, extra};
                                r.record(1, n);
                                const Old want = old_convert(n, k, be);
                                ++cells;
                                if (!same(r.timings(1), want.timings) || !same(r.stats(1), want.speculative)) { ++differ; }
                            }
                        }
                    }
                }
            }
        }
    }
    CHECK(differ == 0 && cells == 4 * 3 * 3 * 3 * 3 * 2 * 2, "A1 the reports equal the old conversion in every cell (%lld cells, %lld differ)", cells, differ);
}

static void test_lanes() {
    TpLaneReports r(3, 3, SpeculativeBackend::Mtp);
    r.record(0, TpLaneNumbers{100.0, 1.0, 10, 20, 0});
    r.record(2, TpLaneNumbers{300.0, 3.0, 30, 60, 4});
    CHECK(r.timings(0).prefill_seconds == 0.1 && r.timings(2).prefill_seconds == 0.3 && r.timings(1).prefill_seconds == 0.0, "B1 each lane has its own numbers, a lane that recorded nothing has none");
    CHECK(r.stats(0).rounds == 10 && r.stats(2).rounds == 30 && r.stats(1).rounds == 0 && r.stats(1).enabled, "B2 and its own guessing numbers");
    CHECK(r.stats(2).drafted_tokens == 30 * 3 + 4 && r.stats(0).drafted_tokens == 30, "B3 drafted words are the rounds times the window and the extension's rows");
    r.clear(2);
    CHECK(r.timings(2).decode_seconds == 0.0 && r.stats(2).rounds == 0 && r.timings(0).decode_seconds == 1.0, "B4 a lane that takes a new chat reports nothing of the last, and only that lane");
    r.record(7, TpLaneNumbers{1, 1, 1, 1, 1});
    r.clear(9);
    CHECK(r.timings(7).prefill_seconds == 0.0 && r.stats(7).rounds == 0 && !r.stats(9).draft_window, "B5 a lane that does not exist is neither stored nor read");
    CHECK(r.timings(0).prefill_seconds == 0.1 && r.timings(0).decode_seconds == 1.0 && r.stats(0).rounds == 10 && r.stats(0).accepted_tokens == 20, "B5b a record or a clear of a lane that does not exist changes no lane that does");
    TpLaneReports plain(2, 0, SpeculativeBackend::None);
    plain.record(0, TpLaneNumbers{1000.0, 2.0, 5, 5, 0});
    CHECK(!plain.stats(0).enabled && plain.stats(0).rounds == 0 && plain.stats(0).backend == SpeculativeBackend::None && plain.timings(0).decode_seconds == 2.0, "B6 the plain speed reports no guessing and still reports its time");
    TpLaneReports mtp_none(1, 3, SpeculativeBackend::None);
    mtp_none.record(0, TpLaneNumbers{0, 0, 1, 1, 0});
    CHECK(mtp_none.stats(0).backend == SpeculativeBackend::Mtp, "B7 a window with no named backend is the MTP speed");
    TpLaneReports d2(1, 4, SpeculativeBackend::DFlash2);
    d2.record(0, TpLaneNumbers{0, 0, 1, 1, 0});
    CHECK(d2.stats(0).backend == SpeculativeBackend::DFlash2, "B8 the DFlash2 speed is named as it is, not as MTP");
}

static void test_threads() {
    TpLaneReports r(1, 3, SpeculativeBackend::Mtp);
    std::atomic<bool> stop{false};
    std::atomic<long long> torn{0}, reads{0};
    std::thread reader([&] {
        while (!stop.load()) {
            const SpeculativeStats s    = r.stats(0);
            const GenerationTimings t   = r.timings(0);
            if (s.drafted_tokens != s.rounds * 3) { ++torn; }
            if (t.decode_seconds / 1000.0 != t.prefill_seconds) { ++torn; }
            ++reads;
        }
    });
    for (long i = 1; i <= 200000; ++i) {
        r.record(0, TpLaneNumbers{static_cast<double>(i), static_cast<double>(i), i, 0, 0});
        if (i % 7 == 0) { r.clear(0); }
    }
    stop.store(true);
    reader.join();
    CHECK(torn.load() == 0 && reads.load() > 0, "C1 a read never sees half of a record (%lld torn of %lld reads)", torn.load(), reads.load());
}

int main() {
    test_parity();
    test_lanes();
    test_threads();
    std::printf("tp_lane_reports: %lld checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
