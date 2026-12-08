#include "core/multi_gpu/argmax_routing.h"
#include "core/multi_gpu/gather_capacity.h"
#include "core/multi_gpu/rank_index.h"

#include <cstdio>
#include <exception>
#include <string>

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  %s: %s\n", cond ? "ok" : "FAIL", what);
    if (!cond) g_fail = 1;
}

bool throws_at(int world, bool ring_exists) {
    try {
        starlight::multi_gpu::require_argmax_transport(world, ring_exists);
        return false;
    } catch (const std::exception& e) {
        const char* m = e.what();
        if (world != 2) {
            const std::string needle = "world=" + std::to_string(world);
            if (std::string(m).find(needle) == std::string::npos) {
                std::printf("  FAIL: refusal at world=%d does not name the world: %s\n", world, m);
                g_fail = 1;
            }
        }
        return true;
    }
}

}

int main() {
    std::printf("GATE-2 argmax routing cell (TpGroup::require_argmax_transport, host-only)\n");

    check(!throws_at(2, true),
          "world=2 WITH the one-shot ring: takes the unconditional path, no throw");

    check(throws_at(4, false),
          "world=4 WITHOUT the ring: THROWS (pre-A-4 this was the silent-null return)");

    check(throws_at(3, false), "world=3 WITHOUT the ring: THROWS (class arm)");
    check(throws_at(8, false), "world=8 WITHOUT the ring: THROWS (class arm)");
    check(throws_at(16, false), "world=16 WITHOUT the ring: THROWS (class arm)");

    check(!throws_at(4, true),
          "world=4 WITH a ring (the R1 future): PASSES — this cell must not block the real arm");
    check(!throws_at(8, true),
          "world=8 WITH a ring: PASSES (class arm for the same future)");

    check(throws_at(1, false), "world=1 WITHOUT a ring: THROWS (no silent accept)");

    if (g_fail == 0) {
        std::printf("tp_argmax_routing_host: all arms passed (refusal armed, pass-path live)\n");
    } else {
        std::printf("tp_argmax_routing_host: FAILURES PRESENT — a routing arm can go silent.\n");
    }

    using starlight::multi_gpu::checked_rank_index;
    auto throws_idx = [](int r, std::size_t world, const char* must_name = nullptr) {
        try {
            (void)checked_rank_index(r, world);
            return false;
        } catch (const std::exception& e) {
            const std::string m = e.what();
            if (m.find("world=") == m.npos && m.find("world of") == m.npos) {
                std::printf("  FAIL: index refusal at rank=%d world=%zu does not name the world: %s\n",
                            r, world, m.c_str());
                g_fail = 1;
            }
            if (must_name != nullptr && m.find(must_name) == m.npos) {
                std::printf("  FAIL: index refusal at rank=%d world=%zu does not name '%s': %s\n",
                            r, world, must_name, m.c_str());
                g_fail = 1;
            }
            return true;
        }
    };
    check(!throws_idx(0, 2), "rank(0) in a world of 2: PASSES (shipped path live)");
    check(!throws_idx(1, 2), "rank(1) in a world of 2: PASSES (the other shipped rank)");
    check(!throws_idx(3, 4), "rank(3) in a world of 4: PASSES (world=4 must be addressable)");
    check(!throws_idx(0, 1), "rank(0) in a world of 1: PASSES (degenerate world, valid index)");
    check(throws_idx(2, 2), "rank(2) in a world of 2: THROWS (pre-A-4 this ALIASED rank 1's state)");
    check(throws_idx(1, 1), "rank(1) in a world of 1: THROWS (the same alias at the smallest world)");
    check(throws_idx(4, 4), "rank(4) in a world of 4: THROWS (off-by-one, class arm)");
    check(throws_idx(-1, 2, "NEGATIVE"),
          "rank(-1) in a world of 2: THROWS and NAMES IT NEGATIVE (not an off-by-one in disguise)");
    check(throws_idx(999999, 4), "rank(999999) in a world of 4: THROWS (no wrap on a big index)");
    check(!throws_idx(2, 4), "rank(2) in a world of 4: PASSES (the same index is legal one world up)");
    bool identity_ok = true;
    for (int r = 0; r < 8; ++r) {
        if (checked_rank_index(r, 8) != static_cast<std::size_t>(r)) { identity_ok = false; }
    }
    check(identity_ok, "in-range indices return THEMSELVES for r=0..7 (no clamp, no remap)");

    using starlight::multi_gpu::require_gather_capacity;
    auto throws_cap = [](int world, std::size_t sendcount, std::size_t capacity, bool expect_arith = true) {
        try {
            require_gather_capacity(world, sendcount, capacity);
            return false;
        } catch (const std::exception& e) {
            const std::string m = e.what();
            if (expect_arith &&
                (m.find("sendcount=") == m.npos || m.find("buffer holds") == m.npos ||
                 m.find("short by") == m.npos)) {
                std::printf("  FAIL: capacity refusal at world=%d does not show its arithmetic: %s\n",
                            world, m.c_str());
                g_fail = 1;
            }
            return true;
        }
    };
    check(!throws_cap(2, 124160, 248320),
          "world=2, sendcount 124160, capacity 248320: PASSES (the shipped vocab-gather path, fits exactly)");
    check(!throws_cap(2, 100, 200), "world=2, 100x2 into 200: PASSES (arithmetic, not a special case)");
    check(!throws_cap(1, 100, 100), "world=1: PASSES at exact fit (gather of one = no growth)");
    check(!throws_cap(4, 62080, 248320),
          "world=4 with PROPERLY DERIVED shard (62080 x 4 = 248320): PASSES — the Class-2 fix must not be blocked by this guard");
    check(throws_cap(4, 124160, 248320),
          "world=4, sendcount 124160, capacity 248320: REFUSES (needs 496640 = 485 KiB past the end)");
    check(throws_cap(8, 124160, 248320), "world=8, same pair-sized shard: REFUSES (class arm)");
    check(throws_cap(3, 124160, 248320), "world=3, same pair-sized shard: REFUSES (class arm)");
    check(throws_cap(2, 100, 199), "world=2 needing 200 into 199: REFUSES (exact-fit boundary is load-bearing)");
    check(!throws_cap(2, 100, 201), "world=2 needing 200 into 201: PASSES (oversized buffer is legal)");
    check(throws_cap(4, 124160, 0), "world=4 with capacity unstated (0): REFUSES — optimistic default is not a guard");
    check(throws_cap(0, 100, 100, false),
          "world=0: REFUSES as not-a-rank-count (malformed-call arm; no product to print, named separately)");
    check(throws_cap(-1, 100, 100, false),
          "world=-1: REFUSES as not-a-rank-count (negative worlds are not a modulo either)");

    if (g_fail == 0) {
        std::printf("tp_argmax_routing_host: all three arm sets passed (routing refusal, index bound, gather capacity)\n");
    } else {
        std::printf("tp_argmax_routing_host: FAILURES PRESENT — an arm can go silent, alias, or overrun.\n");
    }
    return g_fail;
}
