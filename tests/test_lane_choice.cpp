#include "runtime/engine/lane_choice.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

using starlight::runtime::LaneCandidate;
using starlight::runtime::lane_choice_prefers;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) { ++failures; }
}

std::uint32_t scan(const std::vector<LaneCandidate>& lanes) {
    const LaneCandidate* selected = nullptr;
    for (const LaneCandidate& c : lanes) {
        if (selected == nullptr || lane_choice_prefers(c, *selected)) { selected = &c; }
    }
    return selected->lane;
}

std::uint32_t scan_old(const std::vector<LaneCandidate>& lanes) {
    const LaneCandidate* selected = nullptr;
    for (const LaneCandidate& c : lanes) {
        if (selected == nullptr || c.reuse > selected->reuse) { selected = &c; }
    }
    return selected->lane;
}

}

int main() {
    const std::vector<LaneCandidate> side{{0, 0, 100000}, {1, 0, 0}};
    check(scan(side) == 1, "unrelated request -> the EMPTY lane (the 100k conversation survives)");
    check(scan_old(side) == 0, "RED reference: the pre-fix rule picked lane 0 and destroyed the 100k conversation");

    const std::vector<LaneCandidate> back{{0, 99935, 100000}, {1, 0, 214}};
    check(scan(back) == 0, "the matching lane wins whatever the other lane holds");

    const std::vector<LaneCandidate> two{{0, 0, 40000}, {1, 0, 900}};
    check(scan(two) == 1, "both lanes retained, no match -> the shorter retained conversation is the one lost");
    const std::vector<LaneCandidate> two_rev{{0, 0, 900}, {1, 0, 40000}};
    check(scan(two_rev) == 0, "the same, lanes swapped");

    const std::vector<LaneCandidate> shared{{0, 10000, 50000}, {1, 10000, 20000}};
    check(scan(shared) == 1, "equal reuse -> the shorter retained conversation is replaced");

    const std::vector<LaneCandidate> tie{{0, 0, 0}, {1, 0, 0}, {2, 0, 0}};
    check(scan(tie) == 0, "an idle server (all lanes empty) still picks lane 0");

    check(scan({{0, 0, 123456}}) == 0, "one lane: that lane");

    const std::vector<LaneCandidate> partial{{0, 3000, 90000}, {1, 8000, 200000}, {2, 0, 0}};
    check(scan(partial) == 1, "most reuse wins even when that lane holds the longest conversation");

    const std::vector<LaneCandidate> stamp_old_first{{0, 0, 500, 9}, {1, 0, 500, 3}};
    check(scan(stamp_old_first) == 1, "equal reuse, equal retained -> the lane admitted longest ago (smaller stamp) is replaced");
    const std::vector<LaneCandidate> stamp_old_first_rev{{0, 0, 500, 3}, {1, 0, 500, 9}};
    check(scan(stamp_old_first_rev) == 0, "the same, lanes swapped");
    const std::vector<LaneCandidate> stamp_vs_retained{{0, 0, 900, 5}, {1, 0, 40000, 1}};
    check(scan(stamp_vs_retained) == 0, "the shorter retained conversation beats the older stamp (destroying the least work comes first)");
    const std::vector<LaneCandidate> stamp_vs_reuse{{0, 5000, 100, 9}, {1, 0, 0, 1}};
    check(scan(stamp_vs_reuse) == 0, "reuse beats the stamp");
    const std::vector<LaneCandidate> stamp_inert{{0, 0, 500, 0}, {1, 0, 500, 0}};
    check(scan(stamp_inert) == 0, "stamps all 0: the rule is inert, the lower lane stays");
    {
        std::vector<LaneCandidate> lanes{{0, 0, 800, 1}, {1, 0, 800, 2}};
        std::uint64_t clock = 3;
        std::uint32_t previous = 99;
        bool alternates = true;
        for (int i = 0; i < 6; ++i) {
            const std::uint32_t pick = scan(lanes);
            if (pick == previous) { alternates = false; }
            previous = pick;
            lanes[pick].last_admit = clock++;
        }
        check(alternates, "equal lanes + unrelated requests: the choice alternates (RED reference: the stamp-less rule keeps picking lane 0)");
        std::vector<LaneCandidate> no_stamp{{0, 0, 800, 0}, {1, 0, 800, 0}};
        check(scan(no_stamp) == 0 && scan(no_stamp) == 0, "RED reference: without stamps the same lane is picked every time");
    }

    bool all_ok = true;
    int cases   = 0;
    const std::array<std::uint32_t, 3> vals{0, 5, 9};
    const std::array<std::uint64_t, 3> stamps{0, 2, 7};
    for (std::uint32_t a = 0; a < 3; ++a) {
        for (std::uint32_t b = 0; b < 3; ++b) {
            for (std::uint32_t c = 0; c < 3; ++c) {
                for (std::uint32_t d = 0; d < 3; ++d) {
                    for (std::uint32_t e = 0; e < 3; ++e) {
                        for (std::uint32_t f = 0; f < 3; ++f) {
                            for (std::uint32_t sa = 0; sa < 3; ++sa) {
                                for (std::uint32_t sb = 0; sb < 3; ++sb) {
                                    for (std::uint32_t sc = 0; sc < 3; ++sc) {
                                        const std::vector<LaneCandidate> lanes{{0, vals[a], vals[b], stamps[sa]},
                                                                               {1, vals[c], vals[d], stamps[sb]},
                                                                               {2, vals[e], vals[f], stamps[sc]}};
                                        std::uint32_t best = 0;
                                        for (std::uint32_t i = 1; i < 3; ++i) {
                                            const LaneCandidate& x = lanes[i];
                                            const LaneCandidate& y = lanes[best];
                                            if (x.reuse > y.reuse ||
                                                (x.reuse == y.reuse && x.retained_tokens < y.retained_tokens) ||
                                                (x.reuse == y.reuse && x.retained_tokens == y.retained_tokens &&
                                                 x.last_admit < y.last_admit)) {
                                                best = i;
                                            }
                                        }
                                        ++cases;
                                        if (scan(lanes) != best) { all_ok = false; }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    char what[160];
    std::snprintf(what, sizeof(what), "exhaustive: %d three-lane cases agree with the (reuse desc, retained asc, stamp asc, lane asc) order", cases);
    check(all_ok, what);

    std::printf(failures == 0 ? "ALL PASS\n" : "%d FAILED\n", failures);
    return failures == 0 ? 0 : 1;
}
