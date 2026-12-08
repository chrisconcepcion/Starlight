#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace {

int failures = 0;
int checks = 0;
void check(bool cond, const std::string& msg) {
    ++checks;
    if (!cond) { std::printf("  FAIL: %s\n", msg.c_str()); ++failures; }
    else       { std::printf("  ok: %s\n", msg.c_str()); }
}

struct RingModel {
    std::uint64_t stamp = 0;
    std::uint64_t step  = 0;
    const std::uint64_t slots;
    explicit RingModel(std::uint64_t n) : slots(n) {}

    std::pair<std::uint64_t, std::uint64_t> call() {
        const std::uint64_t s = ++stamp;
        const std::uint64_t slot = step % slots;
        ++step;
        return {s, slot};
    }
    std::pair<std::uint64_t, std::uint64_t> retry(std::pair<std::uint64_t, std::uint64_t> prev) { return prev; }

    void reset_step() {  }
    void rewind_stamp()  { stamp = 0; }
    void rewind_step()   { step = 0; }
};

bool accept(int bits, std::uint64_t seen, std::uint64_t expected) {
    if (bits == 32) return (std::uint32_t)seen >= (std::uint32_t)expected;
    return seen >= expected;
}

void leg_pairing() {
    RingModel r(128);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> seen;
    constexpr int kCalls = 400000;
    seen.reserve(kCalls);
    for (int i = 0; i < kCalls; ++i) { if (i % 32 == 0) r.reset_step(); seen.push_back(r.call()); }
    {
        auto probe = seen;
        probe[7] = probe[6];
        std::sort(probe.begin(), probe.end());
        bool caught = false;
        for (size_t i = 1; i < probe.size(); ++i) if (probe[i] == probe[i - 1]) caught = true;
        check(caught, "DETECTOR SELF-TEST: a planted (stamp,slot) twin IS found by the scan this leg depends on");
    }
    std::sort(seen.begin(), seen.end());
    bool dup = false;
    for (size_t i = 1; i < seen.size(); ++i) if (seen[i] == seen[i - 1]) dup = true;
    check(!dup, "PAIRING: 400k calls across 3125 resets + 3120 ring trips share no (stamp,slot) twin");

    RingModel a(128); const auto early = a.call(); a.step = early.second;
    const auto late = a.call();
    check(late.second == early.second && late.first != early.first,
          "PAIRING: the reused slot is reached again (same position) under a DIFFERENT stamp — the stamp difference is the ONLY thing distinguishing fresh from recycled");
    check(!accept(64, early.first, late.first), "DIRECTION stale-HIGH: an older stamp never passes a newer expectation");
    check(accept(64, late.first, late.first),   "DIRECTION fresh: the matching stamp does pass (the leg can fail — it is not always-true)");
    check(accept(64, late.first, early.first),  "DIRECTION monotonic: a newer stamp dominates an older expectation (retry safety)");
}

void leg_reset() {
    RingModel r(128);
    for (int i = 0; i < 500; ++i) r.call();
    const std::uint64_t s_before = r.stamp, p_before = r.step;
    r.reset_step();
    check(r.stamp == s_before && r.step == p_before,
          "RESET: the shipped reset_step shape leaves BOTH domains untouched (no flag-zeroing, no stamp rewind)");
    const auto nxt = r.call();
    check(nxt.first == s_before + 1, "RESET: the next call's stamp strictly dominates everything published before the boundary");

    RingModel bad(128);
    for (int i = 0; i < 500; ++i) bad.call();
    bad.rewind_stamp();
    const auto fresh = bad.call();
    check(fresh.first == 1 && fresh.first < s_before,
          "NEGATIVE (stale-HIGH blindness): zeroing the stamp at reset makes request 2's stamps indistinguishable from never-published — the exact auto-accept hole item 7 closed");
    check(accept(64, s_before, fresh.first),
          "NEGATIVE: a pre-reset stamp now SATISFIES a post-reset expectation (accepted recycle = conviction shape)");

    RingModel part(128); const auto in_flight = part.call(); part.call();
    part.rewind_step();
    bool re_published = false;
    for (int i = 0; i < 1000; ++i) { auto c = part.call(); if (c.second == in_flight.second && c.first > in_flight.first) { re_published = true; break; } }
    check(re_published, "NEGATIVE (position rewind): a rewound slot map DOES eventually re-publish the in-flight slot — the wedge is a LAG/timing death (request 20's shape), not a permanent hole; stating which the model can and cannot show");
}

void leg_width() {
    const std::uint64_t gap = std::uint64_t(1) << 32;
    RingModel r(128);
    auto first_call = r.call();
    r.stamp += gap - 1; r.step += gap - 1;
    auto after_wrap = r.call();
    check((std::uint32_t)after_wrap.first == (std::uint32_t)first_call.first &&
          after_wrap.second == first_call.second,
          "WIDTH(32): at the wrap two DISTINCT calls share one (stamp32, slot) twin — pairing non-injective, the recycled slot is indistinguishable from the fresh commit");
    check(after_wrap.first != first_call.first,
          "WIDTH(64): the same two calls keep DISTINCT stamps at 64 bits — the arithmetic is sound, only the wire width is not");
    check(!accept(32, after_wrap.first, first_call.first + 1),
          "WIDTH(32): a genuinely NEWER publish compares BELOW the next expectation — the poll reads NOT-YET and the call retries to its bound (loud class: AR-RETRY -> AR-FAILOUT, not a silent false-accept)");
    check(accept(64, after_wrap.first, first_call.first + 1),
          "WIDTH(64): the identical ordering passes at 64 bits (the law my differential §3 states: 64-bit or a 63-safe mask)");
    std::printf("  note: WIDTH residual measured-reachable at ~2^31 calls/rank (the Impl comment's own"
                " quote, one_shot_allreduce.cu:294-296); a census boot carries 1,470 AR step lines"
                " (G18d, measured) => ~1.5M such boots to the wrap, and BOTH outcomes above are"
                " detectable — one is a false-accept (silent), one a retry-to-bound (loud). TP4's call"
                " counts are where this stops being remote — that is the row this leg exists for.\n");
}

}

int main() {
    std::printf("ring_pairing_props: the family law as arithmetic (host, zero-device)\n");
    leg_pairing();
    leg_reset();
    leg_width();
    std::printf("ring_pairing_props: %d checks, %d failure(s) — %s\n", checks, failures,
                failures ? "RED" : "PASS");
    if (checks < 10) { std::printf("INSTRUMENT-ERROR: check count %d is below the shipped arm count\n", checks); return 2; }
    return failures ? 1 : 0;
}
