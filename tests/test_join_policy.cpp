#include "lane_choice_model.h"
#include "runtime/tp2/join_policy.h"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace starlight::runtime::tp2;

static int failures = 0;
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

namespace {

LaneCacheEntry entry_of(std::vector<int> ledger) {
    LaneCacheEntry e;
    e.cache_valid           = !ledger.empty();
    e.cached_tokens         = std::move(ledger);
    e.gdn_ckpt_valid        = !e.cached_tokens.empty();
    e.gdn_ckpt_token_count  = e.cached_tokens.empty() ? -1 : 1;
    return e;
}

LaneCacheEntry entry_ckpt(std::vector<int> ledger, std::int64_t ckpt) {
    LaneCacheEntry e = entry_of(std::move(ledger));
    e.gdn_ckpt_token_count = ckpt;
    return e;
}

LaneCacheEntry entry_used(std::vector<int> ledger, std::uint64_t used) {
    LaneCacheEntry e = entry_of(std::move(ledger));
    e.last_used = used;
    return e;
}

std::vector<int> run_of(int first, int n) {
    std::vector<int> v(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) { v[static_cast<std::size_t>(i)] = first + i; }
    return v;
}

std::vector<int> prompt_like(const std::vector<int>& ledger, int same, int total, int own_first) {
    std::vector<int> p(ledger.begin(), ledger.begin() + same);
    for (int i = same; i < total; ++i) { p.push_back(own_first + i); }
    return p;
}

void test_choose_lane() {
    const std::vector<int> a = run_of(1000, 600), b = run_of(5000, 800), c = run_of(9000, 400);
    const std::vector<LaneCacheEntry> mem = {entry_of(a), entry_of(b), entry_of(c)};
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), mem, 0b111u, 3) == 0, "chat A to lane 0");
    CHECK(route_lane_choice(prompt_like(b, 500, 700, 70000), mem, 0b111u, 3) == 1, "chat B to lane 1");
    CHECK(route_lane_choice(prompt_like(c, 300, 700, 70000), mem, 0b111u, 3) == 2, "chat C to lane 2");
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), mem, 0b110u, 3) == 2, "its lane is busy: the free lane that holds the shortest chat");
    std::vector<int> half = a;
    for (std::size_t i = 200; i < half.size(); ++i) { half[i] += 777; }
    const std::vector<LaneCacheEntry> mem2 = {entry_of(a), entry_of(half), entry_of(c)};
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), mem2, 0b110u, 3) == 1, "the free lane with the longer start wins");
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), mem2, 0b101u, 3) == 0, "lane 0 is free and holds all of it");
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), mem2, 0b111u, 3) == 0, "two free lanes claim 500 and 200 tokens: the longer claim, in the lower lane");
    const std::vector<LaneCacheEntry> mem3 = {entry_of(half), entry_of(a), entry_of(c)};
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), mem3, 0b111u, 3) == 1, "two free lanes claim 200 and 500 tokens: the longer claim, in the higher lane");
    const std::vector<LaneCacheEntry> same_ckpt = {entry_ckpt(half, 100), entry_ckpt(a, 100), entry_of(c)};
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), same_ckpt, 0b111u, 3) == 1, "the same checkpoint in two lanes: the lane that holds more of the prompt wins");
    CHECK(join_lane_claim(prompt_like(a, 500, 700, 70000), mem2, 0) == 500 && join_lane_claim(prompt_like(a, 500, 700, 70000), mem2, 1) == 200 && join_lane_claim(prompt_like(a, 500, 700, 70000), mem2, 2) == 0,
          "join_lane_claim: 500, 200 and 0 tokens of the prompt in lanes 0, 1 and 2");
    CHECK(join_lane_claim(prompt_like(a, 500, 700, 70000), mem2, 7) == 0 && join_lane_claim(prompt_like(a, 500, 700, 70000), mem2, -1) == 0, "join_lane_claim: a lane the list does not name holds nothing");
    const std::vector<int> stranger = run_of(123456, 300);
    CHECK(route_lane_choice(stranger, mem, 0b111u, 3) == 2, "a stranger takes the lane that holds the shortest chat (C's, 400 tokens)");
    CHECK(route_lane_choice(stranger, mem, 0b110u, 3) == 2, "a stranger takes the shorter of the two free chats (C's lane)");
    CHECK(route_lane_choice(stranger, mem, 0b100u, 3) == 2, "a stranger takes the only free lane");
    CHECK(route_lane_choice(stranger, mem, 0u, 3) == -1, "no lane is free");
    const std::vector<LaneCacheEntry> twin = {entry_of(a), entry_of(a), entry_of(c)};
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), twin, 0b111u, 3) == 0, "a tie takes the lower lane");
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), twin, 0b110u, 3) == 1, "a tie among the free ones");
    const std::vector<LaneCacheEntry> short_list = {entry_of(a)};
    CHECK(route_lane_choice(stranger, short_list, 0b111u, 3) == 1, "lanes without an entry are empty: the stranger takes the lowest of them and does not push out the chat in lane 0");
    CHECK(route_lane_choice(stranger, short_list, 0b110u, 3) == 1, "... the lowest of them");
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), short_list, 0b110u, 3) == 1, "its lane is busy and the others hold nothing");
    CHECK(route_lane_choice(stranger, mem, 0b1000u, 3) == -1, "a bit above the lanes of the run is no lane");
    LaneCacheEntry stale = entry_of(a);
    stale.cache_valid = false;
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), {stale, entry_of(b), entry_of(c)}, 0b111u, 3) == 0, "a lane that is not valid has no claim (lowest free)");
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), {entry_of(b), stale, entry_of(a)}, 0b111u, 3) == 2, "... and the valid one holding it is chosen");
    CHECK(route_lane_choice({}, mem, 0b111u, 3) == 2, "no tokens, no match: a stranger");
}

void test_fallback_lane() {
    const std::vector<int> a = run_of(1000, 600), b = run_of(5000, 800), c = run_of(9000, 400);
    const std::vector<int> stranger = run_of(123456, 300);
    CHECK(route_lane_choice(stranger, {entry_of(a), entry_of({}), entry_of(c)}, 0b111u, 3) == 1, "A, -, C: the stranger takes the empty lane 1, not lane 0 (A's)");
    CHECK(route_lane_choice(stranger, {entry_of(a), entry_of(b), entry_of({})}, 0b111u, 3) == 2, "A, B, -: lane 2");
    CHECK(route_lane_choice(stranger, {entry_of({}), entry_of(b), entry_of(c)}, 0b111u, 3) == 0, "-, B, C: lane 0");
    CHECK(route_lane_choice(stranger, {entry_of(a), entry_of({}), entry_of({})}, 0b111u, 3) == 1, "A, -, -: the lowest empty lane");
    CHECK(route_lane_choice(stranger, {entry_of({}), entry_of({}), entry_of({})}, 0b111u, 3) == 0, "nothing anywhere: lane 0 (a lone chat keeps lane 0)");
    CHECK(route_lane_choice(stranger, {entry_of({}), entry_of(b), entry_of(c)}, 0b110u, 3) == 2, "lane 0 is empty but busy: it is not free; of B and C the shorter chat, C's lane");
    CHECK(route_lane_choice(stranger, {entry_used(a, 1), entry_used(b, 2), entry_of({})}, 0b111u, 3) == 2, "A (oldest), B, -: the empty lane");
    CHECK(route_lane_choice(stranger, {entry_used(a, 5), entry_used(b, 2), entry_used(c, 9)}, 0b111u, 3) == 2, "A 5, B 2, C 9: C's lane, the shortest chat, although B was used longest ago");
    CHECK(route_lane_choice(stranger, {entry_used(a, 1), entry_used(b, 7), entry_used(c, 3)}, 0b111u, 3) == 2, "A 1, B 7, C 3: C's lane, although A was used longest ago");
    const std::vector<int> a5 = run_of(1000, 500), b5 = run_of(5000, 500), c5 = run_of(9000, 500);
    CHECK(route_lane_choice(stranger, {entry_used(a5, 5), entry_used(b5, 2), entry_used(c5, 9)}, 0b111u, 3) == 1, "A 5, B 2, C 9, all 500 tokens: B's lane");
    CHECK(route_lane_choice(stranger, {entry_used(a5, 5), entry_used(b5, 7), entry_used(c5, 3)}, 0b111u, 3) == 2, "A 5, B 7, C 3, all 500 tokens: C's lane");
    CHECK(route_lane_choice(stranger, {entry_used(a5, 1), entry_used(b5, 7), entry_used(c5, 3)}, 0b111u, 3) == 0, "A 1, B 7, C 3, all 500 tokens: A's lane");
    CHECK(route_lane_choice(stranger, {entry_used(a5, 4), entry_used(b5, 4), entry_used(c5, 4)}, 0b111u, 3) == 0, "the same length and the same time: the lowest lane");
    CHECK(route_lane_choice(stranger, {entry_used(a5, 1), entry_used(b5, 9), entry_used(c5, 4)}, 0b110u, 3) == 2, "A is the oldest but its lane is busy: C's lane");
    LaneCacheEntry stale = entry_used(a, 1);
    stale.cache_valid = false;
    CHECK(route_lane_choice(stranger, {entry_used(b, 2), stale, entry_used(c, 3)}, 0b111u, 3) == 1, "a lane that is not valid is as good as empty");
    CHECK(route_lane_choice(prompt_like(a, 500, 700, 70000), {entry_used(a, 5), entry_used(b, 2), entry_of({})}, 0b110u, 3) == 2, "its lane is busy: the empty lane, not B's");
    CHECK(route_lane_choice(prompt_like(c, 300, 700, 70000), {entry_used(a, 1), entry_of({}), entry_used(c, 99)}, 0b111u, 3) == 2, "its own lane wins over an empty one");

}

void test_a_shared_start_is_not_a_claim() {
    const std::vector<int> header = run_of(1, 40);
    const auto chat = [&](int first, int n) { std::vector<int> v = header; for (int i = 0; i < n; ++i) { v.push_back(first + i); } return v; };
    const std::vector<int> a = chat(1000, 960);
    const std::vector<LaneCacheEntry> mem = {entry_ckpt(a, 768), entry_of({}), entry_of({})};
    const std::vector<int> stranger = chat(50000, 600);
    CHECK(route_lane_choice(stranger, mem, 0b111u, 3) == 1, "a chat that shares only the header with A takes an empty lane, not A's lane 0");
    CHECK(route_lane_choice(stranger, mem, 0b110u, 3) == 1, "(lane 0 busy: the lowest empty lane)");
    const std::vector<int> below = prompt_like(a, 700, 900, 60000);
    CHECK(route_lane_choice(below, mem, 0b111u, 3) == 1, "700 tokens in common, the lane's checkpoint at 768: nothing can be restored, the chat does not take A's lane");
    const std::vector<int> reach = prompt_like(a, 800, 900, 60001);
    CHECK(route_lane_choice(reach, mem, 0b111u, 3) == 0, "800 tokens in common, the lane's checkpoint at 768: the chat takes its lane");
    CHECK(route_lane_choice(prompt_like(a, 768, 900, 60002), mem, 0b111u, 3) == 0, "exactly at the checkpoint: restorable");
    CHECK(route_lane_choice(prompt_like(a, 767, 900, 60003), mem, 0b111u, 3) == 1, "one token short of the checkpoint: not");
    LaneCacheEntry nockpt = entry_ckpt(a, 768);
    nockpt.gdn_ckpt_valid = false;
    CHECK(route_lane_choice(reach, {nockpt, entry_of({}), entry_of({})}, 0b111u, 3) == 1, "a lane with no checkpoint is no claim");
}

void test_lone_chats_keep_their_lanes() {
    std::vector<LaneCacheEntry> mem(3);
    std::uint64_t tick = 0;
    struct Taken { int lane; std::size_t claim; };
    const auto serve = [&](const std::vector<int>& prompt) {
        const int lane = route_lane_choice(prompt, mem, 0b111u, 3);
        std::size_t claim = 0;
        if (lane >= 0 && mem[static_cast<std::size_t>(lane)].cache_valid) { claim = lane_lcp(prompt, mem[static_cast<std::size_t>(lane)].cached_tokens); }
        if (lane >= 0) {
            LaneCacheEntry& e = mem[static_cast<std::size_t>(lane)];
            e.cached_tokens = prompt;
            e.cache_valid   = true;
            e.last_used     = ++tick;
            e.gdn_ckpt_valid       = true;
            e.gdn_ckpt_token_count = static_cast<std::int64_t>(prompt.size()) - 64;
        }
        return Taken{lane, claim};
    };
    const std::vector<int> header = run_of(1, 40);
    const auto with_header = [&](std::vector<int> body) { std::vector<int> v = header; v.insert(v.end(), body.begin(), body.end()); return v; };
    std::vector<int> pa = with_header(run_of(1000, 3000)), pb = with_header(run_of(500000, 2500)), pc = with_header(run_of(900000, 2000));
    int lane_a = -1, lane_b = -1;
    std::size_t prev_a = 0, prev_b = 0;
    for (int turn = 0; turn < 6; ++turn) {
        const Taken ta = serve(pa);
        const Taken tb = serve(pb);
        if (turn == 0) {
            lane_a = ta.lane; lane_b = tb.lane;
            CHECK(lane_a >= 0 && lane_b >= 0 && lane_a != lane_b, "turn 0: two chats, two lanes (%d, %d)", lane_a, lane_b);
            CHECK(ta.claim == 0 && tb.claim == 0, "turn 0: both are read from nothing");
        } else {
            CHECK(ta.lane == lane_a, "turn %d: chat A finds its lane %d again (took %d)", turn, lane_a, ta.lane);
            CHECK(tb.lane == lane_b, "turn %d: chat B finds its lane %d again (took %d)", turn, lane_b, tb.lane);
            CHECK(ta.claim * 10 >= prev_a * 9, "turn %d: chat A reads only what is new (%zu of %zu tokens held)", turn, ta.claim, prev_a);
            CHECK(tb.claim * 10 >= prev_b * 9, "turn %d: chat B reads only what is new (%zu of %zu tokens held)", turn, tb.claim, prev_b);
        }
        prev_a = pa.size(); prev_b = pb.size();
        for (int i = 0; i < 400; ++i) { pa.push_back(20000000 + 1000 * turn + i); pb.push_back(30000000 + 1000 * turn + i); }
    }
    const Taken tc = serve(pc);
    CHECK(tc.lane >= 0 && tc.lane != lane_a && tc.lane != lane_b && tc.claim == 0, "a third chat takes the empty lane (%d) and pushes nobody out", tc.lane);
    const Taken ta2 = serve(pa);
    const Taken tb2 = serve(pb);
    CHECK(ta2.lane == lane_a && tb2.lane == lane_b && ta2.claim * 10 >= prev_a * 9 && tb2.claim * 10 >= prev_b * 9, "after the third chat A and B are still held (A %zu of %zu, B %zu of %zu)", ta2.claim, prev_a, tb2.claim, prev_b);
    const Taken tc2 = serve(pc);
    CHECK(tc2.lane == tc.lane && tc2.claim * 10 >= pc.size() * 9, "C is still held");
    const Taken td = serve(with_header(run_of(700000, 1500)));
    CHECK(td.lane == tc.lane, "a fourth chat takes the lane of the shortest chat (C's lane %d, took %d)", tc.lane, td.lane);
    const Taken ta3 = serve(pa);
    const Taken tb3 = serve(pb);
    CHECK(ta3.lane == lane_a && ta3.claim * 10 >= pa.size() * 9, "A is not pushed out by the fourth chat");
    CHECK(tb3.lane == lane_b && tb3.claim * 10 >= pb.size() * 9, "B is not pushed out by the fourth chat");
}

void test_plan_and_route_lanes() {
    for (JoinSpeed s : {JoinSpeed::DFlash2, JoinSpeed::Mtp, JoinSpeed::Plain}) {
        const JoinPlan p = join_runner_plan(s, true);
        CHECK(p.join_runner && p.pieces && p.why_not == JoinWhyNot::None, "speed %d with the join on: side by side, in pieces, no reason to wait", static_cast<int>(s));
        const JoinPlan q = join_runner_plan(s, false);
        CHECK(!q.join_runner && !q.pieces && q.why_not == JoinWhyNot::SwitchOff, "speed %d with STARLIGHT_JOIN=0: one lane, the reason is the switch", static_cast<int>(s));
    }
    CHECK(route_lanes(join_runner_plan(JoinSpeed::DFlash2, true), 3) == 3U, "the Fast speed keeps its three lanes");
    CHECK(route_lanes(join_runner_plan(JoinSpeed::Mtp, true), 2) == 2U, "the MTP speed keeps its two lanes");
    CHECK(route_lanes(join_runner_plan(JoinSpeed::Mtp, true), 4) == 4U, "the MTP speed keeps its four lanes");
    CHECK(route_lanes(join_runner_plan(JoinSpeed::Plain, true), 4) == 4U, "the plain speed keeps its four lanes");
    CHECK(route_lanes(join_runner_plan(JoinSpeed::Plain, true), 2) == 2U, "the plain speed with two asked has two lanes");
    CHECK(route_lanes(join_runner_plan(JoinSpeed::Plain, false), 3) == 1U, "a plain start with the join off has one lane");
    CHECK(route_lanes(join_runner_plan(JoinSpeed::Mtp, false), 3) == 1U, "an MTP start with the join off has one lane");
    CHECK(route_lanes(join_runner_plan(JoinSpeed::DFlash2, false), 2) == 1U, "a Fast start with the join off has one lane");
    CHECK(route_lanes(join_runner_plan(JoinSpeed::DFlash2, true), 0) == 1U, "no lanes asked: one");
    CHECK(route_lanes(join_runner_plan(JoinSpeed::DFlash2, true), -5) == 1U, "a negative count asked: one");
    CHECK(route_lanes(join_runner_plan(JoinSpeed::DFlash2, true), 1) == 1U, "one chat asked: one");
    CHECK(std::string(join_why_not_text(JoinWhyNot::None)).empty(), "no reason, no words");
    CHECK(std::string(join_why_not_text(JoinWhyNot::SwitchOff)) == "switch off", "the words for the switch");
}

void test_extension_rounds() {
    CHECK(d2_extension_round_allowed(false, 1), "a greedy round on a server of one lane extends");
    CHECK(d2_extension_round_allowed(false, 2), "a greedy round on a server of two lanes extends");
    CHECK(d2_extension_round_allowed(false, 3), "a greedy round on a server of three lanes extends");
    CHECK(d2_extension_round_allowed(false, 4), "a greedy round on a server of four lanes extends");
    CHECK(d2_extension_round_allowed(true, 1), "a sampled round on a server of one lane extends (the old one-chat runner did)");
    CHECK(!d2_extension_round_allowed(true, 2), "a sampled round on a server of two lanes keeps the block");
    CHECK(!d2_extension_round_allowed(true, 3), "a sampled round on a server of three lanes keeps the block");
    CHECK(!d2_extension_round_allowed(true, 4), "a sampled round on a server of four lanes keeps the block");
    CHECK(d2_extension_round_allowed(true, 0), "no lanes counted: one lane, a sampled round extends");
    CHECK(d2_extension_round_allowed(true, -3), "a negative count: one lane");
    CHECK(d2_extension_round_allowed(false, 0), "no lanes counted, greedy: extends");
}

}

int main() {
    test_choose_lane();
    test_fallback_lane();
    test_a_shared_start_is_not_a_claim();
    test_lone_chats_keep_their_lanes();
    test_plan_and_route_lanes();
    test_extension_rounds();
    std::printf("join policy: %lld checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
