#include "runtime/tp2/lane_pool_plan.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace starlight::runtime;
using namespace starlight::runtime::tp2;

namespace {

int failures = 0;
int checks   = 0;

void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", what);
    }
}

struct Rng {
    std::uint64_t s;
    std::uint32_t next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<std::uint32_t>(s >> 33);
    }
    std::uint32_t below(std::uint32_t n) { return n == 0 ? 0 : next() % n; }
    bool coin(std::uint32_t one_in) { return below(one_in) == 0; }
};

struct Counted { std::uint32_t text, backend; };

std::vector<Counted> oracle_counted(const std::vector<LanePoolLane>& lanes) {
    std::vector<Counted> c;
    for (const LanePoolLane& l : lanes) {
        if (l.kind == LaneKind::Running) { c.push_back({l.held_text, l.held_backend}); }
        else { c.push_back({std::min(l.retained_text, l.held_text), 0}); }
    }
    return c;
}

struct OracleResult {
    KvAdmission verdict;
    std::vector<Counted> target;
    std::uint32_t evict_mask;
};

OracleResult oracle_take(const LanePoolGeometry& geo, const std::vector<LanePoolLane>& lanes, std::size_t lane, std::uint32_t want_text, std::uint32_t want_backend) {
    const std::size_t n = lanes.size();
    const std::vector<Counted> counted = oracle_counted(lanes);
    OracleResult r;
    r.evict_mask = 0;
    for (const LanePoolLane& l : lanes) { r.target.push_back({l.held_text, l.held_backend}); }
    const bool has_backend = geo.backend_pool_pages != 0;
    if (want_text > geo.row_pages || want_text > geo.text_pool_pages || want_backend > (has_backend ? geo.row_pages : 0U) || want_backend > geo.backend_pool_pages) {
        r.verdict = KvAdmission::TooLarge;
        return r;
    }
    std::uint64_t others_text = 0, others_backend = 0;
    std::uint64_t committed_text = 0, committed_backend = 0;
    std::vector<std::size_t> evictable;
    for (std::size_t i = 0; i < n; ++i) {
        if (i == lane) { continue; }
        others_text += counted[i].text;
        others_backend += counted[i].backend;
        if (lanes[i].kind == LaneKind::Idle && counted[i].text > 0) { evictable.push_back(i); }
        else { committed_text += counted[i].text; committed_backend += counted[i].backend; }
    }
    const auto fits = [&](std::uint64_t other_t, std::uint64_t other_b) {
        return want_text + other_t <= geo.text_pool_pages && want_backend + other_b <= geo.backend_pool_pages;
    };
    if (fits(others_text, others_backend)) {
        r.verdict = KvAdmission::Admit;
        for (std::size_t i = 0; i < n; ++i) { r.target[i] = {counted[i].text, counted[i].backend}; }
        r.target[lane] = {want_text, want_backend};
        return r;
    }
    if (!fits(committed_text, committed_backend)) {
        r.verdict = KvAdmission::Wait;
        return r;
    }
    std::sort(evictable.begin(), evictable.end(), [&](std::size_t a, std::size_t b) {
        if (lanes[a].retained_tokens != lanes[b].retained_tokens) { return lanes[a].retained_tokens < lanes[b].retained_tokens; }
        if (lanes[a].last_used != lanes[b].last_used) { return lanes[a].last_used < lanes[b].last_used; }
        return a < b;
    });
    std::uint64_t t = others_text, b = others_backend;
    for (std::size_t i = 0; i < n; ++i) { r.target[i] = {counted[i].text, counted[i].backend}; }
    for (std::size_t v : evictable) {
        t -= counted[v].text;
        b -= counted[v].backend;
        r.target[v] = {0, 0};
        r.evict_mask |= 1U << v;
        if (fits(t, b)) { break; }
    }
    r.target[lane] = {want_text, want_backend};
    r.verdict = KvAdmission::AdmitAfterEviction;
    return r;
}

std::vector<LanePoolLane> random_lanes(Rng& rng, const LanePoolGeometry& geo, std::size_t n, bool allow_running = true) {
    std::vector<LanePoolLane> lanes(n);
    std::uint32_t text_left = geo.text_pool_pages, backend_left = geo.backend_pool_pages;
    for (std::size_t i = 0; i < n; ++i) {
        LanePoolLane& l = lanes[i];
        const std::uint32_t k = rng.below(allow_running ? 4 : 3);
        l.kind = k == 0 ? LaneKind::Idle : k == 1 ? LaneKind::Assigned : k == 2 ? LaneKind::Idle : LaneKind::Running;
        l.held_text = rng.coin(4) ? 0 : rng.below(std::min(text_left, geo.row_pages) + 1);
        text_left -= l.held_text;
        l.held_backend = std::min(backend_left, rng.below(geo.row_pages + 1));
        backend_left -= l.held_backend;
        if (l.kind == LaneKind::Running) {
            l.retained_text = 0;
        } else {
            l.retained_text = rng.coin(3) ? 0 : rng.coin(2) ? std::min(l.held_text, 1 + rng.below(3)) : rng.below(l.held_text + 1);
        }
        l.retained_tokens = l.retained_text == 0 ? 0 : rng.coin(2) ? l.retained_text * 64 : (l.retained_text - 1) * 64 + 1 + rng.below(64);
        l.last_used = 1 + rng.below(6);
    }
    return lanes;
}

bool same_target(const std::array<LanePoolTarget, kLanePoolMaxLanes>& got, const std::vector<Counted>& want) {
    for (std::size_t i = 0; i < want.size(); ++i) {
        if (got[i].text != want[i].text || got[i].backend != want[i].backend) { return false; }
    }
    return true;
}

void test_words() {
    const LanePoolGeometry geo{.text_pool_pages = 100, .backend_pool_pages = 0, .row_pages = 100};
    {
        std::vector<LanePoolLane> lanes(2);
        const LanePoolPlan p = lane_pool_plan_take(geo, lanes, 0, {100, 0});
        check(p.verdict == KvAdmission::Admit && p.target[0].text == 100 && p.target[1].text == 0 && p.evict_mask == 0, "an empty card gives one chat the whole pool");
    }
    {
        std::vector<LanePoolLane> lanes(2);
        lanes[0] = {LaneKind::Running, 70, 0, 0, 0, 1};
        const LanePoolPlan p = lane_pool_plan_take(geo, lanes, 1, {40, 0});
        check(p.verdict == KvAdmission::Wait && p.evict_mask == 0 && p.target[0].text == 70 && p.target[1].text == 0, "a chat that does not fit beside a chat that writes waits");
        const LanePoolPlan q = lane_pool_plan_take(geo, lanes, 1, {30, 0});
        check(q.verdict == KvAdmission::Admit && q.target[0].text == 70 && q.target[1].text == 30, "a chat that fits beside a chat that writes is admitted");
    }
    {
        std::vector<LanePoolLane> lanes(2);
        lanes[0] = {LaneKind::Idle, 90, 0, 20, 1200, 1};
        lanes[1] = {LaneKind::Idle, 0, 0, 0, 0, 0};
        const LanePoolPlan p = lane_pool_plan_take(geo, lanes, 1, {80, 0});
        check(p.verdict == KvAdmission::Admit && p.evict_mask == 0 && p.target[0].text == 20 && p.target[1].text == 80, "a finished lane is trimmed to the chat it retains, nobody is given up");
    }
    {
        std::vector<LanePoolLane> lanes(3);
        lanes[0] = {LaneKind::Idle, 30, 0, 30, 1900, 5};
        lanes[1] = {LaneKind::Idle, 30, 0, 30, 1800, 9};
        lanes[2] = {LaneKind::Idle, 0, 0, 0, 0, 0};
        const LanePoolPlan p = lane_pool_plan_take(geo, lanes, 2, {50, 0});
        check(p.verdict == KvAdmission::AdmitAfterEviction && p.evict_mask == 2U && p.target[0].text == 30 && p.target[1].text == 0 && p.target[2].text == 50,
              "the shortest retained chat is given up first, and only one");
        const LanePoolPlan q = lane_pool_plan_take(geo, lanes, 2, {80, 0});
        check(q.verdict == KvAdmission::AdmitAfterEviction && q.evict_mask == 3U && q.target[2].text == 80, "both are given up when one is not enough");
        const LanePoolPlan z = lane_pool_plan_take(geo, lanes, 2, {101, 0});
        check(z.verdict == KvAdmission::TooLarge && z.evict_mask == 0 && z.target[0].text == 30, "a request longer than the pool cannot be, and nothing is given up for it");
    }
    {
        std::vector<LanePoolLane> lanes(3);
        lanes[0] = {LaneKind::Idle, 30, 0, 30, 1900, 9};
        lanes[1] = {LaneKind::Idle, 30, 0, 30, 1900, 4};
        lanes[2] = {LaneKind::Idle, 0, 0, 0, 0, 0};
        const LanePoolPlan p = lane_pool_plan_take(geo, lanes, 2, {50, 0});
        check(p.verdict == KvAdmission::AdmitAfterEviction && p.evict_mask == 2U, "of two chats of one length the one used longest ago goes first");
    }
    {
        std::vector<LanePoolLane> lanes(3);
        lanes[0] = {LaneKind::Idle, 40, 0, 40, 2500, 1};
        lanes[1] = {LaneKind::Assigned, 40, 0, 40, 2500, 1};
        lanes[2] = {LaneKind::Idle, 0, 0, 0, 0, 0};
        const LanePoolPlan p = lane_pool_plan_take(geo, lanes, 0, {60, 0});
        check(p.verdict == KvAdmission::Admit && p.target[0].text == 60 && p.target[1].text == 40, "the taker continues its own chat and the assigned lane keeps its pages");
        const LanePoolPlan q = lane_pool_plan_take(geo, lanes, 2, {55, 0});
        check(q.verdict == KvAdmission::AdmitAfterEviction && q.evict_mask == 1U && q.target[1].text == 40 && q.target[0].text == 0, "the assigned lane is not given up, the idle one is");
        const LanePoolPlan w = lane_pool_plan_take(geo, lanes, 2, {80, 0});
        check(w.verdict == KvAdmission::Wait && w.evict_mask == 0, "when only an assigned lane stands in the way the request waits");
    }
    {
        const LanePoolGeometry g2{.text_pool_pages = 100, .backend_pool_pages = 100, .row_pages = 100};
        std::vector<LanePoolLane> lanes(2);
        lanes[0] = {LaneKind::Running, 30, 50, 0, 0, 1};
        const LanePoolPlan p = lane_pool_plan_take(g2, lanes, 1, {20, 60});
        check(p.verdict == KvAdmission::Wait, "the drafter's pool can be the one that makes a request wait");
        check(p.numbers.binding_is_backend && p.numbers.want_pages == 60 && p.numbers.pool_pages == 100 && p.numbers.free_pages == 50, "and the numbers are those of the drafter's pool");
        const LanePoolPlan q = lane_pool_plan_take(g2, lanes, 1, {20, 50});
        check(q.verdict == KvAdmission::Admit && q.target[1].text == 20 && q.target[1].backend == 50, "a request that fits both pools is admitted");
    }
    {
        const LanePoolGeometry g3{.text_pool_pages = 100, .backend_pool_pages = 0, .row_pages = 60};
        std::vector<LanePoolLane> lanes(2);
        const LanePoolPlan p = lane_pool_plan_take(g3, lanes, 0, {61, 0});
        check(p.verdict == KvAdmission::TooLarge, "a request longer than a row cannot be");
    }
    {
        std::vector<LanePoolLane> lanes(2);
        lanes[0] = {LaneKind::Idle, 30, 0, 50, 3200, 1};
        const LanePoolPlan p = lane_pool_plan_take(geo, lanes, 1, {70, 0});
        check(p.verdict == KvAdmission::Admit && p.target[0].text == 30 && p.target[1].text == 70, "a lane is counted at the smaller of what it holds and what it says it retains");
        const LanePoolPlan q = lane_pool_plan_take(geo, lanes, 1, {71, 0});
        check(q.verdict == KvAdmission::AdmitAfterEviction && q.evict_mask == 1U, "and it is given up only when that is not enough");
    }
    {
        std::vector<LanePoolLane> lanes(2);
        check(lane_pool_plan_take(geo, lanes, 2, {1, 0}).verdict == KvAdmission::TooLarge, "a lane that does not exist takes nothing");
        std::vector<LanePoolLane> none;
        check(lane_pool_plan_take(geo, none, 0, {1, 0}).verdict == KvAdmission::TooLarge, "a card without lanes takes nothing");
        std::vector<LanePoolLane> many(kLanePoolMaxLanes + 1);
        check(lane_pool_plan_take(geo, many, 0, {1, 0}).verdict == KvAdmission::TooLarge, "more lanes than the plan holds take nothing");
    }
}

void test_random_take() {
    Rng rng{0x5eed1234abcdULL};
    for (int iter = 0; iter < 20000; ++iter) {
        LanePoolGeometry geo;
        geo.text_pool_pages    = 4 + rng.below(120);
        geo.backend_pool_pages = rng.coin(2) ? 0U : 4 + rng.below(120);
        geo.row_pages          = rng.coin(3) ? geo.text_pool_pages : 2 + rng.below(geo.text_pool_pages);
        const std::size_t n    = 1 + rng.below(static_cast<std::uint32_t>(kLanePoolMaxLanes));
        const std::vector<LanePoolLane> lanes = random_lanes(rng, geo, n);
        const std::size_t lane = rng.below(static_cast<std::uint32_t>(n));
        const std::uint32_t want_text    = rng.below(geo.text_pool_pages + 8);
        const std::uint32_t want_backend = geo.backend_pool_pages == 0 ? (rng.coin(20) ? 1U : 0U) : rng.below(geo.backend_pool_pages + 8);
        const OracleResult o = oracle_take(geo, lanes, lane, want_text, want_backend);
        const LanePoolPlan p = lane_pool_plan_take(geo, lanes, lane, {want_text, want_backend});
        char what[160];
        std::snprintf(what, sizeof what, "take %d: the verdict is the oracle's (%d vs %d)", iter, static_cast<int>(p.verdict), static_cast<int>(o.verdict));
        check(p.verdict == o.verdict, what);
        if (p.verdict != o.verdict) { continue; }
        std::snprintf(what, sizeof what, "take %d: what every lane holds afterwards is the oracle's", iter);
        check(same_target(p.target, o.target), what);
        std::snprintf(what, sizeof what, "take %d: the lanes given up are the oracle's (%u vs %u)", iter, p.evict_mask, o.evict_mask);
        check(p.evict_mask == o.evict_mask, what);
        if (p.verdict == KvAdmission::Admit || p.verdict == KvAdmission::AdmitAfterEviction) {
            std::uint64_t sum_text = 0, sum_backend = 0;
            for (std::size_t i = 0; i < n; ++i) { sum_text += p.target[i].text; sum_backend += p.target[i].backend; }
            check(sum_text <= geo.text_pool_pages && sum_backend <= geo.backend_pool_pages, "an admitted plan never entitles more than the pool owns");
            check(p.target[lane].text == want_text && p.target[lane].backend == want_backend, "the taker holds what it asked for");
            bool running_kept = true, only_idle_given_up = true;
            for (std::size_t i = 0; i < n; ++i) {
                if (lanes[i].kind == LaneKind::Running && i != lane && (p.target[i].text != lanes[i].held_text || p.target[i].backend != lanes[i].held_backend)) { running_kept = false; }
                if (((p.evict_mask >> i) & 1U) != 0 && (lanes[i].kind != LaneKind::Idle || i == lane)) { only_idle_given_up = false; }
            }
            check(running_kept, "a lane that writes keeps everything it holds");
            check(only_idle_given_up, "only idle lanes other than the taker are given up");
            if (p.verdict == KvAdmission::AdmitAfterEviction) {
                check(p.evict_mask != 0, "a plan that needs room gives somebody up");
            } else {
                check(p.evict_mask == 0, "a request that fits gives nobody up");
            }
        } else {
            for (std::size_t i = 0; i < n; ++i) {
                if (p.target[i].text != lanes[i].held_text || p.target[i].backend != lanes[i].held_backend) { check(false, "a request that waits or cannot be changes nothing"); break; }
            }
            check(p.evict_mask == 0, "a request that waits or cannot be gives nobody up");
        }
    }
}

void test_liveness() {
    Rng rng{0x11ee77ULL};
    for (int iter = 0; iter < 5000; ++iter) {
        LanePoolGeometry geo;
        geo.text_pool_pages    = 4 + rng.below(100);
        geo.backend_pool_pages = rng.coin(2) ? 0U : 4 + rng.below(100);
        geo.row_pages          = geo.text_pool_pages;
        const std::size_t n    = 1 + rng.below(static_cast<std::uint32_t>(kLanePoolMaxLanes));
        std::vector<LanePoolLane> lanes = random_lanes(rng, geo, n, false);
        for (LanePoolLane& l : lanes) { l.kind = LaneKind::Idle; }
        const std::size_t lane = rng.below(static_cast<std::uint32_t>(n));
        const std::uint32_t want_text    = 1 + rng.below(geo.text_pool_pages);
        const std::uint32_t want_backend = geo.backend_pool_pages == 0 ? 0U : rng.below(std::min(geo.backend_pool_pages, geo.row_pages) + 1);
        const LanePoolPlan p = lane_pool_plan_take(geo, lanes, lane, {want_text, want_backend});
        check(p.verdict == KvAdmission::Admit || p.verdict == KvAdmission::AdmitAfterEviction, "nothing waits while no chat writes");
    }
}

void test_engine_contract() {
    Rng rng{0x5eed0017ULL};
    int cases = 0;
    for (int iter = 0; iter < 60000; ++iter) {
        const std::uint32_t n    = 2 + rng.below(7);
        const std::uint32_t pool = 40 + rng.below(4000);
        const std::uint32_t row  = std::max<std::uint32_t>(1, pool / (1 + rng.below(4)));
        const std::size_t taker  = rng.below(n);
        std::vector<LanePoolLane> lanes(n);
        std::vector<std::uint32_t> w(n, 0);
        std::uint64_t admitted_sum = 0;
        for (std::uint32_t i = 0; i < n; ++i) {
            const std::uint32_t k = rng.below(3);
            lanes[i].kind = i == taker ? LaneKind::Running : (k == 0 ? LaneKind::Idle : (k == 1 ? LaneKind::Assigned : LaneKind::Running));
            if (i == taker) { continue; }
            if (lanes[i].kind != LaneKind::Idle) {
                w[i] = 1 + rng.below(row);
                admitted_sum += w[i];
            }
        }
        const std::uint32_t want = 1 + rng.below(row);
        if (admitted_sum + want > pool) { continue; }
        std::uint64_t held_sum = 0;
        bool ok = true;
        for (std::uint32_t i = 0; i < n && ok; ++i) {
            LanePoolLane& l = lanes[i];
            if (i != taker && l.kind == LaneKind::Running) { l.held_text = w[i]; }
            else { l.held_text = rng.below(row + 1); }
            l.retained_text   = rng.below(l.held_text + 1);
            l.retained_tokens = l.retained_text * 64;
            l.last_used       = rng.below(1000);
            if (l.kind == LaneKind::Assigned) { l.retained_text = std::min(l.retained_text, w[i]); }
            held_sum += l.held_text;
        }
        if (held_sum > pool) { continue; }
        (void)ok;
        const std::uint32_t want_eff = std::max(want, lanes[taker].held_text);
        const LanePoolGeometry geo{.text_pool_pages = pool, .backend_pool_pages = 0, .row_pages = row};
        const LanePoolPlan plan = lane_pool_plan_take(geo, std::span<const LanePoolLane>(lanes.data(), n), taker, KvLanePages{want_eff, 0});
        ++cases;
        const bool admitted = plan.verdict == KvAdmission::Admit || plan.verdict == KvAdmission::AdmitAfterEviction;
        check(admitted, "a chat the engine admitted always gets its pages from the plan");
        if (!admitted) { std::printf("  pool=%u row=%u lanes=%u taker=%zu want=%u held=%u admitted_sum=%llu\n", pool, row, n, taker, want, lanes[taker].held_text, static_cast<unsigned long long>(admitted_sum)); continue; }
        std::uint64_t sum = 0;
        for (std::uint32_t i = 0; i < n; ++i) { sum += plan.target[i].text; }
        check(sum <= pool, "after the take the lanes hold no more than the pool owns");
        check(plan.target[taker].text == want_eff, "the taker holds what it asked for");
        for (std::uint32_t i = 0; i < n; ++i) {
            if (i == taker) { continue; }
            if (lanes[i].kind == LaneKind::Running) { check(plan.target[i].text == lanes[i].held_text && ((plan.evict_mask >> i) & 1U) == 0, "a chat that writes keeps every page"); }
            if (lanes[i].kind == LaneKind::Assigned) { check(plan.target[i].text >= std::min(lanes[i].retained_text, lanes[i].held_text) && ((plan.evict_mask >> i) & 1U) == 0, "a lane a request of the run will take keeps the chat that request carries"); }
        }
        check(((plan.evict_mask >> taker) & 1U) == 0, "the taker never gives up its own chat for itself");
    }
    check(cases > 5000, "the contract test ran enough admitted cases");
}

}

int main() {
    test_words();
    test_random_take();
    test_liveness();
    test_engine_contract();
    std::printf("lane_pool_plan: %d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
