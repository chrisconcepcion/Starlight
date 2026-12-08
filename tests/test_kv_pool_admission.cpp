#include "core/paged_kv_cache.h"
#include "runtime/engine/kv_pool_admission.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace starlight::runtime;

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
};

std::uint32_t ref_pages_for_tokens(std::uint32_t tokens) { return 1U + (tokens - 1U) / static_cast<std::uint32_t>(starlight::kPagedKVPageSize); }

struct RefEntitlement {
    std::uint32_t effective_output, reserved, text_pages, backend_pages;
};

RefEntitlement ref_entitlement(std::uint32_t prompt, std::uint32_t requested, std::uint32_t capacity, int backend , std::uint32_t draft_window) {
    RefEntitlement r{};
    const std::uint32_t capacity_output = capacity - prompt + static_cast<std::uint32_t>(1);
    r.effective_output                  = std::min(requested, capacity_output);
    const std::uint32_t reserved        = prompt + (r.effective_output == 0 ? 0U : r.effective_output - 1U);
    r.reserved                          = reserved;
    r.text_pages                        = ref_pages_for_tokens(reserved);
    if (backend == 1) {
        const std::uint32_t mtp_tokens = static_cast<std::uint32_t>(std::min<std::uint64_t>(capacity, static_cast<std::uint64_t>(reserved) + draft_window - 1ULL));
        r.backend_pages                = ref_pages_for_tokens(mtp_tokens);
    } else if (backend == 2) {
        r.backend_pages = ref_pages_for_tokens(reserved);
    }
    return r;
}

bool ref_can_replace(std::uint32_t entitled, std::uint32_t logical_cap, std::uint32_t groups, std::uint32_t old_pages, std::uint32_t new_pages) {
    return old_pages <= entitled && new_pages <= logical_cap && new_pages <= groups - (entitled - old_pages);
}

bool ref_can_replace_after_eviction(std::uint32_t entitled, std::uint32_t logical_cap, std::uint32_t groups, std::uint32_t old_pages, std::uint32_t reclaimable, std::uint32_t new_pages) {
    if (old_pages > entitled || reclaimable > entitled - old_pages || new_pages > logical_cap) { return false; }
    const std::uint32_t committed = entitled - old_pages - reclaimable;
    return new_pages <= groups - committed;
}

void test_pages() {
    static_assert(kKvPoolPageTokens == static_cast<std::uint32_t>(starlight::kPagedKVPageSize), "one page is the pool's page");
    check(kv_pages_for_tokens(0) == 0, "zero tokens need no page");
    check(kv_pages_for_tokens(1) == 1 && kv_pages_for_tokens(64) == 1 && kv_pages_for_tokens(65) == 2 && kv_pages_for_tokens(128) == 2 && kv_pages_for_tokens(129) == 3,
          "pages round up at the page edge");
    bool ok = true;
    for (std::uint32_t t = 1; t < 5000; ++t) { ok = ok && kv_pages_for_tokens(t) == ref_pages_for_tokens(t) && kv_pages_for_tokens(t) * 64U >= t && (kv_pages_for_tokens(t) - 1U) * 64U < t; }
    check(ok, "pages for tokens: the single-card figure, and the least number of pages that holds them (1..4999)");
}

void test_entitlement() {
    KvRequestShape s;
    s.prompt_tokens = 100; s.requested_output_tokens = 50; s.capacity_tokens = 1000;
    KvRequestEntitlement e = kv_request_entitlement(s);
    check(e.valid && e.effective_output_tokens == 50 && !e.output_clipped_by_capacity && e.reserved_context_tokens == 149 && e.text_pages == 3 && e.backend_pages == 0,
          "100-token prompt, 50 asked, window 1000: 149 tokens are fed back, 3 pages, no second pool");
    s.prompt_tokens = 900; s.requested_output_tokens = 500;
    e = kv_request_entitlement(s);
    check(e.valid && e.effective_output_tokens == 101 && e.output_clipped_by_capacity && e.reserved_context_tokens == 1000 && e.text_pages == 16,
          "an answer asked beyond the window is cut at the window (101 tokens), the chat never holds more than the window");
    s.prompt_tokens = 1000; s.requested_output_tokens = 5;
    e = kv_request_entitlement(s);
    check(e.valid && e.effective_output_tokens == 1 && e.reserved_context_tokens == 1000, "a prompt that fills the window leaves room for one token (the last one is not fed back)");
    s.prompt_tokens = 1001;
    check(!kv_request_entitlement(s).valid, "a prompt longer than the window is not entitled to anything (refused by the caller, nothing reserved)");
    s.prompt_tokens = 0;
    check(!kv_request_entitlement(s).valid, "an empty prompt is not entitled to anything");
    s.prompt_tokens = 100; s.requested_output_tokens = 0;
    e = kv_request_entitlement(s);
    check(e.valid && e.effective_output_tokens == 0 && e.reserved_context_tokens == 100 && e.text_pages == 2, "no answer asked: the entitlement is the prompt's pages");
    s.requested_output_tokens = 50; s.backend = KvBackendCache::DraftPages; s.draft_window = 4;
    e = kv_request_entitlement(s);
    check(e.backend_pages == kv_pages_for_tokens(149 + 3), "MTP: the drafter pool is entitled to the text's tokens plus one round of drafts less one (152 tokens, 3 pages)");
    s.prompt_tokens = 990; s.requested_output_tokens = 500; s.capacity_tokens = 1000;
    e = kv_request_entitlement(s);
    check(e.backend_pages == kv_pages_for_tokens(1000), "MTP: the drafter pool is never entitled beyond the window");
    s.backend = KvBackendCache::MirrorsText;
    e = kv_request_entitlement(s);
    check(e.backend_pages == e.text_pages, "a mirroring drafter takes a page for every page");

    bool same = true, bounds = true;
    for (std::uint32_t capacity : {64U, 200U, 1000U, 4097U}) {
        for (std::uint32_t prompt = 1; prompt <= capacity; prompt += (prompt < 140 ? 1 : 37)) {
            for (std::uint32_t asked : {0U, 1U, 2U, 63U, 64U, 65U, 500U, 100000U}) {
                for (int backend = 0; backend < 3; ++backend) {
                    for (std::uint32_t window : {1U, 2U, 4U, 7U}) {
                        KvRequestShape sh;
                        sh.prompt_tokens = prompt; sh.requested_output_tokens = asked; sh.capacity_tokens = capacity;
                        sh.backend = backend == 0 ? KvBackendCache::None : backend == 1 ? KvBackendCache::DraftPages : KvBackendCache::MirrorsText;
                        sh.draft_window = window;
                        const KvRequestEntitlement got = kv_request_entitlement(sh);
                        const RefEntitlement ref       = ref_entitlement(prompt, asked, capacity, backend, window);
                        same   = same && got.valid && got.effective_output_tokens == ref.effective_output && got.reserved_context_tokens == ref.reserved &&
                               got.text_pages == ref.text_pages && got.backend_pages == ref.backend_pages;
                        bounds = bounds && got.reserved_context_tokens <= capacity && got.text_pages <= kv_pages_for_tokens(capacity) && got.backend_pages <= kv_pages_for_tokens(capacity) &&
                                 got.effective_output_tokens <= asked && (got.output_clipped_by_capacity == (asked > capacity - prompt + 1U));
                    }
                }
            }
        }
    }
    check(same, "entitlement: identical to the single-card engine's lines on the whole sweep (4 windows x every prompt x 8 answers x 3 drafters x 4 draft windows)");
    check(bounds, "entitlement: never beyond the window, never more output than asked, the clip flag says exactly when the window cut the answer");
}

struct BrutePool {
    std::uint32_t groups, row_cap;
    std::vector<std::uint32_t> lane_pages;
    std::vector<bool> retained;
    std::uint32_t entitled() const {
        std::uint32_t n = 0;
        for (std::uint32_t p : lane_pages) { n += p; }
        return n;
    }
};

void test_counts_brute_force() {
    bool can_ok = true, evict_ok = true, free_ok = true;
    std::uint64_t cases = 0;
    for (std::uint32_t groups = 1; groups <= 9; ++groups) {
        for (std::uint32_t row_cap = 1; row_cap <= groups + 2; ++row_cap) {
            for (std::uint32_t a = 0; a <= groups; ++a) {
                for (std::uint32_t b = 0; a + b <= groups; ++b) {
                    for (std::uint32_t c = 0; a + b + c <= groups; ++c) {
                        const std::array<std::uint32_t, 3> held{a, b, c};
                        for (std::uint32_t retained_mask = 0; retained_mask < 8; ++retained_mask) {
                            for (std::uint32_t lane = 0; lane < 3; ++lane) {
                                BrutePool bp{groups, row_cap, {a, b, c}, {bool(retained_mask & 1), bool(retained_mask & 2), bool(retained_mask & 4)}};
                                KvPoolCounts counts{groups, row_cap, bp.entitled()};
                                std::uint32_t reclaimable = 0;
                                for (std::uint32_t o = 0; o < 3; ++o) {
                                    if (o != lane && bp.retained[o]) { reclaimable += held[o]; }
                                }
                                for (std::uint32_t want = 0; want <= groups + 2; ++want) {
                                    ++cases;
                                    BrutePool after = bp;
                                    after.lane_pages[lane] = want;
                                    const bool fits_now = want <= row_cap && after.entitled() <= groups;
                                    BrutePool freed = after;
                                    for (std::uint32_t o = 0; o < 3; ++o) {
                                        if (o != lane && bp.retained[o]) { freed.lane_pages[o] = 0; }
                                    }
                                    const bool fits_after = want <= row_cap && freed.entitled() <= groups;
                                    can_ok   = can_ok && kv_pool_can_replace(counts, held[lane], want) == fits_now && ref_can_replace(counts.entitled_pages, row_cap, groups, held[lane], want) == fits_now;
                                    evict_ok = evict_ok && kv_pool_can_replace_after_eviction(counts, held[lane], reclaimable, want) == fits_after &&
                                               ref_can_replace_after_eviction(counts.entitled_pages, row_cap, groups, held[lane], reclaimable, want) == fits_after;
                                }
                                free_ok = free_ok && kv_pool_free_pages(counts, held[lane]) == groups - (bp.entitled() - held[lane]);
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("  brute-force pool: %llu cases\n", static_cast<unsigned long long>(cases));
    check(can_ok, "kv_pool_can_replace == a pool where every page is counted == the single-card lambda");
    check(evict_ok, "kv_pool_can_replace_after_eviction == the same pool with the idle retained chats of the other lanes freed == the single-card lambda");
    check(free_ok, "kv_pool_free_pages is what the allocator leaves for the lane (its own pages are returned in the same step)");
    check(!kv_pool_can_replace({4, 4, 5}, 0, 1), "counts that say more is entitled than owned admit nothing");
    check(!kv_pool_can_replace({4, 4, 2}, 3, 1), "a lane cannot hold more than is entitled in all");
    check(!kv_pool_can_replace_after_eviction({4, 4, 2}, 1, 2, 1), "reclaimable beyond what the other lanes hold admits nothing");
    check(!kv_pool_can_replace_after_eviction({4, 4, 5}, 0, 0, 1), "after giving up chats, counts that say more is entitled than owned still admit nothing");
    check(!kv_pool_can_replace_after_eviction({4, 4, 2}, 3, 0, 1), "after giving up chats, a lane cannot hold more than is entitled in all");
    check(kv_pool_free_pages({4, 4, 5}, 0) == 0 && kv_pool_free_pages({4, 4, 2}, 3) == 0, "free pages of inconsistent counts: none");
}

void test_decision() {
    bool ok = true;
    std::uint64_t cases = 0;
    for (std::uint32_t groups = 1; groups <= 10; ++groups) {
        for (std::uint32_t row_cap = 1; row_cap <= groups + 1; ++row_cap) {
            for (std::uint32_t entitled = 0; entitled <= groups; ++entitled) {
                for (std::uint32_t old_pages = 0; old_pages <= entitled; ++old_pages) {
                    for (std::uint32_t reclaimable = 0; reclaimable <= entitled - old_pages; ++reclaimable) {
                        for (std::uint32_t want = 0; want <= groups + 2; ++want) {
                            ++cases;
                            const KvPoolPair pair{{groups, row_cap, entitled}, {}};
                            const KvAdmissionDecision d = kv_pair_decide(pair, {old_pages, 0}, {reclaimable, 0}, {want, 0});
                            KvAdmission expect;
                            if (want > row_cap || want > groups) { expect = KvAdmission::TooLarge; }
                            else if (want + (entitled - old_pages) <= groups) { expect = KvAdmission::Admit; }
                            else if (want + (entitled - old_pages - reclaimable) <= groups) { expect = KvAdmission::AdmitAfterEviction; }
                            else { expect = KvAdmission::Wait; }
                            ok = ok && d.verdict == expect && d.want_pages == want && d.pool_pages == groups && d.row_pages == row_cap && d.reclaimable_pages == reclaimable &&
                                 d.free_pages == groups - (entitled - old_pages) && !d.binding_is_backend;
                        }
                    }
                }
            }
        }
    }
    std::printf("  decision: %llu cases\n", static_cast<unsigned long long>(cases));
    check(ok, "decision: TooLarge only when it could not fit an empty pool, then Admit, AdmitAfterEviction, Wait (verdict and the numbers a person is told, one text pool)");

    const KvPoolPair pair{{10, 10, 6}, {}};
    check(kv_pair_decide(pair, {0, 0}, {0, 0}, {5, 0}).verdict == KvAdmission::Wait, "pool 10, 6 held by writers, 5 wanted: wait for a writer to finish");
    check(kv_pair_decide(pair, {0, 0}, {2, 0}, {5, 0}).verdict == KvAdmission::AdmitAfterEviction, "the same with 2 held by an idle retained chat: give it up");
    check(kv_pair_decide(pair, {0, 0}, {2, 0}, {11, 0}).verdict == KvAdmission::TooLarge, "11 pages in a pool of 10: refused, with the numbers");

    const KvPoolPair two{{10, 10, 4}, {10, 10, 9}};
    KvAdmissionDecision d = kv_pair_decide(two, {0, 0}, {0, 0}, {3, 3});
    check(d.verdict == KvAdmission::Wait && d.binding_is_backend && d.pool_pages == 10 && d.free_pages == 1 && d.want_pages == 3, "text fits, the drafter's pool does not: wait, and the numbers are the drafter pool's");
    d = kv_pair_decide(two, {0, 0}, {0, 3}, {3, 3});
    check(d.verdict == KvAdmission::AdmitAfterEviction && d.binding_is_backend, "the drafter pool's own retained pages make it fit");
    d = kv_pair_decide(two, {0, 0}, {0, 0}, {3, 11});
    check(d.verdict == KvAdmission::TooLarge && d.binding_is_backend, "the drafter pool cannot ever hold it: refused, and it is the drafter pool that says so");
    d = kv_pair_decide(two, {0, 0}, {0, 0}, {11, 3});
    check(d.verdict == KvAdmission::TooLarge && !d.binding_is_backend, "the text pool cannot ever hold it: refused, and it is the text pool that says so");
    d = kv_pair_decide(two, {0, 0}, {0, 0}, {3, 0});
    check(d.verdict == KvAdmission::Admit, "a request that wants no drafter pages is not held up by a full drafter pool");

    const KvPoolPair both_full{{10, 10, 9}, {7, 7, 6}};
    d = kv_pair_decide(both_full, {0, 0}, {0, 0}, {3, 3});
    check(d.verdict == KvAdmission::Wait && !d.binding_is_backend && d.pool_pages == 10, "both pools say wait: the text pool's numbers are the ones told");
    d = kv_pair_decide(two, {0, 0}, {0, 0}, {11, 3});
    check(d.verdict != KvAdmission::Wait, "a refusal is not softened into a wait by the other pool");

    const KvPoolPair one{{10, 10, 0}, {}};
    d = kv_pair_decide(one, {0, 0}, {0, 0}, {3, 2});
    check(d.verdict == KvAdmission::TooLarge && d.binding_is_backend && !kv_pair_can_replace(one, {0, 0}, {3, 2}) && !kv_pair_can_replace_after_eviction(one, {0, 0}, {0, 0}, {3, 2}),
          "pages asked of a pool that does not exist are refused (never admitted silently)");
    check(kv_pair_can_replace(one, {0, 0}, {3, 0}), "no second pool and no pages asked of it: admitted");
}

std::size_t pick(const KvPoolPair& pool, KvLanePages old_pages, KvLanePages want, const std::vector<KvRetainedLane>& retained, std::vector<std::uint32_t>& out) {
    std::vector<KvRetainedLane> scratch(retained.size());
    out.assign(retained.size(), 99);
    return kv_pair_pick_victims(pool, old_pages, want, retained, scratch, out);
}

void test_victims() {
    std::vector<std::uint32_t> out;
    check(pick({{10, 10, 4}, {}}, {0, 0}, {3, 0}, {{1, {2, 0}, 5000, 1}, {2, {2, 0}, 100, 2}}, out) == 0, "it fits: nobody is given up");
    const KvPoolPair full{{10, 10, 10}, {}};
    std::size_t n = pick(full, {0, 0}, {3, 0}, {{1, {4, 0}, 256, 5}, {2, {4, 0}, 4000, 1}}, out);
    check(n == 1 && out[0] == 1, "the SHORTEST retained chat is given up first (the least work destroyed), and only as many as needed");
    n = pick(full, {0, 0}, {6, 0}, {{1, {4, 0}, 256, 5}, {2, {4, 0}, 4000, 1}}, out);
    check(n == 2 && out[0] == 1 && out[1] == 2, "when one is not enough the longer one follows");
    n = pick(full, {0, 0}, {9, 0}, {{1, {4, 0}, 256, 5}, {2, {4, 0}, 4000, 1}}, out);
    check(n == kKvNoVictims, "when even all of them do not make room (a writer holds the rest): none (wait)");
    n = pick(full, {0, 0}, {3, 0}, {{1, {4, 0}, 900, 5}, {2, {4, 0}, 900, 1}}, out);
    check(n == 1 && out[0] == 2, "equal length: the one admitted longest ago");
    n = pick(full, {0, 0}, {3, 0}, {{2, {4, 0}, 900, 3}, {1, {4, 0}, 900, 3}}, out);
    check(n == 1 && out[0] == 1, "equal length and admission: the lower lane");
    n = pick(full, {0, 0}, {11, 0}, {{1, {4, 0}, 900, 3}, {2, {4, 0}, 900, 3}}, out);
    check(n == kKvNoVictims, "a request longer than the row is not helped by giving anything up");
    {
        std::vector<KvRetainedLane> two_retained{{1, {4, 0}, 256, 5}, {2, {4, 0}, 4000, 1}};
        std::vector<KvRetainedLane> scratch_small(1), scratch_ok(2);
        std::vector<std::uint32_t> out_small(1), out_ok(2);
        check(kv_pair_pick_victims(full, {0, 0}, {3, 0}, two_retained, scratch_small, out_ok) == kKvNoVictims, "scratch too small for the candidates: refused, never a write beyond it");
        check(kv_pair_pick_victims(full, {0, 0}, {3, 0}, two_retained, scratch_ok, out_small) == kKvNoVictims, "room for the victims too small: refused, never a write beyond it");
    }
    n = pick({{10, 10, 6}, {}}, {4, 0}, {6, 0}, {{2, {2, 0}, 100, 1}}, out);
    check(n == 0, "a lane that holds 4 of the 10 and wants 6 fits without giving up anyone else's chat");
    const KvPoolPair twin{{10, 10, 8}, {10, 10, 10}};
    n = pick(twin, {0, 0}, {2, 4}, {{1, {4, 1}, 100, 1}, {2, {4, 3}, 200, 2}, {3, {0, 2}, 300, 3}}, out);
    check(n == 2 && out[0] == 1 && out[1] == 2, "both pools must fit: after the first victim the text pool has room but the drafter pool does not, so the second goes too");
    n = pick(twin, {0, 0}, {2, 5}, {{1, {4, 1}, 100, 1}, {2, {4, 3}, 200, 2}, {3, {0, 2}, 300, 3}}, out);
    check(n == 3 && out[2] == 3, "a victim that frees no text page is still given up when the drafter pool needs its pages");
    check(kv_pair_can_replace_after_eviction(twin, {0, 0}, {8, 6}, {2, 5}) && !kv_pair_can_replace_after_eviction(twin, {0, 0}, {8, 3}, {2, 5}), "the arithmetic behind it: 5 of the drafter's 10 are free only after 6 are given up");

    Rng rng{12345};
    bool prefix_ok = true, minimal_ok = true, none_ok = true;
    for (int iter = 0; iter < 20000; ++iter) {
        const std::uint32_t groups = 4 + rng.below(30);
        const std::uint32_t row    = 1 + rng.below(groups + 2);
        std::vector<KvRetainedLane> r;
        std::uint32_t entitled = 0;
        const std::uint32_t lanes = 1 + rng.below(5);
        for (std::uint32_t l = 0; l < lanes; ++l) {
            const std::uint32_t room = groups - entitled;
            const std::uint32_t p    = rng.below(std::min<std::uint32_t>(room, 8) + 1);
            entitled += p;
            r.push_back({l + 1, {p, 0}, rng.below(8) * 100, rng.below(6)});
        }
        const std::uint32_t writing = rng.below(std::min<std::uint32_t>(groups - entitled, 4) + 1);
        entitled += writing;
        const KvPoolPair pool{{groups, row, entitled}, {}};
        const std::uint32_t want = 1 + rng.below(groups + 1);
        std::vector<std::uint32_t> victims;
        const std::size_t k = pick(pool, {0, 0}, {want, 0}, r, victims);
        std::uint32_t all = 0;
        for (const KvRetainedLane& x : r) { all += x.pages.text; }
        const bool possible = kv_pool_can_replace_after_eviction(pool.text, 0, all, want);
        if (k == kKvNoVictims) { none_ok = none_ok && !possible; continue; }
        none_ok = none_ok && possible;
        std::vector<KvRetainedLane> order = r;
        std::sort(order.begin(), order.end(), [](const KvRetainedLane& a, const KvRetainedLane& b) {
            if (a.retained_tokens != b.retained_tokens) { return a.retained_tokens < b.retained_tokens; }
            if (a.last_admit != b.last_admit) { return a.last_admit < b.last_admit; }
            return a.lane < b.lane;
        });
        std::uint32_t freed = 0;
        for (std::size_t i = 0; i < k; ++i) {
            prefix_ok = prefix_ok && victims[i] == order[i].lane;
            freed += order[i].pages.text;
        }
        minimal_ok = minimal_ok && kv_pool_can_replace_after_eviction(pool.text, 0, freed, want) && (k == 0 || !kv_pool_can_replace_after_eviction(pool.text, 0, freed - order[k - 1].pages.text, want));
    }
    check(prefix_ok, "random pools: the victims are the first of the order of sacrifice (shortest, then longest ago, then lower lane)");
    check(minimal_ok, "random pools: giving them up makes it fit, and giving up one fewer would not");
    check(none_ok, "random pools: 'no victims' exactly when giving up every retained chat would still not fit");
}

struct SimLane {
    enum class State { Empty, Writing, Retained } state = State::Empty;
    std::uint32_t pages          = 0;
    std::uint32_t retained_pages = 0;
    std::uint32_t retained_tokens = 0;
    std::uint64_t last_admit     = 0;
    std::uint32_t ends_at        = 0;
};

struct SimResult {
    bool never_over   = true;
    bool never_refused_fitting = true;
    bool never_idle_wait = true;
    bool waited_ever  = false;
    bool admitted_after_evict_ever = false;
    int admitted = 0, refused = 0;
};

SimResult simulate(std::uint64_t seed, std::uint32_t groups, std::uint32_t row, std::uint32_t lanes_n, bool two_pools) {
    Rng rng{seed};
    std::vector<SimLane> lanes(lanes_n), lanes_b(lanes_n);
    std::uint64_t stamp = 0;
    SimResult res;
    struct Pending { std::uint32_t want_text, want_backend, ends_after, keep_text, keep_backend; };
    std::vector<Pending> queue;
    auto entitled = [&](bool backend) {
        std::uint32_t n = 0;
        for (std::uint32_t l = 0; l < lanes_n; ++l) { n += backend ? lanes_b[l].pages : lanes[l].pages; }
        return n;
    };
    for (std::uint32_t tick = 0; tick < 400; ++tick) {
        for (std::uint32_t l = 0; l < lanes_n; ++l) {
            if (lanes[l].state == SimLane::State::Writing && lanes[l].ends_at == tick) {
                lanes[l].state = SimLane::State::Retained;
                lanes[l].pages = lanes[l].retained_pages;
                lanes_b[l].pages = lanes_b[l].retained_pages;
            }
        }
        if (rng.below(3) == 0) {
            const std::uint32_t want = 1 + rng.below(row + 1);
            queue.push_back({want, two_pools ? 1 + rng.below(want) : 0, 1 + rng.below(25), 1 + rng.below(want), two_pools ? 1 + rng.below(want) : 0});
        }
        while (!queue.empty()) {
            const Pending p = queue.front();
            const KvPoolPair pool{{groups, row, entitled(false)}, two_pools ? KvPoolCounts{groups, row, entitled(true)} : KvPoolCounts{}};
            int lane = -1;
            for (std::uint32_t l = 0; l < lanes_n; ++l) {
                if (lanes[l].state == SimLane::State::Writing) { continue; }
                if (lane < 0 || (lanes[l].state == SimLane::State::Empty && lanes[lane].state != SimLane::State::Empty)) { lane = static_cast<int>(l); }
                else if (lanes[l].state == lanes[lane].state && lanes[l].retained_tokens < lanes[lane].retained_tokens) { lane = static_cast<int>(l); }
            }
            if (lane < 0) { break; }
            const KvLanePages old_pages{lanes[lane].pages, lanes_b[lane].pages};
            KvLanePages reclaim{};
            std::vector<KvRetainedLane> retained;
            for (std::uint32_t l = 0; l < lanes_n; ++l) {
                if (static_cast<int>(l) != lane && lanes[l].state == SimLane::State::Retained) {
                    reclaim.text += lanes[l].pages;
                    reclaim.backend += lanes_b[l].pages;
                    retained.push_back({l, {lanes[l].pages, lanes_b[l].pages}, lanes[l].retained_tokens, lanes[l].last_admit});
                }
            }
            const KvLanePages want{p.want_text, p.want_backend};
            const KvAdmissionDecision d = kv_pair_decide(pool, old_pages, reclaim, want);
            const bool fits_empty = p.want_text <= std::min(row, groups) && (!two_pools || p.want_backend <= std::min(row, groups));
            if (d.verdict == KvAdmission::TooLarge) {
                res.never_refused_fitting = res.never_refused_fitting && !fits_empty;
                ++res.refused;
                queue.erase(queue.begin());
                continue;
            }
            res.never_refused_fitting = res.never_refused_fitting && fits_empty;
            if (d.verdict == KvAdmission::Wait) {
                res.waited_ever = true;
                bool someone_writes = false;
                for (const SimLane& s : lanes) { someone_writes = someone_writes || s.state == SimLane::State::Writing; }
                res.never_idle_wait = res.never_idle_wait && someone_writes;
                break;
            }
            if (d.verdict == KvAdmission::AdmitAfterEviction) {
                std::vector<KvRetainedLane> scratch(retained.size());
                std::vector<std::uint32_t> victims(retained.size());
                const std::size_t k = kv_pair_pick_victims(pool, old_pages, want, retained, scratch, victims);
                res.never_over = res.never_over && k != kKvNoVictims && k > 0;
                for (std::size_t i = 0; i < k; ++i) {
                    lanes[victims[i]] = SimLane{};
                    lanes_b[victims[i]] = SimLane{};
                }
                res.admitted_after_evict_ever = true;
            }
            lanes[lane].state = SimLane::State::Writing;
            lanes[lane].pages = p.want_text;
            lanes_b[lane].pages = p.want_backend;
            lanes[lane].retained_pages = std::min(p.want_text, p.keep_text);
            lanes_b[lane].retained_pages = std::min(p.want_backend, p.keep_backend);
            lanes[lane].retained_tokens = lanes[lane].retained_pages * 64U;
            lanes[lane].last_admit = ++stamp;
            lanes[lane].ends_at = tick + p.ends_after;
            ++res.admitted;
            queue.erase(queue.begin());
            res.never_over = res.never_over && entitled(false) <= groups && (!two_pools || entitled(true) <= groups);
        }
        res.never_over = res.never_over && entitled(false) <= groups && (!two_pools || entitled(true) <= groups);
    }
    return res;
}

void test_simulation() {
    bool over = true, refused = true, idle = true;
    bool waited = false, evicted = false;
    int admitted = 0, refused_n = 0, runs = 0;
    for (std::uint64_t seed = 1; seed <= 600; ++seed) {
        for (std::uint32_t lanes : {2U, 3U, 4U}) {
            for (bool two : {false, true}) {
                const std::uint32_t groups = 6 + static_cast<std::uint32_t>(seed % 40);
                const std::uint32_t row    = 3 + static_cast<std::uint32_t>(seed % groups);
                const SimResult r = simulate(seed * 7919ULL + lanes, groups, std::min(row, groups + 1), lanes, two);
                over = over && r.never_over;
                refused = refused && r.never_refused_fitting;
                idle = idle && r.never_idle_wait;
                waited = waited || r.waited_ever;
                evicted = evicted || r.admitted_after_evict_ever;
                admitted += r.admitted;
                refused_n += r.refused;
                ++runs;
            }
        }
    }
    std::printf("  pool runs: %d (admitted %d, refused %d)\n", runs, admitted, refused_n);
    check(over, "a whole pool run: the entitlements never exceed what the allocator owns, in either pool");
    check(refused, "a whole pool run: a request that could fit an empty pool is never refused, and only one that could not is");
    check(idle, "a whole pool run: a request waits only while somebody writes (nothing waits on an idle card)");
    check(waited && evicted && admitted > 0 && refused_n > 0, "the runs exercise waiting, giving up retained chats, admission and refusal (the checks above are not vacuous)");
}

}

int main() {
    test_pages();
    test_entitlement();
    test_counts_brute_force();
    test_decision();
    test_victims();
    test_simulation();
    std::printf("%d checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
