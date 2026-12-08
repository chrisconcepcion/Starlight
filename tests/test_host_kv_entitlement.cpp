#include "core/host_kv_arena.h"
#include "runtime/tp2/host_kv_entitlement.h"
#include "runtime/tp2/host_kv_step.h"

#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

using namespace starlight::runtime::tp2;
using starlight::HostKVArena;

static long long checks   = 0;
static int failures       = 0;
#define CHECK(cond, ...)                         \
    do {                                         \
        ++checks;                                \
        if (!(cond)) {                           \
            ++failures;                          \
            std::printf("FAIL " __VA_ARGS__);    \
            std::printf("\n");                   \
        }                                        \
    } while (0)

namespace {

bool old_refuses(const std::vector<HostKvEntitlementEntry>& entries, std::uint64_t keep_tag, std::size_t free_bytes, std::size_t image_bytes, std::size_t* reclaimable_out) {
    std::size_t reclaimable = 0;
    for (const auto& e : entries) {
        if (!e.pinned && e.valid && !(keep_tag != 0 && e.tag == keep_tag)) { reclaimable += e.bytes; }
    }
    *reclaimable_out = reclaimable;
    if (free_bytes + reclaimable < image_bytes) { return true; }
    return false;
}

void test_room_grid() {
    std::vector<HostKvEntitlementEntry> options;
    for (const std::uint64_t tag : {0ull, 1ull, 2ull, 3ull}) {
        for (const bool valid : {false, true}) {
            for (const bool pinned : {false, true}) {
                for (const std::size_t bytes : {std::size_t{0}, std::size_t{1}, std::size_t{3}}) { options.push_back({tag, valid, pinned, bytes}); }
            }
        }
    }
    long long cells = 0, refused = 0, fitted = 0, bad = 0, bad_sum = 0;
    const auto run = [&](const std::vector<HostKvEntitlementEntry>& entries) {
        for (const std::uint64_t keep : {0ull, 1ull, 2ull, 9ull}) {
            for (const std::size_t free_bytes : {std::size_t{0}, std::size_t{1}, std::size_t{2}, std::size_t{5}, std::size_t{9}}) {
                for (const std::size_t image : {std::size_t{0}, std::size_t{1}, std::size_t{4}, std::size_t{6}, std::size_t{10}, std::size_t{16}}) {
                    std::size_t old_sum = 0;
                    const bool old_ref  = old_refuses(entries, keep, free_bytes, image, &old_sum);
                    const HostKvRoom r  = host_kv_room_for_image(entries, keep, free_bytes, image);
                    ++cells;
                    if (r.fits == old_ref) { ++bad; }
                    if (r.reclaimable != old_sum) { ++bad_sum; }
                    if (old_ref) { ++refused; } else { ++fitted; }
                }
            }
        }
    };
    run({});
    for (const auto& a : options) {
        run({a});
        for (const auto& b : options) {
            run({a, b});
        }
    }
    std::vector<HostKvEntitlementEntry> thin;
    for (const std::uint64_t tag : {1ull, 2ull}) {
        for (const bool valid : {false, true}) {
            for (const bool pinned : {false, true}) {
                for (const std::size_t bytes : {std::size_t{1}, std::size_t{3}}) { thin.push_back({tag, valid, pinned, bytes}); }
            }
        }
    }
    for (const auto& a : thin) {
        for (const auto& b : thin) {
            for (const auto& c : thin) { run({a, b, c}); }
        }
    }
    CHECK(bad == 0, "room: %lld cells where the verdict differs from the old lines", bad);
    CHECK(bad_sum == 0, "room: %lld cells where the reclaimable sum differs from the old lines (the log prints it)", bad_sum);
    CHECK(cells > 100000 && refused > 1000 && fitted > 1000, "the room grid has both verdicts in number (%lld cells, %lld refused, %lld fitted)", cells, refused, fitted);
    {
        std::vector<HostKvEntitlementEntry> e{{1, true, false, 4}, {2, true, true, 4}, {3, false, false, 4}, {4, true, false, 4}};
        const HostKvRoom r = host_kv_room_for_image(e, 4, 0, 1);
        CHECK(r.reclaimable == 4 && r.fits, "only entry 1 may be dropped (2 is being restored, 3 holds no chat, 4 is kept): %zu", r.reclaimable);
        CHECK(!host_kv_room_for_image(e, 4, 0, 5).fits && host_kv_room_for_image(e, 4, 0, 4).fits, "an image of exactly the room fits, one byte more does not");
        CHECK(host_kv_room_for_image(e, 0, 0, 8).fits && host_kv_room_for_image(e, 0, 0, 8).reclaimable == 8, "with no entry to keep, entry 4 may go too");
    }
}

struct Mirror {
    std::size_t offset;
    std::size_t bytes;
    std::uint64_t tag;
    std::uint64_t stamp;
    bool pinned;
};

void test_eviction_order_against_the_arena() {
    constexpr std::size_t U = 4096;
    std::uint64_t seed      = 0x9e3779b97f4a7c15ull;
    const auto rnd          = [&](std::uint64_t n) {
        seed = seed * 6364136223846793005ull + 1442695040888963407ull;
        return (seed >> 33) % n;
    };
    long long scenarios = 0, calls = 0, bad = 0, nonempty = 0, multi = 0, with_pins = 0;
    for (int sc = 0; sc < 6000; ++sc) {
        const std::size_t units = 8 + rnd(24);
        auto arena              = HostKVArena::make_pageable(units * U);
        std::vector<Mirror> used;
        std::uint64_t clock = 0;
        const int ops       = 4 + static_cast<int>(rnd(40));
        for (int op = 0; op < ops; ++op) {
            const std::uint64_t kind = rnd(10);
            if (kind < 5) {
                const std::size_t bytes = (1 + rnd(4)) * U;
                const std::uint64_t tag = 1 + rnd(5);
                const std::size_t off   = arena.alloc(bytes, tag);
                if (off != HostKVArena::npos) { used.push_back({off, bytes, tag, ++clock, false}); }
            } else if (kind < 7 && !used.empty()) {
                const std::size_t i = rnd(used.size());
                arena.free(used[i].offset);
                used.erase(used.begin() + static_cast<std::ptrdiff_t>(i));
            } else if (kind < 9 && !used.empty()) {
                const std::size_t i = rnd(used.size());
                arena.touch(used[i].offset);
                used[i].stamp = ++clock;
            } else if (!used.empty()) {
                const std::size_t i = rnd(used.size());
                if (!used[i].pinned) {
                    arena.pin(used[i].offset);
                    used[i].pinned = true;
                }
            }
        }
        std::vector<HostKvArenaExtentView> view;
        std::vector<std::uint64_t> tags_seen;
        std::size_t sum_used = 0;
        for (const auto& m : used) {
            view.push_back({m.tag, m.bytes, m.stamp, true, m.pinned});
            sum_used += m.bytes;
            if (m.pinned) { ++with_pins; }
        }
        view.push_back({0, 123, 7, false, false});
        std::size_t dup_tags = 0;
        for (std::size_t i = 0; i < used.size(); ++i) {
            for (std::size_t j = i + 1; j < used.size(); ++j) {
                if (used[i].tag == used[j].tag) { ++dup_tags; }
            }
        }
        if (dup_tags > 0) { ++multi; }
        ++scenarios;
        CHECK(arena.free_bytes() == arena.capacity() - sum_used, "the mirror of the arena's occupancy holds (%zu of %zu)", sum_used, arena.capacity());
        const std::size_t need = rnd(2) == 0 ? rnd(units + 3) * U : rnd(units * U + 2 * U + 1);
        const std::vector<std::uint64_t> expect = host_kv_eviction_order(view, arena.free_bytes(), need);
        const std::vector<std::uint64_t> actual = arena.evict_for(need);
        ++calls;
        if (expect != actual) {
            ++bad;
            if (bad <= 3) { std::printf("  FAIL scenario %d need %zu: rule %zu tags, arena %zu tags\n", sc, need, expect.size(), actual.size()); }
        }
        if (!actual.empty()) { ++nonempty; }
    }
    CHECK(bad == 0, "eviction order: %lld of %lld arenas where the rule and HostKVArena::evict_for give different tags", bad, calls);
    CHECK(scenarios == 6000 && nonempty > 1500 && multi > 1500 && with_pins > 3000, "the arenas cover evictions, tags with several extents and pins (%lld evicting, %lld several-extent, %lld pinned extents)", nonempty, multi, with_pins);
    {
        auto a                   = HostKVArena::make_pageable(10 * U);
        const std::size_t big    = a.alloc(4 * U, 1);
        const std::size_t small1 = a.alloc(1 * U, 2);
        const std::size_t small2 = a.alloc(1 * U, 3);
        const std::size_t mid    = a.alloc(2 * U, 4);
        (void)big; (void)mid;
        a.touch(small1);
        a.pin(small2);
        const std::vector<HostKvArenaExtentView> v{{1, 4 * U, 1, true, false}, {2, U, 5, true, false}, {3, U, 3, true, true}, {4, 2 * U, 4, true, false}};
        CHECK(host_kv_eviction_order(v, 2 * U, U).empty() && a.evict_for(U).empty(), "the room is there: nothing is given back");
        const auto rule = host_kv_eviction_order(v, 2 * U, 4 * U);
        const auto got  = a.evict_for(4 * U);
        CHECK(rule == got && rule.size() == 2 && rule[0] == 2 && rule[1] == 4, "smallest first (2, then 4), the pinned 3 is skipped, the big 1 is not needed: rule %zu tags", rule.size());
    }
}

struct SlotCapResult {
    std::vector<std::uint64_t> dropped;
    bool given_up = false;
};
SlotCapResult slot_cap(std::vector<HostKvSlotView> entries, std::size_t max_entries, std::uint64_t keep_tag) {
    SlotCapResult r;
    while (entries.size() >= max_entries) {
        const std::size_t victim = host_kv_slot_victim(entries, keep_tag);
        if (victim == static_cast<std::size_t>(-1)) { r.given_up = true; return r; }
        r.dropped.push_back(entries[victim].tag);
        entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(victim));
    }
    return r;
}

void test_slot_cap() {
    std::vector<HostKvSlotView> e;
    for (std::uint64_t t = 1; t <= 6; ++t) { e.push_back({t, true, false}); }
    {
        const auto r = slot_cap(e, 6, 0);
        CHECK(r.dropped.size() == 1 && r.dropped[0] == 1 && !r.given_up, "a full copy drops its oldest chat");
    }
    {
        const auto r = slot_cap(e, 6, 1);
        CHECK(r.dropped.size() == 1 && r.dropped[0] == 2 && !r.given_up, "the kept chat is not the one that goes");
    }
    {
        auto p = e;
        p[0].pinned = true; p[1].pinned = true;
        const auto r = slot_cap(p, 6, 3);
        CHECK(r.dropped.size() == 1 && r.dropped[0] == 4, "pinned (1, 2) and kept (3) are passed over: 4 goes");
    }
    {
        auto p = e;
        for (auto& x : p) { x.pinned = true; }
        const auto r = slot_cap(p, 6, 0);
        CHECK(r.dropped.empty() && r.given_up, "every chat is being restored: the park is given up, nothing is dropped");
    }
    {
        auto p = e;
        p[4].pinned = true;
        const auto r = slot_cap(p, 2, 6);
        CHECK(r.dropped == std::vector<std::uint64_t>({1, 2, 3, 4}) && r.given_up, "over the cap: the oldest unprotected go in order (1 2 3 4), then the park is given up (5 is pinned, 6 kept)");
    }
}

void test_several_runs_are_all_freed() {
    constexpr std::size_t U = 4096;
    auto a                   = HostKVArena::make_pageable(4 * U);
    const auto e1 = a.allocate_pages(1, U, 1), e2 = a.allocate_pages(1, U, 2), e3 = a.allocate_pages(1, U, 3), e4 = a.allocate_pages(1, U, 4);
    CHECK(e1.valid() && e2.valid() && e3.valid() && e4.valid(), "four entries of one unit each");
    a.free_pages(e2);
    a.free_pages(e4);
    const auto five = a.allocate_multi_pages(1, 2 * U, 5);
    CHECK(five.valid() && five.runs.size() == 2, "entry 5's image sits in two runs (%zu)", five.runs.size());
    struct Entry { std::uint64_t tag; HostKVArena::HostKVPageRunAllocation allocation; };
    std::vector<Entry> entries{{1, e1}, {3, e3}, {5, five}};
    const auto evicted = a.evict_for(3 * U);
    CHECK(evicted == std::vector<std::uint64_t>({1, 3, 5}), "evict_for names 1, 3 and one run of 5 (%zu tags)", evicted.size());
    CHECK(a.occupied() == U, "evict_for freed 1, 3 and one run of 5: one run of entry 5 is still used (%zu bytes)", a.occupied());
    for (const auto tag : evicted) {
        for (std::size_t i = 0; i < entries.size(); ++i) {
            if (entries[i].tag == tag) {
                host_kv_free_unfreed_runs(a, entries[i].allocation);
                entries.erase(entries.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
    }
    CHECK(entries.empty(), "all three entries are gone");
    CHECK(a.occupied() == 0 && a.free_bytes() == a.capacity(), "the whole image of entry 5 is free again, nothing is left taken with no entry to free it (%zu bytes occupied)", a.occupied());
    auto b = HostKVArena::make_pageable(4 * U);
    const auto f1 = b.allocate_pages(1, U, 1), f2 = b.allocate_pages(1, U, 2), f3 = b.allocate_pages(1, U, 3), f4 = b.allocate_pages(1, U, 4);
    b.free_pages(f2);
    b.free_pages(f4);
    const auto six = b.allocate_multi_pages(1, 2 * U, 6);
    const auto ev  = b.evict_for(4 * U);
    std::vector<Entry> es{{1, f1}, {3, f3}, {6, six}};
    bool threw = false;
    try {
        for (const auto tag : ev) {
            for (std::size_t i = 0; i < es.size(); ++i) {
                if (es[i].tag == tag) { host_kv_free_unfreed_runs(b, es[i].allocation); es.erase(es.begin() + static_cast<std::ptrdiff_t>(i)); break; }
            }
        }
    } catch (const std::exception&) { threw = true; }
    CHECK(!threw && es.empty() && b.occupied() == 0 && ev.size() == 4, "an entry whose runs evict_for named all is not freed twice (%zu tags, %zu bytes occupied)", ev.size(), b.occupied());
    auto c = HostKVArena::make_pageable(2 * U);
    const auto g1 = c.allocate_pages(1, U, 1);
    host_kv_free_unfreed_runs(c, g1);
    CHECK(c.occupied() == 0, "the helper frees a run that is used");
    host_kv_free_unfreed_runs(c, g1);
    CHECK(c.occupied() == 0, "... and does nothing for a run that is already free");
    CHECK(!c.is_used(g1.runs[0].offset) && c.is_used(c.allocate_pages(1, U, 2).runs[0].offset), "is_used tells a free run from a used one");
    auto d = HostKVArena::make_pageable(4 * U);
    const auto h1 = d.allocate_pages(1, U, 1), h2 = d.allocate_pages(1, U, 2), h3 = d.allocate_pages(1, U, 3), h4 = d.allocate_pages(1, U, 4);
    (void)h1; (void)h3;
    d.free_pages(h2);
    d.free_pages(h4);
    const auto seven = d.allocate_multi_pages(1, 2 * U, 7);
    CHECK(seven.runs.size() == 2 && d.occupied() == 4 * U, "entry 7 in two runs fills the arena");
    host_kv_free_unfreed_runs(d, seven);
    CHECK(d.occupied() == 2 * U && d.is_used(h1.runs[0].offset) && d.is_used(h3.runs[0].offset) && !d.is_used(seven.runs[0].offset) && !d.is_used(seven.runs[1].offset), "both runs of entry 7 are freed and entries 1 and 3 stay (%zu bytes occupied)", d.occupied());
}

std::string read_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

std::string squash(const std::string& s) {
    std::string out;
    bool sp = false;
    for (const char c : s) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { sp = true; continue; }
        if (sp && !out.empty()) { out.push_back(' '); }
        sp = false;
        out.push_back(c);
    }
    return out;
}

void test_park_uses_the_rule(const std::string& backend_path) {
    const std::string raw = read_file(backend_path);
    CHECK(!raw.empty(), "E0 the runner's source can be read");
    if (raw.empty()) { return; }
    const std::string b = squash(raw);
    CHECK(b.find("host_kv_room_for_image(room_views, keep_tag, arena->free_bytes(), img.bytes)") != std::string::npos, "E1 the park asks the header whether the image fits (the kept tag, the arena's free bytes, the image's bytes)");
    CHECK(b.find("room_views.push_back({e.tag, e.allocation.valid(), e.pinned, e.bytes})") != std::string::npos, "E2 ... over the entries' tag, validity, pin and size, in that order");
    CHECK(b.find("if (!room.fits) {") != std::string::npos && b.find("room.reclaimable >> 20") != std::string::npos, "E3 ... refuses on !fits and prints the header's reclaimable sum");
    CHECK(b.find("reclaimable += e.bytes") == std::string::npos, "E4 the old sum is gone from the park (one definition)");
    CHECK(b.find("arena->evict_for(img.bytes)") != std::string::npos, "E5 the arena still does the evicting (the header names its order, it does not replace it)");
    CHECK(b.find("host_kv_free_unfreed_runs(*arena, entries[i].allocation); entries.erase(") != std::string::npos, "E7 the park frees every run of an entry it drops on a tag, before it erases the entry (order 28 E-f)");
    CHECK(b.find("host_kv_slot_victim(views, keep_tag)") != std::string::npos, "E6 the slot cap still asks host_kv_slot_victim");
}

}

int main(int argc, char** argv) {
    std::string backend;
    if (argc >= 2) {
        backend = argv[1];
    } else {
#ifdef STARLIGHT_SOURCE_DIR
        backend = std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/tp2_backend.cpp";
#else
        std::printf("FAIL no source path: give tp2_backend.cpp as an argument\n");
        return 1;
#endif
    }
    test_park_uses_the_rule(backend);
    test_room_grid();
    test_eviction_order_against_the_arena();
    test_slot_cap();
    test_several_runs_are_all_freed();
    std::printf("host_kv_entitlement: %lld checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
