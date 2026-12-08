#include "runtime/tp2/ckpt_arena.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace starlight::runtime::tp2;

static int g_checks = 0, g_failed = 0;
#define CHECK(cond, what)                                                                                        \
    do {                                                                                                         \
        ++g_checks;                                                                                              \
        if (!(cond)) { ++g_failed; std::printf("FAIL: %s  [%s:%d]\n", what, __FILE__, __LINE__); }               \
    } while (0)

static std::uint32_t pat(std::size_t lane, std::uint32_t page) { return static_cast<std::uint32_t>(1000 * (lane + 1) + page + 1); }

static bool run_case(const std::vector<CkptShare>& old_share, const std::vector<std::uint32_t>& new_caps, std::uint32_t arena, std::uint32_t stage_pages, const char** why) {
    const CkptLayout lay = ckpt_relayout_plan(old_share, new_caps, arena);
    if (!lay.ok) { *why = "plan refused"; return false; }
    std::vector<std::uint32_t> mem(arena, 0U);
    std::vector<std::uint32_t> caps;
    for (const CkptShare& s : old_share) { caps.push_back(s.cap_pages); }
    const std::vector<std::uint32_t> old_off = ckpt_offsets(caps);
    for (std::size_t l = 0; l < old_share.size(); ++l) {
        for (std::uint32_t p = 0; p < old_share[l].used_pages; ++p) { mem[old_off[l] + p] = pat(l, p); }
    }
    std::uint32_t moved_pages = 0;
    for (const CkptMove& m : lay.moves) {
        if (m.pages == 0) { *why = "a move of no pages"; return false; }
        if (m.from + m.pages > arena || m.to + m.pages > arena) { *why = "a move leaves the arena"; return false; }
        moved_pages += m.pages;
        ckpt_run_move(m, stage_pages, [&](std::uint32_t from, std::uint32_t to, std::uint32_t n) {
            if (n > (stage_pages == 0 ? 1U : stage_pages)) { *why = "a chunk larger than the staging buffer"; }
            std::vector<std::uint32_t> stage(mem.begin() + from, mem.begin() + from + n);
            for (std::uint32_t i = 0; i < n; ++i) { mem[to + i] = stage[i]; }
        });
    }
    for (std::size_t l = 0; l < old_share.size(); ++l) {
        for (std::uint32_t p = 0; p < old_share[l].used_pages; ++p) {
            if (mem[lay.offset[l] + p] != pat(l, p)) { *why = "a saved page did not arrive"; return false; }
        }
    }
    for (std::size_t l = 0; l < old_share.size(); ++l) {
        int n_moves = 0;
        std::uint32_t pages = 0;
        for (const CkptMove& m : lay.moves) {
            if (m.lane == l) { ++n_moves; pages += m.pages; }
        }
        const bool must = old_share[l].used_pages != 0 && lay.offset[l] != old_off[l];
        if (must && (n_moves != 1 || pages != old_share[l].used_pages)) { *why = "a lane that moves is not moved once with its saved pages"; return false; }
        if (!must && n_moves != 0) { *why = "a lane that need not move is moved"; return false; }
    }
    (void)moved_pages;
    return true;
}

int main() {
    {
        const std::uint32_t arena_slack = 3;
        long cases = 0, bad = 0;
        const std::uint32_t K = 4;
        for (std::uint32_t lanes = 1; lanes <= 3; ++lanes) {
            std::vector<std::uint32_t> oc(lanes, 0U), nc(lanes, 0U), used(lanes, 0U);
            std::uint32_t total_o = 1;
            for (std::uint32_t i = 0; i < lanes; ++i) { total_o *= (K + 1); }
            for (std::uint32_t oi = 0; oi < total_o; ++oi) {
                std::uint32_t t = oi;
                for (std::uint32_t i = 0; i < lanes; ++i) { oc[i] = t % (K + 1); t /= (K + 1); }
                for (std::uint32_t ni = 0; ni < total_o; ++ni) {
                    std::uint32_t u = ni;
                    for (std::uint32_t i = 0; i < lanes; ++i) { nc[i] = u % (K + 1); u /= (K + 1); }
                    std::uint32_t so = 0, sn = 0;
                    for (std::uint32_t i = 0; i < lanes; ++i) { so += oc[i]; sn += nc[i]; }
                    const std::uint32_t arena = std::max(so, sn) + arena_slack;
                    std::vector<std::uint32_t> maxu(lanes);
                    std::uint32_t total_u = 1;
                    for (std::uint32_t i = 0; i < lanes; ++i) { maxu[i] = std::min(oc[i], nc[i]); total_u *= (maxu[i] + 1); }
                    for (std::uint32_t ui = 0; ui < total_u; ++ui) {
                        std::uint32_t w = ui;
                        for (std::uint32_t i = 0; i < lanes; ++i) { used[i] = w % (maxu[i] + 1); w /= (maxu[i] + 1); }
                        std::vector<CkptShare> os(lanes);
                        for (std::uint32_t i = 0; i < lanes; ++i) { os[i] = {oc[i], used[i]}; }
                        for (std::uint32_t stage : {1U, 2U, 3U, 5U}) {
                            const char* why = "";
                            ++cases;
                            if (!run_case(os, nc, arena, stage, &why)) {
                                if (++bad <= 5) { std::printf("case failed: %s (lanes %u old", why, lanes); for (auto c : oc) std::printf(" %u", c); std::printf(" new"); for (auto c : nc) std::printf(" %u", c); std::printf(" used"); for (auto c : used) std::printf(" %u", c); std::printf(" stage %u)\n", stage); }
                            }
                        }
                    }
                }
            }
        }
        std::printf("ckpt_arena: %ld layouts run\n", cases);
        CHECK(cases > 100000, "A1 the exhaustive run is not empty");
        CHECK(bad == 0, "A1 every saved page arrives, for every layout of up to 3 lanes and every staging size");
    }
    {
        std::uint64_t x = 88172645463325252ULL;
        auto rnd = [&](std::uint32_t n) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; return static_cast<std::uint32_t>(x % n); };
        long bad = 0;
        for (int it = 0; it < 20000; ++it) {
            const std::uint32_t lanes = 2 + rnd(7);
            std::vector<CkptShare> os(lanes);
            std::vector<std::uint32_t> nc(lanes);
            std::uint32_t so = 0, sn = 0;
            for (std::uint32_t i = 0; i < lanes; ++i) {
                os[i].cap_pages = rnd(40);
                nc[i]           = rnd(40);
                os[i].used_pages = rnd(std::min(os[i].cap_pages, nc[i]) + 1);
                so += os[i].cap_pages;
                sn += nc[i];
            }
            const char* why = "";
            if (!run_case(os, nc, std::max(so, sn) + rnd(5), 1 + rnd(9), &why)) { ++bad; if (bad <= 5) { std::printf("random case failed: %s\n", why); } }
        }
        CHECK(bad == 0, "A1 every saved page arrives, for random layouts of up to 8 lanes");
    }
    {
        const std::vector<CkptShare> os = {{4, 2}, {4, 3}};
        CHECK(!ckpt_relayout_plan(os, std::vector<std::uint32_t>{5, 5}, 9).ok && !ckpt_relayout_plan(os, std::vector<std::uint32_t>{5, 5}, 9).why.empty(), "A3 shares that add up to more than the arena are refused in words");
        CHECK(ckpt_relayout_plan(os, std::vector<std::uint32_t>{5, 5}, 10).ok, "A3 shares that add up to exactly the arena fit");
        CHECK(!ckpt_relayout_plan(os, std::vector<std::uint32_t>{1, 5}, 10).ok && ckpt_relayout_plan(os, std::vector<std::uint32_t>{1, 5}, 10).moves.empty(), "A3 a share below the saved pages is refused with no move");
        CHECK(ckpt_relayout_plan(os, std::vector<std::uint32_t>{3, 5}, 10).ok, "A3 a share equal to the saved pages is kept whole");
        CHECK(!ckpt_relayout_plan(os, std::vector<std::uint32_t>{5}, 10).ok, "A3 another number of lanes is refused");
        const std::vector<CkptShare> bad_in = {{2, 3}};
        CHECK(!ckpt_relayout_plan(bad_in, std::vector<std::uint32_t>{9}, 10).ok, "A3 more saved pages than the old share holds is refused");
    }
    {
        const std::vector<CkptShare> os = {{3, 3}, {0, 0}, {5, 2}};
        const CkptLayout l = ckpt_relayout_plan(os, std::vector<std::uint32_t>{3, 0, 5}, 8);
        CHECK(l.ok && l.moves.empty(), "A5 the same shares plan no move");
        CHECK(l.offset.size() == 3 && l.offset[0] == 0 && l.offset[1] == 3 && l.offset[2] == 3, "A5 the shares follow each other");
        const std::vector<std::uint32_t> caps = {2, 0, 7, 1};
        const std::vector<std::uint32_t> off = ckpt_offsets(caps);
        CHECK(off.size() == 4 && off[0] == 0 && off[1] == 2 && off[2] == 2 && off[3] == 9, "A5 ckpt_offsets is the running sum");
    }
    {
        const std::vector<CkptShare> os = {{2, 1}, {2, 1}, {2, 1}, {2, 1}};
        const CkptLayout r = ckpt_relayout_plan(os, std::vector<std::uint32_t>{3, 3, 3, 3}, 12);
        CHECK(r.ok && r.moves.size() == 3 && r.moves[0].lane == 3 && r.moves[1].lane == 2 && r.moves[2].lane == 1, "order: moves to the right start at the last lane");
        const CkptLayout q = ckpt_relayout_plan(os, std::vector<std::uint32_t>{1, 1, 1, 1}, 8);
        CHECK(q.ok && q.moves.size() == 3 && q.moves[0].lane == 1 && q.moves[1].lane == 2 && q.moves[2].lane == 3, "order: moves to the left start at the first lane");
        const CkptLayout m = ckpt_relayout_plan(os, std::vector<std::uint32_t>{1, 4, 1, 2}, 8);
        CHECK(m.ok && m.moves.size() == 2 && m.moves[0].lane == 2 && m.moves[1].lane == 1, "order: the lanes that move right go before the lanes that move left");
    }
    {
        const std::vector<CkptLaneNow> now = {{10, 4, true}, {10, 6, true}, {10, 9, false}, {10, 5, true}, {7, 0, true}};
        const std::vector<std::uint32_t> caps = {4, 5, 3, 6, 0};
        const CkptClamp c = ckpt_clamp_shares(now, caps);
        CHECK(c.share.size() == 5, "A7 one share for every lane");
        CHECK(c.share[0].used_pages == 4 && ((c.dropped_mask >> 0) & 1U) == 0U, "A7 a copy that fills its new share exactly is kept");
        CHECK(c.share[1].used_pages == 0 && ((c.dropped_mask >> 1) & 1U) == 1U, "A7 a copy longer than its new share is dropped and its lane named");
        CHECK(c.share[2].used_pages == 0 && ((c.dropped_mask >> 2) & 1U) == 0U, "A7 a copy that is not valid is not counted and not dropped, even above the share");
        CHECK(c.share[3].used_pages == 5 && ((c.dropped_mask >> 3) & 1U) == 0U, "A7 a copy below its new share is kept");
        CHECK(c.share[4].used_pages == 0 && ((c.dropped_mask >> 4) & 1U) == 0U, "A7 a lane with nothing saved drops nothing, whatever its share");
        CHECK(c.dropped_mask == 2U, "A7 only the lane whose copy was cut is named");
        CHECK(c.share[0].cap_pages == 10 && c.share[1].cap_pages == 10 && c.share[4].cap_pages == 7, "A7 the share keeps the slice length it has now (the plan moves from it)");
        const std::vector<std::uint32_t> short_caps = {4, 5};
        const CkptClamp sc = ckpt_clamp_shares(std::vector<CkptLaneNow>{{10, 4, true}, {10, 6, true}, {10, 3, true}}, short_caps);
        CHECK(sc.share.size() == 3 && sc.share[2].cap_pages == 0 && sc.share[2].used_pages == 0 && sc.dropped_mask == 2U, "A7 a lane without a new share is left empty and never read past the shares");
        const CkptLayout l = ckpt_relayout_plan(c.share, caps, 20);
        CHECK(l.ok, "A7 the clamped shares are accepted by the plan");
    }
    {
        std::vector<std::uint32_t> mem = {1, 2, 3, 0, 0, 0};
        int calls = 0;
        bool ended = true;
        try {
            ckpt_run_move(CkptMove{0, 0, 3, 3}, 0U, [&](std::uint32_t from, std::uint32_t to, std::uint32_t n) {
                if (++calls > 50) { throw 1; }
                for (std::uint32_t i = 0; i < n; ++i) { mem[to + i] = mem[from + i]; }
            });
        } catch (int) { ended = false; }
        CHECK(ended && calls == 3 && mem[3] == 1 && mem[4] == 2 && mem[5] == 3, "a staging size of none moves the pages one at a time and ends");
    }
    std::printf("ckpt_arena: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed == 0 ? 0 : 1;
}
