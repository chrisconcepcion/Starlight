#include "targets/qwen3_6/impl/runtime/host_prefix_checkpoints.h"

#include <cstdint>
#include <cstdio>
#include <set>
#include <stdexcept>
#include <vector>

using namespace starlight::targets::qwen3_6::detail;

static int failures = 0;
#define CHECK(cond, name)                                                    \
    do {                                                                     \
        if (cond) { std::printf("  PASS %s\n", name); }                      \
        else { std::printf("  FAIL %s\n", name); ++failures; }               \
    } while (0)

static std::vector<std::uint32_t> multiples(std::uint32_t stride, std::uint32_t upto) {
    std::vector<std::uint32_t> out;
    for (std::uint32_t f = stride; f <= upto; f += stride) { out.push_back(f); }
    return out;
}

int main() {
    CHECK(count_prefill_chunks(0, 100000, 512, 0) == (100000 + 511) / 512, "count: stride 0 == ceil(suffix / chunk)");
    CHECK(count_prefill_chunks(0, 100000, 512, 4096) == (100000 + 511) / 512, "count: chunk | stride and aligned base -> no extra step");
    CHECK(count_prefill_chunks(99935, 100500, 512, 4096) == 2, "count: no multiple inside the suffix -> ceil(565 / 512)");
    CHECK(count_prefill_chunks(4000, 9000, 512, 4096) == 11, "count: misaligned base crosses 4096 and 8192 -> 1 + 8 + 2 steps (10 uncut)");
    CHECK(count_prefill_chunks(0, 1, 512, 4096) == 1, "count: one token is one step");
    CHECK(count_prefill_chunks(5, 5, 512, 4096) == 0, "count: empty suffix is zero steps (the planner charges its own 1)");
    {
        std::uint64_t seed = 88172645463325252ULL;
        auto next = [&] { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; };
        bool all_ok = true, projection_never_exceeded = true;
        for (int i = 0; i < 4000; ++i) {
            const std::uint32_t stride = 256U << (next() % 5);
            const std::uint32_t chunk  = 64U + static_cast<std::uint32_t>(next() % 4096);
            const std::uint32_t base   = static_cast<std::uint32_t>(next() % 200000);
            const std::uint32_t prompt = base + 1U + static_cast<std::uint32_t>(next() % 60000);
            std::uint64_t closed = 0;
            std::uint32_t seg_begin = base;
            for (std::uint64_t m = (static_cast<std::uint64_t>(base) / stride + 1) * stride; m < prompt; m += stride) {
                closed += (m - seg_begin + chunk - 1) / chunk;
                seg_begin = static_cast<std::uint32_t>(m);
            }
            closed += (prompt - seg_begin + chunk - 1) / chunk;
            all_ok &= count_prefill_chunks(base, prompt, chunk, stride) == closed;
            projection_never_exceeded &= count_prefill_chunks(base, prompt, chunk, stride) >= count_prefill_chunks(base, prompt, chunk, 0);
        }
        CHECK(all_ok, "count: replay == closed form over 4000 random (base, prompt, chunk, stride)");
        CHECK(projection_never_exceeded, "count: the cut never takes FEWER steps than uncut (the old projection was an under-count)");
    }

    CHECK(common_prefix_length(std::vector<int>{1, 2, 3}, std::vector<int>{1, 2, 4}) == 2, "lcp partial");
    CHECK(common_prefix_length(std::vector<int>{1, 2}, std::vector<int>{1, 2, 3, 4}) == 2, "lcp prefix of longer");
    CHECK(common_prefix_length(std::vector<int>{}, std::vector<int>{1}) == 0, "lcp empty");

    CHECK(clamp_chunk_to_stride(0, 512, 4096) == 512, "clamp: far from a multiple -> nominal");
    CHECK(clamp_chunk_to_stride(3840, 512, 4096) == 256, "clamp: straddling chunk is cut at the multiple");
    CHECK(clamp_chunk_to_stride(3840, 256, 4096) == 256, "clamp: chunk ending exactly on the multiple is untouched");
    CHECK(clamp_chunk_to_stride(4096, 512, 4096) == 512, "clamp: starting on a multiple -> nominal");
    CHECK(clamp_chunk_to_stride(100030, 512, 4096) == 512, "clamp: 100030..100542 crosses no multiple of 4096 (98304/102400)");
    CHECK(clamp_chunk_to_stride(102300, 512, 4096) == 100, "clamp: 102300 + 512 crosses 102400 -> cut to 100");
    CHECK(clamp_chunk_to_stride(1234, 512, 0) == 512, "clamp: stride 0 disables the rule");
    CHECK(clamp_chunk_to_stride(4294967000U, 512, 4096) <= 512, "clamp: no uint32 overflow near 2^32");
    {
        std::uint32_t cursor = 3000, hits = 0;
        const std::uint32_t end = 20000;
        bool ok = true;
        while (cursor < end) {
            const std::uint32_t n = clamp_chunk_to_stride(cursor, std::min<std::uint32_t>(512, end - cursor), 4096);
            ok &= n > 0;
            cursor += n;
            if (cursor % 4096 == 0) { ++hits; }
        }
        CHECK(ok && cursor == end && hits == 4, "clamp: a 3000..20000 prefill visits 4096/8192/12288/16384 exactly");
    }

    CHECK(is_capture_site(4096, 10000, 4096), "site: multiple inside the prompt");
    CHECK(!is_capture_site(8192, 8192, 4096), "site: the prompt end is not a periodic site");
    CHECK(!is_capture_site(0, 10000, 4096), "site: frontier 0 is not a snapshot");
    CHECK(!is_capture_site(4097, 10000, 4096), "site: not on a multiple");
    CHECK(!is_capture_site(4096, 10000, 0), "site: stride 0 = off");

    CHECK(restore_limit(100, 0) == 99, "limit: at least one token is prefilled");
    CHECK(restore_limit(1, 0) == 0 && restore_limit(0, 0) == 0, "limit: 1-token and empty prompts cannot restore");
    CHECK(restore_limit(100000, 2048) == 100000 - 2048, "limit: windowed drafter needs its whole window rebuilt");
    CHECK(restore_limit(1500, 2048) == 0, "limit: prompt shorter than the drafter window never restores");
    CHECK(restore_limit(2048, 2048) == 0, "limit: prompt == window never restores");

    {
        const auto fr = multiples(4096, 16384);
        int calls = 0;
        auto yes = [&](std::uint32_t) { ++calls; return true; };
        auto r = pick_restore_frontier(fr, 0, 15000, yes);
        CHECK(r && *r == 12288, "pick: largest snapshot at or below the limit");
        CHECK(calls == 1, "pick: stops at the first accepted candidate (no scan of the whole ring)");
        auto no12 = [&](std::uint32_t f) { return f != 12288; };
        r = pick_restore_frontier(fr, 0, 15000, no12);
        CHECK(r && *r == 8192, "pick: falls back below a rejected candidate");
        r = pick_restore_frontier(fr, 12288, 16384, yes);
        CHECK(r && *r == 16384, "pick: may exceed a lower current base");
        r = pick_restore_frontier(fr, 16384, 99999, yes);
        CHECK(!r, "pick: nothing beats the reuse the planner already has");
        r = pick_restore_frontier(fr, 0, 4095, yes);
        CHECK(!r, "pick: every snapshot above the limit -> none");
        r = pick_restore_frontier(std::vector<std::uint32_t>{}, 0, 100, yes);
        CHECK(!r, "pick: empty ring");
        int seen_above_limit = 0;
        r = pick_restore_frontier(fr, 0, 8192, [&](std::uint32_t f) { seen_above_limit += f > 8192; return true; });
        CHECK(seen_above_limit == 0 && r && *r == 8192, "pick: accept() is never asked about a frontier above the limit");
    }

    {
        const std::vector<std::uint32_t> even = multiples(1000, 6000);
        CHECK(pick_eviction_victim(even, 2) == 0, "victim: ties thin the oldest first");
        const std::vector<std::uint32_t> uneven = {4096, 8192, 8704, 16384, 20480, 24576};
        CHECK(pick_eviction_victim(uneven, 2) == 1, "victim: the entry with the smallest neighbour gap (8192 between 4096 and 8704)");
        CHECK(pick_eviction_victim(uneven, 5) == 0, "victim: protect_tail narrows the candidates");
        CHECK(pick_eviction_victim(std::vector<std::uint32_t>{1, 2}, 2) == 2, "victim: nothing evictable returns size()");
        CHECK(pick_eviction_victim(std::vector<std::uint32_t>{7}, 0) == 0, "victim: a lone entry with no protection is evictable");
    }

    {
        CheckpointRing<int> ring(4, 2);
        int next_id = 1;
        std::set<int> ids;
        for (std::uint32_t f = 1000; f <= 10000; f += 1000) {
            auto* e = ring.acquire(f);
            if (e->buffer == 0) { e->buffer = next_id++; }
            ids.insert(e->buffer);
        }
        const auto fr = ring.frontiers();
        CHECK(ring.size() == 4, "ring: capacity respected");
        CHECK(next_id == 5 && ids.size() == 4, "ring: evicted buffers are reused, never reallocated (4 buffers for 10 captures)");
        bool ascending = true;
        for (std::size_t i = 1; i < fr.size(); ++i) { ascending &= fr[i - 1] < fr[i]; }
        CHECK(ascending, "ring: frontiers stay ascending");
        CHECK(fr.back() == 10000 && fr[fr.size() - 2] == 9000, "ring: the newest two entries are never thinned");
        CHECK(ring.find(10000) != nullptr && ring.find(1234) == nullptr, "ring: find");

        bool threw = false;
        try { ring.acquire(5000); } catch (const std::logic_error&) { threw = true; }
        CHECK(threw, "ring: a capture below the newest frontier is a logic error (restores truncate first)");

        auto* same = ring.acquire(10000);
        CHECK(same == &ring.entries().back() && ring.size() == 4, "ring: re-capturing the newest frontier overwrites in place");

        const std::size_t before = ring.size();
        ring.drop_above(9500);
        CHECK(ring.size() == before - 1 && ring.entries().back().frontier == 9000, "ring: drop_above removes everything past the truncation frontier");
        CHECK(ring.spare_buffers() == 1, "ring: the dropped buffer is parked, not freed");
        auto* reuse = ring.acquire(9500);
        CHECK(reuse->buffer != 0 && ring.spare_buffers() == 0, "ring: a parked buffer is reused by the next capture");
        ring.clear();
        CHECK(ring.empty(), "ring: clear empties it");
        CHECK(ring.spare_buffers() == 4, "ring: clear parks every buffer");
    }
    {
        CheckpointRing<int> off(0, 2);
        CHECK(off.acquire(1000) == nullptr, "ring: capacity 0 (feature off) never captures");
        CheckpointRing<int> one(1, 2);
        one.acquire(1000)->buffer = 1;
        auto* e2 = one.acquire(2000);
        CHECK(e2 != nullptr && one.size() == 1 && one.entries().front().frontier == 2000 && e2->buffer == 1,
              "ring: capacity 1 replaces its only entry and reuses the buffer");
    }

    {
        const auto fr = multiples(4096, 100040);
        const std::uint32_t lcp = 100012;
        auto accept = [&](std::uint32_t f) { return f <= lcp; };
        auto r = pick_restore_frontier(fr, 0, restore_limit(100040, 0), accept);
        CHECK(r && *r == 98304, "R3: restores the snapshot just below the document end (1.7k tokens left to prefill, not 100k)");
        r = pick_restore_frontier(fr, 0, restore_limit(100040, 2048), accept);
        CHECK(r && *r == 94208, "R3 + DFlash2: the drafter window forces one extra stride back (94208), never closer than 2048 to the end");
        auto edit = [&](std::uint32_t f) { return f <= 50001; };
        r = pick_restore_frontier(fr, 0, restore_limit(100040, 0), edit);
        CHECK(r && *r == 49152, "R5: an edit at token 50,001 restores the snapshot below it (49,152)");
        auto all = [](std::uint32_t) { return true; };
        r = pick_restore_frontier(multiples(4096, 8192), 0, restore_limit(8192, 0), all);
        CHECK(r && *r == 4096, "limit: a snapshot ON the last prompt token is excluded (prompt 8192 -> limit 8191 -> restores 4096)");
    }

    {
        constexpr std::uint32_t kGrid = 128;
        const std::vector<std::uint8_t> text(200000, 0);
        auto g = [&](std::uint32_t f) { return grid_checkpoint_frontier(f, kGrid, text); };
        CHECK(g(20074) == 19968 && g(20074) % kGrid == 0, "grid: queue48's frontier 20,074 (156 x 128 + 106) -> 19,968");
        CHECK(g(100006) == 99968, "grid: the 100k frontier 100,006 -> 99,968 (38 extra tokens recomputed on a restore)");
        CHECK(g(20096) == 20096 && g(128) == 128 && g(kGrid * 1000) == kGrid * 1000, "grid: a frontier already on the grid is unchanged");
        CHECK(g(127) == 0 && g(1) == 0, "grid: below one grid step there is no checkpoint (0)");
        CHECK(g(0) == 0, "grid: frontier 0 stays 0 (the planner rejects it before asking)");
        {
            bool on_grid = true, not_above = true, bounded = true, idem = true, mono = true;
            std::uint32_t prev = 0;
            for (std::uint32_t f = 1; f <= 200000; ++f) {
                const std::uint32_t r = g(f);
                on_grid &= r % kGrid == 0;
                not_above &= r <= f;
                bounded &= f - r < kGrid;
                idem &= g(r == 0 ? 1U : r) == (r == 0 ? 0U : r);
                mono &= r >= prev;
                prev = r;
            }
            CHECK(on_grid, "grid property: the checkpoint frontier is a multiple of the grid for every raw frontier 1..200,000");
            CHECK(not_above, "grid property: never above the raw frontier (the shared prefix [0, raw) always covers [0, checkpoint))");
            CHECK(bounded, "grid property: at most grid - 1 tokens below the raw frontier (the bound on the extra recompute)");
            CHECK(idem, "grid property: idempotent");
            CHECK(mono, "grid property: monotone");
            bool prefix_on_grid = true;
            for (std::uint32_t f = 1; f <= 200000; ++f) { prefix_on_grid &= f % kGrid == 0; }
            CHECK(!prefix_on_grid, "grid property: the PRE-FIX identity mapping is off the grid (this cell is RED on it)");
        }
        {
            std::vector<std::uint8_t> media(2000, 0);
            for (std::uint32_t i = 100; i < 300; ++i) { media[i] = 1; }
            auto m = [&](std::uint32_t f) { return grid_checkpoint_frontier(f, kGrid, media); };
            CHECK(m(310) == 310, "grid media: rounding 310 -> 256 would cross the item (tokens 256..299) -> raw frontier kept");
            CHECK(m(300) == 300, "grid media: a frontier right at the item end whose rounding (256) crosses it keeps the raw frontier");
            CHECK(m(450) == 384, "grid media: the item ends at 299 < 384, so 450 rounds to 384 (the restore base is past the item)");
            CHECK(m(100) == 0, "grid media: media AFTER the frontier does not matter (frontier 100 is below one step -> 0)");
            CHECK(m(60) == 0, "grid media: text-only head, frontier below one step -> 0");
            CHECK(m(1030) == 1024, "grid media: after the item -> rounds to the grid");
            std::vector<std::uint8_t> head_media(2000, 0);
            head_media[5] = 1;
            CHECK(grid_checkpoint_frontier(100, kGrid, head_media) == 100, "grid media: one media token at position 5 inside [0, 100) -> raw frontier kept (not 0)");
        }
        CHECK(grid_checkpoint_frontier(5000, 1, text) == 5000 && grid_checkpoint_frontier(5000, 0, text) == 5000, "grid: grid <= 1 is a no-op (a variant without a grid)");
        CHECK(grid_checkpoint_frontier(300000, kGrid, text) == 300000, "grid: a frontier past the prompt is returned unchanged (the planner validates it, the helper never reads out of range)");
    }

    {
        CHECK(mtp_bridge_entry_retained(19968, 20027, 20726, 20727, true, false), "mtp-bridge: exact repeat at a grid frontier (resident ledger longer, draft KV past it, token agrees) -> retained");
        CHECK(mtp_bridge_entry_retained(99840, 99959, 100078, 100079, true, false), "mtp-bridge: the same at 100k -> retained");
        CHECK(mtp_bridge_entry_retained(98304, 100011, 100500, 100501, true, false), "mtp-bridge: host checkpoint at a stride multiple below a diverging tail, token at the frontier agrees -> retained");
        CHECK(mtp_bridge_entry_retained(19968, 20027, 20726, 20727, false, false) == false, "mtp-bridge: the token at the frontier DIFFERS (an edit exactly at the checkpoint) -> recompute");
        CHECK(mtp_bridge_entry_retained(19968, 20027, 19967, 20727, true, false) == false, "mtp-bridge: the resident draft KV stops one short of the frontier (entry base-1 never computed) -> recompute");
        CHECK(mtp_bridge_entry_retained(19968, 20027, 19968, 20727, true, false), "mtp-bridge: the resident draft KV ends exactly at the frontier (entry base-1 is the last valid) -> retained");
        CHECK(mtp_bridge_entry_retained(19968, 20027, 20726, 19968, true, false) == false, "mtp-bridge: the ledger ends AT the frontier (the append shape: the token at base is new) -> recompute");
        CHECK(mtp_bridge_entry_retained(20027, 20027, 20726, 20727, true, false) == false, "mtp-bridge: zero-suffix hit (base == prompt) -> never (that entry needs the token about to be sampled)");
        CHECK(mtp_bridge_entry_retained(0, 20027, 20726, 20727, true, false) == false, "mtp-bridge: base 0 has no entry base-1");
        CHECK(mtp_bridge_entry_retained(19968, 20027, 20726, 20727, true, true) == false, "mtp-bridge: a request carrying media keeps the multimodal bridge");
        bool grid_ok = true, no_overread = true;
        for (std::uint32_t base = 128; base <= 200000 && grid_ok; base += 128) {
            const std::uint32_t prompt = base + 59;
            grid_ok = mtp_bridge_entry_retained(base, prompt, prompt + 700, prompt + 701, true, false) &&
                      !mtp_bridge_entry_retained(base, prompt, base - 1, prompt + 701, true, false) &&
                      !mtp_bridge_entry_retained(base, prompt, prompt + 700, base, true, false);
        }
        CHECK(grid_ok, "mtp-bridge property: every grid frontier 128..200,000 is retained iff valid-through-base AND ledger past base");
        no_overread = !mtp_bridge_entry_retained(5, 4, 100, 100, true, false) && !mtp_bridge_entry_retained(5, 5, 100, 100, true, false);
        CHECK(no_overread, "mtp-bridge: a frontier at or past the prompt is never retained (no suffix to prefill)");
    }

    std::printf("%s (%d failure%s)\n", failures == 0 ? "ALL PASS" : "FAILED", failures, failures == 1 ? "" : "s");
    return failures == 0 ? 0 : 1;
}
