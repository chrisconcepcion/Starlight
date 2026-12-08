#include "runtime/tp2/mb_prefix_cache.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace starlight::runtime::tp2;

static LaneCacheEntry make_entry(std::vector<int> ledger, bool snap_valid, int snap_tc,
                                 bool ckpt_valid, int ckpt_tc) {
    LaneCacheEntry e;
    e.cached_tokens = std::move(ledger);
    e.cache_valid   = true;
    e.kvarn_prefix_snap.valid       = snap_valid;
    e.kvarn_prefix_snap.token_count = snap_tc;
    e.gdn_ckpt_valid        = ckpt_valid;
    e.gdn_ckpt_token_count  = ckpt_tc;
    return e;
}

static int failures = 0;
#define CHECK(cond, name)                                                    \
    do {                                                                     \
        if (cond) { std::printf("  PASS %s\n", name); }                      \
        else { std::printf("  FAIL %s\n", name); ++failures; }               \
    } while (0)

int main() {
    CHECK(lane_lcp({1, 2, 3}, {1, 2, 4}) == 2, "lcp partial");
    CHECK(lane_lcp({1, 2}, {1, 2, 3, 4}) == 2, "lcp prefix-of-longer");
    CHECK(lane_lcp({}, {1}) == 0, "lcp empty ledger");

    {
        auto e = make_entry({}, false, -1, false, -1);
        auto r = resolve_lane_prefix(e, {10, 20, 30}, 3, 16384, true);
        CHECK(r.prefix_len == 0 && !r.snap_restore, "LCP_EMPTY -> full reset");
    }
    {
        std::vector<int> led(130);
        for (int i = 0; i < 130; ++i) { led[i] = i + 1; }
        auto e = make_entry(led, true, 130, true, 130);
        auto prompt = led;
        prompt.push_back(999);
        auto r = resolve_lane_prefix(e, prompt, static_cast<int>(prompt.size()), 16384, true);
        CHECK(r.prefix_len == 130 && r.snap_restore, "LCP_SNAP_HIT (aligned) -> snap restore");
        auto e2 = make_entry(led, true, 130, true, 64);
        auto r2 = resolve_lane_prefix(e2, prompt, static_cast<int>(prompt.size()), 16384, true);
        CHECK(r2.prefix_len == 64 && !r2.snap_restore, "SNAP>PARK -> demote to park");
    }
    {
        std::vector<int> led(100);
        for (int i = 0; i < 100; ++i) { led[i] = i + 1; }
        auto e = make_entry(led, false, -1, true, 64);
        auto prompt = led;
        prompt.push_back(999);
        auto r = resolve_lane_prefix(e, prompt, static_cast<int>(prompt.size()), 16384, true);
        CHECK(r.prefix_len == 64 && !r.snap_restore, "LCP_CKPT_HIT -> gdnckpt restore");
    }
    {
        std::vector<int> led(42);
        for (int i = 0; i < 42; ++i) { led[i] = i + 1; }
        auto e = make_entry(led, true, 64, true, 64);
        auto prompt = led;
        prompt.push_back(999);
        auto r = resolve_lane_prefix(e, prompt, static_cast<int>(prompt.size()), 16384, true);
        CHECK(r.prefix_len == 0, "LCP_DEMOTED -> R1 full reset");
    }
    {
        auto e = make_entry({1, 2, 3}, true, 64, false, -1);
        auto r = resolve_lane_prefix(e, {4, 5, 6}, 3, 16384, true);
        CHECK(r.prefix_len == 0, "LCP_MISMATCH -> full reset");
    }
    {
        std::vector<int> led(200);
        for (int i = 0; i < 200; ++i) { led[i] = i + 1; }
        auto e = make_entry(led, true, 200, false, -1);
        auto prompt = led;
        prompt.push_back(999);
        auto r = resolve_lane_prefix(e, prompt, static_cast<int>(prompt.size()),
                                     100, true);
        CHECK(r.prefix_len == 0, "plen > P -> reuse refused");
    }
    {
        const int unclamped = static_cast<int>(0x7fffffffu);
        bool is_ctx = true;
        for (int ctx : {1, 512, 4096, 16384, 16385, 24000, 65536, 200000, 262144, 1000000}) {
            is_ctx = is_ctx && prefix_cache_window(unclamped, ctx) == ctx;
        }
        CHECK(is_ctx, "R1: unclamped backstop -> window == max_context at every context (no 16k)");
        CHECK(prefix_cache_window(4096, 200000) == 4096, "R1: backstop still clamps when set (cap < ctx)");
        CHECK(prefix_cache_window(200000, 4096) == 4096, "R1: window never exceeds max_context");
        CHECK(prefix_cache_window(0, 200000) == 1, "R1: 0 backstop (off-switch) -> degenerate 1-token window");

        std::vector<int> led(20000);
        for (int i = 0; i < 20000; ++i) { led[i] = i + 1; }
        auto e = make_entry(led, true, 19968, true, 19968);
        auto prompt = led;
        prompt.push_back(999);
        const int plen = static_cast<int>(prompt.size());
        auto deep = resolve_lane_prefix(e, prompt, plen, prefix_cache_window(unclamped, 24000), true);
        CHECK(deep.prefix_len == 19968 && deep.snap_restore,
              "R1: 20k-token prompt restores at depth under the default window (was refused past 16384)");
        auto clamped = resolve_lane_prefix(e, prompt, plen, prefix_cache_window(4096, 24000), true);
        CHECK(clamped.prefix_len == 0, "R1: --prefix-cache-capacity 4096 still clamps a 20k prompt");
        std::vector<int> led2(60000);
        for (int i = 0; i < 60000; ++i) { led2[i] = i + 1; }
        auto e2 = make_entry(led2, false, -1, true, 59904);
        auto prompt2 = led2;
        prompt2.push_back(999);
        auto deep2 = resolve_lane_prefix(e2, prompt2, static_cast<int>(prompt2.size()),
                                         prefix_cache_window(unclamped, 65536), true);
        CHECK(deep2.prefix_len == 59904 && !deep2.snap_restore, "R1: 60k-token prompt restores at its GDN capture point");
    }
    {
        std::vector<int> led(130);
        for (int i = 0; i < 130; ++i) { led[i] = i + 1; }
        auto e = make_entry(led, true, 130, false, -1);
        auto prompt = led;
        prompt.push_back(999);
        auto r = resolve_lane_prefix(e, prompt, static_cast<int>(prompt.size()), 16384, false);
        CHECK(r.prefix_len == 0, "restore_window=false -> full reset");
    }

    {
        constexpr std::uint32_t C = 2048, M = kPrefixCkptTailMargin;
        auto cold_pos = [&](std::uint32_t end, bool legacy) -> std::int64_t {
            std::uint32_t cursor = 0;
            while (cursor < end) {
                cursor += std::min<std::uint32_t>(C, end - cursor);
                const bool now = legacy ? (end - cursor <= C)
                                        : ckpt_capture_now(cursor, end, C, M, false, 0);
                if (now) { return cursor; }
            }
            return -1;
        };
        CHECK(cold_pos(10551, false) == 10240 && cold_pos(10551, true) == 10240,
              "ckpt pos: cold 10551 -> 10240 (the last chunk start; unchanged from legacy)");
        CHECK(cold_pos(10240 + M, false) == 10240, "ckpt pos: last chunk of exactly `margin` tokens still captures at its start");
        CHECK(cold_pos(10240 + M - 1, false) == 8192,
              "ckpt pos: last chunk shorter than the margin -> one chunk earlier (a turn tail must fit after it)");
        CHECK(cold_pos(10240 + 5, true) == 10240 && cold_pos(10240 + 5, false) == 8192,
              "ckpt pos: legacy captured 5 tokens before the end (unreachable by a chat turn); new rule 8192");
        CHECK(cold_pos(20480, false) == 18432, "ckpt pos: end on a chunk multiple -> the start of the last full chunk");
        CHECK(cold_pos(2100, false) == 2048 && cold_pos(2100, true) == 2048,
              "ckpt pos: one boundary inside the margin and nothing earlier -> the legacy first boundary");
        CHECK(cold_pos(1500, false) == 1500 && cold_pos(1500, true) == 1500,
              "ckpt pos: prompt shorter than one chunk -> the end (legacy fallback, exact repeats still hit)");

        struct Lane {
            std::vector<int> ledger;
            bool ckpt_valid = false;
            std::int64_t ckpt = -1;
            std::vector<int> ckpt_tokens;
        };
        auto run_request = [&](Lane& L, const std::vector<int>& prompt, bool legacy) -> int {
            LaneCacheEntry e;
            e.cached_tokens = L.ledger;
            e.cache_valid = !L.ledger.empty();
            e.gdn_ckpt_valid = L.ckpt_valid;
            e.gdn_ckpt_token_count = L.ckpt;
            const int plen = static_cast<int>(prompt.size());
            const auto r = resolve_lane_prefix(e, prompt, plen, 0x7fffffff, true);
            const int restore = r.prefix_len;
            const bool keep = !legacy && ckpt_kept_valid(e, restore);
            std::uint32_t cursor = static_cast<std::uint32_t>(restore);
            const std::uint32_t end = static_cast<std::uint32_t>(plen);
            bool done = false;
            while (cursor < end) {
                cursor += std::min<std::uint32_t>(C, end - cursor);
                const bool now = legacy ? (end - cursor <= C)
                                        : ckpt_capture_now(cursor, end, C, M, keep, static_cast<std::uint32_t>(restore));
                if (!done && now) {
                    L.ckpt = cursor;
                    L.ckpt_valid = true;
                    L.ckpt_tokens.assign(prompt.begin(), prompt.begin() + cursor);
                    done = true;
                }
            }
            L.ledger = prompt;
            return restore;
        };
        auto ckpt_faithful = [&](const Lane& L) -> bool {
            if (!L.ckpt_valid || L.ckpt > static_cast<std::int64_t>(L.ledger.size())) { return true; }
            return std::equal(L.ckpt_tokens.begin(), L.ckpt_tokens.end(), L.ledger.begin());
        };

        constexpr int kTail = 4;
        auto chat_resets = [&](int first_len, bool legacy, int turns, bool* faithful) -> int {
            Lane L;
            std::uint32_t rng = 12345u + static_cast<std::uint32_t>(first_len);
            int next_id = 1000000;
            std::vector<int> prompt(static_cast<std::size_t>(first_len));
            for (int& t : prompt) { t = next_id++; }
            int resets = 0;
            for (int turn = 0; turn < turns; ++turn) {
                const int prev_len = static_cast<int>(L.ledger.size());
                const int restore = run_request(L, prompt, legacy);
                *faithful = *faithful && ckpt_faithful(L);
                if (turn > 0 && prev_len >= static_cast<int>(C) + kTail + 1 && restore == 0) { ++resets; }
                rng = rng * 1664525u + 1013904223u;
                const int grow = 60 + static_cast<int>((rng >> 8) % 340u);
                prompt.resize(prompt.size() - kTail);
                for (int i = 0; i < grow + kTail; ++i) { prompt.push_back(next_id++); }
            }
            return resets;
        };
        bool faithful_new = true, faithful_old = true;
        int resets_new = 0, resets_old = 0, seqs = 0;
        for (int len = 2100; len <= 41000; len += 457) {
            resets_new += chat_resets(len, false, 24, &faithful_new);
            resets_old += chat_resets(len, true, 24, &faithful_old);
            ++seqs;
        }
        std::printf("  info chat replay: %d conversations x 24 turns; avoidable full resets: new rule %d, legacy rule %d\n",
                    seqs, resets_new, resets_old);
        CHECK(resets_old > 0, "RED witness: the legacy capture rule full-resets turns of a chat");
        CHECK(resets_new == 0, "GREEN: with the new rule every turn after the first restores (no avoidable full reset)");
        CHECK(faithful_new, "invariant: no admissible checkpoint is ever stale (new rule, kept checkpoints included)");

        {
            Lane L;
            int next_id = 5000000;
            std::uint32_t rng = 99u;
            bool faithful = true, restores_ok = true;
            std::vector<int> conv(30000);
            for (int& t : conv) { t = next_id++; }
            for (int step = 0; step < 400; ++step) {
                rng = rng * 1664525u + 1013904223u;
                const std::uint32_t pick = (rng >> 12) % 10u;
                std::vector<int> prompt;
                if (pick < 6 && !L.ledger.empty()) {
                    prompt.assign(L.ledger.begin(), L.ledger.end() - kTail);
                    for (int i = 0; i < 100 + static_cast<int>((rng >> 4) % 300u) + kTail; ++i) { prompt.push_back(next_id++); }
                } else if (pick < 7 && !L.ledger.empty()) {
                    const std::size_t cut = (rng >> 3) % L.ledger.size();
                    prompt.assign(L.ledger.begin(), L.ledger.begin() + cut);
                    for (int i = 0; i < 2500; ++i) { prompt.push_back(next_id++); }
                } else if (pick < 8 && !L.ledger.empty()) {
                    const std::size_t keepn = 1 + (rng >> 5) % L.ledger.size();
                    prompt.assign(L.ledger.begin(), L.ledger.begin() + keepn);
                } else {
                    prompt.resize(1500 + (rng >> 6) % 20000u);
                    for (int& t : prompt) { t = next_id++; }
                }
                if (prompt.empty()) { continue; }
                const std::size_t lcp = lane_lcp(prompt, L.ledger);
                const int restore = run_request(L, prompt, false);
                restores_ok = restores_ok && static_cast<std::size_t>(restore) <= lcp;
                faithful = faithful && ckpt_faithful(L);
            }
            CHECK(faithful, "invariant: random chat / edit / shorter re-send / foreign traffic never leaves a stale checkpoint");
            CHECK(restores_ok, "invariant: the restore point never exceeds the LCP with the cached ledger");
        }

        {
            Lane a, b;
            std::vector<int> p1(10551);
            int id = 1;
            for (int& t : p1) { t = id++; }
            auto follow = [&](const std::vector<int>& prev, int grow) {
                std::vector<int> p(prev.begin(), prev.end() - kTail);
                for (int i = 0; i < grow + kTail; ++i) { p.push_back(id++); }
                return p;
            };
            const auto p2 = follow(p1, 83);
            const auto p3 = follow(p2, 45);
            run_request(a, p1, true);
            const int a2 = run_request(a, p2, true);
            const int a3 = run_request(a, p3, true);
            run_request(b, p1, false);
            const int b2 = run_request(b, p2, false);
            const int b3 = run_request(b, p3, false);
            std::printf("  info shake-out replay: legacy restores %d then %d tokens; new rule %d then %d\n", a2, a3, b2, b3);
            CHECK(a2 == 10240 && a3 == 0, "RED (legacy): turn 2 restores 10240, turn 3 is a full reset (the 5.6 s measured at 10.5k)");
            CHECK(b2 == 10240 && b3 == 10240, "GREEN (new rule): turn 2 and turn 3 both restore 10240");
        }
    }

    {
        std::vector<int> led(512);
        for (int i = 0; i < 512; ++i) { led[i] = i + 1; }
        char payload[8] = {};
        auto snap = [&](bool valid, int tc, bool has_mtp, void* data) {
            auto e = make_entry(led, valid, tc, true, 512);
            e.snap_has_mtp = has_mtp;
            e.kvarn_prefix_snap.ar_hidden.data = data;
            return e;
        };
        CHECK(mtp_full_hit_has_seed(snap(true, 512, true, payload), 512), "GREEN: a snapshot captured by an MTP run at this length, payload present, is a seed");
        CHECK(!mtp_full_hit_has_seed(make_entry(led, false, -1, true, 512), 512), "RED (the crash): a q4_0 entry has no snapshot -> no seed, the full hit is demoted to a cold prefill");
        CHECK(!mtp_full_hit_has_seed(snap(true, 512, true, nullptr), 512), "a snapshot without its payload is no seed");
        CHECK(!mtp_full_hit_has_seed(snap(true, 512, false, payload), 512), "a snapshot captured by a plain run holds no MTP seed");
        CHECK(!mtp_full_hit_has_seed(snap(true, 448, true, payload), 512), "a snapshot of another length is another position's seed");
        CHECK(!mtp_full_hit_has_seed(snap(false, 512, true, payload), 512), "an invalid snapshot is no seed");
    }

    if (failures == 0) {
        std::printf("Cell-1: ALL CHECKS PASSED\n");
        return 0;
    }
    std::printf("Cell-1: %d FAILURES\n", failures);
    return 1;
}
