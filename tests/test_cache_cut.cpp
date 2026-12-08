#include "runtime/tp2/host_kv_step.h"
#include "runtime/tp2/media_ledger.h"
#include "runtime/tp2/cache_cut.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <span>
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

std::uint32_t ckpt_position(std::uint32_t start, std::uint32_t plen, std::uint32_t cache_prefix, std::uint32_t chunk, bool keep) {
    std::uint32_t cursor = start;
    while (cursor < plen) {
        cursor += std::min(chunk, plen - cursor);
        if (cut_ckpt_now(cursor, plen, cache_prefix, chunk, keep, start) && (cursor % 64) == 0) { return cursor; }
    }
    return 0;
}
std::uint32_t ckpt_position_before(std::uint32_t start, std::uint32_t plen, std::uint32_t chunk, bool keep) {
    std::uint32_t cursor = start;
    while (cursor < plen) {
        cursor += std::min(chunk, plen - cursor);
        if (ckpt_capture_now(cursor, plen, chunk, kPrefixCkptTailMargin, keep, start) && (cursor % 64) == 0) { return cursor; }
    }
    return 0;
}

void test_checkpoint_position() {
    const std::uint32_t chunk = 512;
    int moved_before = 0, total = 0;
    for (std::uint32_t orig : {700u, 1000u, 4096u, 4160u, 4200u, 4608u, 12345u, 18486u, 23105u, 36997u, 92240u, 125000u}) {
        const std::uint32_t c0 = ckpt_position(0, orig, 0, chunk, false);
        CHECK(c0 > 0 && c0 <= orig && c0 + kPrefixCkptTailMargin <= orig + 64u, "orig=%u c0=%u", orig, c0);
        for (std::uint32_t note : {1u, 7u, 63u, 64u, 480u, 511u, 512u, 513u, 1500u, 6000u}) {
            const std::uint32_t plen = orig + note;
            const std::uint32_t c1 = ckpt_position(0, plen, orig, chunk, false);
            CHECK(c1 == c0, "cold re-ask orig=%u note=%u: checkpoint %u, the original's %u", orig, note, c1, c0);
            const std::uint32_t c2 = ckpt_position(c0, plen, orig, chunk, true);
            CHECK(c2 == 0, "restored re-ask orig=%u note=%u captured %u", orig, note, c2);
            ++total;
            const std::uint32_t cb = ckpt_position_before(0, plen, chunk, false);
            if (cb > orig || cb != c0) { ++moved_before; }
            CHECK(ckpt_position(0, plen, 0, chunk, false) == cb, "no cut: the position is the uncut rule's (plen=%u)", plen);
        }
    }
    CHECK(moved_before * 4 >= total, "the uncut rule misplaces the checkpoint of a re-ask in at least a quarter of the cases (%d of %d): the test sees the bug", moved_before, total);
    for (std::uint32_t orig : {1000u, 23105u}) {
        for (std::uint32_t note : {1u, 600u, 5000u}) {
            CHECK(ckpt_position(0, orig + note, orig, chunk, false) <= orig, "never inside the note");
        }
    }
}

struct Served {
    int restored = 0;
    int prefilled = 0;
    int ckpt = 0;
};

Served serve_one(LaneCacheEntry& entry, const std::vector<int>& prompt, std::uint32_t cache_prefix, std::uint32_t chunk) {
    Served s;
    const int plen = static_cast<int>(prompt.size());
    const LanePrefixResolution r = resolve_lane_prefix(entry, prompt, plen, 1 << 30, true);
    s.restored  = r.prefix_len;
    s.prefilled = plen - r.prefix_len;
    const bool keep = ckpt_kept_valid(entry, r.prefix_len);
    std::int64_t ckpt = keep ? entry.gdn_ckpt_token_count : -1;
    std::uint32_t cursor = static_cast<std::uint32_t>(r.prefix_len);
    bool captured = false;
    while (cursor < prompt.size()) {
        cursor += std::min<std::uint32_t>(chunk, static_cast<std::uint32_t>(prompt.size()) - cursor);
        if (!captured && cut_ckpt_now(cursor, static_cast<std::uint32_t>(prompt.size()), cache_prefix, chunk, keep, static_cast<std::uint32_t>(r.prefix_len))) {
            ckpt     = cursor;
            captured = true;
        }
    }
    entry.gdn_ckpt_valid       = ckpt > 0;
    entry.gdn_ckpt_token_count = ckpt > 0 ? ckpt : -1;
    entry.cached_tokens        = cut_ledger_prefix(prompt, cache_prefix);
    entry.cache_valid          = true;
    s.ckpt                     = static_cast<int>(ckpt > 0 ? ckpt : 0);
    return s;
}

struct Chain { std::vector<int> chat, with_note, next; };
Chain owner_chain() {
    Chain c;
    for (int i = 0; i < 122195; ++i) { c.chat.push_back(1000 + (i * 7919) % 90000); }
    c.with_note = c.chat;
    for (int i = 0; i < 3333; ++i) { c.with_note.push_back(200000 + i); }
    c.next = c.chat;
    for (int i = 0; i < 6586; ++i) { c.next.push_back(300000 + i); }
    return c;
}

void test_stable_prefix_cut() {
    const std::size_t plen = 125528;
    CHECK(cut_request_cache_prefix(std::optional<std::uint32_t>(122195), plen) == 122195, "a stable prefix inside the prompt is the cut");
    CHECK(cut_request_cache_prefix(std::nullopt, plen) == 0, "no stable prefix: no cut");
    CHECK(cut_request_cache_prefix(std::optional<std::uint32_t>(0), plen) == 0, "0: no cut");
    CHECK(cut_request_cache_prefix(std::optional<std::uint32_t>(static_cast<std::uint32_t>(plen)), plen) == 0, "equal to the prompt: that is no cut");
    CHECK(cut_request_cache_prefix(std::optional<std::uint32_t>(static_cast<std::uint32_t>(plen + 5)), plen) == 0, "beyond the prompt: no cut");
    CHECK(cut_request_cache_prefix(std::optional<std::uint32_t>(1), plen) == 1, "one token is a cut (the frontend decides whether that is worth sending)");
    CHECK(cut_request_cache_prefix(std::optional<std::uint32_t>(122195), plen) == 122195, "a request with pictures is cut like any other (S2n): its ledger has the prompt's length, the frontend names the part");

    const Chain c = owner_chain();
    const std::uint32_t chunk = 512;
    const std::uint32_t cut   = cut_request_cache_prefix(std::optional<std::uint32_t>(static_cast<std::uint32_t>(c.chat.size())), c.with_note.size());
    CHECK(cut == c.chat.size(), "the cut is the client's chat: %u", cut);
    Served today_next{}, fixed_next{};
    for (const bool fixed : {false, true}) {
        LaneCacheEntry entry;
        const Served a = serve_one(entry, c.chat, 0, chunk);
        CHECK(a.restored == 0 && a.ckpt == 121856, "the client's request: checkpoint %d (the log's 121,856)", a.ckpt);
        const Served l = serve_one(entry, c.with_note, fixed ? cut : 0, chunk);
        CHECK(l.restored == 121856, "the re-ask restores the checkpoint of the client's request: %d", l.restored);
        if (!fixed) { CHECK(l.ckpt == 125440, "today the re-ask's checkpoint goes to %d, inside the note (the log's 125,440)", l.ckpt); }
        else        { CHECK(l.ckpt == 121856, "with the cut the checkpoint stays before the note: %d", l.ckpt); }
        const Served n = serve_one(entry, c.next, 0, chunk);
        (fixed ? fixed_next : today_next) = n;
    }
    CHECK(today_next.restored == 0 && today_next.prefilled == static_cast<int>(c.next.size()), "today the client's next request is read from token 0 (restored %d)", today_next.restored);
    CHECK(fixed_next.restored == 121856 && fixed_next.prefilled == static_cast<int>(c.next.size()) - 121856, "with the cut it restores %d and reads %d", fixed_next.restored, fixed_next.prefilled);
    std::printf("  model, the owner's chain (a chat of 122,195 tokens, a note of 3,333, the next request of 128,781): today the next request is read from token %d (%d tokens: 178 s in his log at 722 tokens/s); with the cut it restores %d and reads %d (%.0f s at the same rate)\n",
                today_next.restored, today_next.prefilled, fixed_next.restored, fixed_next.prefilled, fixed_next.prefilled / 722.0);

    {
        LaneCacheEntry entry;
        (void)serve_one(entry, c.chat, 0, chunk);
        (void)serve_one(entry, c.with_note, cut, chunk);
        std::vector<int> second = c.chat;
        for (int i = 0; i < 54; ++i) { second.push_back(400000 + i); }
        const Served s = serve_one(entry, second, cut, chunk);
        CHECK(s.restored == 121856 && s.ckpt == 121856, "a second re-ask restores %d and keeps the checkpoint at %d", s.restored, s.ckpt);
        const Served n = serve_one(entry, c.next, 0, chunk);
        CHECK(n.restored == 121856, "and the client's next request still restores %d", n.restored);
    }
    for (std::uint32_t own : {700u, 4160u, 23105u, 92240u, 122195u}) {
        LaneCacheEntry entry;
        std::vector<int> p;
        for (std::uint32_t i = 0; i < own + 1500; ++i) { p.push_back(static_cast<int>(1000 + i)); }
        const Served s = serve_one(entry, p, own, chunk);
        CHECK(s.ckpt > 0 && static_cast<std::uint32_t>(s.ckpt) <= own && static_cast<std::uint32_t>(s.ckpt) + kPrefixCkptTailMargin + chunk > own, "cold read with a cut at %u: checkpoint %d", own, s.ckpt);
        CHECK(entry.cached_tokens.size() == own, "the ledger is cut to %u (is %zu)", own, entry.cached_tokens.size());
    }
}

struct LaneChat {
    LaneCacheEntry entry;
    int mtp_ckpt_tokens = 0;
    int  drafter_mode = 0;
};
struct LaneServed {
    int restored = 0;
    int ckpt = 0;
    bool image_has_drafter = false;
};

LaneServed serve_lane(LaneChat& lane, const std::vector<int>& prompt, std::uint32_t request_cut, std::uint32_t chunk) {
    LaneServed s;
    LaneCacheEntry& e = lane.entry;
    const int plen = static_cast<int>(prompt.size());
    const LanePrefixResolution r = resolve_lane_prefix(e, prompt, plen, std::numeric_limits<int>::max(), true);
    const int prefix = r.prefix_len;
    s.restored = prefix;
    const bool keep = ckpt_kept_valid(e, prefix);
    std::int64_t ckpt = keep ? e.gdn_ckpt_token_count : -1;
    int mtp_ckpt = keep ? lane.mtp_ckpt_tokens : 0;
    bool captured = false;
    std::uint32_t cursor = static_cast<std::uint32_t>(prefix);
    while (cursor < prompt.size()) {
        cursor += std::min<std::uint32_t>(chunk, static_cast<std::uint32_t>(prompt.size()) - cursor);
        if (!captured && cut_ckpt_now(cursor, static_cast<std::uint32_t>(prompt.size()), request_cut, chunk, keep, static_cast<std::uint32_t>(prefix))) {
            ckpt     = cursor;
            mtp_ckpt = lane.drafter_mode == 1 ? plen : (lane.drafter_mode == 2 ? static_cast<int>(cursor) - static_cast<int>(chunk) : static_cast<int>(cursor));
            captured = true;
        }
    }
    e.gdn_ckpt_valid       = ckpt > 0;
    e.gdn_ckpt_token_count = ckpt > 0 ? ckpt : -1;
    e.cached_tokens        = cut_ledger_prefix(prompt, request_cut);
    e.cache_valid          = true;
    lane.mtp_ckpt_tokens   = mtp_ckpt;
    s.ckpt                 = static_cast<int>(ckpt > 0 ? ckpt : 0);
    s.image_has_drafter    = host_kv_lane_drafter_saved(mtp_ckpt > 0, mtp_ckpt, e.gdn_ckpt_token_count);
    return s;
}

std::vector<int> lane_ledger_after_c(const std::vector<int>& a, const std::vector<int>& c, std::uint32_t cut, std::uint32_t chunk) {
    LaneChat lane;
    serve_lane(lane, a, 0, chunk);
    serve_lane(lane, c, cut, chunk);
    return lane.entry.cached_tokens;
}

void test_lane_cut_with_drafter_checkpoint() {
    {
        const int own = 122195;
        std::vector<int> a, c, n;
        for (int i = 0; i < own; ++i) { a.push_back(1000 + i); }
        c = a; for (int i = 0; i < 200; ++i) { c.push_back(500000 + i); }
        n = a; for (int i = 0; i < 400; ++i) { n.push_back(500000 + i); }
        LaneChat lane;
        const LaneServed sa = serve_lane(lane, a, 0, 512);
        const LaneServed sc = serve_lane(lane, c, static_cast<std::uint32_t>(a.size()), 512);
        const LaneServed sn = serve_lane(lane, n, 0, 512);
        std::printf("  model, an MTP lane asked again with a note, at %d tokens: the original read cold (checkpoint %d), the re-ask restores %d, the next turn restores %d (drafter checkpoint %d)\n", own, sa.ckpt, sc.restored, sn.restored, lane.mtp_ckpt_tokens);
        CHECK(sa.restored == 0 && sa.ckpt > 0 && sa.ckpt <= own - 64 && sa.image_has_drafter, "the original is read cold and its lane image carries the drafter's checkpoint (%d)", sa.ckpt);
        CHECK(sc.restored == sa.ckpt && sc.ckpt == sa.ckpt && sc.image_has_drafter, "the re-ask restores exactly the checkpoint (%d) and keeps it, the drafter's with it", sc.restored);
        CHECK(sn.restored == sa.ckpt && sn.image_has_drafter, "the next turn restores the same checkpoint (%d)", sn.restored);
    }
    int bad_inside = 0, bad_restore = 0, bad_next = 0, bad_drafter = 0, red_hit = 0, red_possible = 0, sizes = 0;
    int bad_position = 0, bad_ledger = 0, bad_cold = 0, bad_diverge = 0;
    for (const std::uint32_t ck : {512u, 1024u}) {
        for (std::uint32_t own = 64; own <= 3 * ck + 100; ++own) {
            std::vector<int> a, c, n;
            for (std::uint32_t i = 0; i < own; ++i) { a.push_back(static_cast<int>(1000 + i)); }
            c = a; for (int i = 0; i < 200; ++i) { c.push_back(500000 + i); }
            n = a; for (int i = 0; i < 400; ++i) { n.push_back(500000 + i); }
            const std::uint32_t cut = static_cast<std::uint32_t>(a.size());
            LaneChat lane;
            const LaneServed sa = serve_lane(lane, a, 0, ck);
            const LaneServed sc = serve_lane(lane, c, cut, ck);
            const LaneServed sn = serve_lane(lane, n, 0, ck);
            ++sizes;
            if (own >= ck + kPrefixCkptTailMargin && !(sa.ckpt + static_cast<int>(kPrefixCkptTailMargin) <= static_cast<int>(own) && sa.ckpt + static_cast<int>(kPrefixCkptTailMargin + ck) > static_cast<int>(own))) { ++bad_position; }
            if (lane_ledger_after_c(a, c, cut, ck) != a) { ++bad_ledger; }
            {
                LaneChat cold;
                const LaneServed cc = serve_lane(cold, c, cut, ck);
                const bool has_boundary = own >= ck;
                const bool ok = cc.restored == 0 && cc.ckpt <= static_cast<int>(own) && (has_boundary ? (cc.ckpt > 0 && cc.image_has_drafter) : (cc.ckpt == 0 && !cc.image_has_drafter));
                if (!ok) { ++bad_cold; }
            }
            if (sa.ckpt > 1) {
                std::vector<int> d(a.begin(), a.begin() + sa.ckpt / 2);
                for (int i = 0; i < 300; ++i) { d.push_back(700000 + i); }
                LaneChat lane2;
                serve_lane(lane2, a, 0, ck);
                const LaneServed sd = serve_lane(lane2, d, 0, ck);
                if (!(sd.restored == 0 && sd.ckpt > 0 && sd.image_has_drafter)) { ++bad_diverge; }
            }
            if (!(sa.ckpt > 0 && sa.ckpt <= static_cast<int>(own))) { ++bad_inside; }
            if (!(sc.restored == sa.ckpt || sa.ckpt == 0) || sc.ckpt != sa.ckpt) { ++bad_restore; }
            if (!(sn.restored == sa.ckpt || sa.ckpt == 0)) { ++bad_next; }
            if (!(sa.image_has_drafter && sc.image_has_drafter && sn.image_has_drafter)) { ++bad_drafter; }
            for (const int mode : {1, 2}) {
                LaneChat red;
                red.drafter_mode = mode;
                const LaneServed ra = serve_lane(red, a, 0, ck);
                if (ra.ckpt > 0 && red.mtp_ckpt_tokens != ra.ckpt) {
                    ++red_possible;
                    if (!ra.image_has_drafter) { ++red_hit; }
                }
            }
        }
    }
    CHECK(bad_inside == 0, "%d sizes where the checkpoint is not inside the original prompt", bad_inside);
    CHECK(bad_position == 0, "%d sizes where the checkpoint is not the last chunk boundary at least the margin before the end", bad_position);
    CHECK(bad_ledger == 0, "%d sizes where the lane's ledger after the re-ask is not the original prompt", bad_ledger);
    CHECK(bad_cold == 0, "%d sizes where a re-ask read cold has its checkpoint beyond the original prompt or no drafter checkpoint with it", bad_cold);
    CHECK(bad_diverge == 0, "%d sizes where a request that shares less than the checkpoint restored something or armed no drafter checkpoint", bad_diverge);
    CHECK(bad_restore == 0, "%d sizes where the re-ask does not restore exactly the checkpoint and keep it", bad_restore);
    CHECK(bad_next == 0, "%d sizes where the next turn does not restore the checkpoint", bad_next);
    CHECK(bad_drafter == 0, "%d sizes where the lane image would not carry the drafter's checkpoint", bad_drafter);
    CHECK(red_possible > 0 && red_hit == red_possible, "RED: a drafter checkpoint at the end of the prompt, or a chunk behind, is refused wherever it differs from the GDN checkpoint (%d of %d cases, %d sizes)", red_hit, red_possible, sizes);
}

}

struct KvServed {
    int restored = 0;
    bool faithful = true;
    int ckpt = 0;
    bool guarded = false;
};

KvServed serve_kvarn_lane(LaneCacheEntry& entry, const std::vector<int>& prompt, std::uint32_t cut, std::uint32_t chunk) {
    KvServed s;
    const int plen = static_cast<int>(prompt.size());
    const LanePrefixResolution r = resolve_lane_prefix(entry, prompt, plen, 1 << 30, true);
    int prefix = r.prefix_len;
    bool snap_restore = r.snap_restore;
    const int snap_tc = entry.kvarn_prefix_snap.valid ? entry.kvarn_prefix_snap.token_count : -1;
    if (prefix > 0 && kvarn_unaligned_gdn_only_restore(prefix, snap_restore && snap_tc == prefix,
                                                       kvarn_snapshot_partial(!snap_restore && entry.gdn_ckpt_valid && prefix == entry.gdn_ckpt_token_count, entry.kvarn_prefix_snap.valid, snap_tc, prefix))) {
        prefix       = 0;
        snap_restore = false;
        s.guarded    = true;
    }
    if (prefix > 0) {
        if (snap_restore) {
            s.faithful = snap_tc == prefix && entry.gdn_ckpt_token_count == prefix;
        } else {
            const bool partial = entry.gdn_ckpt_valid && prefix == entry.gdn_ckpt_token_count && snap_tc > prefix && snap_tc - prefix < 64 && snap_tc / 64 == prefix / 64;
            s.faithful = entry.gdn_ckpt_valid && entry.gdn_ckpt_token_count == prefix && (prefix % 64 == 0 || partial);
        }
    }
    if (prefix > static_cast<int>(r.lcp)) { s.faithful = false; }
    s.restored = prefix;
    const bool keep = ckpt_kept_valid(entry, prefix);
    std::int64_t ckpt = keep ? entry.gdn_ckpt_token_count : -1;
    std::uint32_t cursor = static_cast<std::uint32_t>(prefix);
    bool captured = false;
    while (cursor < prompt.size()) {
        cursor += std::min<std::uint32_t>(chunk, static_cast<std::uint32_t>(prompt.size()) - cursor);
        if (!captured && cut_ckpt_now(cursor, static_cast<std::uint32_t>(prompt.size()), cut, chunk, keep, static_cast<std::uint32_t>(prefix))) {
            ckpt     = cursor;
            captured = true;
        }
    }
    entry.gdn_ckpt_valid       = ckpt > 0;
    entry.gdn_ckpt_token_count = ckpt > 0 ? ckpt : -1;
    entry.cached_tokens        = cut_ledger_prefix(prompt, cut);
    entry.cache_valid          = true;
    entry.kvarn_prefix_snap.valid       = true;
    entry.kvarn_prefix_snap.token_count = plen;
    s.ckpt = static_cast<int>(ckpt > 0 ? ckpt : 0);
    return s;
}

void test_kvarn_cut() {
    CHECK(cut_request_cache_prefix(std::optional<std::uint32_t>(122195), 125528, false) == 122195, "the cut is made for a Fast request on the KVarN tier");
    CHECK(cut_request_cache_prefix(std::optional<std::uint32_t>(122195), 125528, true) == 0, "a request of the plain runner on the KVarN tier keeps its whole prompt (no cut)");
    CHECK(cut_kvarn_keeps_whole_prompt(true, false) && !cut_kvarn_keeps_whole_prompt(true, true) && !cut_kvarn_keeps_whole_prompt(false, false) && !cut_kvarn_keeps_whole_prompt(false, true), "only the KVarN tier without guessed words (the plain runner) keeps the whole prompt: the Fast and the MTP speed are cut");
    CHECK(cut_request_cache_prefix(std::optional<std::uint32_t>(122195), 125528, true) == 0, "a request of the plain runner on the KVarN tier keeps its whole prompt, with pictures too");
    CHECK(cut_request_cache_prefix(std::optional<std::uint32_t>(125528), 125528) == 0 && cut_request_cache_prefix(std::optional<std::uint32_t>(125527), 125528) == 125527, "a cut is a part strictly inside the prompt");
    CHECK(cut_request_cache_prefix(std::nullopt, 125528) == 0, "no stable prefix, no cut");

    {
        std::vector<int> p;
        for (int i = 0; i < 300; ++i) { p.push_back(1000 + i); }
        LaneCacheEntry entry;
        const KvServed first = serve_kvarn_lane(entry, p, 0, 512);
        const KvServed again = serve_kvarn_lane(entry, p, 0, 512);
        CHECK(first.restored == 0 && first.ckpt == 300, "KVarN lane: a chat of 300 tokens is read cold and its checkpoint is its end (%d)", first.ckpt);
        CHECK(again.restored == 300 && again.faithful, "KVarN lane: the same 300 tokens come back whole from the snapshot taken at the checkpoint: %d", again.restored);
    }

    {
        const Chain c = owner_chain();
        const std::uint32_t cut = cut_request_cache_prefix(std::optional<std::uint32_t>(static_cast<std::uint32_t>(c.chat.size())), c.with_note.size());
        {
            LaneCacheEntry entry;
            const KvServed a = serve_kvarn_lane(entry, c.chat, 0, 512);
            const KvServed l = serve_kvarn_lane(entry, c.with_note, cut, 512);
            CHECK(entry.cached_tokens.size() == c.chat.size() && entry.gdn_ckpt_token_count == 121856, "KVarN lane: after the re-ask the ledger is the client's chat (%zu tokens) and the checkpoint %lld", entry.cached_tokens.size(), static_cast<long long>(entry.gdn_ckpt_token_count));
            const KvServed n = serve_kvarn_lane(entry, c.next, 0, 512);
            CHECK(a.restored == 0 && a.faithful && a.ckpt == 121856, "KVarN lane: the client's request is read cold, checkpoint %d", a.ckpt);
            CHECK(l.restored == 121856 && l.faithful && l.ckpt == 121856, "KVarN lane: the re-ask restores %d and keeps the checkpoint at %d (before the note)", l.restored, l.ckpt);
            CHECK(n.restored == 121856 && n.faithful, "KVarN lane: the client's next request restores %d (of %zu), faithful %d", n.restored, c.next.size(), n.faithful ? 1 : 0);
            CHECK(entry.kvarn_prefix_snap.valid && entry.kvarn_prefix_snap.token_count == static_cast<int>(c.next.size()), "the snapshot after the last request is the lane's at the end of the prompt");
            CHECK(entry.cached_tokens.size() == c.next.size(), "the ledger of the last request (no cut) is the whole prompt");
        }
        LaneCacheEntry entry;
        (void)serve_kvarn_lane(entry, c.chat, 0, 512);
        (void)serve_kvarn_lane(entry, c.with_note, 0, 512);
        const KvServed n = serve_kvarn_lane(entry, c.next, 0, 512);
        CHECK(n.restored == 0, "the engine as it was on this tier read the whole chat again (restored %d)", n.restored);
    }

    {
        std::vector<int> p;
        for (int i = 0; i < 1500; ++i) { p.push_back(1000 + i); }
        LaneCacheEntry e1;
        const KvServed first = serve_kvarn_lane(e1, p, 0, 512);
        std::vector<int> q(p.begin(), p.begin() + 1024);
        for (int i = 0; i < 300; ++i) { q.push_back(900000 + i); }
        const KvServed at = serve_kvarn_lane(e1, q, 0, 512);
        CHECK(first.ckpt == 1024 && at.restored == 1024 && at.faithful, "KVarN lane: a request that agrees exactly up to the checkpoint (%d) restores it: %d", first.ckpt, at.restored);
        std::vector<int> s300;
        for (int i = 0; i < 300; ++i) { s300.push_back(1000 + i); }
        LaneCacheEntry e2;
        (void)serve_kvarn_lane(e2, s300, 0, 512);
        std::vector<int> div(s300.begin(), s300.begin() + 200);
        for (int i = 0; i < 100; ++i) { div.push_back(800000 + i); }
        const KvServed dv = serve_kvarn_lane(e2, div, 0, 512);
        CHECK(dv.restored == 0 && dv.faithful, "KVarN lane: a request that agrees only up to 200 of a chat checkpointed at 300 restores nothing: %d", dv.restored);
        std::vector<int> k1;
        for (int i = 0; i < 1000; ++i) { k1.push_back(1000 + i); }
        LaneCacheEntry e3;
        const KvServed ka = serve_kvarn_lane(e3, k1, 0, 512);
        std::vector<int> k2 = k1;
        for (int i = 0; i < 60; ++i) { k2.push_back(700000 + i); }
        const KvServed kb = serve_kvarn_lane(e3, k2, 0, 512);
        CHECK(ka.ckpt == 512 && kb.restored == 512 && kb.ckpt == 512 && kb.faithful, "KVarN lane: a checkpoint kept across a request whose next boundary lies inside the margin stays at %d (restored %d, now %d)", ka.ckpt, kb.restored, kb.ckpt);
    }

    int bad = 0, worth = 0, cuts = 0, unfaithful_first = -1, guarded = 0, beyond = 0;
    for (const std::uint32_t ck : {512u, 1024u}) {
        {
            for (std::uint32_t own = 1; own <= 3 * ck + 100; ++own) {
                std::vector<int> a, l, l2, n, n2;
                for (std::uint32_t i = 0; i < own; ++i) { a.push_back(static_cast<int>(1000 + i)); }
                l = a; for (int i = 0; i < 100; ++i) { l.push_back(200000 + i); }
                l2 = a; for (int i = 0; i < 54; ++i) { l2.push_back(400000 + i); }
                n = a; for (int i = 0; i < 300; ++i) { n.push_back(300000 + i); }
                n2 = n; for (int i = 0; i < 90; ++i) { n2.push_back(600000 + i); }
                LaneCacheEntry entry;
                const KvServed sa = serve_kvarn_lane(entry, a, 0, ck);
                const KvServed sl = serve_kvarn_lane(entry, l, own, ck);
                const KvServed sl2 = serve_kvarn_lane(entry, l2, own, ck);
                const KvServed sn = serve_kvarn_lane(entry, n, 0, ck);
                const KvServed sn2 = serve_kvarn_lane(entry, n2, 0, ck);
                if (!(sa.faithful && sl.faithful && sl2.faithful && sn.faithful && sn2.faithful)) {
                    if (unfaithful_first < 0) { unfaithful_first = static_cast<int>(own); std::printf("  FAIL sweep: KVarN lane, chunk %u, the client's part %u: faithful %d %d %d %d %d (restored %d %d %d %d %d)\n", ck, own, sa.faithful, sl.faithful, sl2.faithful, sn.faithful, sn2.faithful, sa.restored, sl.restored, sl2.restored, sn.restored, sn2.restored); }
                    ++bad;
                }
                if (sa.guarded || sl.guarded || sl2.guarded || sn.guarded || sn2.guarded) { ++guarded; }
                if (own > ck + kPrefixCkptTailMargin) { ++cuts; if (sn.restored > 0 && sn.restored <= static_cast<int>(own)) { ++worth; } }
                if (sl.ckpt > static_cast<int>(own) || sl2.ckpt > static_cast<int>(own)) { ++beyond; }
            }
        }
    }
    CHECK(bad == 0, "KVarN lanes, every client part: %d sizes where a restore resumed from a state that had read other tokens than the ones it resumed after", bad);
    CHECK(beyond == 0, "KVarN lanes: %d sizes where the checkpoint after a cut request lies beyond the cut", beyond);
    CHECK(cuts > 0 && worth == cuts, "KVarN lanes: every client part above one chunk and the margin lets the client's next request restore a checkpoint inside its own part (%d of %d)", worth, cuts);
    int bad_plain = 0, cut_plain = 0, cut_fast = 0;
    for (const std::uint32_t ck : {512u, 1024u}) {
        for (const bool speculates : {true, false}) {
            for (std::uint32_t own = 1; own <= 3 * ck + 100; ++own) {
                std::vector<int> a, l, l2, n;
                for (std::uint32_t i = 0; i < own; ++i) { a.push_back(static_cast<int>(1000 + i)); }
                l = a; for (int i = 0; i < 100; ++i) { l.push_back(200000 + i); }
                l2 = a; for (int i = 0; i < 54; ++i) { l2.push_back(400000 + i); }
                n = a; for (int i = 0; i < 300; ++i) { n.push_back(300000 + i); }
                const std::uint32_t cut_req = cut_request_cache_prefix(std::optional<std::uint32_t>(own), l.size(), cut_kvarn_keeps_whole_prompt(true, speculates));
                if (cut_req != 0) { if (speculates) { ++cut_fast; } else { ++cut_plain; } }
                LaneCacheEntry entry;
                const KvServed sa = serve_kvarn_lane(entry, a, 0, ck);
                const KvServed sl = serve_kvarn_lane(entry, l, cut_req, ck);
                const KvServed sl2 = serve_kvarn_lane(entry, l2, cut_req, ck);
                const KvServed sn = serve_kvarn_lane(entry, n, 0, ck);
                if (!(sa.faithful && sl.faithful && sl2.faithful && sn.faithful)) {
                    if (bad_plain < 4) { std::printf("  FAIL sweep: KVarN lane, %s, chunk %u, the client's part %u: faithful %d %d %d %d (restored %d %d %d %d)\n", speculates ? "guessed words" : "plain", ck, own, sa.faithful, sl.faithful, sl2.faithful, sn.faithful, sa.restored, sl.restored, sl2.restored, sn.restored); }
                    ++bad_plain;
                }
            }
        }
    }
    CHECK(bad_plain == 0, "KVarN lanes of both kinds (cut for the speeds with guessed words, whole for the plain speed), every client part: %d sizes where a restore resumed from a state that had read other tokens than the ones it resumed after", bad_plain);
    CHECK(cut_plain == 0 && cut_fast > 0, "the plain speed gets no cut on the KVarN tier (%d requests were cut) and the speeds with guessed words do (%d requests were cut)", cut_plain, cut_fast);
    {
        constexpr std::uint32_t kLead = 8, kCols = 200;
        const auto picture_ledger = [](std::vector<int> ids, std::uint8_t salt) {
            MediaLedgerItem item;
            item.digest.fill(salt);
            item.modality = 1;
            item.grid_t = 1; item.grid_h = 40; item.grid_w = 20;
            item.spans.emplace_back(std::size_t{kLead}, std::size_t{kCols});
            return media_ledger_tokens(ids, std::span<const MediaLedgerItem>(&item, 1));
        };
        const auto chat_ids = [](std::uint32_t total) {
            std::vector<int> v;
            for (std::uint32_t i = 0; i < total; ++i) { v.push_back(i >= kLead && i < kLead + kCols ? 151655 : static_cast<int>(1000 + i)); }
            return v;
        };
        int bad_pic = 0, cuts_pic = 0, worth_pic = 0, beyond_pic = 0, other_bad = 0, other_restored = 0, cut_pic = 0;
        for (const std::uint32_t ck : {512u, 1024u}) {
            for (std::uint32_t own = kLead + kCols; own <= 3 * ck + 100; ++own) {
                std::vector<int> a = picture_ledger(chat_ids(own), 7), l = a, l2 = a, n = a, other;
                for (int i = 0; i < 100; ++i) { l.push_back(200000 + i); }
                for (int i = 0; i < 54; ++i) { l2.push_back(400000 + i); }
                for (int i = 0; i < 300; ++i) { n.push_back(300000 + i); }
                other = picture_ledger(chat_ids(own), 9);
                for (int i = 0; i < 300; ++i) { other.push_back(300000 + i); }
                const std::uint32_t cut = cut_request_cache_prefix(std::optional<std::uint32_t>(own), l.size());
                if (cut != 0) { ++cut_pic; }
                for (const int runner : {0, 1}) {
                    const std::uint32_t request_cut = runner == 1 ? cut_request_cache_prefix(std::optional<std::uint32_t>(own), l.size(), true) : cut;
                    bool faithful = true;
                    int restored_n = 0, ckpt_l = 0, ckpt_l2 = 0, restored_other = 0;
                    {
                        LaneCacheEntry entry;
                        const KvServed sa = serve_kvarn_lane(entry, a, 0, ck);
                        const KvServed sl = serve_kvarn_lane(entry, l, request_cut, ck);
                        const KvServed sl2 = serve_kvarn_lane(entry, l2, request_cut, ck);
                        const KvServed sn = serve_kvarn_lane(entry, n, 0, ck);
                        const KvServed so = serve_kvarn_lane(entry, other, 0, ck);
                        faithful = sa.faithful && sl.faithful && sl2.faithful && sn.faithful && so.faithful;
                        restored_n = sn.restored; ckpt_l = sl.ckpt; ckpt_l2 = sl2.ckpt; restored_other = so.restored;
                    }
                    if (!faithful) { if (bad_pic < 4) { std::printf("  FAIL picture sweep: runner %d, chunk %u, the client's part %u is not faithful\n", runner, ck, own); } ++bad_pic; }
                    if (runner == 0 && ckpt_l > static_cast<int>(own)) { ++beyond_pic; }
                    if (runner == 0 && ckpt_l2 > static_cast<int>(own)) { ++beyond_pic; }
                    if (runner == 0 && own > ck + kPrefixCkptTailMargin) { ++cuts_pic; if (restored_n > 0 && restored_n <= static_cast<int>(own)) { ++worth_pic; } }
                    if (restored_other > static_cast<int>(kLead)) { ++other_restored; }
                    if (!faithful) { ++other_bad; }
                }
            }
        }
        CHECK(bad_pic == 0 && other_bad == 0, "pictures: %d runner/size cells where a restore resumed from a state that had read other tokens than the ones it resumed after", bad_pic);
        CHECK(beyond_pic == 0, "pictures: %d lane cells where the checkpoint after a cut request lies beyond the cut", beyond_pic);
        CHECK(cut_pic > 0, "pictures: the frontend's part of a chat with a picture is a cut (%d sizes)", cut_pic);
        CHECK(cuts_pic > 0 && worth_pic == cuts_pic, "pictures, lanes: every client part above one chunk and the margin lets the client's next request restore a checkpoint inside its own part, picture included (%d of %d)", worth_pic, cuts_pic);
        CHECK(other_restored == 0, "pictures: a request that carries another picture restored more than the text before the picture in %d cells", other_restored);
    }
    CHECK(guarded > 0, "the guard fires in the sweeps (%d sizes) and every size is faithful", guarded);
    {
        long long cells = 0, bad_partial = 0, bad_guard = 0;
        for (int prefix = 0; prefix <= 200; ++prefix) {
            for (int snap_tc = -1; snap_tc <= 260; ++snap_tc) {
                for (const bool via : {false, true}) {
                    for (const bool valid : {false, true}) {
                        const bool want = via && valid && snap_tc > prefix && snap_tc - prefix < 64 && snap_tc / 64 == prefix / 64;
                        const bool got  = kvarn_snapshot_partial(via, valid, snap_tc, prefix);
                        ++cells;
                        if (want != got) { ++bad_partial; }
                    }
                }
            }
            for (const bool exact : {false, true}) {
                for (const bool partial : {false, true}) {
                    const bool want = prefix > 0 && prefix % 64 != 0 && !exact && !partial;
                    if (kvarn_unaligned_gdn_only_restore(prefix, exact, partial) != want) { ++bad_guard; }
                }
            }
        }
        CHECK(bad_partial == 0 && cells > 100000, "kvarn_snapshot_partial: %lld of %lld cells differ from the rule written out", bad_partial, cells);
        CHECK(bad_guard == 0, "kvarn_unaligned_gdn_only_restore: %lld cells differ from the rule written out", bad_guard);
        CHECK(!kvarn_unaligned_gdn_only_restore(128, false, false) && !kvarn_unaligned_gdn_only_restore(0, false, false) && kvarn_unaligned_gdn_only_restore(300, false, false) && !kvarn_unaligned_gdn_only_restore(300, true, false) && !kvarn_unaligned_gdn_only_restore(300, false, true),
              "named: aligned points and the snapshot cases are untouched, an unaligned checkpoint alone is refused");
    }
    {
        std::vector<int> t1, t2, t3;
        for (int i = 0; i < 300; ++i) { t1.push_back(1000 + i); }
        t2 = t1; for (int i = 0; i < 400; ++i) { t2.push_back(500000 + i); }
        t3 = t2; for (int i = 0; i < 100; ++i) { t3.push_back(600000 + i); }
        LaneCacheEntry entry;
        (void)serve_kvarn_lane(entry, t1, 0, 512);
        const KvServed b = serve_kvarn_lane(entry, t2, 0, 512);
        const KvServed c = serve_kvarn_lane(entry, t3, 0, 512);
        CHECK(b.restored == 300 && b.faithful && !b.guarded, "KVarN lane: the second turn restores the snapshot at 300 (exact) and goes on: %d", b.restored);
        CHECK(c.faithful && c.guarded && c.restored == 0, "KVarN lane: the third turn would restore the checkpoint at 300 alone (the snapshot has moved on to 700): it is read whole (restored %d, guarded %d)", c.restored, c.guarded ? 1 : 0);
    }
}


int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--only-lane-drafter") {
        test_lane_cut_with_drafter_checkpoint();
        std::printf("cache cut (lane drafter part only): %lld checks, %d failed\n", checks, failures);
        return failures == 0 ? 0 : 1;
    }
    if (argc > 1 && std::string(argv[1]) == "--only-kvarn-cut") {
        test_kvarn_cut();
        std::printf("cache cut (KVarN cut part only): %lld checks, %d failed\n", checks, failures);
        return failures == 0 ? 0 : 1;
    }
    test_checkpoint_position();
    test_stable_prefix_cut();
    test_lane_cut_with_drafter_checkpoint();
    test_kvarn_cut();
    std::printf("cache cut: %lld checks, %d failed\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
