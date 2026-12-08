#include "runtime/tp2/dflash2_window_carry.h"
#include "runtime/tp2/host_kv_step.h"
#include "lane_choice_model.h"
#include "runtime/tp2/join_policy.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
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

constexpr int kSharedPrefix = 2000;

std::vector<int> chat_start(int id, int own_tokens, int shared = kSharedPrefix) {
    std::vector<int> t;
    for (int i = 0; i < shared; ++i) { t.push_back(1 + i); }
    for (int i = 0; i < own_tokens; ++i) { t.push_back(id * 1000000 + i); }
    return t;
}

std::vector<int> next_turn(const std::vector<int>& prev, int id, int more) {
    std::vector<int> t = prev;
    const int base = static_cast<int>(t.size());
    for (int i = 0; i < more; ++i) { t.push_back(id * 1000000 + base + i); }
    return t;
}

struct Policy {
    const char* name;
    bool (*park)(const HostKvLaneView&, bool better_parked_match);
    bool (*restore)(bool found, std::size_t parked_match, std::size_t lane_match);
    int supersede = 1;
    int keep_mode = 1;
};

bool park_real(const HostKvLaneView& l, bool better) { return host_kv_should_park(l, better); }
bool restore_real(bool found, std::size_t m, std::size_t lane) { return host_kv_should_restore(found, m, lane); }

bool park_never(const HostKvLaneView&, bool) { return false; }
bool restore_never(bool, std::size_t, std::size_t) { return false; }

bool park_even_when_chat_goes_on(const HostKvLaneView& l, bool better) {
    return l.valid && l.ledger > 0 && (better || l.gdn_ckpt_tokens > 0);
}
bool park_without_checkpoint_test(const HostKvLaneView& l, bool better) {
    (void)better;
    const bool retained = l.valid && l.match >= l.ledger;
    return l.valid && !retained && l.ledger > 0;
}
bool restore_any_found(bool found, std::size_t, std::size_t) { return found; }
bool restore_when_not_shorter(bool found, std::size_t m, std::size_t lane) { return found && m >= lane; }

constexpr Policy kReal            {"real rule",                      park_real,                  restore_real, 1, 1};
constexpr Policy kNoCopy          {"DFlash2 runner before the change", park_never,               restore_never, 1, 1};
constexpr Policy kNeverPark       {"mutant: never park",             park_never,                 restore_real, 1, 1};
constexpr Policy kNeverRestore    {"mutant: park, never restore",    park_real,                  restore_never, 1, 1};
constexpr Policy kRestoreAny      {"mutant: restore whatever found", park_real,                  restore_any_found, 1, 1};
constexpr Policy kRestoreTie      {"mutant: restore on a tie",       park_real,                  restore_when_not_shorter, 1, 1};
constexpr Policy kParkWhenGoesOn  {"mutant: park a chat that goes on", park_even_when_chat_goes_on, restore_real, 1, 1};
constexpr Policy kFirstVersion    {"the Fast step as first built (the park may drop the entry about to be taken back)", park_real, restore_real, 0, 0};
constexpr Policy kKeepOnly        {"keeps the entry about to be taken back, drops nothing superseded (the second version)", park_real, restore_real, 0, 1};
constexpr Policy kSupersedeExact  {"mutant: a copy counts as superseded only when the lane carries it to the last token", park_real, restore_real, 2, 1};
constexpr Policy kKeepNewest      {"mutant: keeps the newest entry, not the one about to be taken back", park_real, restore_real, 1, 2};
constexpr Policy kParkNoCkpt      {"mutant: park without checkpoint", park_without_checkpoint_test, restore_real, 1, 1};

struct Entry { std::vector<int> ledger; std::uint64_t tag = 0; };

struct Model {
    Model(const Policy& p, std::size_t slot_cap) : pol(p), slots(slot_cap) {}
    Policy pol;
    std::size_t slots;
    std::size_t min_tokens = 64;
    bool lane_valid = false;
    std::vector<int> lane;
    std::int64_t ckpt = -1;
    std::vector<Entry> net;
    std::uint64_t next_tag = 1;
    int parks = 0;
    int restores = 0;

    struct Best { bool found = false; std::size_t index = 0; std::size_t match = 0; };

    Best find_best(const std::vector<int>& prompt) const {
        Best b;
        for (std::size_t i = 0; i < net.size(); ++i) {
            const std::size_t m = host_kv_match_len(prompt, net[i].ledger);
            if (m >= min_tokens && m > b.match) { b = {true, i, m}; }
        }
        return b;
    }

    std::size_t serve(const std::vector<int>& prompt, bool has_checkpoint = true) {
        HostKvLaneView v;
        v.valid = lane_valid;
        v.ledger = lane.size();
        v.match = (lane_valid && !lane.empty()) ? host_kv_match_len(prompt, lane) : 0;
        v.gdn_ckpt_tokens = ckpt;
        const Best before = find_best(prompt);
        const bool better = before.found && before.match > v.match;
        if (pol.park(v, better)) {
            std::uint64_t keep = 0;
            if (pol.keep_mode == 1 && better) { keep = net[before.index].tag; }
            if (pol.keep_mode == 2 && !net.empty()) { keep = net.back().tag; }
            if (pol.supersede != 0) {
                for (std::size_t i = net.size(); i-- > 0;) {
                    const bool exact = host_kv_match_len(lane, net[i].ledger) >= net[i].ledger.size() && !net[i].ledger.empty();
                    const bool sup = pol.supersede == 1 ? host_kv_superseded(lane, net[i].ledger) : exact;
                    if (sup && net[i].tag != keep) { net.erase(net.begin() + static_cast<std::ptrdiff_t>(i)); }
                }
            }
            bool gave_up = false;
            while (net.size() >= slots) {
                std::vector<HostKvSlotView> views;
                for (const auto& e : net) { views.push_back({e.tag, true, false}); }
                const std::size_t victim = host_kv_slot_victim(views, keep);
                if (victim == static_cast<std::size_t>(-1)) { gave_up = true; break; }
                net.erase(net.begin() + static_cast<std::ptrdiff_t>(victim));
            }
            if (!gave_up) {
                net.push_back({lane, next_tag++});
                ++parks;
            }
        }
        const Best resolved = find_best(prompt);
        if (pol.restore(resolved.found, resolved.match, v.match)) {
            lane = net[resolved.index].ledger;
            Entry e = net[resolved.index];
            net.erase(net.begin() + static_cast<std::ptrdiff_t>(resolved.index));
            net.push_back(e);
            lane_valid = true;
            ckpt = static_cast<std::int64_t>(lane.size());
            ++restores;
        }
        const std::size_t reused = lane_valid ? host_kv_match_len(prompt, lane) : 0;
        lane = prompt;
        lane_valid = true;
        ckpt = has_checkpoint ? static_cast<std::int64_t>(prompt.size()) : -1;
        return reused;
    }
};

struct TurnResult {
    int chat = 0;
    std::size_t prompt = 0;
    std::size_t previous_prompt = 0;
    std::size_t reused = 0;
};

std::vector<TurnResult> take_turns(Model& m, int chats, int rounds, int start_tokens, int more) {
    std::vector<std::vector<int>> prompt(chats);
    std::vector<TurnResult> out;
    for (int c = 0; c < chats; ++c) {
        prompt[c] = chat_start(c + 1, start_tokens);
        TurnResult r{c, prompt[c].size(), 0, m.serve(prompt[c])};
        out.push_back(r);
    }
    for (int round = 0; round < rounds; ++round) {
        for (int c = 0; c < chats; ++c) {
            const std::size_t previous = prompt[c].size();
            prompt[c] = next_turn(prompt[c], c + 1, more);
            TurnResult r{c, prompt[c].size(), previous, m.serve(prompt[c])};
            out.push_back(r);
        }
    }
    return out;
}

bool every_turn_keeps_its_chat(const std::vector<TurnResult>& rs, double* worst = nullptr) {
    bool ok = true;
    double w = 1.0;
    for (const auto& r : rs) {
        if (r.previous_prompt == 0) { continue; }
        const double f = static_cast<double>(r.reused) / static_cast<double>(r.previous_prompt);
        w = std::min(w, f);
        if (f < 0.90) { ok = false; }
    }
    if (worst) { *worst = w; }
    return ok;
}

bool nothing_kept(const std::vector<TurnResult>& rs) {
    for (const auto& r : rs) {
        if (r.previous_prompt != 0 && r.reused > static_cast<std::size_t>(kSharedPrefix)) { return false; }
    }
    return true;
}

std::vector<int> with_effort_sentence(std::vector<int> t) {
    std::vector<int> sentence(40);
    for (int i = 0; i < 40; ++i) { sentence[i] = 900000000 + i; }
    t.insert(t.begin() + 10, sentence.begin(), sentence.end());
    return t;
}

std::vector<int> next_turn_rewriting_tail(const std::vector<int>& prev, int id, int more, int tail = 6) {
    std::vector<int> t(prev.begin(), prev.end() - tail);
    for (int i = 0; i < tail; ++i) { t.push_back(700000000 + id * 1000 + i + static_cast<int>(prev.size())); }
    const int base = static_cast<int>(t.size());
    for (int i = 0; i < more; ++i) { t.push_back(id * 1000000 + base + i); }
    return t;
}

struct PairResult {
    int chat = 0;
    int variant = 0;
    std::size_t prompt = 0;
    std::size_t previous_prompt = 0;
    std::size_t reused = 0;
};

template <class M>
std::vector<PairResult> take_turns_in_pairs(M& m, int chats, int rounds, int start_tokens, int more, int shared = 20) {
    m.serve(chat_start(99, 1000, shared));
    std::vector<std::vector<int>> base(chats);
    std::vector<std::array<std::size_t, 2>> previous(chats, {0, 0});
    std::vector<PairResult> out;
    for (int round = 0; round <= rounds; ++round) {
        for (int c = 0; c < chats; ++c) {
            base[c] = round == 0 ? chat_start(c + 1, start_tokens, shared) : next_turn_rewriting_tail(base[c], c + 1, more);
            for (int variant = 0; variant < 2; ++variant) {
                const std::vector<int> prompt = variant == 0 ? with_effort_sentence(base[c]) : base[c];
                const std::size_t reused = m.serve(prompt);
                out.push_back({c, variant, prompt.size(), previous[c][variant], reused});
                previous[c][variant] = prompt.size();
            }
        }
    }
    return out;
}

bool every_pair_request_keeps(const std::vector<PairResult>& rs, int* misses = nullptr) {
    int bad = 0;
    for (const auto& r : rs) {
        if (r.previous_prompt != 0 && static_cast<double>(r.reused) < 0.90 * static_cast<double>(std::min(r.previous_prompt, r.prompt))) { ++bad; }
    }
    if (misses) { *misses = bad; }
    return bad == 0;
}

struct Verdicts {
    bool two_chats = false;
    bool three_chats = false;
    bool same_chat_quiet = false;
    bool unrelated_between = false;
    bool no_checkpoint = false;
    bool newer_lane_wins = false;
    bool newcomer_no_restore = false;
};

Verdicts judge(const Policy& p) {
    Verdicts v;
    {
        Model m{p, 4};
        const auto rs = take_turns(m, 2, 3, 60000, 3000);
        v.two_chats = every_turn_keeps_its_chat(rs);
    }
    {
        Model m{p, 6};
        const auto rs = take_turns(m, 3, 3, 40000, 2500);
        v.three_chats = every_turn_keeps_its_chat(rs);
    }
    {
        Model m{p, 4};
        std::vector<int> a = chat_start(1, 50000);
        bool whole = true;
        std::size_t previous = 0;
        for (int i = 0; i < 5; ++i) {
            const std::size_t reused = m.serve(a);
            if (i > 0 && reused != previous) { whole = false; }
            previous = a.size();
            a = next_turn(a, 1, 2000);
        }
        v.same_chat_quiet = whole && m.parks == 0 && m.restores == 0;
    }
    {
        Model m{p, 4};
        std::vector<int> a = chat_start(1, 60000);
        m.serve(a);
        m.serve(chat_start(7, 300));
        const std::vector<int> a2 = next_turn(a, 1, 2500);
        const std::size_t reused = m.serve(a2);
        v.unrelated_between = reused * 10 >= a.size() * 9;
    }
    {
        Model m{p, 4};
        std::vector<int> a = chat_start(1, 600);
        m.serve(a, false);
        m.serve(chat_start(2, 600), false);
        v.no_checkpoint = m.parks == 0;
    }
    {
        Model m{p, 4};
        std::vector<int> a1 = chat_start(1, 30000);
        m.serve(a1);
        std::vector<int> b1 = chat_start(2, 30000);
        m.serve(b1);
        std::vector<int> a2 = next_turn(a1, 1, 2000);
        m.serve(a2);
        const int restores_before = m.restores;
        std::vector<int> a3 = next_turn(a2, 1, 2000);
        const std::size_t reused = m.serve(a3);
        v.newer_lane_wins = m.restores == restores_before && reused == a2.size();
    }
    {
        Model m{p, 4};
        m.serve(chat_start(1, 30000));
        m.serve(chat_start(2, 30000));
        const std::size_t reused = m.serve(chat_start(3, 30000));
        v.newcomer_no_restore = m.restores == 0 && reused == static_cast<std::size_t>(kSharedPrefix);
    }
    return v;
}

}

void show_pairs(const char* label, const Policy& p, std::size_t slots, int chats) {
    Model m{p, slots};
    const auto rs = take_turns_in_pairs(m, chats, 3, 60000, 3000);
    std::printf("%s -- %d chats, a pair of requests for every turn, %zu saved chats allowed\n", label, chats, slots);
    int n = 0, read_again = 0;
    for (const auto& r : rs) {
        ++n;
        const bool counted = r.previous_prompt != 0;
        const bool kept = !counted || static_cast<double>(r.reused) >= 0.90 * static_cast<double>(std::min(r.previous_prompt, r.prompt));
        if (!kept) { ++read_again; }
        std::printf("  request %2d: chat %c %-9s prompt %6zu, taken from the lane or the copy %6zu  %s\n", n, static_cast<char>('A' + r.chat), r.variant == 0 ? "as sent" : "asked again", r.prompt, r.reused,
                    !counted ? "(first time)" : (kept ? "kept" : "READ AGAIN"));
    }
    std::printf("  requests that read their chat again: %d\n\n", read_again);
}

void show_turns(const char* label, const Policy& p, std::size_t slots, int chats) {
    Model m{p, slots};
    const auto rs = take_turns(m, chats, 3, 60000, 3000);
    std::printf("%s -- %d chats taking turns (one request each), %zu saved chats allowed\n", label, chats, slots);
    int n = 0, read_again = 0;
    for (const auto& r : rs) {
        ++n;
        const bool counted = r.previous_prompt != 0;
        const bool kept = !counted || static_cast<double>(r.reused) >= 0.90 * static_cast<double>(r.previous_prompt);
        if (!kept) { ++read_again; }
        std::printf("  request %2d: chat %c, prompt %6zu, taken from the lane or the copy %6zu  %s\n", n, static_cast<char>('A' + r.chat), r.prompt, r.reused,
                    !counted ? "(first time)" : (kept ? "kept" : "READ AGAIN"));
    }
    std::printf("  requests that read their chat again: %d\n\n", read_again);
}

namespace {
struct LanePolicy {
    const char* name;
    bool ram = true;
    bool (*park)(const HostKvLaneView&, bool) = park_real;
    bool (*restore)(bool, std::size_t, std::size_t) = restore_real;
    int keep_mode = 1;
    bool skip_if_held = true;
    bool aligned_only = true;
    bool whole_ledger_only = true;
    bool claim_view = true;
};

bool lane_park_ignoring_retained(const HostKvLaneView& l, bool better) {
    return l.valid && l.ledger > 0 && (better || l.gdn_ckpt_tokens > 0);
}
bool lane_restore_never(bool, std::size_t, std::size_t) { return false; }

constexpr LanePolicy kLanesOnly      {"the join engine of 4 Nov 17:40 (lanes alone)", false};
constexpr LanePolicy kLaneRam        {"lanes with the RAM copy (the rule)"};
constexpr LanePolicy kLaneNoRestore  {"mutant: lanes park, never restore", true, park_real, lane_restore_never};
constexpr LanePolicy kLaneNoPark     {"mutant: lanes restore, never park", true, park_never, restore_real};
constexpr LanePolicy kLaneParkGoesOn {"mutant: parks a chat that goes on", true, lane_park_ignoring_retained};
constexpr LanePolicy kLaneKeepNothing{"mutant: the park may drop the entry about to be taken back", true, park_real, restore_real, 0};
constexpr LanePolicy kLaneCopyAgain  {"mutant: copies a lane the RAM copy already holds", true, park_real, restore_real, 1, false};
constexpr LanePolicy kLaneUnaligned  {"mutant: saves a checkpoint off a page boundary", true, park_real, restore_real, 1, true, false};
constexpr LanePolicy kLanePartial    {"mutant: a saved lane serves a prompt that carries only part of it", true, park_real, restore_real, 1, true, true, false};
constexpr LanePolicy kLaneRawView    {"mutant: the lane counts as the same chat by raw shared start", true, park_real, restore_real, 1, true, true, true, false};

struct LaneGroup {
    LaneGroup(const LanePolicy& p, int lane_count, std::size_t slots) : pol(p), n(lane_count), slot_cap(slots), lanes(static_cast<std::size_t>(lane_count)) {}
    LanePolicy pol;
    int n;
    std::size_t slot_cap;
    std::vector<LaneCacheEntry> lanes;
    std::vector<Entry> net;
    std::uint64_t next_tag = 1, tick = 0;
    std::size_t min_tokens = 64;
    int parks = 0, restores = 0, wasted_restores = 0;

    struct Best { bool found = false; std::size_t index = 0; std::size_t match = 0; };
    Best find_best_lane(const std::vector<int>& prompt) const {
        Best b;
        for (std::size_t i = 0; i < net.size(); ++i) {
            const std::size_t m = pol.whole_ledger_only ? host_kv_lane_image_match(prompt, net[i].ledger) : host_kv_match_len(prompt, net[i].ledger);
            if (m >= min_tokens && m > b.match) { b = {true, i, m}; }
        }
        return b;
    }
    bool holds(const std::vector<int>& ledger, std::int64_t ckpt) const {
        if (ckpt <= 0) { return false; }
        for (const auto& e : net) {
            if (e.ledger.size() >= static_cast<std::size_t>(ckpt) && host_kv_match_len(ledger, e.ledger) >= static_cast<std::size_t>(ckpt)) { return true; }
        }
        return false;
    }
    void park_lane(const LaneCacheEntry& e, std::uint64_t keep) {
        for (std::size_t i = net.size(); i-- > 0;) {
            if (net[i].tag != keep && host_kv_superseded(e.cached_tokens, net[i].ledger)) { net.erase(net.begin() + static_cast<std::ptrdiff_t>(i)); }
        }
        while (net.size() >= slot_cap) {
            std::vector<HostKvSlotView> views;
            for (const auto& x : net) { views.push_back({x.tag, true, false}); }
            const std::size_t victim = host_kv_slot_victim(views, keep);
            if (victim == static_cast<std::size_t>(-1)) { return; }
            net.erase(net.begin() + static_cast<std::ptrdiff_t>(victim));
        }
        Entry img;
        img.ledger.assign(e.cached_tokens.begin(), e.cached_tokens.begin() + static_cast<std::ptrdiff_t>(e.gdn_ckpt_token_count));
        img.tag = next_tag++;
        net.push_back(std::move(img));
        ++parks;
    }
    static std::int64_t checkpoint_after(int plen, int start, std::int64_t old_ckpt) {
        if (plen - 64 - start >= 512) { return start + 512 * ((plen - 64 - start) / 512); }
        return start > 0 ? old_ckpt : plen;
    }

    std::size_t serve(const std::vector<int>& prompt, int* lane_out = nullptr) {
        const int plen = static_cast<int>(prompt.size());
        const std::uint32_t all_free = (1u << n) - 1u;
        const int lane = route_lane_choice(prompt, lanes, all_free, n);
        if (lane_out) { *lane_out = lane; }
        LaneCacheEntry& e = lanes[static_cast<std::size_t>(lane)];
        if (pol.ram) {
            const std::size_t claim = join_lane_claim(prompt, lanes, lane);
            HostKvLaneView v;
            v.valid = e.cache_valid;
            v.ledger = e.cached_tokens.size();
            v.match = pol.claim_view ? (claim > 0 ? v.ledger : 0) : host_kv_match_len(prompt, e.cached_tokens);
            v.gdn_ckpt_tokens = e.gdn_ckpt_valid ? e.gdn_ckpt_token_count : -1;
            const Best before = find_best_lane(prompt);
            const bool better = before.found && before.match > claim;
            const bool parkable = pol.aligned_only ? host_kv_lane_parkable(e.gdn_ckpt_valid, e.gdn_ckpt_token_count, v.ledger, min_tokens) : (e.gdn_ckpt_valid && e.gdn_ckpt_token_count > 0);
            if (pol.park(v, better) && parkable && !(pol.skip_if_held && holds(e.cached_tokens, e.gdn_ckpt_token_count))) {
                park_lane(e, (pol.keep_mode == 1 && better) ? net[before.index].tag : 0);
            }
            const Best resolved = find_best_lane(prompt);
            if (pol.restore(resolved.found, resolved.match, claim)) {
                const Entry img = net[resolved.index];
                e.cached_tokens = img.ledger;
                e.gdn_ckpt_valid = true;
                e.gdn_ckpt_token_count = static_cast<std::int64_t>(img.ledger.size());
                e.cache_valid = true;
                e.kvarn_prefix_snap.valid = false;
                e.last_used = ++tick;
                net.erase(net.begin() + static_cast<std::ptrdiff_t>(resolved.index));
                net.push_back(img);
                ++restores;
                if (host_kv_match_len(prompt, img.ledger) < img.ledger.size()) { ++wasted_restores; }
            }
        }
        const LanePrefixResolution r = resolve_lane_prefix(e, prompt, plen, std::numeric_limits<int>::max(), true);
        const int start = r.prefix_len;
        e.gdn_ckpt_token_count = checkpoint_after(plen, start, e.gdn_ckpt_valid ? e.gdn_ckpt_token_count : -1);
        e.gdn_ckpt_valid = true;
        e.cached_tokens = prompt;
        e.cache_valid = true;
        e.kvarn_prefix_snap.valid = false;
        e.last_used = ++tick;
        return static_cast<std::size_t>(start);
    }
};

struct LaneVerdicts {
    bool two_chats_pairs = false;
    bool three_chats_pairs = false;
    bool two_chats_tight = false;
    bool goes_on_quiet = false;
    bool restored_not_recopied = false;
    bool newcomer_no_restore = false;
    bool partial_carry = false;
    bool short_not_parked = false;
};

LaneVerdicts judge_lanes(const LanePolicy& p) {
    LaneVerdicts v;
    {
        LaneGroup g{p, 3, 6};
        const auto rs = take_turns_in_pairs(g, 2, 3, 60000, 3000);
        v.two_chats_pairs = every_pair_request_keeps(rs);
    }
    {
        LaneGroup g{p, 3, 6};
        const auto rs = take_turns_in_pairs(g, 3, 3, 40000, 2500);
        v.three_chats_pairs = every_pair_request_keeps(rs);
    }
    {
        int misses = 0;
        LaneGroup g{p, 3, 1};
        const auto rs = take_turns_in_pairs(g, 2, 3, 60000, 3000);
        every_pair_request_keeps(rs, &misses);
        v.two_chats_tight = misses <= 3;
    }
    {
        LaneGroup g{p, 3, 6};
        std::vector<int> a = chat_start(1, 50000);
        bool whole = true;
        std::size_t previous_ckpt = 0;
        for (int i = 0; i < 5; ++i) {
            const std::size_t reused = g.serve(a);
            if (i > 0 && static_cast<double>(reused) < 0.90 * static_cast<double>(a.size() - 2000)) { whole = false; }
            (void)previous_ckpt;
            a = next_turn_rewriting_tail(a, 1, 2000);
        }
        v.goes_on_quiet = whole && g.parks == 0 && g.restores == 0;
    }
    {
        LaneGroup g{p, 3, 6};
        const std::vector<int> a = chat_start(1, 60000);
        g.serve(a);
        g.serve(chat_start(2, 60000));
        g.serve(chat_start(3, 60000));
        g.serve(chat_start(4, 60000));
        g.serve(a);
        g.serve(chat_start(5, 60000));
        g.serve(chat_start(6, 60000));
        g.serve(chat_start(7, 60000));
        const int saves = g.parks;
        const std::size_t reused = g.serve(a);
        v.restored_not_recopied = saves == 4 && reused * 10 >= a.size() * 9 && g.wasted_restores == 0 && g.restores >= 2;
    }
    {
        LaneGroup g{p, 3, 6};
        g.serve(chat_start(1, 40000));
        g.serve(chat_start(2, 40000));
        g.serve(chat_start(3, 40000));
        g.serve(chat_start(4, 40000));
        const int restores_before = g.restores;
        const std::size_t reused = g.serve(chat_start(5, 40000));
        v.newcomer_no_restore = g.restores == restores_before && reused == 0;
    }
    {
        LaneGroup g{p, 3, 6};
        const std::vector<int> a = chat_start(1, 60000);
        g.serve(a);
        g.serve(chat_start(2, 60000));
        g.serve(chat_start(3, 60000));
        g.serve(chat_start(4, 60000));
        std::vector<int> edited(a.begin(), a.begin() + 30000);
        for (int i = 0; i < 20000; ++i) { edited.push_back(555000000 + i); }
        const int wasted_before = g.wasted_restores;
        const std::size_t reused = g.serve(edited);
        v.partial_carry = reused == 0 && g.wasted_restores == wasted_before;
    }
    {
        LaneGroup g{p, 3, 6};
        g.serve(chat_start(1, 280, 20));
        g.serve(chat_start(2, 280, 20));
        g.serve(chat_start(3, 280, 20));
        g.serve(chat_start(4, 280, 20));
        v.short_not_parked = g.parks == 0;
    }
    return v;
}

void show_lane_pairs(const char* label, const LanePolicy& p, std::size_t slots, int chats) {
    LaneGroup g{p, 3, slots};
    const auto rs = take_turns_in_pairs(g, chats, 3, 60000, 3000);
    std::printf("%s -- %d chats, a pair of requests for every turn, 3 lanes, %zu saved chats allowed\n", label, chats, slots);
    int n = 0, read_again = 0;
    for (const auto& r : rs) {
        ++n;
        const bool counted = r.previous_prompt != 0;
        const bool kept = !counted || static_cast<double>(r.reused) >= 0.90 * static_cast<double>(std::min(r.previous_prompt, r.prompt));
        if (!kept) { ++read_again; }
        std::printf("  request %2d: chat %c %-9s prompt %6zu, restored %6zu  %s\n", n, static_cast<char>('A' + r.chat), r.variant == 0 ? "as sent" : "asked again", r.prompt, r.reused,
                    !counted ? "(first time)" : (kept ? "kept" : "READ AGAIN"));
    }
    std::printf("  requests that read their chat again: %d   (copies made %d, taken back %d)\n\n", read_again, g.parks, g.restores);
}

}

int main(int argc, char** argv) {
    if (argc > 1 && std::string(argv[1]) == "--show") {
        show_turns("the Fast runner as it was (it never asked the RAM copy)", kNoCopy, 6, 2);
        show_turns("the Fast runner with the RAM copy", kReal, 6, 2);
        show_pairs("the Fast step as first built (what the engine log of 4 Nov 12:15 shows)", kFirstVersion, 6, 2);
        show_pairs("keeping the entry about to be taken back, dropping nothing superseded", kKeepOnly, 6, 3);
        show_pairs("the rule", kReal, 6, 2);
        show_pairs("the rule", kReal, 6, 3);
        show_lane_pairs("the join engine of 4 Nov 17:40: three lanes, no second place", kLanesOnly, 6, 2);
        show_lane_pairs("three lanes and the RAM copy", kLaneRam, 6, 2);
        show_lane_pairs("three lanes and the RAM copy", kLaneRam, 6, 3);
        return 0;
    }
    std::printf("host_kv_step: the RAM copy's rule for chats that take turns\n");

    {
        HostKvLaneView v;
        v.valid = true; v.ledger = 60000; v.match = 2000; v.gdn_ckpt_tokens = 59904;
        CHECK(host_kv_should_park(v, false), "another chat arrives, the lane holds a restorable chat: park it");
        v.gdn_ckpt_tokens = -1;
        CHECK(!host_kv_should_park(v, false), "no checkpoint and no better parked chat: nothing worth parking");
        CHECK(host_kv_should_park(v, true), "no checkpoint but a better parked chat exists: the lane is dropped, so it is parked");
        v.gdn_ckpt_tokens = 59904; v.match = 60000;
        CHECK(!host_kv_should_park(v, true), "the prompt keeps the whole ledger (the same chat goes on): never parked");
        v.match = 61000;
        CHECK(!host_kv_should_park(v, false), "the prompt reaches past the ledger: still the same chat, never parked");
        v.valid = false; v.match = 0;
        CHECK(!host_kv_should_park(v, true), "an invalid lane is never parked");
        v.valid = true; v.ledger = 0; v.match = 0;
        CHECK(!host_kv_should_park(v, true), "an empty ledger is never parked");

        CHECK(host_kv_should_restore(true, 60000, 2000), "a parked chat matches far more than the lane: take it back");
        CHECK(!host_kv_should_restore(true, 2000, 2000), "a tie (only the shared system prompt): keep the lane");
        CHECK(!host_kv_should_restore(true, 1000, 2000), "the parked chat matches less than the lane: keep the lane");
        CHECK(!host_kv_should_restore(false, 99999, 0), "nothing found: nothing to restore");
    }
    {
        const std::vector<int> a{1, 2, 3, 4, 5};
        CHECK(host_kv_match_len(a, {1, 2, 3, 9}) == 3, "match stops at the first difference");
        CHECK(host_kv_match_len(a, {}) == 0, "nothing matches an empty ledger");
        CHECK(host_kv_match_len(a, a) == 5, "a ledger equal to the prompt matches whole");
        CHECK(host_kv_match_len({1, 2}, a) == 2, "a prompt shorter than the ledger matches only itself");
    }

    {
        const Verdicts real = judge(kReal);
        CHECK(real.two_chats, "RAM copy rule: two chats of 60,000 tokens taking turns keep >= 90 %% of their own previous prompt on every turn");
        CHECK(real.three_chats, "RAM copy rule: three chats taking turns keep >= 90 %% on every turn");
        CHECK(real.same_chat_quiet, "RAM copy rule: the same chat five turns in a row copies nothing and reuses its whole previous prompt");
        CHECK(real.unrelated_between, "RAM copy rule: an unrelated short request between two turns does not cost the chat its memory");
        CHECK(real.no_checkpoint, "RAM copy rule: a lane without a checkpoint is not parked");
        CHECK(real.newer_lane_wins, "RAM copy rule: an older copy of the chat never replaces the lane's newer state");
        CHECK(real.newcomer_no_restore, "RAM copy rule: a chat that is new to the engine takes nothing back from the copy (only the system prompt matches)");
    }
    {
        Model m{kNoCopy, 4};
        const auto rs = take_turns(m, 2, 3, 60000, 3000);
        CHECK(!every_turn_keeps_its_chat(rs), "RED: with no RAM copy two chats taking turns do NOT keep their chats");
        CHECK(nothing_kept(rs), "RED: with no RAM copy every turn after the first reads from the system prompt alone (the log of 3 Nov: the whole chat again)");
        CHECK(m.parks == 0 && m.restores == 0, "RED: the runner before the change copies nothing");
        Model m1{kNoCopy, 4};
        std::vector<int> a = chat_start(1, 50000);
        m1.serve(a);
        const std::size_t same = m1.serve(next_turn(a, 1, 2000));
        CHECK(same == a.size(), "RED control: ONE chat alone was always kept by the lane (the problem is only chats that take turns)");
    }

    {
        const Policy* mutants[] = {&kNeverPark, &kNeverRestore, &kRestoreAny, &kRestoreTie, &kParkWhenGoesOn, &kParkNoCkpt};
        for (const Policy* p : mutants) {
            const Verdicts v = judge(*p);
            const bool all_pass = v.two_chats && v.three_chats && v.same_chat_quiet && v.unrelated_between && v.no_checkpoint && v.newer_lane_wins && v.newcomer_no_restore;
            CHECK(!all_pass, "%s is caught by a row", p->name);
        }
        CHECK(!judge(kNeverPark).two_chats, "never parking: caught by the two-chat row");
        CHECK(!judge(kNeverRestore).two_chats, "never restoring: caught by the two-chat row");
        CHECK(!judge(kRestoreAny).newer_lane_wins || !judge(kRestoreAny).same_chat_quiet,
              "restoring whatever is found: caught by the newer-lane or the quiet-chat row");
        CHECK(!judge(kParkWhenGoesOn).same_chat_quiet, "parking a chat that goes on: caught by the quiet-chat row");
        CHECK(!judge(kParkNoCkpt).no_checkpoint, "parking without a checkpoint: caught by the no-checkpoint row");
        CHECK(!judge(kRestoreTie).newcomer_no_restore, "restoring on a tie: caught by the newcomer row (a whole chat copied for nothing)");
    }

    {
        constexpr std::int64_t window = 2048;
        const std::vector<int> a = chat_start(1, 60000);
        const std::vector<int> b = chat_start(2, 60000);
        const std::int32_t frontier = 59904;
        auto carry_of = [&](const std::vector<int>& p) {
            Dflash2WindowCarry c;
            c.slab.assign(1024, std::byte{0x5A});
            c.frontier = frontier;
            c.lo = frontier - 2048;
            c.prefix_hash = dflash2_prefix_hash(p.data(), static_cast<std::size_t>(frontier));
            return c;
        };
        const Dflash2WindowCarry image_a = carry_of(a);
        Dflash2WindowCarry lane = carry_of(b);
        const std::uint64_t hash_a = dflash2_prefix_hash(a.data(), static_cast<std::size_t>(frontier));
        const std::uint64_t hash_b = dflash2_prefix_hash(b.data(), static_cast<std::size_t>(frontier));
        CHECK(hash_a != hash_b, "the two chats have different prefix hashes");
        CHECK(!dflash2_carry_applies(lane, frontier, frontier + 2000, window, hash_a),
              "RED: before the restore the lane's carry (chat B's) never applies to chat A's prefix");
        host_kv_restore_carry(image_a, lane);
        CHECK(dflash2_carry_applies(lane, frontier, frontier + 2000, window, hash_a),
              "after taking chat A back its own window applies: the first rounds draft from the window a cold prefill would have fed");
        CHECK(!dflash2_carry_applies(lane, frontier, frontier + 2000, window, hash_b),
              "chat B's prefix never matches chat A's window");
        Dflash2WindowCarry none;
        host_kv_restore_carry(none, lane);
        CHECK(!lane.has_image(), "an image without a window leaves the lane NO window (never the previous chat's)");
        CHECK(!dflash2_carry_applies(lane, frontier, frontier + 2000, window, hash_a), "and no window applies");
    }

    {
        Model m{kFirstVersion, 6};
        const auto rs = take_turns_in_pairs(m, 2, 3, 60000, 3000);
        int misses = 0;
        CHECK(!every_pair_request_keeps(rs, &misses), "RED: the Fast step as first built loses saved chats when every turn is a pair of requests");
        const PairResult* first_miss = nullptr;
        for (const auto& r : rs) {
            if (r.previous_prompt != 0 && static_cast<double>(r.reused) < 0.90 * static_cast<double>(std::min(r.previous_prompt, r.prompt))) { first_miss = &r; break; }
        }
        CHECK(first_miss != nullptr && first_miss->chat == 1 && first_miss->variant == 1,
              "RED: the first request that reads its chat again is the SECOND chat's re-ask of round 1 (the engine log: request 8), got chat %d variant %d",
              first_miss ? first_miss->chat : -1, first_miss ? first_miss->variant : -1);
        CHECK(misses >= 3, "RED: and it goes on in the later rounds (the engine log: requests 12, ...): %d misses", misses);
    }
    {
        int misses = 0;
        Model m{kReal, 6};
        const auto rs = take_turns_in_pairs(m, 2, 3, 60000, 3000);
        CHECK(every_pair_request_keeps(rs, &misses), "2 chats, pairs of requests, 6 saved chats: every request keeps its chat (%d misses)", misses);
        Model m4{kReal, 4};
        const auto rs4 = take_turns_in_pairs(m4, 2, 3, 60000, 3000);
        CHECK(every_pair_request_keeps(rs4, &misses), "2 chats, pairs of requests, exactly 4 saved chats (two each): every request keeps its chat (%d misses)", misses);
        Model m_long{kReal, 6};
        const auto rs_long = take_turns_in_pairs(m_long, 2, 3, 60000, 3000, kSharedPrefix);
        CHECK(every_pair_request_keeps(rs_long, &misses), "the same chats with a 2,000-token system prompt in common: every request keeps its chat (%d misses)", misses);
        Model m3{kReal, 6};
        const auto rs3 = take_turns_in_pairs(m3, 3, 3, 40000, 2500);
        CHECK(every_pair_request_keeps(rs3, &misses), "3 chats, pairs of requests, 6 saved chats (two each, what the Launcher sends): every request keeps its chat (%d misses)", misses);
        CHECK(m3.net.size() <= 6, "the copy never holds more saved chats than its slots");
    }
    {
        Model m{kKeepOnly, 6};
        const auto rs = take_turns_in_pairs(m, 3, 3, 40000, 2500);
        CHECK(!every_pair_request_keeps(rs), "3 chats, pairs of requests, 6 saved chats, copies of earlier turns kept: a live chat is pushed out");
        Model m10{kKeepOnly, 10};
        const auto rs10 = take_turns_in_pairs(m10, 3, 3, 40000, 2500);
        CHECK(every_pair_request_keeps(rs10), "the same needs 10 slots when the stale copies stay");
        Model me{kSupersedeExact, 6};
        const auto rse = take_turns_in_pairs(me, 3, 3, 40000, 2500);
        CHECK(!every_pair_request_keeps(rse), "mutant: counting a copy superseded only when the lane carries it to its very last token (the template rewrites the closing tokens of a turn) drops nothing");
    }
    {
        Model m{kKeepNewest, 6};
        const auto rs = take_turns_in_pairs(m, 2, 3, 60000, 3000);
        CHECK(!every_pair_request_keeps(rs), "mutant: keeping the newest entry instead of the one about to be taken back still loses chats");
    }
    {
        std::vector<HostKvSlotView> v{{11, true, false}, {12, true, false}, {13, true, false}};
        CHECK(host_kv_slot_victim(v, 0) == 0, "no entry to keep: the oldest goes");
        CHECK(host_kv_slot_victim(v, 11) == 1, "the oldest is the kept one: the next oldest goes");
        v[1].pinned = true;
        CHECK(host_kv_slot_victim(v, 11) == 2, "a pinned entry (a restore in flight) is never dropped either");
        v[2].valid = false;
        CHECK(host_kv_slot_victim(v, 11) == static_cast<std::size_t>(-1), "nothing may be dropped: the park is given up, never the kept chat");
        CHECK(host_kv_slot_victim({}, 0) == static_cast<std::size_t>(-1), "an empty copy has nothing to drop");
    }


    {
        LaneGroup g{kLanesOnly, 3, 6};
        const auto rs = take_turns_in_pairs(g, 2, 3, 60000, 3000);
        int misses = 0;
        CHECK(!every_pair_request_keeps(rs, &misses), "RED: lanes alone lose chats when every turn is a pair of requests");
        CHECK(misses >= 4, "RED: it is every round, not one unlucky turn: %d misses of 12", misses);
        CHECK(g.parks == 0 && g.restores == 0, "RED: the lanes alone copy nothing");
        LaneGroup one{kLanesOnly, 3, 6};
        std::vector<int> a = chat_start(1, 50000);
        one.serve(a);
        const std::size_t same = one.serve(next_turn_rewriting_tail(a, 1, 2000));
        CHECK(same * 10 >= a.size() * 9, "RED control: one chat alone is kept by its lane (%zu of %zu)", same, a.size());
    }
    {
        const LaneVerdicts real = judge_lanes(kLaneRam);
        CHECK(real.two_chats_pairs, "lanes + RAM copy: 2 chats, pairs of requests, 3 lanes, 6 saved chats: every request keeps >= 90 %% of its chat");
        CHECK(real.three_chats_pairs, "lanes + RAM copy: 3 chats, pairs of requests (six memories): every request keeps >= 90 %%");
        CHECK(real.two_chats_tight, "lanes + RAM copy: 2 chats, pairs of requests, only 1 saved chat: no more than the 3 requests of B's re-ask read their chat again");
        CHECK(real.goes_on_quiet, "lanes + RAM copy: the same chat five turns in a row copies nothing and keeps its chat");
        CHECK(real.restored_not_recopied, "lanes + RAM copy: a chat brought back for a short follow-up and pushed out again is not copied a second time");
        CHECK(real.newcomer_no_restore, "lanes + RAM copy: a chat that is new to everybody takes nothing back");
        CHECK(real.partial_carry, "lanes + RAM copy: a prompt that carries only half of a saved chat takes nothing back and wastes no copy");
        CHECK(real.short_not_parked, "lanes + RAM copy: a chat whose checkpoint is off a page boundary is not saved");
        LaneGroup g4{kLaneRam, 3, 4};
        const auto rs4 = take_turns_in_pairs(g4, 2, 3, 60000, 3000);
        int misses = 0;
        CHECK(every_pair_request_keeps(rs4, &misses), "2 chats, pairs, 3 lanes, only 4 saved chats: every request keeps its chat (%d misses)", misses);
        LaneGroup g2{kLaneRam, 2, 6};
        const auto rs2 = take_turns_in_pairs(g2, 2, 3, 60000, 3000);
        CHECK(every_pair_request_keeps(rs2, &misses), "the same on a two-lane server (%d misses)", misses);
        LaneGroup gl{kLaneRam, 3, 6};
        const auto rsl = take_turns_in_pairs(gl, 2, 3, 60000, 3000, kSharedPrefix);
        CHECK(every_pair_request_keeps(rsl, &misses), "the same chats with a 2,000-token system prompt in common (%d misses)", misses);
        CHECK(gl.net.size() <= 6, "the copy never holds more saved chats than its slots");
        CHECK(gl.wasted_restores == 0, "no chat is taken back that the request does not carry");
    }
    {
        const LaneVerdicts alone = judge_lanes(kLanesOnly);
        CHECK(!alone.two_chats_pairs && !alone.three_chats_pairs, "RED: the lanes alone fail both pair rows");
    }
    {
        const LanePolicy* mutants[] = {&kLaneNoRestore, &kLaneNoPark, &kLaneParkGoesOn, &kLaneKeepNothing, &kLaneCopyAgain, &kLaneUnaligned, &kLanePartial, &kLaneRawView};
        for (const LanePolicy* p : mutants) {
            const LaneVerdicts v = judge_lanes(*p);
            const bool all_pass = v.two_chats_pairs && v.three_chats_pairs && v.two_chats_tight && v.goes_on_quiet && v.restored_not_recopied && v.newcomer_no_restore && v.partial_carry && v.short_not_parked;
            CHECK(!all_pass, "%s is caught by a row", p->name);
        }
        CHECK(!judge_lanes(kLaneNoRestore).two_chats_pairs, "never restoring into a lane: caught by the two-chat row");
        CHECK(!judge_lanes(kLaneNoPark).two_chats_pairs, "never saving a lane: caught by the two-chat row");
        CHECK(!judge_lanes(kLaneParkGoesOn).goes_on_quiet, "saving a chat that goes on in its lane: caught by the quiet row");
        CHECK(!judge_lanes(kLaneKeepNothing).two_chats_tight, "a park that may drop the entry about to be taken back: caught by the one-saved-chat row");
        CHECK(!judge_lanes(kLaneCopyAgain).restored_not_recopied, "copying a lane the RAM copy already holds: caught by the follow-up row");
        CHECK(!judge_lanes(kLaneUnaligned).short_not_parked, "saving a checkpoint off a page boundary: caught by the short-chat row");
        CHECK(!judge_lanes(kLanePartial).partial_carry, "a saved lane serving a prompt that carries part of it: caught by the partial row");
        CHECK(!judge_lanes(kLaneRawView).goes_on_quiet || !judge_lanes(kLaneRawView).two_chats_pairs, "counting a lane as the same chat by its raw shared start: caught by a row");
    }
    {
        CHECK(host_kv_lane_parkable(true, 92160, 92280, 64), "a checkpoint on a page boundary inside the ledger is saved");
        CHECK(!host_kv_lane_parkable(false, 92160, 92280, 64), "a lane without a valid checkpoint is not saved");
        CHECK(!host_kv_lane_parkable(true, 92161, 92280, 64), "a checkpoint off a page boundary is not saved");
        CHECK(!host_kv_lane_parkable(true, 0, 92280, 64), "an empty checkpoint is not saved");
        CHECK(!host_kv_lane_parkable(true, 128, 100, 64), "a checkpoint past the ledger is not saved");
        CHECK(!host_kv_lane_parkable(true, 64, 4000, 128), "a checkpoint under the minimum is not saved");
        CHECK(host_kv_lane_pages_committed(92160, 92280), "KVarN: a checkpoint with 120 tokens after it is a committed page");
        CHECK(host_kv_lane_pages_committed(64, 66), "KVarN: two tokens after the checkpoint: the first one's KV is appended, the page is committed");
        CHECK(!host_kv_lane_pages_committed(64, 65), "KVarN: one token after the checkpoint has no KV appended yet: the page may be an open tile");
        CHECK(!host_kv_lane_pages_committed(64, 64), "KVarN: a ledger that ends AT the checkpoint holds no token after it");
        CHECK(!host_kv_lane_pages_committed(0, 4000), "KVarN: an empty checkpoint is no page");
        CHECK(!host_kv_lane_pages_committed(128, 100), "KVarN: a checkpoint past the ledger is no page");
        const std::vector<int> ledger{1, 2, 3, 4};
        CHECK(host_kv_lane_image_match({1, 2, 3, 4, 5, 6}, ledger) == 4, "a prompt that carries the whole saved ledger gets it back");
        CHECK(host_kv_lane_image_match({1, 2, 3, 9, 5, 6}, ledger) == 0, "a prompt that leaves the ledger early gets nothing back");
        CHECK(host_kv_lane_image_match({1, 2, 3}, ledger) == 0, "a prompt shorter than the ledger gets nothing back");
        CHECK(host_kv_lane_image_match({1, 2, 3, 4}, {}) == 0, "nothing matches an empty ledger");
    }

    {
        const auto legacy_armed = [](bool join_armed, bool dflash2, bool mtp, bool mb_pc, std::size_t mib, bool env) { return join_armed && (dflash2 || mtp) && mb_pc && mib > 0 && env; };
        struct Speed { const char* name; bool dflash2, mtp; };
        const Speed speeds[] = {{"plain (no drafter)", false, false}, {"MTP", false, true}, {"DFlash2 (Fast)", true, false}};
        int legacy_misses = 0;
        for (const Speed& sp : speeds) {
            CHECK(host_kv_lane_copy_armed(true, true, 6144, true), "%s: a session with the prefix cache on and --host-kv-mib 6144 keeps its lanes' chats in the RAM copy", sp.name);
            CHECK(!host_kv_lane_copy_armed(false, true, 6144, true), "%s: a run that is not a session (tests, tools) never does", sp.name);
            CHECK(!host_kv_lane_copy_armed(true, false, 6144, true), "%s: without the multi-lane prefix cache there is no checkpoint to save at", sp.name);
            CHECK(!host_kv_lane_copy_armed(true, true, 0, true), "%s: --host-kv-mib 0 (the default) keeps nothing", sp.name);
            CHECK(!host_kv_lane_copy_armed(true, true, 6144, false), "%s: STARLIGHT_D2_HOST_KV=0 turns it off for every runner", sp.name);
            if (legacy_armed(true, sp.dflash2, sp.mtp, true, 6144, true) != host_kv_lane_copy_armed(true, true, 6144, true)) { ++legacy_misses; }
        }
        CHECK(legacy_misses == 1, "the legacy rule (dflash2 || mtp) is caught by exactly one speed row, the plain one (%d)", legacy_misses);
        CHECK(!legacy_armed(true, false, false, true, 6144, true), "RED: the legacy rule leaves a plain server's chats out of the RAM copy");
    }

    std::printf("host_kv_step: %lld checks, %d failure(s)\n", checks, failures);
    return failures == 0 ? 0 : 1;
}
