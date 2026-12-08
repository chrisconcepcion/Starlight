#define STARLIGHT_QWEN36_RUNTIME_NS k21_cell
#include "core/tensor.h"
#include "targets/qwen3_6/impl/runtime/stack_extend.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace cell {
inline int g_fail = 0;
inline void check(bool ok, const char* what) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) { ++g_fail; }
}
struct Rng {
    std::uint64_t state;
    explicit Rng(std::uint64_t seed) : state(seed * 0x9E3779B97F4A7C15ULL + 1ULL) {}
    std::uint32_t next() {
        state += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return static_cast<std::uint32_t>(z >> 32);
    }
};
}

namespace sx = starlight::targets::qwen3_6::detail::k21_cell::schedule;

namespace {

using Tokens = std::vector<std::int32_t>;

#define K21_VECTORS(X)                                                                                                        \
    X("period2_overlap", "", "1,2,1,2,1,2,1", 2, 4, 24, "2,1", 5, 5)                                                          \
    X("no_repeat", "10,11,12", "13,14,15,16", 1, 8, 24, "", 0, 0)                                                             \
    X("copy_span", "50,51,52,53,54,55,56,57,58,59,60,61,900,50,51,52", "53,54,55,56,57,58,59", 3, 8, 24,                      \
      "60,61,900,50,51,52,53,54", 10, 10)                                                                                     \
    X("tie_prefers_later", "3,4,5,0,3,4,5,1", "3,4,5", 2, 4, 24, "1,3,4,5", 3, 7)                                            \
    X("longest_beats_later", "8,1,2,3,4,6,2,3,4", "1,2,3,4", 2, 8, 24, "6,2,3,4,1,2,3,4", 4, 5)                              \
    X("below_min_match", "8,1,2,3,4,6,2,3,4", "1,2,3,4", 5, 8, 24, "", 4, 0)                                                  \
    X("at_min_match", "8,1,2,3,4,6,2,3,4", "1,2,3,4", 4, 8, 24, "6,2,3,4,1,2,3,4", 4, 5)                                      \
    X("cap_ties_to_later", "5,6,7,8,0,6,7,8,1", "5,6,7,8", 2, 4, 3, "1,5,6,7", 3, 8)                                          \
    X("cap_uncapped_longest", "5,6,7,8,0,6,7,8,1", "5,6,7,8", 2, 4, 24, "0,6,7,8", 4, 4)                                      \
    X("clip_by_room", "", "4,4", 1, 4, 24, "4", 1, 1)                                                                         \
    X("clip_by_K", "", "1,2,1,2,1,2,1", 2, 1, 24, "2", 5, 5)                                                                  \
    X("single_token", "", "9", 1, 4, 24, "", 0, 0)                                                                            \
    X("empty", "", "", 1, 4, 24, "", 0, 0)                                                                                    \
    X("period3_overlap", "", "1,2,3,1,2,3,1", 2, 8, 24, "2,3,1", 4, 4)                                                        \
    X("history_only_match", "7,7,7,7", "", 1, 3, 24, "7", 3, 3)                                                               \
    X("chain_only_history_empty", "", "3,3,3", 1, 2, 24, "3", 2, 2)                                                           \
    X("run_of_one_token", "2,2,2,2,2,2", "2,2,2,2,2,2,2", 3, 8, 24, "2", 12, 12)

struct Vector {
    const char* name;
    const char* history;
    const char* chain;
    std::uint32_t min_match, max_extra, max_match;
    const char* expected;
    std::uint32_t match, source;
};
constexpr Vector kVectors[] = {
#define K21_ROW(n, h, c, m, k, mm, e, em, es) {n, h, c, m, k, mm, e, em, es},
    K21_VECTORS(K21_ROW)
#undef K21_ROW
};

Tokens parse_tokens(const char* s) {
    Tokens out;
    const char* p = s;
    while (*p != '\0') {
        char* end = nullptr;
        out.push_back(static_cast<std::int32_t>(std::strtol(p, &end, 10)));
        p = (*end == ',') ? end + 1 : end;
    }
    return out;
}

struct Result {
    std::uint32_t appended = 0, match = 0, source = 0;
    Tokens tokens;
    bool operator==(const Result& o) const {
        return appended == o.appended && match == o.match && source == o.source && tokens == o.tokens;
    }
};

Result reference(const Tokens& hist, const Tokens& chain, std::uint32_t min_match, std::uint32_t max_extra,
                 std::uint32_t max_match, std::uint32_t max_scan, std::size_t out_cap) {
    Result r;
    Tokens ctx = hist;
    ctx.insert(ctx.end(), chain.begin(), chain.end());
    const long L = static_cast<long>(ctx.size());
    if (min_match == 0 || max_extra == 0 || out_cap == 0 || L < 2 || max_match == 0) { return r; }
    const long e_min = (max_scan == 0) ? 0 : std::max<long>(0, L - 1 - static_cast<long>(max_scan));
    long best_e = -1;
    for (long e = L - 2; e >= e_min; --e) {
        if (ctx[static_cast<std::size_t>(e)] != ctx[static_cast<std::size_t>(L - 1)]) { continue; }
        std::uint32_t m = 0;
        while (m < max_match && e - static_cast<long>(m) >= 0 &&
               ctx[static_cast<std::size_t>(e - m)] == ctx[static_cast<std::size_t>(L - 1 - m)]) {
            ++m;
        }
        if (m > r.match) { r.match = m; best_e = e; }
    }
    if (r.match < min_match || best_e < 0) { return r; }
    const long src = best_e + 1;
    const std::size_t n = std::min<std::size_t>({static_cast<std::size_t>(L - src), max_extra, out_cap});
    r.tokens.assign(ctx.begin() + src, ctx.begin() + src + static_cast<long>(n));
    r.appended = static_cast<std::uint32_t>(n);
    r.source   = static_cast<std::uint32_t>(src);
    return r;
}

constexpr std::int32_t kGuard = 0x5a5a5a5a;

Result production(const Tokens& hist, const Tokens& chain, std::uint32_t min_match, std::uint32_t max_extra,
                  std::uint32_t max_match, std::uint32_t max_scan, std::size_t out_cap, bool* guard_ok = nullptr) {
    sx::StackExtendConfig cfg;
    cfg.min_match = min_match;
    cfg.max_extra = max_extra;
    cfg.max_match = max_match;
    cfg.max_scan  = max_scan;
    Tokens buf(out_cap + 8, kGuard);
    const auto res = sx::stack_extend(std::span<const std::int32_t>(hist), std::span<const std::int32_t>(chain), cfg,
                                      std::span<std::int32_t>(buf.data(), out_cap));
    Result r;
    r.appended = res.appended;
    r.match    = res.match;
    r.source   = res.source;
    r.tokens.assign(buf.begin(), buf.begin() + res.appended);
    if (guard_ok != nullptr) {
        bool ok = res.appended <= out_cap;
        for (std::size_t i = res.appended; i < buf.size(); ++i) { ok = ok && buf[i] == kGuard; }
        *guard_ok = ok;
    }
    return r;
}

enum Mutant : int {
    kIdentity = 0,
    kFirstOnTie,
    kSourceOffByOne,
    kNoMatchCap,
    kMinMatchStrict,
    kChainNotScanned,
    kNoOverlapIntoChain,
    kOneRowPastEnd,
    kIgnoreMaxExtra,
    kShortestWins,
    kIgnoreScanWindow,
    kSelfMatch,
    kCapOffByOne,
    kIgnoreOutSize,
    kIgnoreMinMatch,
    kMutantCount
};
const char* const kMutantNames[] = {
    "identity",         "first-on-tie",    "source-off-by-one", "no-match-cap",      "min-match-strict",
    "chain-not-scanned", "no-overlap",     "one-row-past-end",  "ignore-max-extra",  "shortest-wins",
    "ignore-scan-window", "self-match",    "cap-off-by-one",    "ignore-out-size",   "ignore-min-match"};

Result mutated(int mut, const Tokens& hist, const Tokens& chain, std::uint32_t min_match, std::uint32_t max_extra,
               std::uint32_t max_match, std::uint32_t max_scan, std::size_t out_cap) {
    Result r;
    const std::size_t h      = hist.size();
    const std::size_t length = h + chain.size();
    if (min_match == 0 || max_extra == 0 || out_cap == 0 || length < 2 || max_match == 0) { return r; }
    const auto at = [&](std::size_t i) -> std::int32_t {
        if (i >= length) { return -7; }
        return i < h ? hist[i] : chain[i - h];
    };
    const std::int32_t last = at(length - 1);
    std::size_t first_p =
        (max_scan == 0 || length - 1 <= max_scan) ? 1 : length - max_scan;
    if (mut == kIgnoreScanWindow) { first_p = 1; }
    std::size_t end_p = length;
    if (mut == kChainNotScanned) { end_p = std::min(length, h + 1); }
    if (mut == kSelfMatch) { end_p = length + 1; }
    const std::uint32_t cap = mut == kNoMatchCap ? 0xffffffffu
                              : mut == kCapOffByOne ? (max_match > 1 ? max_match - 1 : 1) : max_match;
    std::uint32_t best_m = 0;
    std::size_t best_p   = 0;
    for (std::size_t p = first_p; p < end_p; ++p) {
        if (at(p - 1) != last) { continue; }
        std::uint32_t m = 1;
        while (m < cap && (p - 1) >= m && at(p - 1 - m) == at(length - 1 - m)) { ++m; }
        bool better;
        if (mut == kFirstOnTie) {
            better = m > best_m;
        } else if (mut == kShortestWins) {
            better = best_m == 0 || m < best_m || (m == best_m && p > best_p);
        } else {
            better = m > best_m || (m == best_m && p > best_p);
        }
        if (better) { best_m = m; best_p = p; }
    }
    r.match = best_m;
    const std::uint32_t need = mut == kIgnoreMinMatch ? 1 : (mut == kMinMatchStrict ? min_match + 1 : min_match);
    if (best_m < need || best_p == 0) { return r; }
    std::size_t room = length - best_p;
    if (mut == kNoOverlapIntoChain) { room = h > best_p ? h - best_p : 0; }
    if (mut == kOneRowPastEnd) { room += 1; }
    std::size_t n = std::min<std::size_t>(room, out_cap);
    if (mut != kIgnoreMaxExtra) { n = std::min<std::size_t>(n, max_extra); }
    if (mut == kIgnoreOutSize) { n = std::min<std::size_t>(room, max_extra); }
    std::size_t src = best_p;
    if (mut == kSourceOffByOne) { src = best_p - 1; }
    for (std::size_t i = 0; i < n; ++i) { r.tokens.push_back(at(src + i)); }
    r.appended = static_cast<std::uint32_t>(n);
    r.source   = static_cast<std::uint32_t>(src);
    return r;
}

struct Case {
    Tokens hist, chain;
    std::uint32_t min_match, max_extra, max_match, max_scan;
    std::size_t out_cap;
};

Tokens random_tokens(cell::Rng& rng, std::size_t n, std::uint32_t alphabet) {
    Tokens t(n);
    for (auto& x : t) { x = static_cast<std::int32_t>(rng.next() % alphabet); }
    return t;
}

std::vector<Case> build_corpus() {
    std::vector<Case> cases;
    cell::Rng rng(21);
    const std::uint32_t alphabets[] = {1, 2, 3, 4, 6, 8, 16, 50, 1000, 248077};
    const std::uint32_t mins[]      = {1, 2, 3, 4, 8, 24};
    const std::uint32_t caps[]      = {1, 2, 3, 4, 8, 24};
    const std::uint32_t scans[]     = {0, 3, 7, 16, 64, sx::kStackExtendScanWindow};
    for (int i = 0; i < 120000; ++i) {
        const std::uint32_t alpha = alphabets[rng.next() % 10];
        const bool longer         = (rng.next() % 10) < 3;
        const std::size_t hlen    = longer ? rng.next() % 2000 : rng.next() % 40;
        const std::size_t clen    = rng.next() % 10;
        Case c;
        c.hist      = random_tokens(rng, hlen, alpha);
        c.chain     = random_tokens(rng, clen, alpha);
        c.min_match = mins[rng.next() % 6];
        c.max_extra = 1 + rng.next() % 8;
        c.max_match = caps[rng.next() % 6];
        c.max_scan  = scans[rng.next() % 6];
        c.out_cap   = (rng.next() % 4 == 0) ? 1 + rng.next() % 3 : c.max_extra + (rng.next() % 3);
        cases.push_back(std::move(c));
    }
    for (int i = 0; i < 6000; ++i) {
        const std::size_t period = 1 + rng.next() % 6;
        Tokens pattern           = random_tokens(rng, period, 50);
        Case c;
        c.hist = random_tokens(rng, rng.next() % 12, 50);
        const std::size_t reps = 2 + rng.next() % 4;
        for (std::size_t r = 0; r < reps; ++r) {
            c.hist.insert(c.hist.end(), pattern.begin(), pattern.end());
        }
        for (std::size_t j = 0; j < 7; ++j) { c.chain.push_back(pattern[(j + (rng.next() % 2)) % period]); }
        c.min_match = 1 + rng.next() % 6;
        c.max_extra = 1 + rng.next() % 8;
        c.max_match = caps[rng.next() % 6];
        c.max_scan  = scans[rng.next() % 6];
        c.out_cap   = c.max_extra;
        cases.push_back(std::move(c));
    }
    for (int i = 0; i < 6000; ++i) {
        Case c;
        const Tokens prompt  = random_tokens(rng, 40 + rng.next() % 400, (rng.next() % 3 == 0) ? 12 : 5000);
        const std::size_t s0 = rng.next() % (prompt.size() - 20);
        const std::size_t sl = 8 + rng.next() % 12;
        c.hist               = prompt;
        c.hist.push_back(900001);
        const std::size_t shown = 1 + rng.next() % (sl - 7 > 1 ? sl - 7 : 1);
        for (std::size_t j = 0; j < shown; ++j) { c.hist.push_back(prompt[s0 + j]); }
        for (std::size_t j = 0; j < 7 && s0 + shown + j < prompt.size(); ++j) { c.chain.push_back(prompt[s0 + shown + j]); }
        c.min_match = 1 + rng.next() % 6;
        c.max_extra = 1 + rng.next() % 8;
        c.max_match = caps[rng.next() % 6];
        c.max_scan  = scans[rng.next() % 6];
        c.out_cap   = c.max_extra;
        cases.push_back(std::move(c));
    }
    for (const auto& v : kVectors) {
        Case c;
        c.hist      = parse_tokens(v.history);
        c.chain     = parse_tokens(v.chain);
        c.min_match = v.min_match;
        c.max_extra = v.max_extra;
        c.max_match = v.max_match;
        c.max_scan  = sx::kStackExtendScanWindow;
        c.out_cap   = v.max_extra;
        cases.push_back(std::move(c));
    }
    return cases;
}

std::string join(const Tokens& t) {
    std::string s;
    for (std::size_t i = 0; i < t.size(); ++i) { s += (i ? "," : "") + std::to_string(t[i]); }
    return s;
}

}

int main() {
    std::puts("DFlash2 stack extension (K21 cell, host): stack_extend.h vs reference / properties / vectors / parser / cost / mutants");

    const std::vector<Case> corpus = build_corpus();
    std::printf("  corpus: %zu cases\n", corpus.size());

    std::size_t diff = 0, guard_bad = 0, impure = 0, extended = 0, no_match = 0, below_min = 0;
    for (const auto& c : corpus) {
        bool guard_ok = true;
        const Result got = production(c.hist, c.chain, c.min_match, c.max_extra, c.max_match, c.max_scan, c.out_cap, &guard_ok);
        const Result want = reference(c.hist, c.chain, c.min_match, c.max_extra, c.max_match, c.max_scan, c.out_cap);
        if (!(got == want)) {
            if (diff < 3) {
                std::printf("  DIFF hist=%s chain=%s M=%u K=%u mm=%u scan=%u out=%zu: got n=%u m=%u s=%u [%s] want n=%u m=%u s=%u [%s]\n",
                            join(c.hist.size() > 30 ? Tokens(c.hist.end() - 30, c.hist.end()) : c.hist).c_str(),
                            join(c.chain).c_str(), c.min_match, c.max_extra, c.max_match, c.max_scan, c.out_cap,
                            got.appended, got.match, got.source, join(got.tokens).c_str(), want.appended, want.match,
                            want.source, join(want.tokens).c_str());
            }
            ++diff;
        }
        if (!guard_ok) { ++guard_bad; }
        const Result again = production(c.hist, c.chain, c.min_match, c.max_extra, c.max_match, c.max_scan, c.out_cap);
        if (!(again == got)) { ++impure; }
        extended += got.appended > 0;
        no_match += got.match == 0;
        below_min += (got.match > 0 && got.appended == 0);
    }
    std::printf("  cases extended=%zu no-occurrence=%zu below-min-match=%zu\n", extended, no_match, below_min);
    cell::check(diff == 0, "stack_extend == independent brute-force reference on every case (appended, match, source, tokens)");
    cell::check(guard_bad == 0, "stack_extend never writes past `appended` (guard bytes intact) and appended <= out size");
    cell::check(impure == 0, "stack_extend is pure: the same inputs give the same outputs");
    cell::check(extended > 20000 && no_match > 1000 && below_min > 1000,
                "corpus is not vacuous: extended / no-occurrence / below-min-match populations are all large");

    std::size_t prop_bad = 0, prefix_bad = 0, split_bad = 0, split_checked = 0;
    for (std::size_t ci = 0; ci < corpus.size(); ++ci) {
        const Case& c = corpus[ci];
        const Result r = production(c.hist, c.chain, c.min_match, c.max_extra, c.max_match, c.max_scan, c.out_cap);
        Tokens ctx = c.hist;
        ctx.insert(ctx.end(), c.chain.begin(), c.chain.end());
        if (r.appended > 0) {
            bool ok = r.source >= 1 && r.source <= ctx.size() - 1 && r.appended <= c.max_extra && r.appended <= c.out_cap &&
                      r.source + r.appended <= ctx.size() && r.match >= c.min_match && r.match <= c.max_match;
            for (std::uint32_t i = 0; ok && i < r.appended; ++i) { ok = r.tokens[i] == ctx[r.source + i]; }
            for (std::uint32_t j = 0; ok && j < r.match; ++j) { ok = ctx[r.source - 1 - j] == ctx[ctx.size() - 1 - j]; }
            prop_bad += !ok;
        } else {
            prop_bad += !(r.tokens.empty());
        }
        if (r.match > 0 && r.match < c.min_match) { prop_bad += (r.appended != 0); }
        if (ci % 3 == 0 && c.max_extra < 8) {
            const Result wide = production(c.hist, c.chain, c.min_match, 8, c.max_match, c.max_scan, 8);
            const Result narrow = production(c.hist, c.chain, c.min_match, c.max_extra, c.max_match, c.max_scan, 8);
            bool ok = wide.match == narrow.match && wide.source == narrow.source && narrow.appended <= wide.appended;
            for (std::uint32_t i = 0; ok && i < narrow.appended; ++i) { ok = narrow.tokens[i] == wide.tokens[i]; }
            prefix_bad += !ok;
        }
        if (ctx.size() <= 48 && ci % 2 == 0) {
            for (std::size_t s = 0; s <= ctx.size(); s += 1 + (ci % 3)) {
                const Tokens h2(ctx.begin(), ctx.begin() + static_cast<long>(s));
                const Tokens c2(ctx.begin() + static_cast<long>(s), ctx.end());
                const Result alt = production(h2, c2, c.min_match, c.max_extra, c.max_match, c.max_scan, c.out_cap);
                ++split_checked;
                split_bad += !(alt == r);
            }
        }
    }
    std::printf("  split-invariance checks: %zu\n", split_checked);
    cell::check(prop_bad == 0, "extended results are ctx[source..source+n), source in [1,|ctx|-1], n <= min(room,K,out), match >= M, suffix really matches");
    cell::check(prefix_bad == 0, "widening max_extra only appends more of the SAME occurrence's continuation (prefix property)");
    cell::check(split_bad == 0 && split_checked > 20000, "result is independent of where ctx is split into history|chain");

    std::size_t vec_bad = 0;
    for (const auto& v : kVectors) {
        const Tokens h = parse_tokens(v.history), c = parse_tokens(v.chain), want = parse_tokens(v.expected);
        const Result got = production(h, c, v.min_match, v.max_extra, v.max_match, sx::kStackExtendScanWindow, v.max_extra);
        const bool ok = got.tokens == want && got.match == v.match && got.source == v.source;
        if (!ok) {
            std::printf("  VECTOR %s: got [%s] m=%u s=%u want [%s] m=%u s=%u\n", v.name, join(got.tokens).c_str(), got.match,
                        got.source, v.expected, v.match, v.source);
            ++vec_bad;
        }
    }
    std::printf("  pinned vectors: %zu\n", sizeof(kVectors) / sizeof(kVectors[0]));
    cell::check(vec_bad == 0, "pinned vectors (shared with the python headroom tool's selftest) all reproduce");

    {
        const Tokens h = {7, 1, 2, 3, 4, 5, 6}, c = {7};
        const Result in_window  = production(h, c, 1, 4, 24, 0, 4);
        const Result out_window = production(h, c, 1, 4, 24, 4, 4);
        const Result edge       = production(h, c, 1, 4, 24, 7, 4);
        cell::check(in_window.appended == 4 && in_window.source == 1 && in_window.tokens == Tokens({1, 2, 3, 4}),
                    "scan window: unbounded scan finds the farthest occurrence");
        cell::check(out_window.appended == 0 && out_window.match == 0, "scan window: an occurrence outside the window is not a candidate");
        cell::check(edge.appended == 4 && edge.source == 1, "scan window: the window edge is inclusive (p == |ctx| - window is scanned)");
    }
    {
        const Tokens h = {1, 2, 3, 1, 2}, c = {3, 1};
        cell::check(production(h, c, 0, 4, 24, 0, 4).appended == 0, "min_match == 0 disables the extension");
        cell::check(production(h, c, 2, 0, 24, 0, 4).appended == 0, "max_extra == 0 disables the extension");
        cell::check(production(h, c, 2, 4, 0, 0, 4).appended == 0, "max_match == 0 disables the extension");
        cell::check(production(h, c, 2, 4, 24, 0, 0).appended == 0, "an empty output span appends nothing");
    }

    {
        const auto parses = [](const char* s, long limit, std::uint32_t* m, std::uint32_t* k) {
            try {
                const auto cfg = sx::parse_stack_extension(s, limit);
                *m = cfg.min_match;
                *k = cfg.max_extra;
                return true;
            } catch (const std::invalid_argument&) {
                return false;
            }
        };
        std::uint32_t m = 99, k = 99;
        bool ok = true;
        ok = ok && parses(nullptr, 8, &m, &k) && m == 0 && k == 0;
        ok = ok && parses("", 8, &m, &k) && m == 0 && k == 0;
        ok = ok && parses("0", 8, &m, &k) && m == 0 && k == 0;
        ok = ok && parses("off", 8, &m, &k) && m == 0 && k == 0;
        ok = ok && parses("3:8", 8, &m, &k) && m == 3 && k == 8;
        ok = ok && parses("1:1", 8, &m, &k) && m == 1 && k == 1;
        ok = ok && parses("24:4", 8, &m, &k) && m == 24 && k == 4;
        cell::check(ok, "STARLIGHT_D2_STACK_EXT: unset/''/0/off disable; M:K parses (M 1..24, K 1..limit)");
        const char* bad[] = {"3", "3:", ":4", "3:4x", "x:4", "3:y", "0:4", "25:4", "3:0", "3:9", "-1:4", "3:-1", " 3:4", "3 :4",
                             "3:4:5", "on", "1", "3.5:4"};
        std::size_t accepted_bad = 0;
        for (const char* s : bad) {
            std::uint32_t mm = 0, kk = 0;
            if (parses(s, 8, &mm, &kk)) {
                std::printf("  parser accepted garbage '%s' -> %u:%u\n", s, mm, kk);
                ++accepted_bad;
            }
        }
        cell::check(accepted_bad == 0, "STARLIGHT_D2_STACK_EXT: malformed values are refused, never silently reinterpreted");
    }

    {
        struct Res { const char* value; std::uint32_t m, k; };
        static const Res kRes[] = {{nullptr, 4, 8}, {"", 0, 0}, {"0", 0, 0}, {"off", 0, 0}, {"3:8", 3, 8}, {"6:2", 6, 2}, {"24:1", 24, 1}};
        const auto resolves = [](const char* s, std::uint32_t* m, std::uint32_t* k) {
            try {
                const auto cfg = sx::resolve_stack_extension(s, 8);
                *m = cfg.min_match;
                *k = cfg.max_extra;
                return true;
            } catch (const std::invalid_argument&) {
                return false;
            }
        };
        const auto resolve_mutant = [](int mut, const char* s, std::uint32_t* m, std::uint32_t* k) {
            const bool unset = s == nullptr;
            const bool off   = !unset && (s[0] == '\0' || std::strcmp(s, "0") == 0 || std::strcmp(s, "off") == 0);
            *m = *k = 0;
            if (unset) {
                if (mut == 1) { return; }
                *m = 4; *k = 8; return;
            }
            if (off) {
                if (mut == 2 && std::strcmp(s, "0") == 0) { *m = 4; *k = 8; return; }
                if (mut == 3 && s[0] == '\0') { *m = 4; *k = 8; return; }
                return;
            }
            if (mut == 4) { *m = 4; *k = 8; return; }
            const auto cfg = sx::parse_stack_extension(s, 8);
            *m = cfg.min_match; *k = cfg.max_extra;
        };
        constexpr int kResMutants = 5;
        std::uint32_t m = 99, k = 99;
        bool ok = true;
        for (const auto& c : kRes) { ok = ok && resolves(c.value, &m, &k) && m == c.m && k == c.k; }
        cell::check(ok, "STARLIGHT_D2_STACK_EXT: UNSET = the default policy 4:8; ''/0/off disable; an explicit M:K wins over the default");
        cell::check(std::strcmp(sx::kStackExtendDefaultPolicy, "4:8") == 0, "the shipped default policy is exactly 4:8 (changing it is a reviewed edit, not a drift)");
        std::size_t accepted_bad = 0;
        for (const char* s : {"3", "3:", ":4", "3:9", "0:4", "on", "1", "3:4x", " 3:4"}) {
            std::uint32_t mm = 0, kk = 0;
            accepted_bad += resolves(s, &mm, &kk) ? 1u : 0u;
        }
        cell::check(accepted_bad == 0, "the default never swallows a typo: a malformed value still throws instead of falling back to 4:8");
        for (int mut = 0; mut < kResMutants; ++mut) {
            bool matches = true;
            for (const auto& c : kRes) {
                std::uint32_t mm = 99, kk = 99;
                resolve_mutant(mut, c.value, &mm, &kk);
                matches = matches && mm == c.m && kk == c.k;
            }
            if (mut == 0) {
                cell::check(matches, "resolver mutant 0 (faithful copy) passes the predicate");
            } else {
                std::printf("  resolver mutant %d is %s\n", mut, matches ? "NOT REJECTED" : "rejected");
                cell::check(!matches, "every resolver mutant is REJECTED by the predicate that accepts production");
            }
        }

        const auto cap_of = [](const char* s, std::uint32_t* out) {
            try {
                *out = sx::parse_stack_extension_ctx_cap(s);
                return true;
            } catch (const std::invalid_argument&) {
                return false;
            }
        };
        std::uint32_t c = 12345;
        cell::check(sx::kStackExtendDefaultContextCap == 49152u, "the shipped default frontier cap is exactly 49152 (the measured range's edge)");
        ok = cap_of(nullptr, &c) && c == sx::kStackExtendDefaultContextCap;
        ok = ok && cap_of("0", &c) && c == 0;
        ok = ok && cap_of("off", &c) && c == 0;
        ok = ok && cap_of("1", &c) && c == 1;
        ok = ok && cap_of("8192", &c) && c == 8192;
        ok = ok && cap_of("1073741824", &c) && c == 1073741824u;
        cell::check(ok, "STARLIGHT_D2_STACK_EXT_CTX: unset = the default cap; 0/off = no cap; N in 1..2^30 parses");
        std::size_t bad_cap = 0;
        for (const char* s : {"", "-1", "+5", " 8", "8 ", "8k", "0x10", "08", "00", "1.5", "1e3", "1073741825", "99999999999", "on", "none"}) {
            std::uint32_t cc = 0;
            if (cap_of(s, &cc)) {
                std::printf("  cap parser accepted garbage '%s' -> %u\n", s, cc);
                ++bad_cap;
            }
        }
        cell::check(bad_cap == 0, "STARLIGHT_D2_STACK_EXT_CTX: malformed values are refused (a cap typo must fail the boot, not silently uncap)");

        struct Gate { std::uint32_t frontier, cap; bool allowed; };
        static const Gate kGate[] = {{0, 8192, true},      {8191, 8192, true},   {8192, 8192, true},   {8193, 8192, false},
                                     {40000, 8192, false}, {1, 1, true},         {2, 1, false},        {0, 0, true},
                                     {40000, 0, true},     {4294967295u, 0, true}};
        const auto gate_mutant = [](int mut, std::uint32_t frontier, std::uint32_t cap) {
            switch (mut) {
            case 0: return cap == 0 || frontier <= cap;
            case 1: return cap == 0 || frontier < cap;
            case 2: return frontier <= cap;
            case 3: return true;
            case 4: return cap == 0 || frontier <= cap + 1;
            default: return false;
            }
        };
        bool gate_ok = true;
        for (const auto& g : kGate) { gate_ok = gate_ok && sx::stack_extension_round_allowed(g.frontier, g.cap) == g.allowed; }
        cell::check(gate_ok, "stack_extension_round_allowed: frontier <= cap extends, cap + 1 does not, cap 0 never refuses");
        for (int mut = 0; mut < 5; ++mut) {
            bool matches = true;
            for (const auto& g : kGate) { matches = matches && gate_mutant(mut, g.frontier, g.cap) == g.allowed; }
            if (mut == 0) {
                cell::check(matches, "gate mutant 0 (faithful copy) passes the predicate");
            } else {
                std::printf("  gate mutant %d is %s\n", mut, matches ? "NOT REJECTED" : "rejected");
                cell::check(!matches, "every gate mutant is REJECTED by the predicate that accepts production");
            }
        }
    }

    {
        struct Case { std::uint32_t append, chain_k; std::int32_t capacity, want; };
        static const Case kCases[] = {
            {1, 7, 16, 8},  {3, 7, 16, 8},  {7, 7, 16, 8},  {8, 7, 16, 8},
            {9, 7, 16, 16}, {12, 7, 16, 16}, {16, 7, 16, 16},
            {1, 7, 8, 8},   {8, 7, 8, 8},
            {1, 7, 12, 8},  {9, 7, 12, 12}, {12, 7, 12, 12},
            {1, 3, 4, 4},   {4, 3, 4, 4},
        };
        const auto mutant = [](int mut, std::uint32_t append, std::uint32_t chain_k, std::int32_t capacity) -> std::int32_t {
            const std::int32_t base = static_cast<std::int32_t>(chain_k) + 1;
            switch (mut) {
            case 0: return append <= static_cast<std::uint32_t>(base) ? base : capacity;
            case 1: return capacity;
            case 2: return base;
            case 3: return append < static_cast<std::uint32_t>(base) ? base : capacity;
            case 4: return append <= static_cast<std::uint32_t>(base) + 1 ? base : capacity;
            default: return append <= static_cast<std::uint32_t>(base) ? capacity : base;
            }
        };
        bool ok = true;
        for (const auto& c : kCases) { ok = ok && sx::drafter_append_columns(c.append, c.chain_k, c.capacity) == c.want; }
        cell::check(ok, "drafter_append_columns: un-extended append -> chain_k + 1 columns, longer append -> the capacity, extension off -> the capacity");
        bool bounds = true;
        for (std::int32_t capacity = 8; capacity <= 16; ++capacity) {
            for (std::uint32_t append = 1; append <= static_cast<std::uint32_t>(capacity); ++append) {
                const std::int32_t r = sx::drafter_append_columns(append, 7, capacity);
                bounds = bounds && r >= static_cast<std::int32_t>(append) && r <= capacity;
            }
        }
        cell::check(bounds, "drafter_append_columns: never narrower than the append it must ingest, never wider than the capacity (all appends 1..capacity, capacity 8..16)");
        for (int mut = 0; mut < 6; ++mut) {
            bool matches = true;
            for (const auto& c : kCases) { matches = matches && mutant(mut, c.append, c.chain_k, c.capacity) == c.want; }
            if (mut == 0) {
                cell::check(matches, "ingest-width mutant 0 (faithful copy) passes the predicate");
            } else {
                std::printf("  ingest-width mutant %d is %s\n", mut, matches ? "NOT REJECTED" : "rejected");
                cell::check(!matches, "every ingest-width mutant is REJECTED by the predicate that accepts production");
            }
        }
    }

    {
        constexpr std::int32_t kRows = 5 * 5120;
        std::vector<unsigned char> buf(static_cast<std::size_t>(kRows) * 16 * 2);
        const auto mutant = [](int mut, const starlight::Tensor& pending, std::int32_t rows, std::int32_t cols) -> starlight::Tensor {
            const std::int32_t capacity = pending.ne[1];
            switch (mut) {
            case 0: return pending.slice(1, 0, cols).view({rows, cols});
            case 1: return pending.view({rows, cols});
            case 2: return pending.slice(1, capacity - cols, cols).view({rows, cols});
            case 3: return pending.slice(1, 0, cols).view({rows * cols});
            default: return pending.slice(0, 0, cols).view({rows, cols});
            }
        };
        const auto accepts = [&](const auto& fn) -> bool {
            bool ok = true;
            for (const std::int32_t capacity : {8, 9, 12, 16}) {
                const starlight::Tensor pending(buf.data(), starlight::DType::BF16, {kRows, capacity, 1});
                for (std::int32_t cols = 1; cols <= capacity; ++cols) {
                    try {
                        const starlight::Tensor t = fn(pending, kRows, cols);
                        ok = ok && t.data == pending.data && t.ne[0] == kRows && t.ne[1] == cols && t.ne[2] == 1 && t.ne[3] == 1 && t.is_contiguous() &&
                             t.numel() == static_cast<std::int64_t>(kRows) * cols;
                        if (cols == capacity) {
                            const starlight::Tensor old = pending.view({kRows, cols});
                            ok = ok && t.data == old.data && t.dtype == old.dtype && t.nb[0] == old.nb[0] && t.nb[1] == old.nb[1] && t.nb[2] == old.nb[2];
                        }
                    } catch (const std::exception&) {
                        ok = false;
                    }
                }
            }
            return ok;
        };
        cell::check(accepts([](const starlight::Tensor& p, std::int32_t r, std::int32_t c) { return sx::pending_feature_prefix(p, r, c); }),
                    "pending_feature_prefix: every width 1..capacity (capacity 8/9/12/16) -> the rank-2 [rows, cols] prefix of the tap buffer, contiguous, no throw; full width == the old reshape");
        {
            const starlight::Tensor pending(buf.data(), starlight::DType::BF16, {kRows, 16, 1});
            std::string what;
            try { (void)pending.view({kRows, 8}); } catch (const std::invalid_argument& e) { what = e.what(); }
            cell::check(what == "view element count mismatch",
                        "RED witness: the pre-fix reshape of a 16-wide tap buffer to the 8-column ingest throws the e2e's exact fatal ('view element count mismatch')");
        }
        for (int mut = 0; mut < 5; ++mut) {
            const bool matches = accepts([&](const starlight::Tensor& p, std::int32_t r, std::int32_t c) { return mutant(mut, p, r, c); });
            if (mut == 0) {
                cell::check(matches, "pending-prefix mutant 0 (faithful copy) passes the predicate");
            } else {
                std::printf("  pending-prefix mutant %d is %s\n", mut, matches ? "NOT REJECTED" : "rejected");
                cell::check(!matches, "every pending-prefix mutant is REJECTED by the predicate that accepts production");
            }
        }
    }

    {
        cell::Rng rng(99);
        Tokens adv(sx::kStackExtendScanWindow + 100, 5);
        Tokens chain(7, 5);
        Tokens rnd = random_tokens(rng, sx::kStackExtendScanWindow + 100, 248077);
        Tokens rnd_chain = random_tokens(rng, 7, 248077);
        sx::StackExtendConfig cfg;
        cfg.min_match = 3;
        cfg.max_extra = 8;
        std::int32_t out[8];
        const int reps = 40;
        auto time_one = [&](const Tokens& h, const Tokens& c) {
            const auto t0 = std::chrono::steady_clock::now();
            std::uint32_t sink = 0;
            for (int i = 0; i < reps; ++i) { sink += sx::stack_extend(h, c, cfg, out).appended; }
            const auto t1 = std::chrono::steady_clock::now();
            if (sink == 0xffffffffu) { std::puts("."); }
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / reps;
        };
        const double adv_us = time_one(adv, chain);
        const double rnd_us = time_one(rnd, rnd_chain);
        std::printf("  scan cost @ %u-token window: adversarial %.0f us, random %.0f us per call\n",
                    sx::kStackExtendScanWindow, adv_us, rnd_us);
        cell::check(adv_us < 5000.0 && rnd_us < 1500.0, "scan cost on a full 32768-token window stays inside the host budget (adversarial < 5 ms, random < 1.5 ms)");
    }

    {
        std::vector<std::size_t> detected(kMutantCount, 0);
        std::size_t identity_bad = 0;
        for (const auto& c : corpus) {
            const Result want = reference(c.hist, c.chain, c.min_match, c.max_extra, c.max_match, c.max_scan, c.out_cap);
            const Result prod = production(c.hist, c.chain, c.min_match, c.max_extra, c.max_match, c.max_scan, c.out_cap);
            for (int m = 0; m < kMutantCount; ++m) {
                const Result got = mutated(m, c.hist, c.chain, c.min_match, c.max_extra, c.max_match, c.max_scan, c.out_cap);
                if (m == kIdentity) {
                    identity_bad += !(got == prod);
                } else {
                    detected[m] += !(got == want);
                }
            }
        }
        cell::check(identity_bad == 0, "mutant 0 (identity copy of the algorithm) == production on every case");
        std::size_t undetected = 0;
        for (int m = 1; m < kMutantCount; ++m) {
            std::printf("  mutant %-18s differs from the reference on %zu cases\n", kMutantNames[m], detected[m]);
            undetected += (detected[m] == 0);
        }
        cell::check(undetected == 0, "every mutant is REJECTED by the same predicate that accepts production (comparator can fail)");
    }

    std::printf("  checks failed: %d\n", cell::g_fail);
    std::puts(cell::g_fail == 0 ? "PASS" : "FAIL");
    return cell::g_fail == 0 ? 0 : 1;
}
