#include "runtime/tp2/dflash2_host_lookup.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace tp2 = starlight::runtime::tp2;

namespace {

int g_fail = 0;
int g_cells = 0;

void expect(bool ok, const char* what) {
    ++g_cells;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL  %s\n", what);
    }
}

constexpr std::uint32_t kK      = 7;
constexpr std::uint32_t kWindow = 2048;

tp2::DFlash2HostLookup::Config cfg(bool enabled = true) {
    tp2::DFlash2HostLookup::Config c;
    c.enabled            = enabled;
    c.params.min_dist    = kWindow;
    c.params.enter_match = 8;
    c.params.stay_match  = 3;
    c.params.hot_min     = 3;
    c.params.max_match   = 24;
    c.params.k           = kK;
    return c;
}

std::vector<int> random_tokens(std::mt19937_64& rng, std::size_t n) {
    std::uniform_int_distribution<int> d(1, 150000);
    std::vector<int> v(n);
    for (int& t : v) { t = d(rng); }
    return v;
}

std::vector<int> fresh_drafts() { return std::vector<int>(kK, -7); }

void cell_far_hit() {
    std::mt19937_64 rng(11);
    std::vector<int> prompt = random_tokens(rng, 4000);
    const std::vector<int> block = random_tokens(rng, 40);
    for (std::size_t i = 0; i < block.size(); ++i) { prompt[100 + i] = block[i]; }
    for (std::size_t i = 0; i < 20; ++i) { prompt.push_back(block[i]); }
    tp2::DFlash2HostLookup lk;
    lk.begin(cfg(), prompt, block[20]);
    std::vector<int> drafts = fresh_drafts();
    const int n = lk.apply(drafts);
    expect(n == static_cast<int>(kK), "far hit: all k drafts overridden");
    bool same = n == static_cast<int>(kK);
    for (std::uint32_t i = 0; i < kK && same; ++i) { same = drafts[i] == block[21 + i]; }
    expect(same, "far hit: drafts are the continuation of the copy source (block[21..28))");
    expect(lk.hits() == 1 && lk.rounds() == 1 && lk.overridden() == kK, "far hit: counters");
}

void cell_near_source_is_not_used() {
    std::mt19937_64 rng(12);
    std::vector<int> prompt = random_tokens(rng, 4000);
    const std::vector<int> block = random_tokens(rng, 40);
    const std::size_t at = prompt.size() - 600;
    for (std::size_t i = 0; i < block.size(); ++i) { prompt[at + i] = block[i]; }
    for (std::size_t i = 0; i < 20; ++i) { prompt.push_back(block[i]); }
    tp2::DFlash2HostLookup lk;
    lk.begin(cfg(), prompt, block[20]);
    std::vector<int> drafts = fresh_drafts();
    expect(lk.apply(drafts) == 0, "near source (inside min_dist): no override");
    bool untouched = true;
    for (int d : drafts) { untouched = untouched && d == -7; }
    expect(untouched, "near source: drafts untouched");
}

void cell_short_match_is_not_used() {
    std::mt19937_64 rng(13);
    std::vector<int> prompt = random_tokens(rng, 4000);
    const std::vector<int> block = random_tokens(rng, 40);
    for (std::size_t i = 0; i < block.size(); ++i) { prompt[100 + i] = block[i]; }
    for (std::size_t i = 0; i < 6; ++i) { prompt.push_back(block[i]); }
    tp2::DFlash2HostLookup lk;
    lk.begin(cfg(), prompt, block[6]);
    std::vector<int> drafts = fresh_drafts();
    expect(lk.apply(drafts) == 0, "match shorter than enter_match: no override");
}

void cell_short_ledger() {
    std::mt19937_64 rng(14);
    std::vector<int> prompt = random_tokens(rng, 2000);
    tp2::DFlash2HostLookup lk;
    lk.begin(cfg(), prompt, 5);
    std::vector<int> drafts = fresh_drafts();
    expect(lk.apply(drafts) == 0 && lk.hits() == 0, "ledger <= min_dist + enter: early out");
}

void cell_disabled() {
    std::mt19937_64 rng(15);
    std::vector<int> prompt = random_tokens(rng, 4000);
    const std::vector<int> block = random_tokens(rng, 40);
    for (std::size_t i = 0; i < block.size(); ++i) { prompt[100 + i] = block[i]; }
    for (std::size_t i = 0; i < 20; ++i) { prompt.push_back(block[i]); }
    tp2::DFlash2HostLookup lk;
    lk.begin(cfg(false), prompt, block[20]);
    std::vector<int> drafts = fresh_drafts();
    expect(lk.apply(drafts) == 0, "disabled: no override even with a perfect copy source");
    const std::size_t before = lk.ledger_size();
    const std::vector<int> lic = {1, 2, 3};
    lk.commit(lic, 2);
    expect(lk.ledger_size() == before && !lk.enabled(), "disabled: commit leaves the ledger alone");
}

void cell_commit_continues_the_copy() {
    std::mt19937_64 rng(16);
    std::vector<int> prompt = random_tokens(rng, 4000);
    const std::vector<int> block = random_tokens(rng, 60);
    for (std::size_t i = 0; i < block.size(); ++i) { prompt[100 + i] = block[i]; }
    for (std::size_t i = 0; i < 20; ++i) { prompt.push_back(block[i]); }
    tp2::DFlash2HostLookup lk;
    lk.begin(cfg(), prompt, block[20]);
    std::vector<int> drafts = fresh_drafts();
    expect(lk.apply(drafts) == static_cast<int>(kK), "continue: round 1 hit");
    std::vector<int> licensed(block.begin() + 21, block.begin() + 29);
    const std::size_t before = lk.ledger_size();
    lk.commit(licensed, static_cast<int>(kK));
    expect(lk.ledger_size() == before + licensed.size(), "continue: ledger grew by accepted + 1");
    std::vector<int> d2 = fresh_drafts();
    const int n = lk.apply(d2);
    bool same = n == static_cast<int>(kK);
    for (std::uint32_t i = 0; i < kK && same; ++i) { same = d2[i] == block[29 + i]; }
    expect(same, "continue: round 2 drafts block[29..36)");
}

void cell_two_ranks_agree() {
    std::mt19937_64 rng(17);
    std::vector<int> prompt = random_tokens(rng, 6000);
    const std::vector<int> block = random_tokens(rng, 300);
    for (std::size_t i = 0; i < block.size(); ++i) { prompt[500 + i] = block[i]; }
    for (std::size_t i = 0; i < 30; ++i) { prompt.push_back(block[i]); }
    tp2::DFlash2HostLookup r0, r1;
    r0.begin(cfg(), prompt, block[30]);
    r1.begin(cfg(), prompt, block[30]);
    std::size_t pos = 31;
    bool agree = true;
    std::mt19937_64 acc(99);
    for (int round = 0; round < 200 && agree; ++round) {
        std::vector<int> a = fresh_drafts(), b = fresh_drafts();
        const int na = r0.apply(a), nb = r1.apply(b);
        agree = na == nb && a == b;
        const int accepted = static_cast<int>(acc() % (kK + 1));
        std::vector<int> licensed;
        for (int i = 0; i < accepted; ++i) { licensed.push_back(block[pos++ % block.size()]); }
        licensed.push_back(block[pos++ % block.size()]);
        r0.commit(licensed, accepted);
        r1.commit(licensed, accepted);
        agree = agree && r0.hits() == r1.hits() && r0.overridden() == r1.overridden();
    }
    expect(agree, "two ranks, 200 rounds of random acceptance: identical drafts and counters");
    expect(r0.hits() > 0, "two ranks: the copy was actually found (non-vacuity)");
}

void cell_config_from_env() {
    unsetenv("RADIANCE_LOOKUP_DRAFT");
    unsetenv("RADIANCE_LOOKUP_ENTER");
    unsetenv("RADIANCE_LOOKUP_STAY");
    unsetenv("RADIANCE_LOOKUP_HOT");
    unsetenv("RADIANCE_LOOKUP_MIN_DIST");
    unsetenv("RADIANCE_LOOKUP_MAXL");
    tp2::DFlash2HostLookup::Config c = tp2::DFlash2HostLookup::config_from_env(5, 2048);
    expect(c.enabled && c.params.enter_match == 8 && c.params.stay_match == 3 && c.params.hot_min == 3 &&
               c.params.max_match == 24 && c.params.min_dist == 2048 && c.params.k == 5,
           "config defaults: on, enter 8, stay 3, hot 3, maxl 24, min_dist = window, k as given");
    setenv("RADIANCE_LOOKUP_DRAFT", "0", 1);
    expect(!tp2::DFlash2HostLookup::config_from_env(5, 2048).enabled, "RADIANCE_LOOKUP_DRAFT=0 disables");
    setenv("RADIANCE_LOOKUP_DRAFT", "1", 1);
    setenv("RADIANCE_LOOKUP_ENTER", "12", 1);
    setenv("RADIANCE_LOOKUP_MIN_DIST", "100", 1);
    c = tp2::DFlash2HostLookup::config_from_env(7, 2048);
    expect(c.enabled && c.params.enter_match == 12 && c.params.min_dist == 100, "env overrides are read");
    unsetenv("RADIANCE_LOOKUP_DRAFT");
    unsetenv("RADIANCE_LOOKUP_ENTER");
    unsetenv("RADIANCE_LOOKUP_MIN_DIST");
}

void cell_trace() {
    unsetenv("RADIANCE_LOOKUP_TRACE");
    expect(!tp2::DFlash2HostLookup::config_from_env(7, 2048).trace, "trace: off by default");
    setenv("RADIANCE_LOOKUP_TRACE", "0", 1);
    expect(!tp2::DFlash2HostLookup::config_from_env(7, 2048).trace, "trace: RADIANCE_LOOKUP_TRACE=0 is off");
    setenv("RADIANCE_LOOKUP_TRACE", "1", 1);
    expect(tp2::DFlash2HostLookup::config_from_env(7, 2048).trace, "trace: RADIANCE_LOOKUP_TRACE=1 is on");
    unsetenv("RADIANCE_LOOKUP_TRACE");
    std::mt19937_64 rng(11);
    std::vector<int> prompt = random_tokens(rng, 4000);
    const std::vector<int> block = random_tokens(rng, 40);
    for (std::size_t i = 0; i < block.size(); ++i) { prompt[100 + i] = block[i]; }
    for (std::size_t i = 0; i < 20; ++i) { prompt.push_back(block[i]); }
    tp2::DFlash2HostLookup::Config c = cfg();
    c.trace = true;
    tp2::DFlash2HostLookup lk;
    lk.begin(c, prompt, block[20]);
    std::vector<int> drafts = fresh_drafts();
    expect(lk.apply(drafts) == static_cast<int>(kK), "trace: round 1 is a far hit");
    const std::vector<int> lic1 = {block[21], block[22], block[23], 200001};
    lk.commit(lic1, 3);
    std::vector<int> drafts2 = fresh_drafts();
    expect(lk.apply(drafts2) == 0, "trace: round 2 (the tail ends in a token the history never held) is a miss");
    const std::vector<int> lic2 = {200002};
    lk.commit(lic2, 0);
    const std::string want = " trace=7/3:" + std::to_string(block[24]) + ">200001@4021,0/0";
    expect(lk.trace_text() == want, "trace: one entry per committed round; a partial accept names the lost draft, the target's token and the ledger size");
    tp2::DFlash2HostLookup quiet;
    quiet.begin(cfg(), prompt, block[20]);
    std::vector<int> d3 = fresh_drafts();
    quiet.apply(d3);
    quiet.commit(lic1, 3);
    expect(quiet.trace_text().empty(), "trace: off records nothing and prints nothing");
    lk.begin(c, prompt, block[20]);
    expect(lk.trace_text() == " trace=", "trace: begin() clears the record (a new request starts empty)");
}

}

int main() {
    cell_far_hit();
    cell_near_source_is_not_used();
    cell_short_match_is_not_used();
    cell_short_ledger();
    cell_disabled();
    cell_commit_continues_the_copy();
    cell_two_ranks_agree();
    cell_config_from_env();
    cell_trace();
    if (g_cells < 25) {
        std::printf("FAIL  only %d checks ran (want >= 25)\n", g_cells);
        return 1;
    }
    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cells, g_fail);
    return g_fail ? 1 : 0;
}
