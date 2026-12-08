#include "runtime/tp2/batched_round_prep.h"

#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

namespace tp2 = starlight::runtime::tp2;

namespace {

int g_fail = 0;
int g_cells = 0;

void expect(bool ok, const std::string& what) {
    ++g_cells;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL  %s\n", what.c_str());
    }
}

int one_chat_literal(int max_out, int gen_before) {
    return (max_out - gen_before - 1) > 1 ? (max_out - gen_before - 1) - 1 : 0;
}

int old_batched_mirror(int max_out, int gen_after, int a) {
    const int remaining_after = max_out - gen_after;
    return (remaining_after - (a + 1)) > 1 ? (remaining_after - (a + 1)) - 1 : 0;
}

int subject(int max_out, int gen_after, int a) {
#ifdef NEXT_EXTENT_MUTANT_OLD_MIRROR
    return old_batched_mirror(max_out, gen_after, a);
#else
    (void)a;
    return tp2::dflash2_budget_extent(max_out, gen_after);
#endif
}

struct Schedule {
    std::vector<int> emitted;
    int short_rounds = 0;
};

template <class Rule>
Schedule run_lane(int k, int max_out, Rule rule, const std::vector<int>& head = {}) {
    Schedule s;
    int gen = 1;
    int ext = std::min(k, std::max(0, max_out - 2));
    int guard = 0;
    while (gen < max_out && ++guard < 10000) {
        const int a       = s.emitted.size() < head.size() ? std::min(ext, head[s.emitted.size()]) : ext;
        const int emitted = std::min(a + 1, max_out - gen);
        gen += emitted;
        s.emitted.push_back(emitted);
        if (emitted < k + 1) { ++s.short_rounds; }
        ext = std::max(0, std::min(k, rule(gen, a)));
    }
    return s;
}

std::string join(const std::vector<int>& v, std::size_t from) {
    std::string out;
    for (std::size_t i = from; i < v.size(); ++i) { out += (i != from ? "," : "") + std::to_string(v[i]); }
    return out;
}

std::string tail_of(const Schedule& s, std::size_t n = 5) { return join(s.emitted, s.emitted.size() > n ? s.emitted.size() - n : 0); }

void cell_rule_is_the_one_chat_rule() {
    bool same = true;
    int first_bad = -1;
    for (int max_out : {1, 2, 3, 4, 5, 16, 17, 64, 191, 192, 193, 256, 1000}) {
        for (int gen = 0; gen <= max_out + 2; ++gen) {
            if (tp2::dflash2_budget_extent(max_out, gen) != one_chat_literal(max_out, gen)) { same = false; first_bad = max_out * 10000 + gen; }
        }
    }
    expect(same, "the shared rule equals the one-chat runner's own expression for every (budget, emitted) of the grid (first mismatch " + std::to_string(first_bad) + ")");
    bool closed = true;
    for (int rem = -3; rem <= 300; ++rem) {
        const int want = rem >= 3 ? rem - 2 : 0;
        if (tp2::dflash2_budget_extent(1000, 1000 - rem) != want) { closed = false; }
    }
    expect(closed, "closed form: remaining - 2 while three or more tokens remain, else 0");
}

void cell_never_past_the_budget() {
    bool ok = true;
    for (int max_out : {2, 3, 4, 9, 10, 11, 64, 192, 193}) {
        for (int gen = 1; gen < max_out; ++gen) {
            const int ext = tp2::dflash2_budget_extent(max_out, gen);
            if (ext < 0 || ext + 1 > max_out - gen) { ok = false; }
        }
    }
    expect(ok, "the extent is >= 0 and a round of ext + 1 tokens never exceeds the remaining budget");
}

void cell_tail_is_at_most_two_short_rounds() {
    bool ok = true;
    std::string first_bad;
    for (int k = 1; k <= 7; ++k) {
        for (int max_out : {2, 3, 4, 5, 8, 9, 10, 16, 17, 33, 64, 100, 128, 191, 192, 193, 256}) {
            const Schedule s = run_lane(k, max_out, [&](int gen, int a) { return subject(max_out, gen, a); });
            int total = 1;
            for (int e : s.emitted) { total += e; }
            if (s.short_rounds > 2 || total != max_out) {
                ok = false;
                if (first_bad.empty()) { first_bad = "k=" + std::to_string(k) + " max_out=" + std::to_string(max_out) + " short=" + std::to_string(s.short_rounds) + " total=" + std::to_string(total); }
            }
        }
    }
    expect(ok, "a lane that accepts every draft spends at most two short rounds at the tail of its budget and emits exactly the budget (first failure: " + first_bad + ")");
}

void cell_owner_case_schedule() {
    const Schedule s = run_lane(7, 192, [&](int gen, int a) { return subject(192, gen, a); }, {2, 7});
    expect(s.emitted.size() == 26 && tail_of(s, 3) == "8,3,1", "k=7, 192 tokens, head a = 2, 7: 26 rounds, tail 8,3,1 (the one-chat run's) (got " + std::to_string(s.emitted.size()) + " rounds, tail " + tail_of(s, 3) + ")");
    const Schedule s4 = run_lane(4, 192, [&](int gen, int a) { return subject(192, gen, a); });
    expect(s4.short_rounds <= 2, "k=4, 192 tokens: at most two short rounds (got " + std::to_string(s4.short_rounds) + ", tail " + tail_of(s4) + ")");
}

void cell_the_old_mirror_is_caught() {
    const Schedule old7 = run_lane(7, 192, [&](int gen, int a) { return old_batched_mirror(192, gen, a); }, {2, 7});
    const Schedule new7 = run_lane(7, 192, [&](int gen, int) { return tp2::dflash2_budget_extent(192, gen); }, {2, 7});
    expect(tail_of(old7, 5) == "4,4,1,2,1", "old mirror, k=7, 192 tokens, head a = 2, 7: the tail is 4,4,1,2,1 (the multibatch lane the harness traced: 28 rounds) (got " + tail_of(old7, 5) + ")");
    expect(old7.short_rounds > 2, "old mirror: more than two short rounds at the tail -- the tail cell is RED on it (short rounds " + std::to_string(old7.short_rounds) + ")");
    expect(old7.emitted.size() == 28 && new7.emitted.size() == 26, "old mirror costs exactly two more rounds than the shared rule on this case (" + std::to_string(old7.emitted.size()) + " against " +
                                                                    std::to_string(new7.emitted.size()) + ")");
}

}

int main() {
    cell_rule_is_the_one_chat_rule();
    cell_never_past_the_budget();
    cell_tail_is_at_most_two_short_rounds();
    cell_owner_case_schedule();
    cell_the_old_mirror_is_caught();
    if (g_cells < 9) {
        std::printf("FAIL  only %d checks ran (want >= 9)\n", g_cells);
        return 1;
    }
    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cells, g_fail);
    return g_fail ? 1 : 0;
}
