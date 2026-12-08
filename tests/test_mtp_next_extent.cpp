#include "runtime/tp2/batched_round_prep.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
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

int kernel_budget_lines(int remaining_budget, int licensed) {
    const int remaining     = remaining_budget - licensed;
    const int budget_extent = remaining > 1 ? remaining - 1 : 0;
    return budget_extent;
}

int old_batched_mirror(int max_out, int gen_after, int a) {
    const int remaining_after = max_out - gen_after;
    return (remaining_after - (a + 1)) > 1 ? (remaining_after - (a + 1)) - 1 : 0;
}

int subject(int max_out, int gen_after, int a) {
#ifdef MTP_EXTENT_MUTANT_OLD_MIRROR
    return old_batched_mirror(max_out, gen_after, a);
#else
    (void)a;
    return tp2::mtp_budget_extent(max_out, gen_after);
#endif
}

struct Schedule {
    std::vector<int> emitted;
    int short_rounds = 0;
};

template <class Rule>
Schedule run_lane(int k, int max_out, Rule rule) {
    Schedule s;
    int gen = 1;
    int ext = std::max(0, std::min(k, rule(max_out, 1, 0)));
    int guard = 0;
    while (gen < max_out && ++guard < 10000) {
        const int a       = ext;
        const int emitted = std::min(a + 1, max_out - gen);
        gen += emitted;
        s.emitted.push_back(emitted);
        if (emitted < k + 1) { ++s.short_rounds; }
        ext = std::max(0, std::min(k, rule(max_out, gen, a)));
    }
    return s;
}

std::string join(const std::vector<int>& v, std::size_t from) {
    std::string out;
    for (std::size_t i = from; i < v.size(); ++i) { out += (i != from ? "," : "") + std::to_string(v[i]); }
    return out;
}

std::string tail_of(const Schedule& s, std::size_t n = 5) { return join(s.emitted, s.emitted.size() > n ? s.emitted.size() - n : 0); }

void cell_helper_is_the_kernels_rule() {
    bool same = true;
    long first_bad = -1;
    for (int max_out : {1, 2, 3, 4, 5, 16, 17, 64, 191, 192, 193, 256, 1000}) {
        for (int before = 0; before <= max_out + 2; ++before) {
            for (int licensed = 1; licensed <= 8; ++licensed) {
                if (tp2::mtp_budget_extent(max_out, before + licensed) != kernel_budget_lines(max_out - before, licensed)) { same = false; first_bad = max_out * 10000L + before; }
            }
        }
    }
    expect(same, "the shared rule equals the kernel's budget lines fed with the remaining before the round, for every (budget, emitted before, licensed) of the grid (first mismatch " + std::to_string(first_bad) + ")");
    bool closed = true;
    for (int rem = -3; rem <= 300; ++rem) {
        const int want = rem > 1 ? rem - 1 : 0;
        if (tp2::mtp_budget_extent(1000, 1000 - rem) != want) { closed = false; }
    }
    expect(closed, "closed form: remaining - 1 while two or more tokens remain, else 0");
}

void cell_never_past_the_budget() {
    bool ok = true;
    for (int max_out : {2, 3, 4, 9, 10, 11, 64, 192, 193}) {
        for (int gen = 1; gen < max_out; ++gen) {
            const int ext = tp2::mtp_budget_extent(max_out, gen);
            if (ext < 0 || ext + 1 > max_out - gen) { ok = false; }
        }
    }
    expect(ok, "the extent is >= 0 and a round of ext + 1 tokens never exceeds the remaining budget");
}

void cell_tail_is_at_most_one_short_round() {
    bool ok = true, parity = true;
    std::string first_bad, first_par;
    for (int k = 1; k <= 7; ++k) {
        for (int max_out = 2; max_out <= 300; ++max_out) {
            const Schedule s = run_lane(k, max_out, [&](int m, int gen, int a) { return subject(m, gen, a); });
            int total = 1;
            for (int e : s.emitted) { total += e; }
            if (s.short_rounds > 1 || total != max_out) {
                ok = false;
                if (first_bad.empty()) { first_bad = "k=" + std::to_string(k) + " max_out=" + std::to_string(max_out) + " short=" + std::to_string(s.short_rounds) + " total=" + std::to_string(total); }
            }
            const int one_chat_rounds = (max_out - 1 + k) / (k + 1);
            if (static_cast<int>(s.emitted.size()) != one_chat_rounds) {
                parity = false;
                if (first_par.empty()) { first_par = "k=" + std::to_string(k) + " max_out=" + std::to_string(max_out) + " rounds=" + std::to_string(s.emitted.size()) + " one-chat=" + std::to_string(one_chat_rounds); }
            }
        }
    }
    expect(ok, "a lane that accepts every draft spends at most ONE short round at the tail of its budget and emits exactly the budget, k = 1..7, budgets 2..300 (first failure: " + first_bad + ")");
    expect(parity, "the multi-chat lane takes exactly the one-chat runner's number of rounds, ceil((budget - 1) / (k + 1)), k = 1..7, budgets 2..300 (first failure: " + first_par + ")");
}

void cell_owner_case_schedule() {
    const Schedule s = run_lane(3, 64, [&](int m, int gen, int a) { return subject(m, gen, a); });
    expect(s.emitted.size() == 16 && tail_of(s, 4) == "4,4,4,3", "k=3, 64 tokens: 16 rounds, tail 4,4,4,3 (got " + std::to_string(s.emitted.size()) + " rounds, tail " + tail_of(s, 4) + ")");
    const Schedule s200 = run_lane(3, 200, [&](int m, int gen, int a) { return subject(m, gen, a); });
    expect(s200.emitted.size() == 50, "k=3, 200 tokens: 50 rounds (got " + std::to_string(s200.emitted.size()) + ")");
    const Schedule s7 = run_lane(7, 64, [&](int m, int gen, int a) { return subject(m, gen, a); });
    expect(s7.emitted.size() == 8 && tail_of(s7, 3) == "8,8,7", "k=7, 64 tokens: 8 rounds, tail 8,8,7 (got " + std::to_string(s7.emitted.size()) + " rounds, tail " + tail_of(s7, 3) + ")");
}

void cell_the_old_mirror_is_caught() {
    const Schedule old3 = run_lane(3, 64, [&](int m, int gen, int a) { return old_batched_mirror(m, gen, a); });
    const Schedule new3 = run_lane(3, 64, [&](int m, int gen, int) { return tp2::mtp_budget_extent(m, gen); });
    expect(tail_of(old3, 5) == "4,3,1,2,1", "old mirror, k=3, 64 tokens: the tail is 4,3,1,2,1 (got " + tail_of(old3, 5) + ")");
    expect(old3.short_rounds > 1, "old mirror: more than one short round at the tail -- the tail cell is RED on it (short rounds " + std::to_string(old3.short_rounds) + ")");
    expect(old3.emitted.size() == 18 && new3.emitted.size() == 16, "old mirror costs exactly two more rounds than the shared rule on a 64-token reply (" + std::to_string(old3.emitted.size()) + " against " +
                                                                    std::to_string(new3.emitted.size()) + ")");
    bool faithful = true;
    for (int max_out : {2, 3, 4, 9, 64, 192}) {
        for (int gen_after = 1; gen_after <= max_out; ++gen_after) {
            for (int a = 0; a <= 7; ++a) {
                if (old_batched_mirror(max_out, gen_after, a) != kernel_budget_lines(max_out - gen_after, a + 1)) { faithful = false; }
            }
        }
    }
    expect(faithful, "the old mirror equals the kernel's lines fed the remaining AFTER the round: a faithful copy of a wrong input");
}

std::string squeeze(const std::string& in) {
    std::string out;
    bool space = false;
    for (char c : in) {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') { space = true; continue; }
        if (space && !out.empty()) { out += ' '; }
        space = false;
        out += c;
    }
    return out;
}

int count_of(const std::string& hay, const std::string& needle) {
    int n = 0;
    for (std::size_t p = hay.find(needle); p != std::string::npos; p = hay.find(needle, p + needle.size())) { ++n; }
    return n;
}

int scan_backend(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::printf("FAIL  cannot read %s\n", path.c_str());
        return 1;
    }
    std::stringstream ss;
    ss << f.rdbuf();
    std::string code;
    {
        const std::string raw = ss.str();
        for (std::size_t i = 0; i < raw.size();) {
            if (raw.compare(i, 2, "//") == 0) {
                while (i < raw.size() && raw[i] != '\n') { ++i; }
            } else {
                code += raw[i++];
            }
        }
    }
    const std::string s = squeeze(code);
    int bad = 0;
    auto need = [&](const std::string& what, const std::string& text, int want) {
        const int got = count_of(s, text);
        ++g_cells;
        if (got != want) {
            ++bad;
            ++g_fail;
            std::printf("FAIL  %s (wanted %d of `%s`, found %d)\n", what.c_str(), want, text.c_str(), got);
        }
    };
    need("round 0 of a joined lane takes its budget from the shared rule",
         "const int budget = mtp_budget_extent(lanes[b].req->max_output_tokens, 1);", 1);
    need("the round's mirror of an MTP lane takes its budget from the shared rule",
         ": mtp_budget_extent(req.max_output_tokens, gen_after);", 1);
    need("the kernel is handed the remaining BEFORE the round",
         "remain_h[j] = lanes[b].req->max_output_tokens - genb_h[static_cast<std::size_t>(j)];", 1);
    need("no site subtracts the licensed tokens a second time", "remaining_after - (a + 1)", 0);
    need("the kernel is not handed the remaining after the round (generated.size())",
         "remain_h[j] = lanes[b].req->max_output_tokens - static_cast<int>(lanes[b].generated.size());", 0);
    return bad;
}

}

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--scan") == 0) {
        const int bad = scan_backend(argv[2]);
        std::printf("%s: scan of %s, %d failed\n", bad ? "FAIL" : "PASS", argv[2], bad);
        return bad ? 1 : 0;
    }
    cell_helper_is_the_kernels_rule();
    cell_never_past_the_budget();
    cell_tail_is_at_most_one_short_round();
    cell_owner_case_schedule();
    cell_the_old_mirror_is_caught();
#ifdef STARLIGHT_SOURCE_DIR
    scan_backend(std::string(STARLIGHT_SOURCE_DIR) + "/src/runtime/tp2/tp2_backend.cpp");
#endif
    if (g_cells < 12) {
        std::printf("FAIL  only %d checks ran (want >= 12)\n", g_cells);
        return 1;
    }
    std::printf("%s: %d checks, %d failed\n", g_fail ? "FAIL" : "PASS", g_cells, g_fail);
    return g_fail ? 1 : 0;
}
