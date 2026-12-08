#include "cpu_miss.h"
#include "cpu_miss_q20.h"

#include <dlfcn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#if defined(CPU_MISS_TEST_GGUF)
#include <filesystem>
#include <optional>

#include "artifact/gguf_reader.h"
#endif

using namespace starlight::flash_next::cpumiss;

namespace {

struct BaseTraits {
    const char* type_name;
    std::int64_t blck_size, blck_size_interleave;
    std::size_t type_size;
    bool is_quantized;
    void (*to_float)(const void* x, float* y, std::int64_t k);
    void (*from_float_ref)(const float* x, void* y, std::int64_t k);
};
using GetBase = const BaseTraits* (*)(int);

std::uint16_t half_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, 4);
    const std::uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = int((u >> 23) & 0xFF) - 127 + 15;
    const std::uint32_t man = (u >> 13) & 0x3FFu;
    if (exp <= 0) return std::uint16_t(sign);
    if (exp >= 31) return std::uint16_t(sign | 0x7BFFu);
    return std::uint16_t(sign | (std::uint32_t(exp) << 10) | man);
}

float half_to_float(std::uint16_t h) {
    const int sign = (h >> 15) & 1, exp = (h >> 10) & 0x1F, man = h & 0x3FF;
    float v;
    if (exp == 0) v = std::ldexp(float(man), -24);
    else v = std::ldexp(float(man | 0x400), exp - 25);
    return sign ? -v : v;
}

struct Fmt { int type; const char* name; };
const Fmt kGuFmts[] = {{16, "IQ2_XXS"}, {17, "IQ2_XS"}, {18, "IQ3_XXS"}, {21, "IQ3_S"}, {22, "IQ2_S"}, {29, "IQ1_M"}};
const Fmt kDownFmts[] = {{20, "IQ4_NL"}, {42, "Q2_0"}};

int g_fail = 0;
void check(bool ok, const char* what, const std::string& detail = "") {
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s %s\n", what, detail.c_str());
    }
}

}

int main(int argc, char** argv) {
    const char* env = std::getenv("STARLIGHT_FN_CPU_GGML");
    {
        const std::vector<std::string> named = library_candidates("/x/libggml-cpu.so", "/opt/engine");
        check(named.size() == 1 && named[0] == "/x/libggml-cpu.so", "a named library is the ONLY candidate (nothing behind it)", std::to_string(named.size()) + " candidates");
        const std::vector<std::string> dflt = library_candidates(nullptr, "/opt/engine");
        check(dflt.size() >= 2 && dflt[0] == "/opt/engine/ggml_cpu/libggml-cpu.so.0", "without a name the first candidate is the ggml_cpu folder beside the engine", dflt.empty() ? "none" : dflt[0]);
        bool personal = false;
        for (const std::string& c : dflt) personal = personal || c.find("/home/") != std::string::npos;
        check(!personal, "no default candidate names a home folder");
        check(library_candidates("", "/opt/engine") == dflt, "an empty STARLIGHT_FN_CPU_GGML is not a name");
        check(ggml_version_ok("0.24.0"), "ggml 0.24.0 is accepted");
        check(!ggml_version_ok("0.24.1") && !ggml_version_ok("0.23.0") && !ggml_version_ok("0.24") && !ggml_version_ok("0.24.0.1") && !ggml_version_ok("") && !ggml_version_ok(nullptr),
              "every other version, an empty one and none at all are refused");
    }
    {
        const auto run = [](int threshold, int calls) {
            std::uint8_t seen = 0;
            std::string s;
            for (int i = 0; i < calls; ++i) s += admit_now(seen, threshold) ? 'A' : 'c';
            return s;
        };
        check(run(2, 9) == "ccAccAccA", "admission threshold 2: two CPU computes, then one admitting miss, over and over", run(2, 9));
        check(run(1, 6) == "cAcAcA", "admission threshold 1: every second miss admits", run(1, 6));
        check(run(4, 11) == "ccccAccccAc", "admission threshold 4: four CPU computes, then one admitting miss", run(4, 11));
        check(run(0, 5) == "ccccc" && run(-3, 5) == "ccccc", "threshold 0 (and a negative one) never admits: V0, the unchanged CPU path");
        check(run(255, 300) == std::string(255, 'c') + "A" + std::string(44, 'c'), "threshold 255: the count reaches 255 and the 256th miss admits (no wrap)");
        check(run(1000, 600) == std::string(600, 'c'), "a threshold beyond the counter never admits (the count saturates and does not wrap into an admission)");
        std::uint8_t a = 0, b = 0;
        std::string da, db;
        for (int i = 0; i < 9; ++i) {
            da += admit_now(a, 2) ? 'A' : 'c';
            if (i % 3 == 0) db += admit_now(b, 2) ? 'A' : 'c';
        }
        check(da == run(2, 9) && db == run(2, 3), "two experts missing in an interleaved order each follow their own count", da + " / " + db);
    }
    {
        const auto run = [](int threshold, int every, int gap, int misses) {
            std::uint8_t seen = 0;
            ForgetClock clk;
            clk.every = every;
            std::string s;
            for (int i = 0; i < misses; ++i) {
                if (i > 0) forget_halve(&seen, 1, clk.advance(gap));
                s += admit_now(seen, threshold) ? 'A' : 'c';
            }
            return s;
        };
        std::uint8_t v[8] = {0, 1, 2, 3, 4, 100, 254, 255};
        forget_halve(v, 8);
        check(v[0] == 0 && v[1] == 0 && v[2] == 1 && v[3] == 1 && v[4] == 2 && v[5] == 50 && v[6] == 127 && v[7] == 127, "a halving is an integer shift: 0 1 2 3 4 100 254 255 -> 0 0 1 1 2 50 127 127",
              std::to_string(v[0]) + " " + std::to_string(v[1]) + " " + std::to_string(v[2]) + " " + std::to_string(v[3]) + " " + std::to_string(v[4]) + " " + std::to_string(v[5]) + " " + std::to_string(v[6]) + " " + std::to_string(v[7]));
        std::uint8_t w2[8] = {0, 1, 2, 3, 4, 100, 254, 255}, w9[8] = {0, 1, 2, 3, 4, 100, 254, 255}, w0[8] = {0, 1, 2, 3, 4, 100, 254, 255};
        forget_halve(w2, 8, 2);
        forget_halve(w9, 8, 9);
        forget_halve(w0, 8, 0);
        check(w2[4] == 1 && w2[5] == 25 && w2[6] == 63 && w2[7] == 63 && w2[3] == 0 && w9[7] == 0 && w9[6] == 0 && w0[7] == 255 && w0[5] == 100, "two halvings at once shift by two (100 -> 25), nine leave nothing, none change nothing");
        check(run(2, 256, 200, 10) == "cccccAcccc", "rule 2 with a half-life of 256 tokens: an expert that comes back every 200 tokens is admitted ONCE in 10 misses", run(2, 256, 200, 10));
        check(run(2, 0, 200, 10) == "ccAccAccAc", "the same expert without forgetting (H = 0) follows the counts of cell 7: ccA over and over", run(2, 0, 200, 10));
        check(run(2, 256, 50, 12) == "ccAccAccAccc", "a busy expert (back every 50 tokens) is admitted on the same beat as without forgetting until a halving lands between its misses", run(2, 256, 50, 12));
        check(run(2, 0, 50, 12) == "ccAccAccAccA", "the same busy expert without forgetting", run(2, 0, 50, 12));
        check(run(1, 256, 300, 8) == "cccccccc" && run(1, 0, 300, 8) == "cAcAcAcA", "rule 1 with forgetting never admits an expert that comes back only every 300 tokens (its count of 1 is gone at the next halving); without it every second miss admits");
        check(run(2, 256, 100, 12) == "ccAccAcccAcc", "rule 2, 256 tokens, an expert back every 100 tokens: one halving delays an admission by one miss", run(2, 256, 100, 12));
        check(run(2, 1, 4, 6) == "cccccc", "a half-life of 1 token (a halving per token, four per call) leaves no count above 0: nothing is ever admitted");
        check(run(0, 256, 100, 6) == "cccccc", "threshold 0 never admits, with or without forgetting");
        const auto sched = [](int every, int step, int total) {
            ForgetClock clk;
            clk.every = every;
            std::string s;
            for (int t = 0; t < total; t += step) {
                const int due = clk.advance(step);
                if (due > 0) s += std::to_string(clk.tokens) + ":" + std::to_string(due) + " ";
            }
            return s;
        };
        check(sched(256, 4, 1100) == "256:1 512:1 768:1 1024:1 ", "the clock owes a halving exactly when the token count reaches 256, 512, 768 and 1024 (calls of 4 tokens)", sched(256, 4, 1100));
        check(sched(256, 3, 1100) == "258:1 513:1 768:1 1026:1 ", "calls of 3 tokens: the halving is owed by the call that crosses the line, never early", sched(256, 3, 1100));
        check(sched(1, 4, 12) == "4:4 8:4 12:4 ", "a half-life of 1 token with calls of 4 tokens: a call can owe several halvings (all of them are counted)", sched(1, 4, 12));
        check(sched(0, 4, 10000).empty() && sched(-5, 4, 10000).empty(), "H = 0 (and a negative H) never owes a halving: forgetting is off");
        ForgetClock z;
        z.every = 256;
        check(z.advance(0) == 0 && z.advance(-3) == 0 && z.tokens == 0, "zero or negative tokens advance nothing");
        const auto calls = [](int every, const std::vector<std::pair<int, int>>& seq) {
            ForgetClock clk;
            clk.every = every;
            int owed = 0;
            for (const auto& c : seq) owed += clk.on_call(c.first, c.second);
            return std::to_string(clk.tokens) + ":" + std::to_string(owed);
        };
        const auto windows = [&](int every, int nwin, int layers, int rows) {
            std::vector<std::pair<int, int>> seq;
            for (int w = 0; w < nwin; ++w)
                for (int l = 0; l < layers; ++l) seq.emplace_back(l, rows);
            return calls(every, seq);
        };
        check(windows(256, 3, 64, 4) == "12:0", "three windows of 64 layer calls, 4 rows each, count 12 rows (not 768): one advance a window", windows(256, 3, 64, 4));
        check(windows(256, 65, 64, 4) == "260:1", "65 windows of 4 rows reach 256 at the 64th: one halving owed in all, none early", windows(256, 65, 64, 4));
        check(calls(256, {{3, 4}, {7, 4}, {40, 4}, {3, 4}, {7, 4}, {40, 4}, {3, 4}, {7, 4}, {40, 4}}) == "12:0", "a window whose calls skip layers (3, 7, 40) is still one window each time the index falls back");
        check(calls(256, {{5, 4}, {5, 4}, {5, 4}}) == "12:0", "a window of one layer (the same index again) is a new window every call: the index does not rise");
        check(calls(256, {{0, 1}, {1, 1}, {2, 1}, {0, 4}, {1, 4}}) == "5:0", "windows of different row counts (1 then 4): the rows of the FIRST call of each window count");
        check(calls(0, {{0, 4}, {1, 4}, {0, 4}}) == "0:0" && calls(-1, {{0, 4}, {0, 4}}) == "0:0", "forgetting off (H <= 0): no rows counted, nothing owed");
        check(calls(8, {{0, 4}, {1, 4}, {0, 4}, {1, 4}, {0, 4}, {1, 4}}) == "12:1", "H = 8, windows of 4 rows: the second window reaches 8 (one halving), the third is at 12: one halving owed in all");
    }
    {
        struct Out {
            int np = 0, ne = 0;
            std::uint64_t admitted = 0, over_cap = 0, bg = 0, bg_copy = 0;
            std::vector<char> take, fill;
            std::vector<std::uint8_t> seen;
        };
        const auto plan = [](const std::vector<int>& order, const std::vector<int>& pairs, std::vector<std::uint8_t> seen, int admit, bool bg, int cap) {
            Out o;
            o.take.assign(pairs.size(), 0);
            o.fill.assign(pairs.size(), 0);
            std::vector<std::uint8_t*> sp(pairs.size());
            for (std::size_t g = 0; g < pairs.size(); ++g) sp[g] = &seen[g];
            const MissPlan p = plan_misses(order.data(), int(order.size()), pairs.data(), sp.data(), admit, bg, cap, o.take.data(), o.fill.data());
            o.np = p.np; o.ne = p.ne; o.admitted = p.admitted; o.over_cap = p.over_cap; o.bg = p.bg; o.bg_copy = p.bg_copy;
            o.seen = seen;
            return o;
        };
        const auto old_loop = [](const std::vector<int>& order, const std::vector<int>& pairs, std::vector<std::uint8_t> seen, int admit, int cap) {
            Out o;
            o.take.assign(pairs.size(), 0);
            o.fill.assign(pairs.size(), 0);
            for (std::size_t mi = 0; mi < order.size(); ++mi) {
                const int g = order[mi];
                const int n = pairs[std::size_t(g)];
                if (admit > 0 && admit_now(seen[std::size_t(g)], admit)) {
                    ++o.admitted;
                    continue;
                }
                if (o.np + n > cap) {
                    o.over_cap += order.size() - mi;
                    break;
                }
                o.np += n;
                ++o.ne;
                o.take[std::size_t(g)] = 1;
            }
            o.seen = seen;
            return o;
        };
        const auto model_bg = [](const std::vector<int>& order, const std::vector<int>& pairs, std::vector<std::uint8_t> seen, int admit, bool bg, int cap) {
            Out o;
            o.take.assign(pairs.size(), 0);
            o.fill.assign(pairs.size(), 0);
            bool stopped = false;
            int left = int(order.size());
            for (const int g : order) {
                if (stopped) break;
                const int n = pairs[std::size_t(g)];
                const bool adm = admit > 0 && (seen[std::size_t(g)] >= admit);
                if (admit > 0) {
                    if (adm) seen[std::size_t(g)] = 0; else if (seen[std::size_t(g)] < 255) ++seen[std::size_t(g)];
                }
                if (adm) {
                    ++o.admitted;
                    if (bg && o.np + n <= cap) { o.np += n; ++o.ne; o.take[std::size_t(g)] = 1; o.fill[std::size_t(g)] = 1; ++o.bg; }
                    else if (bg) ++o.bg_copy;
                } else if (o.np + n <= cap) {
                    o.np += n; ++o.ne; o.take[std::size_t(g)] = 1;
                } else {
                    o.over_cap += std::uint64_t(left);
                    stopped = true;
                }
                --left;
            }
            o.seen = seen;
            return o;
        };
        const auto same = [](const Out& a, const Out& b) {
            return a.np == b.np && a.ne == b.ne && a.admitted == b.admitted && a.over_cap == b.over_cap && a.bg == b.bg && a.bg_copy == b.bg_copy && a.take == b.take && a.fill == b.fill && a.seen == b.seen;
        };
        std::mt19937 prng(155163);
        int cases = 0, bad_old = 0, bad_model = 0, bad_prop = 0, filled_total = 0, copy_total = 0, over_total = 0;
        for (int it = 0; it < 6000; ++it) {
            const int ng = 1 + int(prng() % 9);
            std::vector<int> pairs(static_cast<std::size_t>(ng)), order;
            std::vector<std::uint8_t> seen(static_cast<std::size_t>(ng));
            for (int g = 0; g < ng; ++g) { pairs[std::size_t(g)] = 1 + int(prng() % 4); seen[std::size_t(g)] = std::uint8_t(prng() % 4); }
            for (int g = 0; g < ng; ++g) if (prng() % 5 != 0) order.push_back(g);
            for (std::size_t i = order.size(); i > 1; --i) std::swap(order[i - 1], order[prng() % i]);
            if (it % 2 == 0) std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return pairs[std::size_t(a)] < pairs[std::size_t(b)]; });
            const int admit = int(prng() % 4), cap = 1 + int(prng() % 8);
            const Out off = plan(order, pairs, seen, admit, false, cap);
            const Out ref = old_loop(order, pairs, seen, admit, cap);
            if (!same(off, ref) || off.bg != 0 || off.bg_copy != 0 || std::count(off.fill.begin(), off.fill.end(), char(1)) != 0) ++bad_old;
            for (const bool bg : {false, true}) {
                const Out got = plan(order, pairs, seen, admit, bg, cap);
                const Out mod = model_bg(order, pairs, seen, admit, bg, cap);
                if (!same(got, mod)) ++bad_model;
                int tp = 0, tn = 0, nf = 0;
                bool ok = got.np <= cap;
                for (int g = 0; g < ng; ++g) {
                    if (got.take[std::size_t(g)]) { tp += pairs[std::size_t(g)]; ++tn; }
                    if (got.fill[std::size_t(g)]) {
                        ++nf;
                        ok = ok && got.take[std::size_t(g)] && bg && admit > 0 && seen[std::size_t(g)] >= admit && got.seen[std::size_t(g)] == 0;
                    }
                }
                ok = ok && tp == got.np && tn == got.ne && std::uint64_t(nf) == got.bg;
                if (!ok) ++bad_prop;
                if (bg) { filled_total += nf; copy_total += int(got.bg_copy); over_total += int(got.over_cap); }
                ++cases;
            }
        }
        check(bad_old == 0, "the plan with the background off is the loop of Entry 155 on 6,000 random calls (taken groups, counts, counters, the groups left over the cap)", std::to_string(bad_old) + " calls differ");
        check(bad_model == 0, "the plan agrees with the second formulation of the rule on 12,000 random plans", std::to_string(bad_model) + " plans differ");
        check(bad_prop == 0, "every plan keeps its invariants: pairs taken <= the cap, a background copy only for a taken admitted group whose count restarted, the totals add up", std::to_string(bad_prop) + " plans break one");
        check(filled_total > 500 && copy_total > 100 && over_total > 500, "the random plans reach the background copy, the admitted-without-room case and the over-cap stop (the cell cannot pass without exercising them)",
              std::to_string(filled_total) + " copies, " + std::to_string(copy_total) + " no-room, " + std::to_string(over_total) + " over cap");
        const auto one = [&](int threshold, bool bg, int calls, int cap, int pairs_n) {
            std::vector<std::uint8_t> seen(1, 0);
            std::string str;
            for (int i = 0; i < calls; ++i) {
                const Out o = plan({0}, {pairs_n}, seen, threshold, bg, cap);
                seen = o.seen;
                str += o.take[0] ? (o.fill[0] ? 'B' : 'c') : (o.admitted ? 'A' : 'o');
            }
            return str;
        };
        check(one(2, false, 9, 4, 1) == "ccAccAccA", "rule 2, background off: the copy path admits every third miss (the chip waits for it)", one(2, false, 9, 4, 1));
        check(one(2, true, 9, 4, 1) == "ccBccBccB", "rule 2, background on: every third miss is computed on the CPU AND copied behind the kernels (the chip does not wait)", one(2, true, 9, 4, 1));
        check(one(1, true, 6, 4, 1) == "cBcBcB" && one(1, false, 6, 4, 1) == "cAcAcA", "rule 1, background on and off", one(1, true, 6, 4, 1) + " / " + one(1, false, 6, 4, 1));
        check(one(2, true, 9, 2, 3) == "ooAooAooA" && one(2, false, 9, 2, 3) == "ooAooAooA", "a group that never fits the CPU (3 pairs, cap 2): the background cannot take it, it takes the copy path when admitted, on and off alike", one(2, true, 9, 2, 3));
        check(one(0, true, 6, 4, 1) == "cccccc" && one(0, true, 6, 1, 2) == "oooooo", "threshold 0 admits nothing: the background never starts, the plan is the V0 plan");
        check(plan({0, 1}, {3, 1}, {2, 0}, 2, true, 2).take == std::vector<char>({0, 1}) && plan({0, 1}, {3, 1}, {2, 0}, 2, true, 2).bg_copy == 1,
              "an admitted group with no room on the CPU takes the copy path and the plan goes on: the smaller group behind it is still computed");
        const Out two = plan({0, 1}, {2, 2}, {2, 2}, 2, true, 3);
        check(two.take == std::vector<char>({1, 0}) && two.fill == std::vector<char>({1, 0}) && two.np == 2 && two.bg == 1 && two.bg_copy == 1 && two.seen[0] == 0 && two.seen[1] == 0,
              "two admitted groups of 2 pairs, cap 3: the first is computed and copied in the background, the second finds no room (copy path); both counts restart");
        const Out mix = plan({0, 1, 2}, {1, 1, 1}, {2, 0, 0}, 2, true, 2);
        check(mix.take == std::vector<char>({1, 1, 0}) && mix.fill == std::vector<char>({1, 0, 0}) && mix.np == 2 && mix.over_cap == 1,
              "an admitted group takes part of the CPU's room: with cap 2 the admitted group and one ordinary group fit, the third is over the cap", std::to_string(mix.np) + " " + std::to_string(int(mix.over_cap)));
    }
    {
        const char* ok = std::getenv("CPU_MISS_STUB_OK");
        const char* bad = std::getenv("CPU_MISS_STUB_BAD");
        if (!ok || !bad) {
            std::printf("cpu_miss_test: cell 6 (the version gate at load) SKIPPED: CPU_MISS_STUB_OK / CPU_MISS_STUB_BAD are not set (cpu_miss_cell.sh builds them)\n");
        } else {
            auto child_loads = [](const char* lib) {
                std::fflush(stdout);
                const pid_t pid = fork();
                if (pid == 0) {
                    setenv("STARLIGHT_FN_CPU_GGML", lib, 1);
                    freopen("/dev/null", "w", stderr);
                    Executor* ex = Executor::instance();
                    _exit(ex != nullptr && ex->library()[0] != '\0' ? 1 : 0);
                }
                int st = 0;
                if (pid < 0 || waitpid(pid, &st, 0) != pid || !WIFEXITED(st)) return -1;
                return WEXITSTATUS(st);
            };
            check(child_loads(bad) == 0, "a library that reports another ggml version (9.9.9) is REFUSED at load", "the executor came up on it");
            check(child_loads(ok) == 1, "a library that reports ggml 0.24.0 is accepted at load", "the executor refused it");
        }
    }
    Executor* ex = Executor::instance();
    if (!ex) {
        std::printf("cpu_miss_test: SKIP (the ggml CPU library cannot be loaded; set STARLIGHT_FN_CPU_GGML)\n");
        return g_fail == 0 ? 0 : 1;
    }
    std::string lib = ex->library();
    const std::string base_dir = lib.substr(0, lib.rfind('/') == std::string::npos ? 0 : lib.rfind('/') + 1);
    void* bh = dlopen((base_dir + "libggml-base.so.0").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!bh) bh = dlopen((base_dir + "libggml-base.so").c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!bh) bh = dlopen("libggml-base.so", RTLD_NOW | RTLD_LOCAL);
    if (!bh) {
        std::printf("cpu_miss_test: SKIP (libggml-base cannot be loaded for the reference: %s)\n", dlerror());
        return g_fail == 0 ? 0 : 1;
    }
    auto get_base = reinterpret_cast<GetBase>(dlsym(bh, "ggml_get_type_traits"));
    if (!get_base) {
        std::printf("cpu_miss_test: SKIP (no ggml_get_type_traits)\n");
        return g_fail == 0 ? 0 : 1;
    }
    (void)env;
    const int D = 2560, FF = 640, NEXP = 3, T = 4;
    const std::string model = argc > 1 ? argv[1] : "";
#if defined(CPU_MISS_TEST_GGUF)
    std::optional<starlight::artifact::GgufModel> gg_store;
    if (!model.empty()) gg_store.emplace(starlight::artifact::GgufModel::open(std::vector<std::filesystem::path>{model}));
    const starlight::artifact::GgufModel* gg = gg_store ? &*gg_store : nullptr;
#else
    if (!model.empty()) std::printf("cpu_miss_test: a model path was given but this build has no GGUF reader (-DCPU_MISS_TEST_GGUF): synthetic weights\n");
#endif
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x(std::size_t(T) * D);
    for (auto& v : x) v = nd(rng);
    int cells = 0;
    {
        struct CpuTraits {
            void (*from_float)(const float*, void*, std::int64_t);
            void (*vec_dot)(int, float*, std::size_t, const void*, std::size_t, const void*, std::size_t, int);
            int vec_dot_type;
            std::int64_t nrows;
        };
        using GetCpu = const CpuTraits* (*)(int);
        void* ch = dlopen(ex->library(), RTLD_NOW | RTLD_LOCAL);
        const GetCpu get_cpu = ch ? reinterpret_cast<GetCpu>(dlsym(ch, "ggml_get_type_traits_cpu")) : nullptr;
        const CpuTraits *t20 = get_cpu ? get_cpu(42) : nullptr, *t80 = get_cpu ? get_cpu(8) : nullptr;
        if (!q20::cpu_ok() || !t20 || !t80 || !t20->vec_dot || !t80->from_float) {
            std::printf("  Q2_0 AVX2 kernel: SKIP (no AVX2 / FMA / F16C here, or the library has no Q2_0 / Q8_0 traits)\n");
        } else {
            std::mt19937 r2(2020);
            std::normal_distribution<float> n2(0.f, 1.f);
            double worst_ref = 0, worst_exact = 0;
            int rows_total = 0, bad_caught = 0, bad_rows = 0;
            for (int ff : {64, 640, 1280}) {
                for (float amp : {0.01f, 1.0f, 50.0f}) {
                    const int nb64 = ff / 64, nb32 = ff / 32;
                    std::vector<float> act(ff);
                    for (auto& v : act) v = amp * n2(r2);
                    std::vector<std::uint8_t> q8(std::size_t(nb32) * 34);
                    t80->from_float(act.data(), q8.data(), ff);
                    alignas(64) std::int8_t at[64 * 32], at_bad[64 * 32];
                    alignas(64) std::int16_t ps[64 * 16], ps_bad[64 * 16];
                    float d1[64], d1_bad[64];
                    for (int b = 0; b < nb32; ++b) {
                        q20::prepare_block(q8.data() + std::size_t(b) * 34, at + b * 32, ps + b * 16, d1 + b);
                        q20::prepare_block_unpermuted(q8.data() + std::size_t(b) * 34, at_bad + b * 32, ps_bad + b * 16, d1_bad + b);
                    }
                    for (int row = 0; row < 1500; ++row) {
                        std::vector<std::uint8_t> w(std::size_t(nb64) * 18);
                        for (auto& c : w) c = std::uint8_t(r2());
                        for (int i = 0; i < nb64; ++i) {
                            const std::uint16_t h = half_bits((0.002f + 0.02f * float(r2() % 100) / 100.f) * ((r2() & 1) ? 1.f : -1.f));
                            const std::uint16_t hs = std::uint16_t(h & 0x7FFFu) | std::uint16_t((r2() & 1) ? 0x8000u : 0u);
                            std::memcpy(&w[std::size_t(i) * 18], &hs, 2);
                        }
                        float ref = 0.f;
                        t20->vec_dot(ff, &ref, 0, w.data(), 0, q8.data(), 0, 1);
                        const float got = q20::dot_row(w.data(), nb64, at, ps, d1);
                        const float bad = q20::dot_row(w.data(), nb64, at_bad, ps_bad, d1_bad);
                        double exact = 0, absum = 0;
                        for (int i = 0; i < nb64; ++i) {
                            std::uint16_t hs;
                            std::memcpy(&hs, &w[std::size_t(i) * 18], 2);
                            const float d0f = half_to_float(hs);
                            for (int k = 0; k < 2; ++k) {
                                std::uint16_t hy;
                                std::memcpy(&hy, q8.data() + std::size_t(2 * i + k) * 34, 2);
                                const float d1f = half_to_float(hy);
                                const std::int8_t* qy = reinterpret_cast<const std::int8_t*>(q8.data() + std::size_t(2 * i + k) * 34 + 2);
                                long long si = 0, sa = 0;
                                for (int b = 0; b < 8; ++b) {
                                    const std::uint8_t byte = w[std::size_t(i) * 18 + 2 + 8 * k + b];
                                    for (int g = 0; g < 4; ++g) {
                                        const int wv = int((byte >> (2 * g)) & 3) - 1;
                                        si += wv * qy[4 * b + g];
                                        sa += std::abs(wv * qy[4 * b + g]);
                                    }
                                }
                                exact += double(d0f) * d1f * double(si);
                                absum += std::fabs(double(d0f) * d1f) * double(sa);
                            }
                        }
                        const double tol = 1e-5 * absum + 1e-12;
                        worst_ref = std::max(worst_ref, std::fabs(double(got) - double(ref)) / tol);
                        worst_exact = std::max(worst_exact, std::fabs(double(got) - exact) / tol);
                        ++rows_total;
                        if (absum > 0 && std::fabs(double(bad) - exact) > 1e-3 * absum) ++bad_caught;
                        if (absum > 0) ++bad_rows;
                    }
                }
            }
            check(worst_ref <= 1.0, "Q2_0 AVX2 kernel agrees with ggml's generic dot product (1e-5 of the absolute terms)", "worst " + std::to_string(worst_ref) + " of the tolerance");
            check(worst_exact <= 1.0, "Q2_0 AVX2 kernel agrees with the exact double sum (1e-5 of the absolute terms)", "worst " + std::to_string(worst_exact) + " of the tolerance");
            check(bad_rows > 0 && bad_caught * 10 >= bad_rows * 9, "the cell can fail: an unpermuted activation is caught on >= 90 % of the rows", std::to_string(bad_caught) + " of " + std::to_string(bad_rows));
            std::printf("  Q2_0 AVX2 kernel: %d rows (widths 64 / 640 / 1280, three activation sizes): worst gap to ggml %.3f and to the exact sum %.3f of the tolerance; the unpermuted mutant is caught on %d of %d rows\n", rows_total, worst_ref, worst_exact, bad_caught, bad_rows);
            {
                const int ff = 640, nb64 = ff / 64, nb32 = ff / 32;
                const std::size_t nrows = 2560 * 40, rb = std::size_t(nb64) * 18;
                std::vector<std::uint8_t> slab(nrows * rb);
                for (auto& c : slab) c = std::uint8_t(r2());
                for (std::size_t o = 0; o + 18 <= slab.size(); o += 18) { const std::uint16_t h = half_bits(0.01f); std::memcpy(&slab[o], &h, 2); }
                std::vector<float> act(ff);
                for (auto& v : act) v = n2(r2);
                std::vector<std::uint8_t> q8(std::size_t(nb32) * 34);
                t80->from_float(act.data(), q8.data(), ff);
                alignas(64) std::int8_t at[64 * 32];
                alignas(64) std::int16_t ps[64 * 16];
                float d1[64];
                for (int b = 0; b < nb32; ++b) q20::prepare_block(q8.data() + std::size_t(b) * 34, at + b * 32, ps + b * 16, d1 + b);
                double sink = 0;
                auto clock_ns = [] { return std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
                for (int rep = 0; rep < 2; ++rep) {
                    const double a0 = clock_ns();
                    for (std::size_t r = 0; r < nrows; ++r) sink += q20::dot_row(slab.data() + r * rb, nb64, at, ps, d1);
                    const double a1 = clock_ns();
                    for (std::size_t r = 0; r < nrows; ++r) { float v; t20->vec_dot(ff, &v, 0, slab.data() + r * rb, 0, q8.data(), 0, 1); sink += v; }
                    const double a2 = clock_ns();
                    if (rep == 1) std::printf("  Q2_0 row of 640 weights, one thread (information only): AVX2 kernel %.1f ns, ggml generic loop %.1f ns (%.1fx)  [%g]\n", (a1 - a0) / double(nrows), (a2 - a1) / double(nrows), (a2 - a1) / (a1 - a0), sink > 1e300 ? sink : 0.0);
                }
            }
            ++cells;
        }
    }
    for (const Fmt& gu : kGuFmts) {
        for (const Fmt& dn : kDownFmts) {
            const BaseTraits* bg = get_base(gu.type);
            const BaseTraits* bd = get_base(dn.type);
            if (!bg || !bd || !bg->to_float || !bd->to_float) continue;
            if (!ex->supports(gu.type, dn.type, D, FF)) {
                std::printf("  %-8s + %-6s: not supported by the loaded library (skipped)\n", gu.name, dn.name);
                continue;
            }
            Shape sh;
            sh.gu_type = gu.type;
            sh.d_type = dn.type;
            sh.D = D;
            sh.FF = FF;
            sh.gu_row = std::size_t(D / bg->blck_size) * bg->type_size;
            sh.d_row = std::size_t(FF / bd->blck_size) * bd->type_size;
            const std::size_t gu_slab = sh.gu_row * FF, d_slab = sh.d_row * D;
            std::vector<std::uint8_t> gate(gu_slab * NEXP), up(gu_slab * NEXP), down(d_slab * NEXP);
            bool real = false;
#if defined(CPU_MISS_TEST_GGUF)
            if (gg) {
                for (int L = 0; L < 64 && !real; ++L) {
                    const auto* tg = gg->find("blk." + std::to_string(L) + ".ffn_gate_exps.weight");
                    const auto* tu = gg->find("blk." + std::to_string(L) + ".ffn_up_exps.weight");
                    const auto* td = gg->find("blk." + std::to_string(L) + ".ffn_down_exps.weight");
                    if (!tg || !tu || !td || !tg->data || !tu->data || !td->data) continue;
                    if (int(tg->type_id) != gu.type || int(td->type_id) != dn.type) continue;
                    const std::size_t gb = tg->nbytes / 512, db = td->nbytes / 512;
                    if (gb != gu_slab || db != d_slab) continue;
                    for (int e = 0; e < NEXP; ++e) {
                        const int ex_id = 37 + 101 * e;
                        std::memcpy(gate.data() + std::size_t(e) * gu_slab, tg->data + std::size_t(ex_id) * gb, gu_slab);
                        std::memcpy(up.data() + std::size_t(e) * gu_slab, tu->data + std::size_t(ex_id) * gb, gu_slab);
                        std::memcpy(down.data() + std::size_t(e) * d_slab, td->data + std::size_t(ex_id) * db, d_slab);
                    }
                    real = true;
                }
            }
#endif
            if (!real) {
                if (gu.type == 29) { std::printf("  %-8s + %-6s: needs the model's bytes (skipped without one)\n", gu.name, dn.name); continue; }
                auto fill = [&](std::vector<std::uint8_t>& v, const BaseTraits* b) {
                    for (auto& c : v) c = std::uint8_t(rng());
                    for (std::size_t o = 0; o + b->type_size <= v.size(); o += b->type_size) {
                        const std::uint16_t h = half_bits(0.002f + 0.01f * float(rng() % 100) / 100.f);
                        std::memcpy(&v[o], &h, 2);
                    }
                };
                fill(gate, bg);
                fill(up, bg);
                fill(down, bd);
            }
            auto deq_rows = [&](const std::uint8_t* base, const BaseTraits* b, std::size_t row_bytes, int rows, int k) {
                std::vector<float> w(std::size_t(rows) * k);
                for (int r = 0; r < rows; ++r) b->to_float(base + std::size_t(r) * row_bytes, &w[std::size_t(r) * k], k);
                return w;
            };
            double worst = 0;
            std::vector<std::vector<float>> ref;
            std::vector<PairSpec> pairs;
            const std::size_t guard = 64;
            std::vector<float> outbuf((std::size_t(NEXP) * T) * (D + 2 * guard), std::nanf(""));
            int np = 0;
            for (int e = 0; e < NEXP; ++e) {
                const std::vector<float> wg = deq_rows(gate.data() + std::size_t(e) * gu_slab, bg, sh.gu_row, FF, D);
                const std::vector<float> wu = deq_rows(up.data() + std::size_t(e) * gu_slab, bg, sh.gu_row, FF, D);
                const std::vector<float> wd = deq_rows(down.data() + std::size_t(e) * d_slab, bd, sh.d_row, D, FF);
                for (int t = 0; t < T; ++t, ++np) {
                    std::vector<double> a(FF);
                    for (int r = 0; r < FF; ++r) {
                        double g = 0, u = 0;
                        for (int k = 0; k < D; ++k) { g += double(wg[std::size_t(r) * D + k]) * x[std::size_t(t) * D + k]; u += double(wu[std::size_t(r) * D + k]) * x[std::size_t(t) * D + k]; }
                        a[r] = g / (1.0 + std::exp(-g)) * u;
                    }
                    std::vector<float> y(D);
                    for (int r = 0; r < D; ++r) {
                        double s = 0;
                        for (int j = 0; j < FF; ++j) s += double(wd[std::size_t(r) * FF + j]) * a[j];
                        y[r] = float(s);
                    }
                    ref.push_back(std::move(y));
                    PairSpec ps;
                    ps.gate = gate.data() + std::size_t(e) * gu_slab;
                    ps.up = up.data() + std::size_t(e) * gu_slab;
                    ps.down = down.data() + std::size_t(e) * d_slab;
                    ps.token = t;
                    ps.out = &outbuf[std::size_t(np) * (D + 2 * guard) + guard];
                    pairs.push_back(ps);
                }
            }
            auto reset_out = [&] { std::fill(outbuf.begin(), outbuf.end(), std::nanf("")); };
            Call call;
            ex->run(call, sh, x.data(), pairs.data(), int(pairs.size()));
            std::vector<float> first = outbuf;
            for (int p = 0; p < int(pairs.size()); ++p) {
                double num = 0, den = 0;
                bool finite = true;
                for (int r = 0; r < D; ++r) {
                    const float v = pairs[std::size_t(p)].out[r];
                    if (!std::isfinite(v)) finite = false;
                    num += (double(v) - ref[std::size_t(p)][r]) * (double(v) - ref[std::size_t(p)][r]);
                    den += double(ref[std::size_t(p)][r]) * ref[std::size_t(p)][r];
                }
                check(finite, "every row written", std::string(gu.name) + "+" + dn.name + " pair " + std::to_string(p));
                worst = std::max(worst, std::sqrt(num / std::max(den, 1e-30)));
                for (std::size_t g = 0; g < guard; ++g) {
                    check(std::isnan(pairs[std::size_t(p)].out[-std::ptrdiff_t(g) - 1]) && std::isnan(pairs[std::size_t(p)].out[D + g]), "guard words intact", std::string(gu.name) + "+" + dn.name);
                    if (g_fail > 8) break;
                }
            }
            check(worst <= 0.03, "relative L2 error vs the float reference <= 3 %", std::string(gu.name) + "+" + dn.name + " worst " + std::to_string(worst));
            std::vector<std::vector<float>> outs(4, std::vector<float>(outbuf.size(), std::nanf("")));
            std::vector<std::thread> th;
            for (int c = 0; c < 4; ++c)
                th.emplace_back([&, c] {
                    std::vector<PairSpec> ps = pairs;
                    for (std::size_t p = 0; p < ps.size(); ++p) ps[p].out = &outs[std::size_t(c)][p * (D + 2 * guard) + guard];
                    Call cc;
                    for (int rep = 0; rep < 3; ++rep) ex->run(cc, sh, x.data(), ps.data(), int(ps.size()));
                });
            for (auto& t : th) t.join();
            bool same = true;
            for (int c = 0; c < 4; ++c)
                for (std::size_t p = 0; p < pairs.size() && same; ++p)
                    for (int r = 0; r < D; ++r)
                        if (std::memcmp(&outs[std::size_t(c)][p * (D + 2 * guard) + guard + r], &first[p * (D + 2 * guard) + guard + r], 4) != 0) { same = false; break; }
            check(same, "same bits with four concurrent callers", std::string(gu.name) + "+" + dn.name);

            if (dn.type == 42 && ex->q20_enabled()) {
                ex->set_q20_for_test(false);
                reset_out();
                Call cg;
                ex->run(cg, sh, x.data(), pairs.data(), int(pairs.size()));
                double wst = 0;
                for (int p = 0; p < int(pairs.size()); ++p) {
                    double num = 0, den = 0;
                    for (int r = 0; r < D; ++r) {
                        const double a = pairs[std::size_t(p)].out[r], b = first[std::size_t(p) * (D + 2 * guard) + guard + r];
                        num += (a - b) * (a - b);
                        den += a * a;
                    }
                    wst = std::max(wst, std::sqrt(num / std::max(den, 1e-30)));
                }
                ex->set_q20_for_test(true);
                check(wst <= 1e-5, "executor: AVX2 Q2_0 kernel vs ggml's generic loop, relative L2 <= 1e-5", std::string(gu.name) + "+" + dn.name + " worst " + std::to_string(wst));
                std::printf("      executor on the AVX2 Q2_0 kernel vs ggml's generic loop: worst relative L2 gap %.2e over %d pairs\n", wst, int(pairs.size()));
            }
            reset_out();
            std::printf("  %-8s + %-6s: %s weights, worst relative L2 error %.4f over %d pairs%s\n", gu.name, dn.name, real ? "real" : "random", worst, int(pairs.size()), same ? ", bits stable" : ", BITS DIFFER");
            ++cells;
        }
    }
    check(cells > 0, "at least one format pair was tested");
    const Stats st = ex->stats();
    std::printf("cpu_miss_test: %d format pairs, %d pool thread(s), %llu begins, %llu pairs, tasks by the pool %llu / by callers %llu: %s\n", cells, ex->threads(), (unsigned long long)st.begins, (unsigned long long)st.pairs,
                (unsigned long long)st.tasks_pool, (unsigned long long)st.tasks_caller, g_fail == 0 ? "PASS" : "FAIL");
    return g_fail == 0 ? 0 : 1;
}
