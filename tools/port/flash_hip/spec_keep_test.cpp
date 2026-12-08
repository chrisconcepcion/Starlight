#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "sampler.h"

using namespace starlight::flash_next;

namespace {

int g_cells = 0, g_failed = 0;
void cell(const char* name, bool ok, const std::string& why = "") {
    ++g_cells;
    if (ok) {
        std::printf("PASS %s\n", name);
    } else {
        ++g_failed;
        std::printf("FAIL %s: %s\n", name, why.c_str());
    }
}

struct Row {
    std::vector<int> ids;
    std::vector<float> adj;
    SamplerOptions o;
    std::uint64_t seed = 1, index = 0;
};

Row random_row(std::mt19937_64& g) {
    static const float temps[] = {0.2f, 0.6f, 1.0f, 1.3f};
    static const float tops[] = {0.5f, 0.9f, 0.95f, 1.0f};
    Row r;
    const int k = 1 + int(g() % 40);
    r.o.temperature = temps[g() % 4];
    r.o.top_p = tops[g() % 4];
    r.o.top_k = k;
    r.seed = g();
    r.index = g() % 100000;
    std::vector<int> pool;
    while (int(pool.size()) < k) {
        const int id = int(g() % 248000);
        if (std::find(pool.begin(), pool.end(), id) == pool.end()) pool.push_back(id);
    }
    std::vector<float> lg(k);
    float v = float(int(g() % 2000)) / 100.f;
    for (int j = 0; j < k; ++j) {
        lg[j] = v;
        const unsigned m = unsigned(g() % 8);
        if (m != 0) v -= float(m) * float(g() % 1000) / 500.f;
    }
    for (int a = 0; a < k;) {
        int b = a;
        while (b + 1 < k && lg[b + 1] == lg[a]) ++b;
        std::sort(pool.begin() + a, pool.begin() + b + 1);
        a = b + 1;
    }
    r.ids = pool;
    r.adj = lg;
    return r;
}

struct Ref {
    std::vector<long double> prob;
    int keep = 0;
    bool boundary = false;
};
Ref reference(const Row& r) {
    const int k = int(r.ids.size());
    std::vector<long double> w(k);
    long double tot = 0;
    for (int j = 0; j < k; ++j) {
        w[j] = std::exp((static_cast<long double>(r.adj[j]) - static_cast<long double>(r.adj[0])) / static_cast<long double>(r.o.temperature));
        tot += w[j];
    }
    Ref f;
    f.prob.assign(k, 0.0L);
    long double cum = 0;
    f.keep = k;
    for (int j = 0; j < k; ++j) {
        cum += w[j] / tot;
        if (r.o.top_p < 1.0f && std::fabs(static_cast<double>(cum - static_cast<long double>(r.o.top_p))) < 1e-9) f.boundary = true;
        if (cum >= static_cast<long double>(r.o.top_p)) {
            f.keep = j + 1;
            break;
        }
    }
    long double kept = 0;
    for (int j = 0; j < f.keep; ++j) kept += w[j];
    for (int j = 0; j < f.keep; ++j) f.prob[j] = w[j] / kept;
    return f;
}

double prob_of(const Row& r, int id) { return ranked_prob(r.ids.data(), r.adj.data(), int(r.ids.size()), r.o, id); }

bool dump_replay(const char* path, int argc, char** argv) {
    std::FILE* f = std::fopen(path, "rb");
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", path);
        return false;
    }
    std::vector<double> ps;
    for (int i = 0; i < argc; ++i) ps.push_back(std::atof(argv[i]));
    long row = 0;
    for (;;) {
        std::int32_t hdr[11];
        if (std::fread(hdr, sizeof hdr, 1, f) != 1) break;
        if (hdr[0] != 0x31445053) {
            std::fprintf(stderr, "bad magic at row %ld\n", row);
            return false;
        }
        std::uint64_t seed = 0;
        float tp[2];
        if (std::fread(&seed, sizeof seed, 1, f) != 1 || std::fread(tp, sizeof tp, 1, f) != 1) break;
        const int draft = hdr[5], n_p = hdr[7], n_q = hdr[8], pos = hdr[9];
        Row r;
        r.ids.resize(n_p);
        r.adj.resize(n_p);
        std::vector<int> qid(n_q);
        std::vector<float> ql(n_q);
        if (n_p > 0 && (std::fread(r.ids.data(), 4, n_p, f) != std::size_t(n_p) || std::fread(r.adj.data(), 4, n_p, f) != std::size_t(n_p))) break;
        if (n_q > 0 && (std::fread(qid.data(), 4, n_q, f) != std::size_t(n_q) || std::fread(ql.data(), 4, n_q, f) != std::size_t(n_q))) break;
        r.o.temperature = tp[0];
        r.o.top_p = tp[1];
        r.o.top_k = hdr[10];
        r.seed = seed;
        r.index = std::uint64_t(pos);
        const RowVerdict base = verify_row(r.ids.data(), r.adj.data(), n_p, r.o, seed, r.index, draft, 0.0);
        std::printf("row %ld drawn %d p_draft %.17g", row, base.emit, ranked_prob(r.ids.data(), r.adj.data(), n_p, r.o, draft));
        for (double p : ps) {
            const RowVerdict v = verify_row(r.ids.data(), r.adj.data(), n_p, r.o, seed, r.index, draft, p);
            std::printf(" %d %d %d", v.emit, int(v.kept), int(v.relaxed));
        }
        std::printf("\n");
        ++row;
    }
    std::fclose(f);
    return true;
}

}

int main(int argc, char** argv) {
    if (argc >= 3 && std::strcmp(argv[1], "--replay") == 0) return dump_replay(argv[2], argc - 3, argv + 3) ? 0 : 1;

    std::mt19937_64 g(0x5EC4EE9ull);
    constexpr int N = 20000;
    std::vector<Row> rows;
    rows.reserve(N);
    for (int i = 0; i < N; ++i) rows.push_back(random_row(g));
    std::vector<int> drafts(N);
    for (int i = 0; i < N; ++i) {
        const Row& r = rows[i];
        const int k = int(r.ids.size());
        const unsigned m = unsigned(g() % 4);
        if (m < 2) drafts[i] = r.ids[g() % k];
        else if (m == 2) drafts[i] = sample_from_ranked_c(r.ids.data(), r.adj.data(), k, r.o, r.seed, r.index);
        else drafts[i] = 248000 + int(g() % 1000);
    }

    {
        int bad = 0, relaxed = 0;
        std::string first;
        const double offs[] = {0.0, -1.0, -1e-300};
        for (double off : offs)
            for (int i = 0; i < N; ++i) {
                const Row& r = rows[i];
                const int k = int(r.ids.size());
                const int drawn = sample_from_ranked_c(r.ids.data(), r.adj.data(), k, r.o, r.seed, r.index);
                const bool exact_kept = drawn == drafts[i];
                const RowVerdict v = verify_row(r.ids.data(), r.adj.data(), k, r.o, r.seed, r.index, drafts[i], off);
                relaxed += v.relaxed;
                if (v.emit != drawn || v.kept != exact_kept || v.relaxed) {
                    if (!bad) first = "row " + std::to_string(i) + " keep_p " + std::to_string(off);
                    ++bad;
                }
            }
        cell("OFF (keep_p <= 0) is the exact rule: emit = the draw, kept only when the draft is the draw, never relaxed", bad == 0 && relaxed == 0, std::to_string(bad) + " rows differ, first " + first);
    }

    {
        int bad = 0, skipped = 0, sumbad = 0;
        std::string first;
        for (int i = 0; i < N; ++i) {
            const Row& r = rows[i];
            const Ref ref = reference(r);
            if (ref.boundary) {
                ++skipped;
                continue;
            }
            double total = 0;
            for (int j = 0; j < int(r.ids.size()); ++j) {
                const double p = prob_of(r, r.ids[j]);
                total += p;
                if (std::fabs(p - static_cast<double>(ref.prob[j])) > 1e-9) {
                    if (!bad) first = "row " + std::to_string(i) + " rank " + std::to_string(j);
                    ++bad;
                }
            }
            if (std::fabs(total - 1.0) > 1e-9) ++sumbad;
        }
        cell("ranked_prob equals an independent long double reference at every rank (kept weights over the kept sum; 0 beyond the top-p cut)", bad == 0 && skipped < N / 200,
             std::to_string(bad) + " ranks differ, first " + first + ", skipped " + std::to_string(skipped));
        cell("the probabilities of one row sum to 1 over its kept set", sumbad == 0, std::to_string(sumbad) + " rows do not");
        int out = 0, n_out = 0;
        for (int i = 0; i < N; ++i)
            if (drafts[i] >= 248000) {
                ++n_out;
                if (prob_of(rows[i], drafts[i]) != 0.0) ++out;
            }
        cell("a word outside the candidate list has probability 0", out == 0 && n_out > 1000, std::to_string(out) + " of " + std::to_string(n_out) + " unlisted words have a probability");
        {
            const Row r0 = rows[0];
            Row cold = r0;
            cold.o.temperature = 0.f;
            cell("ranked_prob at temperature 0 is 0 (no division by zero; the greedy path never judges a guess by probability)", prob_of(cold, cold.ids[0]) == 0.0, "temperature 0 gave a probability");
            const RowVerdict none = verify_row(nullptr, nullptr, 0, r0.o, 1, 1, 5, 0.15);
            cell("a row without candidates yields no word and keeps nothing", none.emit == -1 && !none.kept && !none.relaxed, "emit " + std::to_string(none.emit));
        }
        int tail = 0;
        for (int i = 0; i < N; ++i) {
            const Row& r = rows[i];
            const int drawn = sample_from_ranked_c(r.ids.data(), r.adj.data(), int(r.ids.size()), r.o, r.seed, r.index);
            if (prob_of(r, drawn) <= 0.0) ++tail;
        }
        cell("the draw's word always has a positive probability (the draw and the probability use the same kept set)", tail == 0, std::to_string(tail) + " draws fell outside the kept set");
    }

    {
        const double thr[] = {0.05, 0.10, 0.15, 0.25, 0.35, 0.50, 1.0};
        int bad_keep = 0, bad_emit = 0, bad_flag = 0, unlikely = 0, relaxed_total = 0, unlisted_kept = 0;
        std::string first;
        for (int i = 0; i < N; ++i) {
            const Row& r = rows[i];
            const int k = int(r.ids.size());
            const int drawn = sample_from_ranked_c(r.ids.data(), r.adj.data(), k, r.o, r.seed, r.index);
            const double pd = prob_of(r, drafts[i]);
            for (double t : thr) {
                const RowVerdict v = verify_row(r.ids.data(), r.adj.data(), k, r.o, r.seed, r.index, drafts[i], t);
                const bool want = drafts[i] == drawn || pd >= t;
                if (v.kept != want) {
                    if (!bad_keep) first = "row " + std::to_string(i) + " keep_p " + std::to_string(t);
                    ++bad_keep;
                }
                if (v.emit != (want ? drafts[i] : drawn)) ++bad_emit;
                if (v.relaxed != (want && drafts[i] != drawn)) ++bad_flag;
                if (v.relaxed && prob_of(r, v.emit) < t) ++unlikely;
                if (v.kept && drafts[i] >= 248000) ++unlisted_kept;
                relaxed_total += v.relaxed;
            }
        }
        int turned_on = 0;
        for (int i = 0; i < N; ++i) {
            const Row& r = rows[i];
            const int k = int(r.ids.size());
            bool was_kept = true;
            for (double t : thr) {
                const bool kp = verify_row(r.ids.data(), r.adj.data(), k, r.o, r.seed, r.index, drafts[i], t).kept;
                if (kp && !was_kept) ++turned_on;
                was_kept = kp;
            }
        }
        cell("ON keeps exactly the guesses that are the draw or that have probability >= keep_p (seven thresholds, 20,000 rows)", bad_keep == 0, std::to_string(bad_keep) + " verdicts differ, first " + first);
        cell("ON writes the guess when it keeps it and the full model's draw when it does not", bad_emit == 0, std::to_string(bad_emit) + " rows write the wrong word");
        cell("ON marks a guess relaxed exactly when it is kept without being the draw", bad_flag == 0, std::to_string(bad_flag) + " rows mark wrongly");
        cell("every word ON puts in place of the draw has probability >= keep_p (the quality guarantee)", unlikely == 0, std::to_string(unlikely) + " substituted words are less likely than keep_p");
        cell("a word outside the candidate list is never kept", unlisted_kept == 0, std::to_string(unlisted_kept) + " unlisted guesses kept");
        cell("raising keep_p never keeps a guess a lower keep_p refused (the rule is monotone)", turned_on == 0, std::to_string(turned_on) + " verdicts turn on at a higher threshold");
        cell("the relaxed rule keeps guesses at all (the thresholds are not vacuous)", relaxed_total > 1000, "only " + std::to_string(relaxed_total) + " relaxed keeps over the 140,000 verdicts");
    }

    {
        const int ids[2] = {10, 20};
        const float adj[2] = {1.0f, 1.0f};
        SamplerOptions o;
        o.temperature = 1.0f;
        o.top_p = 1.0f;
        o.top_k = 2;
        const std::uint64_t idx = 0;
        const int drawn = sample_from_ranked_c(ids, adj, 2, o, 7, idx);
        const int guess = drawn == 10 ? 20 : 10;
        const RowVerdict at = verify_row(ids, adj, 2, o, 7, idx, guess, 0.5);
        const RowVerdict above = verify_row(ids, adj, 2, o, 7, idx, guess, 0.5 + 1e-12);
        cell("the threshold is inclusive: probability exactly keep_p is kept, a hair (1e-12) above is not", at.kept && at.relaxed && at.emit == guess && !above.kept && !above.relaxed && above.emit != guess,
             "at: kept " + std::to_string(at.kept) + " relaxed " + std::to_string(at.relaxed) + "; above: kept " + std::to_string(above.kept));
    }

    {
        const int ids[3] = {5, 6, 7};
        const float adj[3] = {10.0f, 5.0f, 4.0f};
        SamplerOptions o;
        o.temperature = 1.0f;
        o.top_p = 0.9f;
        o.top_k = 3;
        int kept_cut = 0;
        for (std::uint64_t idx = 0; idx < 5000; ++idx) {
            const RowVerdict v = verify_row(ids, adj, 3, o, 3, idx, 6, 1e-12);
            kept_cut += v.kept;
        }
        Row sharp;
        sharp.ids = {5, 6, 7};
        sharp.adj = {10.f, 5.f, 4.f};
        sharp.o = o;
        cell("a listed word the top-p cut removed is never kept (probability 0 under the draw), even at keep_p 1e-12", kept_cut == 0 && prob_of(sharp, 6) == 0.0 && prob_of(sharp, 5) > 0.999, std::to_string(kept_cut) + " kept");
    }

    {
        const int ids_p[8] = {1, 2, 3, 4, 5, 6, 7, 8};
        const float lg_p[8] = {3.0f, 2.6f, 2.2f, 1.5f, 1.2f, 0.6f, 0.2f, -0.5f};
        const int ids_q[8] = {2, 1, 4, 3, 6, 5, 8, 7};
        const float lg_q[8] = {3.1f, 2.5f, 2.0f, 1.9f, 0.9f, 0.8f, 0.1f, -0.2f};
        SamplerOptions o;
        o.temperature = 1.0f;
        o.top_p = 1.0f;
        o.top_k = 8;
        const int M = 200000;
        std::vector<double> cnt_off(9, 0), cnt_on(9, 0);
        double mean_off = 0, mean_on = 0;
        long relaxed = 0;
        int sub_unlikely = 0;
        for (int i = 0; i < M; ++i) {
            const int draft = sample_from_ranked_c(ids_q, lg_q, 8, o, 99, std::uint64_t(i));
            const RowVerdict off = verify_row(ids_p, lg_p, 8, o, 99, std::uint64_t(i), draft, 0.0);
            const RowVerdict on = verify_row(ids_p, lg_p, 8, o, 99, std::uint64_t(i), draft, 0.15);
            cnt_off[off.emit] += 1;
            cnt_on[on.emit] += 1;
            mean_off += ranked_prob(ids_p, lg_p, 8, o, off.emit);
            mean_on += ranked_prob(ids_p, lg_p, 8, o, on.emit);
            relaxed += on.relaxed;
            if (on.relaxed && ranked_prob(ids_p, lg_p, 8, o, on.emit) < 0.15) ++sub_unlikely;
        }
        double worst_off = 0, tv_on = 0;
        for (int j = 0; j < 8; ++j) {
            const double p = ranked_prob(ids_p, lg_p, 8, o, ids_p[j]);
            const double se = std::sqrt(p * (1 - p) / M);
            worst_off = std::max(worst_off, std::fabs(cnt_off[ids_p[j]] / M - p) / se);
            tv_on += 0.5 * std::fabs(cnt_on[ids_p[j]] / M - p);
        }
        cell("over 200,000 indices OFF writes the target's own distribution (every word within 5 standard errors)", worst_off < 5.0, "worst deviation " + std::to_string(worst_off) + " standard errors");
        std::printf("INFO synthetic row: mean probability of the written words OFF %.4f, ON %.4f\n", mean_off / M, mean_on / M);
        cell("ON changes at most as many words as it keeps relaxed (the shift in distribution is bounded by the relaxed share)", tv_on <= double(relaxed) / M + 0.01, "shift " + std::to_string(tv_on) + " against relaxed share " + std::to_string(double(relaxed) / M));
        cell("ON keeps some relaxed guesses on a row where the head and the target disagree", relaxed > 1000, std::to_string(relaxed) + " relaxed keeps");
        cell("every substituted word of the 200,000 indices has probability >= 0.15", sub_unlikely == 0, std::to_string(sub_unlikely) + " words below");
    }

    {
        struct T { const char* s; bool ok; double v; };
        const T table[] = {{nullptr, true, 0.0}, {"", true, 0.0}, {"0", true, 0.0}, {"off", true, 0.0}, {"0.15", true, 0.15}, {"1", true, 1.0}, {"1.0", true, 1.0}, {"0.0001", true, 0.0001},
                           {"1e-1", true, 0.1}, {"0.5.1", false, 0}, {"abc", false, 0}, {"-0.1", false, 0}, {"1.5", false, 0}, {"nan", false, 0}, {"inf", false, 0}, {"0.15x", false, 0},
                           {"on", false, 0}, {"0.0", false, 0}};
        int bad = 0;
        std::string first;
        for (const T& t : table) {
            double v = -1;
            std::string why;
            const bool ok = parse_keep_p(t.s, &v, &why);
            if (ok != t.ok || (ok && std::fabs(v - t.v) > 1e-12) || (!ok && (why.empty() || v != 0.0))) {
                if (!bad) first = t.s ? t.s : "(null)";
                ++bad;
            }
        }
        cell("the setting's text: absent / empty / 0 / off = OFF, a number in (0, 1] = ON, everything else (a typo, 0.0, 1.5, nan, inf, trailing junk) is refused with a reason", bad == 0,
             std::to_string(bad) + " texts parse wrongly, first \"" + first + "\"");
    }

    {
        cell("every build defaults to exact drafting", kSpecKeepDefault == 0.0, std::to_string(kSpecKeepDefault));
        for (const char* text : {static_cast<const char*>(nullptr), "", "0", "off", "abc"}) {
            double value = -1.0;
            std::string why;
            const bool ok = parse_keep_p(text, &value, &why, 0.25);
            const bool absent = !text || !text[0];
            const bool bad = text && std::string(text) == "abc";
            cell("parser caller-default and explicit exact word", ok == !bad && value == (absent ? 0.25 : 0.0));
        }
        struct T { const char* s; bool ok; double v; };
        const T table[] = {{nullptr, true, kSpecKeepDefault}, {"", true, kSpecKeepDefault}, {"0", true, 0.0}, {"off", true, 0.0}, {"0.15", true, 0.15}, {"0.35", true, 0.35}, {"1", true, 1.0},
                           {"0.0", false, 0}, {"on", false, 0}, {"abc", false, 0}, {"-0.1", false, 0}, {"1.5", false, 0}, {"nan", false, 0}, {"0.15x", false, 0}};
        int bad = 0;
        std::string first;
        for (const T& t : table) {
            double v = -1;
            std::string why;
            const bool ok = parse_keep_p(t.s, &v, &why, kSpecKeepDefault);
            if (ok != t.ok || (ok && std::fabs(v - t.v) > 1e-12) || (!ok && (why.empty() || v != 0.0))) {
                if (!bad) first = t.s ? t.s : "(null)";
                ++bad;
            }
        }
        cell("with exact default (0.0): absent / empty / 0 / off = OFF, a number = itself, everything else refused with the setting left OFF (a typo never means the default)", bad == 0,
             std::to_string(bad) + " texts parse wrongly, first \"" + first + "\"");
        double v = -1;
        std::string why;
        const bool none_ok = parse_keep_p(nullptr, &v, &why) && v == 0.0;
        cell("a caller of the parser that passes no default keeps the exact rule when nothing is named", none_ok, "absent text parsed to " + std::to_string(v));
        const T named[] = {{nullptr, true, 0.35}, {"", true, 0.35}, {"0", true, 0.0}, {"off", true, 0.0}, {"0.35", true, 0.35}, {"abc", false, 0}};
        int bad2 = 0;
        std::string first2;
        for (const T& t : named) {
            double v2 = -1;
            std::string why2;
            const bool ok2 = parse_keep_p(t.s, &v2, &why2, 0.35);
            if (ok2 != t.ok || (ok2 && std::fabs(v2 - t.v) > 1e-12) || (!ok2 && (why2.empty() || v2 != 0.0))) {
                if (!bad2) first2 = t.s ? t.s : "(null)";
                ++bad2;
            }
        }
        cell("with a caller default of 0.35: absent / empty = 0.35, 0 / off = the exact rule, a refusal leaves OFF and never 0.35", bad2 == 0,
             std::to_string(bad2) + " texts parse wrongly, first \"" + first2 + "\"");
    }

    std::printf(g_failed == 0 ? "OK: %d cells\n" : "FAILED: %d of %d cells\n", g_failed == 0 ? g_cells : g_failed, g_cells);
    return g_failed == 0 ? 0 : 1;
}
