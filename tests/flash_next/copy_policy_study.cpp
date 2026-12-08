#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "suffix_drafter.h"

using starlight::flash_next::SuffixDrafter;

static std::vector<int> parse_array(const std::string& line, const char* key) {
    std::vector<int> v;
    const std::string k = std::string("\"") + key + "\":[";
    const std::size_t b = line.find(k);
    if (b == std::string::npos) return v;
    const char* p = line.c_str() + b + k.size();
    while (*p && *p != ']') {
        char* e = nullptr;
        v.push_back(static_cast<int>(std::strtol(p, &e, 10)));
        p = e;
        if (*p == ',') ++p;
    }
    return v;
}

int main(int argc, char** argv) {
    std::vector<std::string> logs;
    double c_base = 15.4, c_row = 6.15, mtp_rate = 0.075, catchup = 0.4;
    int min_match = 3;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--c-base") && i + 1 < argc) c_base = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--c-row") && i + 1 < argc) c_row = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--mtp-rate") && i + 1 < argc) mtp_rate = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--catchup") && i + 1 < argc) catchup = std::atof(argv[++i]);
        else if (!std::strcmp(argv[i], "--min-match") && i + 1 < argc) min_match = std::atoi(argv[++i]);
        else logs.push_back(argv[i]);
    }
    if (logs.empty()) {
        std::fprintf(stderr, "usage: copy_policy_study LOG.jsonl [...] [--c-base ms] [--c-row ms] [--mtp-rate tok/ms] [--catchup ms] [--min-match N]\n");
        return 2;
    }
    const int kBins = 10;
    auto bin_of = [](int L) { return L <= 3 ? 0 : L == 4 ? 1 : L == 5 ? 2 : L == 6 ? 3 : L == 7 ? 4 : L <= 9 ? 5 : L <= 11 ? 6 : L <= 15 ? 7 : L <= 23 ? 8 : 9; };
    const char* names[kBins] = {"3", "4", "5", "6", "7", "8-9", "10-11", "12-15", "16-23", "24+"};
    long cnt[kBins] = {}, atleast[kBins][8] = {};
    double save[kBins][8] = {};
    long n_pos = 0, n_prop = 0;
    for (const std::string& path : logs) {
        std::ifstream f(path);
        std::string line;
        while (std::getline(f, line)) {
            std::vector<int> p = parse_array(line, "p"), g = parse_array(line, "g");
            if (g.size() < 2) continue;
            SuffixDrafter d(min_match, 32);
            for (int id : p) d.append(id);
            for (std::size_t i = 0; i + 1 < g.size(); ++i) {
                d.append(g[i]);
                ++n_pos;
                std::int32_t out[16];
                const int n = d.propose(7, out);
                if (n <= 0) continue;
                ++n_prop;
                const int b = bin_of(d.last_match());
                ++cnt[b];
                int m = 0;
                while (m < n && i + 1 + m < g.size() && out[m] == g[i + 1 + m]) ++m;
                for (int j = 1; j <= 7; ++j) atleast[b][j] += (j <= n && m >= j);
                for (int r = 1; r <= 7; ++r) {
                    if (r > n) continue;
                    const int mr = m < r ? m : r;
                    save[b][r] += double(1 + mr) / mtp_rate - (c_base + c_row * r + catchup);
                }
            }
        }
    }
    std::printf("positions %ld, with a proposal (min match %d) %ld (%.1f %%); c_copy(r) = %.2f + %.2f r + %.2f catch-up ms, MTP rate %.4f tok/ms (%.1f ms per token)\n", n_pos, min_match, n_prop,
                n_pos ? 100.0 * n_prop / n_pos : 0.0, c_base, c_row, catchup, mtp_rate, 1.0 / mtp_rate);
    std::printf("%-6s %7s %6s | P(first j draft tokens all right) j=1..7                                | mean saving per window (ms) r=1..7 | best r\n", "match", "n", "share");
    double total_best = 0;
    for (int b = 0; b < kBins; ++b) {
        if (!cnt[b]) continue;
        std::printf("%-6s %7ld %5.2f%% |", names[b], cnt[b], 100.0 * cnt[b] / n_pos);
        for (int j = 1; j <= 7; ++j) std::printf(" %5.3f", double(atleast[b][j]) / cnt[b]);
        std::printf(" |");
        int best = 0;
        double bs = 0;
        for (int r = 1; r <= 7; ++r) {
            const double s = save[b][r] / cnt[b];
            std::printf(" %+6.1f", s);
            if (s > bs) { bs = s; best = r; }
        }
        std::printf(" | %d\n", best);
        total_best += bs * cnt[b];
    }
    (void)total_best;
    int best_r[kBins] = {};
    for (int b = 0; b < kBins; ++b) {
        double bs = 0;
        for (int r = 1; r <= 7; ++r)
            if (cnt[b] && save[b][r] / cnt[b] > bs) { bs = save[b][r] / cnt[b]; best_r[b] = r; }
    }
    auto walk = [&](const int* policy, const char* label) {
        double t_hyb = 0, t_base = 0;
        long tokens = 0, windows = 0, copy_tokens = 0;
        for (const std::string& path : logs) {
            std::ifstream f(path);
            std::string line;
            while (std::getline(f, line)) {
                std::vector<int> p = parse_array(line, "p"), g = parse_array(line, "g");
                if (g.size() < 2) continue;
                SuffixDrafter d(min_match, 32);
                for (int id : p) d.append(id);
                d.append(g[0]);
                std::size_t i = 0;
                while (i + 1 < g.size()) {
                    std::int32_t out[16];
                    const int n = d.propose(7, out);
                    const int r = n > 0 ? policy[bin_of(d.last_match())] : 0;
                    std::size_t adv = 1;
                    if (r > 0 && n >= r) {
                        int m = 0;
                        while (m < r && i + 1 + m < g.size() && out[m] == g[i + 1 + m]) ++m;
                        adv = std::size_t(m) + 1;
                        t_hyb += c_base + c_row * r + catchup;
                        ++windows;
                        copy_tokens += long(adv);
                    } else {
                        t_hyb += 1.0 / mtp_rate;
                    }
                    if (i + adv > g.size() - 1) adv = g.size() - 1 - i;
                    for (std::size_t j = 0; j < adv; ++j) d.append(g[i + 1 + j]);
                    i += adv;
                    tokens += long(adv);
                }
            }
        }
        t_base = double(tokens) / mtp_rate;
        std::printf("walk %-34s: %5ld copy windows carry %5ld of %ld tokens (%.1f %%), decode rate %+.2f %% vs MTP only\n", label, windows, copy_tokens, tokens, 100.0 * copy_tokens / double(tokens), 100.0 * (t_base / t_hyb - 1));
    };
    walk(best_r, "best r per bin");
    for (int lmin = 4; lmin <= 12; lmin += (lmin < 8 ? 1 : 2)) {
        for (int kc : {2, 3, 4, 6}) {
            int pol[kBins];
            for (int b = 0; b < kBins; ++b) {
                const int lo = b == 0 ? 3 : b == 1 ? 4 : b == 2 ? 5 : b == 3 ? 6 : b == 4 ? 7 : b == 5 ? 8 : b == 6 ? 10 : b == 7 ? 12 : b == 8 ? 16 : 24;
                pol[b] = lo >= lmin ? kc : 0;
            }
            char label[64];
            std::snprintf(label, sizeof label, "Lmin %d, K %d", lmin, kc);
            walk(pol, label);
        }
    }
    std::printf("best r per bin:");
    for (int b = 0; b < kBins; ++b) std::printf(" %s:%d", names[b], best_r[b]);
    std::printf("\n");
    return 0;
}
