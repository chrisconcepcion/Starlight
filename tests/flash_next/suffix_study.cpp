#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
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
    if (argc < 2) {
        std::fprintf(stderr, "usage: suffix_study LOG.jsonl [min_match=3] [max_k=7]\n");
        return 2;
    }
    const int min_match = argc > 2 ? std::atoi(argv[2]) : 3, max_k = argc > 3 ? std::atoi(argv[3]) : 7;
    const int kBins = 8;
    auto bin_of = [](int L) { return L <= 3 ? 0 : L == 4 ? 1 : L <= 6 ? 2 : L <= 9 ? 3 : L <= 15 ? 4 : L <= 23 ? 5 : L <= 31 ? 6 : 7; };
    const char* names[kBins] = {"3", "4", "5-6", "7-9", "10-15", "16-23", "24-31", "32+"};
    long n_pos = 0, n_prop = 0;
    long cnt[kBins] = {}, hit1[kBins] = {}, hit2[kBins] = {}, hit3[kBins] = {}, hit4[kBins] = {}, summ[kBins] = {}, sumn[kBins] = {};
    long reqs = 0;
    std::ifstream f(argv[1]);
    std::string line;
    while (std::getline(f, line)) {
        std::vector<int> p = parse_array(line, "p"), g = parse_array(line, "g");
        if (g.size() < 2) continue;
        ++reqs;
        SuffixDrafter d(min_match, 32);
        for (int id : p) d.append(id);
        for (std::size_t i = 0; i + 1 < g.size(); ++i) {
            d.append(g[i]);
            ++n_pos;
            std::int32_t out[16];
            const int n = d.propose(max_k, out);
            if (n <= 0) continue;
            ++n_prop;
            const int b = bin_of(d.last_match());
            int m = 0;
            while (m < n && i + 1 + m < g.size() && out[m] == g[i + 1 + m]) ++m;
            ++cnt[b];
            hit1[b] += m >= 1;
            hit2[b] += m >= 2;
            hit3[b] += m >= 3;
            hit4[b] += m >= 4;
            summ[b] += m;
            sumn[b] += n;
        }
    }
    {
        const double mtp_ms = 22.5, mtp_acc = 0.72, c0 = 16.6, per_row = 3.7, catchup = 0.4;
        for (int lmin : {4, 5, 6, 7, 8, 10, 12}) {
            for (int kc : {3, 5, 7}) {
                if (kc > max_k) continue;
                double hyb_ms = 0, base_ms = 0;
                long tokens = 0, copy_cycles = 0, mtp_cycles = 0;
                std::uint64_t rng = 88172645463325252ull;
                auto urand = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return double(rng >> 11) * (1.0 / 9007199254740992.0); };
                std::ifstream f2(argv[1]);
                std::string line2;
                while (std::getline(f2, line2)) {
                    std::vector<int> p = parse_array(line2, "p"), g = parse_array(line2, "g");
                    if (g.size() < 2) continue;
                    SuffixDrafter d(min_match, 32);
                    for (int id : p) d.append(id);
                    d.append(g[0]);
                    std::size_t i = 0;
                    while (i + 1 < g.size()) {
                        std::int32_t out[16];
                        const int n = d.propose(std::min(kc, max_k), out);
                        std::size_t adv;
                        if (n > 0 && d.last_match() >= lmin) {
                            int m = 0;
                            while (m < n && i + 1 + m < g.size() && out[m] == g[i + 1 + m]) ++m;
                            adv = std::size_t(m) + 1;
                            hyb_ms += c0 + per_row * n + catchup;
                            ++copy_cycles;
                        } else {
                            adv = 1 + (urand() < mtp_acc ? 1 : 0);
                            hyb_ms += mtp_ms;
                            ++mtp_cycles;
                        }
                        adv = std::min(adv, g.size() - 1 - i);
                        for (std::size_t j = 0; j < adv; ++j) d.append(g[i + 1 + j]);
                        i += adv;
                        tokens += long(adv);
                    }
                }
                base_ms = double(tokens) / (1.0 + mtp_acc) * mtp_ms;
                std::printf("sim Lmin %2d kc %d: copy cycles %5ld, mtp cycles %5ld, tokens %ld, speedup vs MTP-only %+.1f %%\n", lmin, kc, copy_cycles, mtp_cycles, tokens, 100.0 * (base_ms / hyb_ms - 1));
            }
        }
    }
    {
        const double mtp_ms = 22.5, mtp_acc = 0.72, c0 = 16.6, per_row = 3.7, catchup = 0.4;
        for (int lmin : {4, 5, 6, 7, 8, 10, 12}) {
            for (int kc : {3, 5, 7}) {
                if (kc > max_k) continue;
                double hyb_ms = 0, base_ms = 0;
                long tokens = 0, copy_cycles = 0, mtp_cycles = 0;
                std::uint64_t rng = 88172645463325252ull;
                auto urand = [&]() { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return double(rng >> 11) * (1.0 / 9007199254740992.0); };
                std::ifstream f2(argv[1]);
                std::string line2;
                while (std::getline(f2, line2)) {
                    std::vector<int> p = parse_array(line2, "p"), g = parse_array(line2, "g");
                    if (g.size() < 2) continue;
                    SuffixDrafter d(min_match, 32);
                    for (int id : p) d.append(id);
                    d.append(g[0]);
                    std::size_t i = 0;
                    while (i + 1 < g.size()) {
                        std::int32_t out[16];
                        const int n = d.propose(std::min(kc, max_k), out);
                        std::size_t adv;
                        if (n > 0 && d.last_match() >= lmin) {
                            int m = 0;
                            while (m < n && i + 1 + m < g.size() && out[m] == g[i + 1 + m]) ++m;
                            adv = std::size_t(m) + 1;
                            hyb_ms += c0 + per_row * n + catchup;
                            ++copy_cycles;
                        } else {
                            adv = 1 + (urand() < mtp_acc ? 1 : 0);
                            hyb_ms += mtp_ms;
                            ++mtp_cycles;
                        }
                        adv = std::min(adv, g.size() - 1 - i);
                        for (std::size_t j = 0; j < adv; ++j) d.append(g[i + 1 + j]);
                        i += adv;
                        tokens += long(adv);
                    }
                }
                base_ms = double(tokens) / (1.0 + mtp_acc) * mtp_ms;
                std::printf("sim Lmin %2d kc %d: copy cycles %5ld, mtp cycles %5ld, tokens %ld, speedup vs MTP-only %+.1f %%\n", lmin, kc, copy_cycles, mtp_cycles, tokens, 100.0 * (base_ms / hyb_ms - 1));
            }
        }
    }
    std::printf("requests %ld, generated positions %ld, positions with a proposal (min_match %d): %ld (%.1f %%)\n", reqs, n_pos, min_match, n_prop, n_pos ? 100.0 * n_prop / n_pos : 0.0);
    std::printf("%-8s %8s %8s %8s %8s %8s %8s %8s\n", "match", "n", "share%", "P(>=1)", "P(>=2)", "P(>=3)", "P(>=4)", "mean m");
    for (int b = 0; b < kBins; ++b)
        if (cnt[b])
            std::printf("%-8s %8ld %8.2f %8.3f %8.3f %8.3f %8.3f %8.2f\n", names[b], cnt[b], 100.0 * cnt[b] / n_pos, double(hit1[b]) / cnt[b], double(hit2[b]) / cnt[b], double(hit3[b]) / cnt[b], double(hit4[b]) / cnt[b], double(summ[b]) / cnt[b]);
    return 0;
}
