#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include "ckpt_thin.h"

namespace ft = starlight::flash_next;

namespace {

int failures = 0;
void check(const std::string& name, bool ok) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++failures;
}

constexpr int kSpacing = ft::kCkptSpacingDefault;
constexpr int kRecent = ft::kCkptRecentDefault;
constexpr double kCkptMiB = 114.0;

std::vector<int> apply(const std::vector<int>& pos, int spacing, int recent) {
    const std::vector<bool> keep = ft::thin_checkpoints(pos, spacing, recent);
    std::vector<int> out;
    for (std::size_t i = 0; i < pos.size(); ++i)
        if (keep[i]) out.push_back(pos[i]);
    return out;
}

void feed(std::vector<int>& ck, int start, int n, int chunk, int gen_prompt) {
    for (int p = start + chunk; p < n; p += chunk) ck.push_back(p);
    if (n - gen_prompt > start && (ck.empty() || n - gen_prompt > ck.back())) ck.push_back(n - gen_prompt);
    ck.push_back(n);
}

int bound(int last_pos) { return 2 * (last_pos / kSpacing) + kRecent + 2; }

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed) {}
    int next(int lo, int hi) {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return lo + static_cast<int>((s >> 33) % static_cast<std::uint64_t>(hi - lo + 1));
    }
};

}

int main() {
    {
        std::vector<int> ck;
        feed(ck, 0, 40000, 16384, 6);
        ck = apply(ck, kSpacing, kRecent);
        int n = 40000, turns = 0, worst = 0;
        bool within = true, prev_end_kept = true, last_kept = true;
        std::size_t unthinned = ck.size();
        while (n + 700 <= 245760) {
            const int n_prev = n;
            n += 700;
            ++turns;
            feed(ck, n_prev, n, 16384, 6);
            unthinned += 2;
            ck = apply(ck, kSpacing, kRecent);
            worst = std::max(worst, static_cast<int>(ck.size()));
            if (static_cast<int>(ck.size()) > bound(n)) within = false;
            bool has_prev_end = false;
            for (int p : ck) has_prev_end = has_prev_end || p == n_prev;
            if (!has_prev_end) prev_end_kept = false;
            if (ck.back() != n) last_kept = false;
        }
        std::printf("  note  %d turns: kept %zu checkpoints at the end (worst %d, bound %d), a list that is never thinned would hold %zu (%.1f GiB at %.0f MiB each)\n", turns, ck.size(), worst, bound(n), unthinned, unthinned * kCkptMiB / 1024.0, kCkptMiB);
        check("bound: a 293-turn agent chat (40k to 245k tokens) never holds more than 2*(position/spacing)+recent+2 checkpoints", within);
        check("memory: the same chat ends under 3 GiB of checkpoints (a list that is only added to: 66 GiB)", ck.size() * kCkptMiB < 3.0 * 1024.0);
        check("a continuing chat restores its own previous end: that checkpoint survives every turn (no turn re-prefills more than before)", prev_end_kept);
        check("the newest checkpoint (the end, the only one with logits) is always kept", last_kept);
    }

    {
        const int prompts[] = {191866, 194869, 196237, 197538, 198131, 198822, 200498, 201026, 203345, 204791, 206197, 207100};
        std::vector<int> ck;
        int prev = 0;
        for (int n : prompts) {
            feed(ck, prev, n, 16384, 6);
            ck = apply(ck, kSpacing, kRecent);
            prev = n;
        }
        std::printf("  note  the 12 requests: %zu checkpoints kept = %.2f GiB (before: 2 per request on top of the 11 chunk boundaries = 35 = 3.9 GiB)\n", ck.size(), ck.size() * kCkptMiB / 1024.0);
        check("the 12 requests (191,866 to 207,100 tokens) keep at most 26 checkpoints = 2.9 GiB (a list only added to: 35 = 3.9 GiB, +0.23 GiB each request after)", ck.size() <= 26);
    }

    {
        std::vector<int> ck;
        feed(ck, 0, 191866, 16384, 6);
        for (int n = 191866 + 1400; n < 230000; n += 1400) feed(ck, n - 1400, n, 16384, 6);
        ck = apply(ck, kSpacing, kRecent);
        int lattice = 0;
        for (int j = 1; j <= 11; ++j)
            for (int p : ck) lattice += p == j * 16384;
        check("the 11 chunk-boundary checkpoints of the cold prefill (16,384 apart) all survive 27 more turns", lattice == 11);
    }

    {
        Rng r(20261028);
        bool gap_ok = true, subset_ok = true, newest_ok = true, idem_ok = true, bound_ok = true;
        int cases = 0;
        const int spacings[] = {512, 4096, 16384};
        for (int trial = 0; trial < 300; ++trial) {
            const int spacing = spacings[trial % 3];
            const int recent = r.next(1, 8);
            const int len = r.next(0, 120);
            std::vector<int> pos;
            int p = 0;
            for (int i = 0; i < len; ++i) {
                p += r.next(1, i % 7 == 0 ? 20000 : 3000);
                pos.push_back(p);
            }
            const std::vector<bool> keep = ft::thin_checkpoints(pos, spacing, recent);
            const std::vector<int> kept = apply(pos, spacing, recent);
            ++cases;
            for (std::size_t i = 0; i < pos.size(); ++i)
                if (pos.size() - i <= static_cast<std::size_t>(recent) && !keep[i]) newest_ok = false;
            std::size_t j = 0;
            for (std::size_t i = 0; i < pos.size() && j < kept.size(); ++i)
                if (pos[i] == kept[j]) ++j;
            if (j != kept.size()) subset_ok = false;
            std::vector<int> qs = pos;
            qs.push_back(0);
            for (int q : qs) {
                int orig = 0, now = 0;
                for (int x : pos) if (x <= q) orig = x;
                for (int x : kept) if (x <= q) now = x;
                if (orig - now >= spacing) gap_ok = false;
            }
            if (apply(kept, spacing, recent) != kept) idem_ok = false;
            if (!pos.empty() && static_cast<int>(kept.size()) > 2 * (pos.back() / spacing) + std::max(1, recent) + 2) bound_ok = false;
        }
        std::printf("  note  %d random sequences (spacing 512 / 4096 / 16384, recent 1..8, up to 120 checkpoints)\n", cases);
        check("restore cost: for every common prefix the surviving restore point is fewer than `spacing` tokens behind the one that would have been used", gap_ok);
        check("the newest `recent` checkpoints are always kept", newest_ok);
        check("what is kept is an ordered subset of what was there (no checkpoint is invented or moved)", subset_ok);
        check("thinning a thinned list changes nothing (idempotent)", idem_ok);
        check("the number kept is at most 2*(last position/spacing)+recent+2 on any sequence", bound_ok);
    }

    {
        const int lmax = 16384, base_cap = 1024, gen_prompt = 6, family = 18432;
        int worst_a = 0, worst_b = 0, n_at_worst_a = 0, q_at_worst_a = 0;
        const bool spacing_is_family = (kSpacing == 16384);
        const int rungs[] = {8000, 16000, 32000, 40000, 65600, 98000, 131072, 190000, 245504, 262144};
        for (const int align : {8, 64, 256, 512}) {
            std::vector<int> ck;
            int prev = 0;
            for (const int n : rungs) {
                int m = (n - prev + lmax - 1) / lmax;
                int c = ((n - prev) + m - 1) / m;
                c = (c + align - 1) / align * align;
                if (c > n - prev || c <= base_cap) c = base_cap;
                feed(ck, prev, n, c, gen_prompt);
                ck = apply(ck, kSpacing, kRecent);
                for (const int p : ck) {
                    for (const int q : {p - 1, p}) {
                        if (q < 0 || q > n) continue;
                        int now = 0;
                        for (const int x : ck) if (x <= q) now = x;
                        if (q - now > worst_a) { worst_a = q - now; n_at_worst_a = n; q_at_worst_a = q; }
                    }
                }
                prev = n;
            }
        }
        {
            std::vector<int> ck;
            int prev = 0;
            for (const int n : rungs) {
                feed(ck, prev, n, base_cap, gen_prompt);
                ck = apply(ck, kSpacing, kRecent);
                for (const int p : ck) {
                    for (const int q : {p - 1, p}) {
                        if (q < 0 || q > n) continue;
                        int now = 0;
                        for (const int x : ck) if (x <= q) now = x;
                        if (q - now > worst_b) worst_b = q - now;
                    }
                }
                prev = n;
            }
        }
        std::printf("  note  reuse slack on this lane: a loaned single chat restores at most %d tokens short of the shared text (worst at q = %d of a %d-token chat), multi-chat pieces at most %d; the family's number is %d\n",
                    worst_a, q_at_worst_a, n_at_worst_a, worst_b, family);
        check("this lane's checkpoint spacing IS the 16,384 every Flash card's sentence cites (kCkptSpacingDefault)", spacing_is_family);
        check("restore cost, single chat (balanced loaned chunks of at most 16,384): a shared text's end restores at most 16,384 tokens short", spacing_is_family && worst_a <= kSpacing);
        check("restore cost, multi-chat (pieces of 1,024): a shared text's end restores at most 16,384 tokens short", spacing_is_family && worst_b <= kSpacing);
        check("the family's reuse_slack_tokens 18,432 is a bound on this lane on both plans (16,384 measured here, the 2,048 to spare)", worst_a <= family && worst_b <= family);
    }

    {
        const std::vector<int> many = {5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560};
        check("spacing 0 keeps everything (STARLIGHT_FN_CKPT_SPACING=0: the behaviour before)", apply(many, 0, 6).size() == many.size());
        check("two checkpoints are never thinned", apply({10, 20}, 4096, 1).size() == 2);
        check("a window as large as the list keeps everything", apply(many, 4096, 10).size() == many.size());
        check("an empty list stays empty", apply({}, 4096, 6).empty());
    }

    std::printf("%s\n", failures ? "RED" : "GREEN");
    return failures ? 1 : 0;
}
