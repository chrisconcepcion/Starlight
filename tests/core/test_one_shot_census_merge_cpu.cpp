#include "core/multi_gpu/one_shot_census_merge.h"

#include <cstdio>

using namespace starlight::multi_gpu;
namespace {

int failures = 0;
void check(const char* name, bool cond) {
    std::printf("  [%s] %s\n", cond ? "PASS" : "FAIL", name);
    if (!cond) ++failures;
}

int served_winner_tok(CensusCand my_win, CensusCand peer_win) {
    return (peer_win.val > my_win.val || (peer_win.val == my_win.val && peer_win.tok < my_win.tok))
               ? peer_win.tok
               : my_win.tok;
}

struct Row {
    CensusCand my_w, my_r, pw_w, pw_r;
    int want_chosen, want_rival;
    const char* why;
};

}

int main() {
    const Row rows[] = {
        {{10.f, 7}, {9.f, 8}, {9.5f, 130000}, {8.f, 130001}, 7, 130000,
         "peer shard-winner outranks my local rival -> rival is cross-shard, not my #2"},
        {{5.f, 3}, {1.f, 4}, {5.f, 124165}, {2.f, 124166}, 3, 124165,
         "cross-half EXACT tie: chosen=lower id, rival=the other 5.0 (gap-0 fork visible)"},
        {{4.f, 100}, {3.9f, 101}, {6.f, 124200}, {5.f, 124201}, 124200, 124201,
         "peer takes top AND its local rival outclasses my demoted winner"},
        {{10.f, 7}, {9.9f, 9}, {5.f, 124001}, {4.f, 124002}, 7, 9,
         "my local rival beats peer shard-winner -> rival stays intra-shard legitimately"},
        {{7.f, 101}, {-1e30f, -1}, {7.f, 9}, {-1e30f, -1}, 9, 101,
         "value tie x2 with empty sentinel rivals skipped on both shards"},
        {{1.f, 42}, {1.f, 42}, {-1e30f, -1}, {-1e30f, -1}, 42, 42,
         "degenerate: all candidates = chosen -> rival=chosen fallback (never -1 leaks)"},
    };

    bool p1 = true, p2 = true, p3 = true;
    for (const auto& r : rows) {
        const CensusRow got = merge_census(r.my_w, r.my_r, r.pw_w, r.pw_r);
        if (got.chosen_tok != r.want_chosen || got.rival_tok != r.want_rival) {
            p2 = false;
            std::printf("    row MISMATCH (%s): got=(%d,%.4g|%d,%.4g) want_chosen=%d "
                        "want_rival=%d\n",
                        r.why, got.chosen_tok, got.chosen_val, got.rival_tok, got.rival_val,
                        r.want_chosen, r.want_rival);
        }
        if (r.my_w.tok >= 0 && r.pw_w.tok >= 0 && got.chosen_tok != served_winner_tok(r.my_w, r.pw_w)) {
            p1 = false;
            std::printf("    ANTI-DRIFT VIOLATION (%s): census chosen=%d served=%d\n", r.why,
                        got.chosen_tok, served_winner_tok(r.my_w, r.pw_w));
        }
        const CensusRow sw = merge_census(r.pw_w, r.pw_r, r.my_w, r.my_r);
        if (sw.chosen_tok != got.chosen_tok || sw.rival_tok != got.rival_tok ||
            sw.chosen_val != got.chosen_val || sw.rival_val != got.rival_val) {
            p3 = false;
            std::printf("    SYMMETRY VIOLATION (%s)\n", r.why);
        }
    }
    check("P2 rival-merge 6-row mutation table (constants/sign-flips/winner-only paste die)",
          p2);
    check("P1 anti-drift: census chosen == shipping comparator on every row", p1);
    check("P3 both-ranks identity: merge(a,b) == merge(b,a) field-for-field", p3);

    {
        CensusCand f{0.f, -1}, s{0.f, -1};
        census_take2(f, s, CensusCand{0.f, -1});
        check("take2 skips empty sentinels (first stays empty)", f.tok == -1 && s.tok == -1);
        census_take2(f, s, CensusCand{2.f, 5});
        census_take2(f, s, CensusCand{2.f, 5});
        check("take2 idempotent on duplicate rows (no self-rival)",
              f.tok == 5 && s.tok == -1);
        census_take2(f, s, CensusCand{2.f, 1});
        check("equal-value fold: LOWER id is promoted to first, old first demotes to rival",
              f.tok == 1 && s.tok == 5);
    }

    std::printf("RIVAL-LEG MERGE BATTERY: %s (%d failures)\n",
                failures == 0 ? "PASS" : "FAIL — the census pair is dead or lying", failures);
    return failures == 0 ? 0 : 1;
}
