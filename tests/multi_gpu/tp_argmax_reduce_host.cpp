#include <cmath>
#include <cstddef>
#include <iostream>
#include <vector>

#include "core/multi_gpu/argmax_reduce.h"

using starlight::multi_gpu::ArgmaxChampion;
using starlight::multi_gpu::champion_beats;
using starlight::multi_gpu::champion_softmax_conf;
using starlight::multi_gpu::reduce_champions;

namespace {

int g_failures = 0;
void check(bool ok, const char* what) {
    std::cout << (ok ? "ok   " : "FAIL ") << what << "\n";
    if (!ok) ++g_failures;
}

std::vector<ArgmaxChampion> four_rank_row() {
    return {
        {0.5f,   5, 100.0f},
        {3.0f, 130,  80.0f},
        {2.0f, 145,  60.0f},
        {1.0f, 250,  40.0f},
    };
}

}

int main() {
    const auto c = four_rank_row();
    check(reduce_champions(c.data(), c.size()).tok == 130, "4-rank row reduces to the global winner (tok=130)");
    check(reduce_champions(c.data(), c.size()).val == 3.0f, "the winner carries its value, not a default");

    {
        const ArgmaxChampion only_own[1] = {c[0]};
        check(reduce_champions(only_own, 1).tok != reduce_champions(c.data(), c.size()).tok,
              "FALSIFIER: reducing a partial champion set yields a DIFFERENT token (cell can tell total from partial)");
        const ArgmaxChampion missing_leader[3] = {c[0], c[2], c[3]};
        check(reduce_champions(missing_leader, 3).tok == 145,
              "a missing leader degrades to the next champion, visibly (145) — not silently to the right answer");
        const ArgmaxChampion shards[2][2] = {{c[0], c[1]}, {c[2], c[3]}};
        check(reduce_champions(shards[0], 2).tok != reduce_champions(shards[1], 2).tok,
              "two half-and-half splits disagree (130 vs 145) — this is the exact silent split R1 must not produce");
    }

    {
        const auto full = reduce_champions(c.data(), c.size()).tok;
        bool all_same = true;
        for (std::size_t rot = 0; rot < c.size(); ++rot) {
            std::vector<ArgmaxChampion> r(c.size());
            for (std::size_t i = 0; i < c.size(); ++i) r[i] = c[(i + rot) % c.size()];
            if (reduce_champions(r.data(), r.size()).tok != full) all_same = false;
        }
        std::vector<ArgmaxChampion> rev(c.rbegin(), c.rend());
        if (reduce_champions(rev.data(), rev.size()).tok != full) all_same = false;
        check(all_same, "winner is invariant under every rotation and the reversal (total order, so W-way reduce is legal)");
    }

    {
        const ArgmaxChampion tie[3] = {{2.0f, 77, 1.f}, {2.0f, 12, 1.f}, {2.0f, 90, 1.f}};
        check(reduce_champions(tie, 3).tok == 12, "exact value tie -> LOWEST global token id wins");
        check(champion_beats({2.f, 12, 0.f}, {2.f, 77, 0.f}), "beats() agrees: (2.0,12) beats (2.0,77)");
        check(!champion_beats({2.f, 77, 0.f}, {2.f, 12, 0.f}), "and not the reverse (asymmetry is real, not both-false)");
        check(!champion_beats({2.f, 12, 0.f}, {2.f, 12, 0.f}), "a champion does not beat itself (irreflexive)");
        const ArgmaxChampion me{1.f, 5, 1.f}, peer{1.f, 3, 1.f};
        const int ring_expr = (peer.val > me.val || (peer.val == me.val && peer.tok < me.tok)) ? peer.tok : me.tok;
        const int refactored = champion_beats(peer, me) ? peer.tok : me.tok;
        check(ring_expr == refactored && refactored == 3,
              "the refactored call reproduces the ring's literal expression on the same inputs");
    }

    {
        const float M = 3.0f;
        const double S = std::exp(0.5 - M) * 100.0 + std::exp(3.0 - M) * 80.0 +
                         std::exp(2.0 - M) * 60.0 + std::exp(1.0 - M) * 40.0;
        const float got = champion_softmax_conf(c.data(), c.size());
        check(std::fabs(got - 1.0 / S) < 1e-5 * (1.0 / S), "W-rank conf equals the hand-computed full-vocab softmax");
        const double S_local = std::exp(0.0) * 100.0 + std::exp(0.0) * 80.0 +
                               std::exp(-1.0) * 60.0 + std::exp(-2.0) * 40.0;
        check(std::fabs(got - 1.0f / S_local) > 1e-3f, "conf is NOT the per-shard-local-max value (global shift is load-bearing)");
        const ArgmaxChampion zeroed[2] = {{1.f, 5, 0.f}, {2.f, 6, 0.f}};
        check(champion_softmax_conf(zeroed, 2) == 0.0f, "degenerate row (all sumexp 0) returns 0, not a guess");
    }

    {
        const ArgmaxChampion w2[2] = {{4.f, 9, 2.f}, {4.f, 4, 8.f}};
        const ArgmaxChampion w2r[2] = {w2[1], w2[0]};
        check(reduce_champions(w2, 2).tok == reduce_champions(w2r, 2).tok,
              "world=2 reduce is order-independent (identical tokens either way)");
        check(reduce_champions(w2, 2).tok == 4, "world=2 tie picks 4 over 9 (lowest id)");
        check(reduce_champions(c.data(), 1).tok == c[0].tok, "n=1 reduce is the identity (single-rank degenerate)");
    }

    std::cout << (g_failures == 0 ? "PASS" : "FAIL") << ": tp_argmax_reduce_host (" << g_failures << ")\n";
    return g_failures == 0 ? 0 : 1;
}
