#include "core/multi_gpu/argmax_r1.h"
#include "core/multi_gpu/argmax_reduce.h"
#include "core/multi_gpu/argmax_routing.h"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

using namespace starlight::multi_gpu;

static int g_fails = 0;
static void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fails;
}
template <class F>
static bool throws_named(F&& f, const char* needle) {
    try { f(); } catch (const std::exception& e) {
        return std::string(e.what()).find(needle) != std::string::npos;
    } catch (...) { return false; }
    return false;
}

struct Xor {
    std::uint64_t s;
    explicit Xor(std::uint64_t seed) : s(seed * 6364136223846793005ull + 1442695040888963407ull) {}
    float operator()() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        const float u = static_cast<float>(s % 1000000) / 1000000.0f;
        return (u - 0.5f) * 60.0f;
    }
};

static ArgmaxChampion reference_full_argmax(const std::vector<float>& v) {
    ArgmaxChampion c;
    c.val = v[0]; c.tok = 0;
    for (std::size_t i = 1; i < v.size(); ++i) {
        if (v[i] > c.val) { c.val = v[i]; c.tok = static_cast<int>(i); }
    }
    float s = 0.0f;
    for (float x : v) s += std::exp(x - c.val);
    c.sumexp = s;
    return c;
}

static int run_r1(const std::vector<float>& full, int world, const int* remap) {
    const int n_rows = static_cast<int>(full.size()) / world;
    std::vector<ArgmaxChampion> gathered(static_cast<std::size_t>(world));
    for (int r = 0; r < world; ++r) {
        gathered[r] = r1_shard_champion(full.data() + static_cast<std::size_t>(r) * n_rows,
                                        n_rows, r);
    }
    std::vector<ArgmaxChampion> buf(static_cast<std::size_t>(kR1MaxWorld));
    for (int r = 0; r < world; ++r) buf[r1_gather_index(1, r, 0)] = gathered[r];
    ArgmaxChampion c[kR1MaxWorld];
    for (int r = 0; r < world; ++r) c[r] = buf[r1_gather_index(1, r, 0)];
    const ArgmaxChampion w = reduce_champions(c, static_cast<std::size_t>(world));
    return remap ? remap[w.tok] : w.tok;
}

int main() {
    for (int world : {2, 3, 4, 5, 7, 8}) {
        int mism = 0, trials = 400;
        for (int trial = 0; trial < trials; ++trial) {
            Xor g(trial * 31 + world);
            const int n_rows = 128;
            std::vector<float> full(static_cast<std::size_t>(n_rows) * world);
            for (auto& x : full) x = g();
            if (trial % 7 == 3) {
                const float m = full[0];
                for (int r = 0; r < world; ++r) full[static_cast<std::size_t>(r) * n_rows] = m;
            }
            if (trial % 11 == 5) {
                for (auto& x : full) x = 1.5f;
            }
            const int got = run_r1(full, world, nullptr);
            const int want = reference_full_argmax(full).tok;
            if (got != want) ++mism;
        }
        check(mism == 0, "W=" + std::to_string(world) + ": allgather->reduce == full-row-set argmax"
                         " (400 trials incl. exact-tie + all-equal)");
    }

    {
        Xor g(7);
        std::vector<float> full(256);
        for (auto& x : full) x = g();
        const auto c0 = r1_shard_champion(full.data(), 128, 0);
        const auto c1 = r1_shard_champion(full.data() + 128, 128, 1);
        const int best_lit = (c1.val > c0.val || (c1.val == c0.val && c1.tok < c0.tok))
                                 ? c1.tok : c0.tok;
        const ArgmaxChampion cs[2] = {c0, c1};
        check(reduce_champions(cs, 2).tok == best_lit,
              "W=2 reduce == the ring's LITERAL comparator expression (refactor cannot drift)");
        const float M = (c0.val > c1.val) ? c0.val : c1.val;
        const float S = c0.sumexp * std::exp(c0.val - M) + c1.sumexp * std::exp(c1.val - M);
        const float conf_hdr = champion_softmax_conf(cs, 2);
        check(std::fabs(conf_hdr - 1.0f / S) <= 1e-5f * (1.0f / S),
              "W=2 conf == the ring's fixed-combine value (ascending world order both)");
    }

    {
        const int n_rows = 128, world = 4;
        std::vector<float> full(static_cast<std::size_t>(n_rows) * world, -10.0f);
        full[5] = 7.0f;
        full[n_rows + 3] = 7.0f;
        std::vector<int> perm(full.size());
        for (std::size_t i = 0; i < perm.size(); ++i) perm[i] = static_cast<int>(i);
        perm[5] = 900; perm[131] = 100;
        const int got = run_r1(full, world, perm.data());
        check(got == perm[5],
              "remap-LAST reproduces perm[full-argmax] on a cross-shard EXACT TIE (global 5 < 131"
              " decides, then remap)");
        ArgmaxChampion c[4];
        for (int r = 0; r < world; ++r)
            c[r] = r1_shard_champion(full.data() + static_cast<std::size_t>(r) * n_rows, n_rows, r);
        for (auto& ch : c) ch.tok = perm[static_cast<std::size_t>(ch.tok)];
        const int wrong = reduce_champions(c, world).tok;
        check(wrong == perm[131],
              "POSITIVE CONTROL — remap-BEFORE-reduce picks the FLIPPED tie (perm[131]=100 beats"
              " perm[5]=900): the arm now CAN condemn the §4 class; vacuity self-caught at first run");
    }

    {
        check(sizeof(ArgmaxChampion) == 12, "wire = 12 B ArgmaxChampion (pad is ring-parity-only;"
                                            " R1 must never stride by 16)");
        check(r1_send_bytes(kR1MaxTokens) == 384 && r1_recv_bytes(kR1MaxTokens, kR1MaxWorld) == 3072,
              "send/recv extents derived from sizeof (cell literals are EXPECTATIONS, code never"
              " carries them) — 32 tok: 384 B/rank, staging 3072 B");
        bool distinct = true; std::vector<char> seen(16 * 8, 0);
        for (int r = 0; r < 8; ++r)
            for (std::size_t t = 0; t < 16; ++t) {
                const std::size_t i = r1_gather_index(16, r, t);
                if (i >= seen.size() || seen[i]) distinct = false;
                seen[i] = 1;
            }
        check(distinct, "r1_gather_index(T=16,r,t) is bijective onto the fixed recv staging (no"
                        " two ranks' champions share a slot; GATE-3 class dead in the wire math)");
    }

    {
        check(argmax_route(2, true, false) == ArgmaxRoute::Ring, "w=2 + ring -> Ring");
        check(argmax_route(2, true, true) == ArgmaxRoute::Ring, "w=2 + ring (+hypothetical r1) ->"
              " Ring FIRST: the guarded return means world=2 can NEVER route into R1");
        check(argmax_route(4, false, true) == ArgmaxRoute::Rccl, "w=4 no-ring staged -> Rccl (ARM 6"
              " future, now fact)");
        check(argmax_route(4, false, false) == ArgmaxRoute::Refuse, "w=4 HALF-WIRED -> Refuse: the"
              " widen does not smuggle an unconditional fall-through (the :350 class, predicate half)");
        check(argmax_route(1, false, true) == ArgmaxRoute::Refuse, "w=1 -> Refuse (belt; no modulo"
              " arithmetic anywhere near this)");
        check(throws_named([&]{ require_argmax_transport(4, false); }, "world=4"),
              "require_argmax_transport(4,false) still THROWS naming the world (refusal-not-guess)");
    }

    {
        require_r1_shape(4, 16, 4096);
        check(throws_named([]{ require_r1_shape(9, 16, 4096); }, "outside [2,8]"), "world=9 named"
              " (needle was 'kR1MaxWorld' at first run — the MESSAGE names the interval, not the"
              " constant; expectation fixed to the message's own words, refusal itself correct)");
        check(throws_named([]{ require_r1_shape(1, 16, 4096); }, "world=1"), "world=1 named");
        check(throws_named([]{ require_r1_shape(4, 33, 4096); }, "kR1MaxTokens"), "T=33 named");
        check(throws_named([]{ require_r1_shape(4, 0, 4096); }, "T=0"), "T=0 named");
        check(throws_named([]{ require_r1_shape(4, 16, 0); }, "rows"), "n_rows=0 named");
    }

    {
        check(throws_named([]{ r1_conf_at(nullptr, 3, 4); }, "NO R1 TRANSPORT"),
              "null conf ring THROWS naming itself — an absent transport never impersonates the"
              " no-data sentinel");
        float ring[kR1ConfSlots];
        for (std::size_t i = 0; i < kR1ConfSlots; ++i) ring[i] = 0.0f;
        check(r1_conf_at(ring, 0, 4) == 0.0f, "sentinel preserved: unwritten slot reads 0.0f"
              " (W5's fail-closed no-data meaning, unchanged by R1)");
        ring[(7 + kR1ConfSlots) % kR1ConfSlots] = 0.25f;
        check(r1_conf_at(ring, 7 + kR1ConfSlots, 4) == 0.25f, "step%32 slot indexing mirrors the"
              " ring's conf_at arithmetic EXACTLY (armed_base logic transport-agnostic)");
    }

    {
        Xor g(9);
        std::vector<float> full(4 * 128, 1.5f);
        ArgmaxChampion c[4];
        for (int r = 0; r < 4; ++r)
            c[r] = r1_shard_champion(full.data() + static_cast<std::size_t>(r) * 128, 128, r);
        int mutated_winner = c[0].tok;
        for (int r = 1; r < 4; ++r) if (c[r].tok > mutated_winner) mutated_winner = c[r].tok;
        check(mutated_winner != reduce_champions(c, 4).tok && mutated_winner == 384,
              "FALSIFIER a: tie-to-HIGH would choose tok=384 (shard 3, 3*128), not the rule's"
              " tok=0 — the tie arm in family 1 CAN fail, its green is observed not assumed"
              " (first run expected 510: my arithmetic error, 4x128 tops at 384+127 not 511)");
        std::vector<float> f2(4 * 128);
        Xor g2(77);
        for (auto& x : f2) x = g2();
        f2[3 * 128 + 5] = 1e20f;
        ArgmaxChampion all4[4];
        for (int r = 0; r < 4; ++r)
            all4[r] = r1_shard_champion(f2.data() + static_cast<std::size_t>(r) * 128, 128, r);
        const int with3 = reduce_champions(all4, 3).tok;
        check(with3 != reference_full_argmax(f2).tok && all4[3].tok == reference_full_argmax(f2).tok,
              "FALSIFIER b: dropping a shard CHANGES the answer — 'every rank reduces the FULL"
              " row set' is a load-bearing claim this cell can actually condemn");
    }

    if (g_fails) {
        std::printf("tp_argmax_r1_host: %d FAILURE(S) — RED\n", g_fails);
        return 1;
    }
    std::printf("PASS: tp_argmax_r1_host (shape laws, determinism-equality, coordinate control,"
                " route table, guards, conf law, 2 falsifiers — all arms)\n");
    return 0;
}
