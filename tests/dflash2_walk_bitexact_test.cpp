#include "runtime/tp2/dflash2_walk.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace walk = starlight::runtime::tp2::walk;

namespace {

constexpr int kBlockP = 8;
constexpr int kTopK   = 16;

float bits_to_f32(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &wide, sizeof(f));
    return f;
}

void oracle_walk(const std::vector<std::int16_t>& h_sc,
                 const std::vector<std::int32_t>& h_ids, int lanes, int max_drafts,
                 std::vector<int>& drafts, std::vector<int>& per_lane) {
    drafts.assign(static_cast<std::size_t>(lanes) * max_drafts, 0);
    per_lane.assign(static_cast<std::size_t>(lanes), 0);
    for (int b = 0; b < lanes; ++b) {
        int predecessor = 0;
        int produced    = 0;
        for (int i = 1; i < kBlockP; ++i) {
            const int col = b * kBlockP + i;
            const std::int16_t* row =
                h_sc.data() + static_cast<std::size_t>(col) * kTopK * kTopK;
            const std::int32_t* ids =
                h_ids.data() + static_cast<std::size_t>(col) * kTopK;
            int best     = 0;
            float best_v = bits_to_f32(
                static_cast<std::uint16_t>(row[predecessor * kTopK]));
            for (int c = 1; c < kTopK; ++c) {
                const float v = bits_to_f32(
                    static_cast<std::uint16_t>(row[predecessor * kTopK + c]));
                if (v > best_v) { best_v = v; best = c; }
            }
            predecessor = best;
            if (produced < max_drafts) {
                drafts[static_cast<std::size_t>(b) * max_drafts + produced] = ids[best];
                ++produced;
            }
        }
        per_lane[static_cast<std::size_t>(b)] = produced;
    }
}

struct OracleTracker {
    bool prev_used       = false;
    std::uint32_t prev_len = 0;
};

std::uint32_t oracle_lookup(const std::vector<std::int32_t>& history,
                            std::vector<int>& drafts, std::uint32_t k,
                            OracleTracker& tracker, std::uint32_t last_accepted,
                            std::uint32_t min_dist, int enter_match, int stay_match,
                            int hot_min, int max_match) {
    const std::uint32_t length = static_cast<std::uint32_t>(history.size());
    if (length <= min_dist + static_cast<std::uint32_t>(enter_match)) {
        tracker.prev_used = false;
        return 0;
    }
    const bool cont     = (tracker.prev_len + last_accepted) == length;
    const bool resolved = cont && tracker.prev_used;
    const bool hot      = resolved && (last_accepted >= static_cast<std::uint32_t>(hot_min));
    const int need      = hot ? stay_match : enter_match;

    int best_m       = 0;
    std::uint32_t best_p = 0;
    const std::uint32_t max_p = length - min_dist;
    for (std::uint32_t p = 1; p <= max_p; ++p) {
        if (history[p - 1] != history[length - 1]) { continue; }
        int m = 1;
        while (m < max_match && (p - 1 >= static_cast<std::uint32_t>(m)) &&
               history[p - 1 - static_cast<std::uint32_t>(m)] ==
                   history[length - 1 - static_cast<std::uint32_t>(m)]) {
            ++m;
        }
        if (m >= need && (m > best_m || (m == best_m && p > best_p))) {
            best_m = m;
            best_p = p;
        }
    }
    if (best_m >= need && best_p > 0) {
        const std::uint32_t clen = std::min<std::uint32_t>(length - best_p, k);
        for (std::uint32_t i = 0; i < clen; ++i) {
            drafts[i] = static_cast<int>(history[best_p + i]);
        }
        tracker.prev_used = true;
        tracker.prev_len  = length;
        return clen;
    }
    if (best_m > 0) {  }
    tracker.prev_used = false;
    tracker.prev_len  = length;
    return 0;
}

std::uint32_t sim_device_lookup(const std::vector<std::int32_t>& history,
                                std::vector<std::int32_t>& drafts,
                                const walk::LookupParams& par,
                                walk::LookupTracker& tracker,
                                std::uint32_t last_accepted, int threads,
                                const std::vector<std::uint32_t>& order) {
    const std::uint32_t length = static_cast<std::uint32_t>(history.size());
    if (length <= par.min_dist + par.enter_match) {
        tracker.prev_used = 0;
        return 0;
    }
    const std::uint32_t need = walk::lookup_need(par, tracker, length, last_accepted);
    std::vector<int> best_m(static_cast<std::size_t>(threads), 0);
    std::vector<std::uint32_t> best_p(static_cast<std::size_t>(threads), 0);
    const std::uint32_t max_p = length - par.min_dist;
    for (std::uint32_t pos = 1; pos <= max_p; ++pos) {
        const std::uint32_t p = order.empty() ? pos : order[pos - 1];
        const int t = static_cast<int>(pos % static_cast<std::uint32_t>(threads));
        if (history[p - 1] != history[length - 1]) { continue; }
        const int m = walk::lookup_match_len(history.data(), length, p, par.max_match);
        if (m >= static_cast<int>(need) &&
            walk::lookup_beats(m, p, best_m[t], best_p[t])) {
            best_m[t] = m;
            best_p[t] = p;
        }
    }
    for (int stride = threads / 2; stride > 0; stride >>= 1) {
        for (int t = 0; t < stride; ++t) {
            if (walk::lookup_beats(best_m[t + stride], best_p[t + stride], best_m[t],
                                   best_p[t])) {
                best_m[t] = best_m[t + stride];
                best_p[t] = best_p[t + stride];
            }
        }
    }
    return static_cast<std::uint32_t>(walk::lookup_resolve(
        history.data(), length, par, tracker, need, best_m[0], best_p[0], drafts.data()));
}

std::uint32_t g_checked = 0;

void require(bool ok, const char* what, std::uint64_t case_id) {
    ++g_checked;
    if (!ok) {
        std::fprintf(stderr, "FAIL case %llu: %s\n",
                     static_cast<unsigned long long>(case_id), what);
        std::exit(1);
    }
}

void walk_case(std::mt19937_64& rng, std::uint64_t case_id, bool tie_storm) {
    const int lanes = 1 + static_cast<int>(rng() % 2);
    const int k     = 1 + static_cast<int>(rng() % 7);
    const int cols  = kBlockP * lanes;
    const std::size_t n_sc = static_cast<std::size_t>(cols) * kTopK * kTopK;

    std::vector<std::uint16_t> sc_bits(n_sc);
    std::vector<std::int16_t> sc_bits_i16(n_sc);
    std::vector<std::int32_t> ids(static_cast<std::size_t>(cols) * kTopK);
    std::uniform_int_distribution<int> bit16(0, 0xFFFF);
    for (std::size_t i = 0; i < n_sc; ++i) {
        std::uint16_t b = static_cast<std::uint16_t>(bit16(rng));
        if (tie_storm) {
            const int mode = static_cast<int>(rng() % 3);
            if (mode == 0) {
                b = 0x3F80;
            } else if (mode == 1) {
                b = static_cast<std::uint16_t>(0x3800 + (rng() % 64));
            }
        }
        sc_bits[i]     = b;
        sc_bits_i16[i] = static_cast<std::int16_t>(b);
    }
    if (tie_storm) {
        for (std::size_t col = 0; col < static_cast<std::size_t>(cols); ++col) {
            for (int rep = 0; rep < 4; ++rep) {
                const std::size_t row = static_cast<std::size_t>(rng() % kTopK);
                const std::size_t dst = static_cast<std::size_t>(rng() % kTopK);
                const std::size_t src =
                    col * kTopK * kTopK + row * kTopK + static_cast<std::size_t>(rng() % kTopK);
                const std::size_t dsti = col * kTopK * kTopK + row * kTopK + dst;
                sc_bits[dsti]         = sc_bits[src];
                sc_bits_i16[dsti]     = sc_bits_i16[src];
            }
        }
    }
    for (auto& id : ids) { id = static_cast<std::int32_t>(rng() % 248320); }

    std::vector<int> d1, d2, pl1, pl2;
    oracle_walk(sc_bits_i16, ids, lanes, k, d1, pl1);
    std::vector<std::int32_t> d2w(static_cast<std::size_t>(lanes) * k, 0);
    std::vector<std::int32_t> pl2w(static_cast<std::size_t>(lanes), 0);
    for (int b = 0; b < lanes; ++b) {
        pl2w[static_cast<std::size_t>(b)] = walk::walk_lane(
            sc_bits.data(), ids.data(), b * kBlockP, kBlockP - 1, kTopK, k,
            d2w.data() + static_cast<std::size_t>(b) * k);
    }
    d2.assign(d2w.begin(), d2w.end());
    pl2.assign(pl2w.begin(), pl2w.end());

    require(d1 == d2, "walk drafts diverge", case_id);
    require(pl1 == pl2, "walk produced diverges", case_id);

    if (tie_storm) {
        std::vector<std::uint16_t> flat(n_sc, 0x3F80);
        std::vector<std::int16_t> flat_i16(n_sc, 0x3F80);
        std::vector<int> fe_d1, fe_pl1, fe_d2, fe_pl2;
        oracle_walk(flat_i16, ids, lanes, k, fe_d1, fe_pl1);
        std::vector<std::int32_t> fe_d2w(static_cast<std::size_t>(lanes) * k, 0);
        for (int b = 0; b < lanes; ++b) {
            walk::walk_lane(flat.data(), ids.data(), b * kBlockP, kBlockP - 1, kTopK, k,
                            fe_d2w.data() + static_cast<std::size_t>(b) * k);
        }
        fe_d2.assign(fe_d2w.begin(), fe_d2w.end());
        require(fe_d1 == fe_d2, "all-equal tie walk diverges", case_id);
        for (int b = 0; b < lanes; ++b) {
            for (int i = 0; i < k; ++i) {
                const std::size_t col = static_cast<std::size_t>(b * kBlockP + 1 + i);
                require(fe_d2[static_cast<std::size_t>(b) * k + static_cast<std::size_t>(i)] ==
                            ids[col * kTopK],
                        "all-equal tie must take slot 0", case_id);
            }
        }
    }
}

walk::LookupParams random_params(std::mt19937_64& rng) {
    walk::LookupParams p{};
    p.min_dist    = 1 + static_cast<std::uint32_t>(rng() % 8);
    p.enter_match = 1 + static_cast<std::uint32_t>(rng() % 4);
    p.stay_match  = 1 + static_cast<std::uint32_t>(rng() % p.enter_match + 1);
    p.hot_min     = static_cast<std::uint32_t>(rng() % 3);
    p.max_match   = 2 + static_cast<std::uint32_t>(rng() % 6);
    p.k           = 1 + static_cast<std::uint32_t>(rng() % 7);
    return p;
}

void lookup_case(std::mt19937_64& rng, std::uint64_t case_id, int rounds) {
    const walk::LookupParams par = random_params(rng);
    const std::uint32_t length = par.min_dist + par.enter_match +
                                 static_cast<std::uint32_t>(rng() % 400);
    std::vector<std::int32_t> history(static_cast<std::size_t>(length));
    const std::int32_t alphabet = 4 + static_cast<std::int32_t>(rng() % 12);
    for (auto& t : history) { t = static_cast<std::int32_t>(rng() % static_cast<std::uint32_t>(alphabet)); }
    const std::size_t suffix_len = 3 + static_cast<std::size_t>(rng() % 10);
    for (std::size_t i = 0; i < suffix_len && i < history.size(); ++i) {
        history[history.size() - 1 - i] = 1000 + static_cast<std::int32_t>(i);
        if (history.size() >= 2 * suffix_len + 8) {
            history[history.size() - 1 - i - suffix_len - 4] =
                1000 + static_cast<std::int32_t>(i);
        }
    }

    OracleTracker o_tr{};
    walk::LookupTracker w_tr{0, 0};
    walk::LookupTracker s_tr{0, 0};
    for (int r = 0; r < rounds; ++r) {
        const std::uint32_t len = static_cast<std::uint32_t>(history.size());
        const std::uint32_t last_acc = static_cast<std::uint32_t>(rng() % 9);
        std::vector<int> base(static_cast<std::size_t>(par.k), -1);
        std::vector<int> o_drafts = base;
        const std::uint32_t o_count = oracle_lookup(history, o_drafts, par.k, o_tr,
                                                    last_acc, par.min_dist,
                                                    static_cast<int>(par.enter_match),
                                                    static_cast<int>(par.stay_match),
                                                    static_cast<int>(par.hot_min),
                                                    static_cast<int>(par.max_match));

        std::vector<std::int32_t> w_drafts(static_cast<std::size_t>(par.k), -1);
        const int w_count = walk::lookup_walk(history.data(), len, par, w_tr,
                                              last_acc, w_drafts.data());

        std::vector<std::int32_t> s_drafts(static_cast<std::size_t>(par.k), -1);
        std::vector<std::uint32_t> order;
        if (case_id % 3 == 0) {
            for (std::uint32_t p = 1; p <= len - par.min_dist; ++p) { order.push_back(p); }
            std::shuffle(order.begin(), order.end(), rng);
        }
    const int threads = 1 << static_cast<int>(case_id % 4);
    const std::uint32_t s_count = sim_device_lookup(history, s_drafts, par, s_tr,
                                                    last_acc, threads, order);

        require(o_count == static_cast<std::uint32_t>(w_count), "lookup count vs oracle",
                case_id * 1000 + static_cast<std::uint64_t>(r));
        require(o_count == s_count, "lookup count vs device-sim",
                case_id * 1000 + static_cast<std::uint64_t>(r));
        for (std::uint32_t i = 0; i < par.k; ++i) {
            const int ov = i < o_count ? o_drafts[i] : -1;
            require(static_cast<int>(w_drafts[i]) == ov, "lookup drafts vs oracle",
                    case_id * 1000 + static_cast<std::uint64_t>(r));
            require(static_cast<int>(s_drafts[i]) == ov, "lookup drafts vs device-sim",
                    case_id * 1000 + static_cast<std::uint64_t>(r));
        }
        require(w_tr.prev_used == (o_tr.prev_used ? 1u : 0u), "tracker prev_used",
                case_id * 1000 + static_cast<std::uint64_t>(r));
        require(s_tr.prev_used == (o_tr.prev_used ? 1u : 0u), "sim tracker prev_used",
                case_id * 1000 + static_cast<std::uint64_t>(r));
        require(w_tr.prev_len == o_tr.prev_len, "tracker prev_len",
                case_id * 1000 + static_cast<std::uint64_t>(r));
        require(s_tr.prev_len == o_tr.prev_len, "sim tracker prev_len",
                case_id * 1000 + static_cast<std::uint64_t>(r));

        history.push_back(static_cast<std::int32_t>(rng() %
                                                    static_cast<std::uint32_t>(alphabet)));
        if (history.size() > 2400) { history.erase(history.begin()); }
    }
}

}

int main() {
    std::mt19937_64 rng(0xD2C0DE5);
    constexpr std::uint64_t kWarmCases = 100000;
    constexpr std::uint64_t kTieCases  = 20000;
    for (std::uint64_t c = 0; c < kWarmCases; ++c) { walk_case(rng, c, false); }
    for (std::uint64_t c = 0; c < kTieCases; ++c) { walk_case(rng, (1ull << 20) + c, true); }
    std::uint64_t lookup_rounds = 0;
    for (std::uint64_t c = 0; c < 100000; ++c) {
        const int rounds = 1 + static_cast<int>(c % 3);
        lookup_case(rng, c, rounds);
        lookup_rounds += static_cast<std::uint64_t>(rounds);
    }
    std::printf(
        "dflash2_walk_bitexact: PASS — %llu walk cases (incl %llu tie storms), "
        "%llu lookup rounds, %llu checks, all byte-identical\n",
        static_cast<unsigned long long>(kWarmCases + kTieCases),
        static_cast<unsigned long long>(kTieCases),
        static_cast<unsigned long long>(lookup_rounds),
        static_cast<unsigned long long>(g_checked));
    return 0;
}
