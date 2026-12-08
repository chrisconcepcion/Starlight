#include <cmath>
#include <cstdio>
#include <functional>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "sampler.h"

using starlight::flash_next::SamplerOptions;
using starlight::flash_next::sample_next;
using starlight::flash_next::sample_from_ranked_c;
using starlight::flash_next::sample_from_ranked_g;
using starlight::flash_next::sample_from_ranked_u;
using starlight::flash_next::unit_uniform;

namespace {

int failures = 0;
void check(const std::string& name, bool ok) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++failures;
}

int legacy_sample(const std::vector<float>& logits, int valid_below, const std::function<bool(int)>& valid, float temperature, int top_k, float top_p,
                  std::uint64_t seed, std::mt19937_64& rng_, bool& rng_seeded_) {
    const int n = std::min<int>(valid_below, static_cast<int>(logits.size()));
    if (temperature <= 0.f) {
        int best = -1;
        for (int i = 0; i < n; ++i)
            if (valid(i) && (best < 0 || logits[i] > logits[best])) best = i;
        return best;
    }
    if (!rng_seeded_) {
        rng_.seed(seed);
        rng_seeded_ = true;
    }
    std::vector<int> idx;
    idx.reserve(n);
    for (int i = 0; i < n; ++i)
        if (valid(i)) idx.push_back(i);
    const int k = top_k > 0 ? std::min<int>(top_k, static_cast<int>(idx.size())) : static_cast<int>(idx.size());
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return logits[a] > logits[b]; });
    idx.resize(k);
    std::vector<double> p(k);
    const double mx = logits[idx[0]];
    double sum = 0;
    for (int j = 0; j < k; ++j) {
        p[j] = std::exp((static_cast<double>(logits[idx[j]]) - mx) / temperature);
        sum += p[j];
    }
    double cum = 0;
    int keep = k;
    for (int j = 0; j < k; ++j) {
        cum += p[j] / sum;
        if (cum >= top_p) {
            keep = j + 1;
            break;
        }
    }
    double s2 = 0;
    for (int j = 0; j < keep; ++j) s2 += p[j];
    double r = std::uniform_real_distribution<double>(0.0, s2)(rng_);
    for (int j = 0; j < keep; ++j) {
        r -= p[j];
        if (r <= 0) return idx[j];
    }
    return idx[keep - 1];
}

const auto all_valid = [](int) { return true; };

int draw(const std::vector<float>& lg, SamplerOptions o, int valid_below = 1 << 30) {
    std::mt19937_64 rng{1};
    bool seeded = false;
    return sample_next(lg, valid_below, all_valid, o, rng, seeded);
}

SamplerOptions stoch(float t, int k, float p, std::uint64_t seed = 7) {
    SamplerOptions o;
    o.temperature = t;
    o.top_k = k;
    o.top_p = p;
    o.seed = seed;
    return o;
}


struct Cand {
    std::vector<int> ids;
    std::vector<float> lg;
};
std::map<int, double> kept_dist(const Cand& c, float temperature, float top_p) {
    std::vector<double> w;
    double sum = 0;
    for (float v : c.lg) {
        w.push_back(std::exp((double(v) - double(c.lg[0])) / temperature));
        sum += w.back();
    }
    double cum = 0;
    size_t keep = w.size();
    for (size_t j = 0; j < w.size(); ++j) {
        cum += w[j] / sum;
        if (cum >= top_p) {
            keep = j + 1;
            break;
        }
    }
    double s2 = 0;
    for (size_t j = 0; j < keep; ++j) s2 += w[j];
    std::map<int, double> d;
    for (size_t j = 0; j < keep; ++j) d[c.ids[j]] = w[j] / s2;
    return d;
}
double analytic_race_match(const std::map<int, double>& P, const std::map<int, double>& Q) {
    std::set<int> all;
    for (auto& [i, v] : P) all.insert(i);
    for (auto& [i, v] : Q) all.insert(i);
    double tot = 0;
    for (auto& [x, px] : P) {
        auto it = Q.find(x);
        if (it == Q.end()) continue;
        double s = 0;
        for (int y : all) {
            const double py = P.count(y) ? P.at(y) : 0.0, qy = Q.count(y) ? Q.at(y) : 0.0;
            s += std::max(py / px, qy / it->second);
        }
        tot += 1.0 / s;
    }
    return tot;
}
double max_coupling(const std::map<int, double>& P, const std::map<int, double>& Q) {
    double t = 0;
    for (auto& [x, px] : P)
        if (Q.count(x)) t += std::min(px, Q.at(x));
    return t;
}

}

int main() {
    std::printf("flash_next sampler cells (host only)\n");

    {
        std::mt19937_64 rng{1};
        bool sd = false;
        SamplerOptions g;
        std::vector<float> lg = {1.f, 5.f, 5.f, 2.f};
        check("greedy: picks the maximum, the LOWEST id among exact ties", sample_next(lg, 4, all_valid, g, rng, sd) == 1);
        check("greedy: honours valid() (an invalid maximum is skipped)", sample_next(lg, 4, [](int i) { return i != 1; }, g, rng, sd) == 2);
        check("greedy: honours valid_below", sample_next(lg, 1, all_valid, g, rng, sd) == 0);
        std::vector<int> counts = {0, 3, 0, 0};
        g.presence_penalty = 100.f;
        g.counts = &counts;
        check("greedy: presence penalty and counts are skipped (spec: penalties never touch a greedy row)", sample_next(lg, 4, all_valid, g, rng, sd) == 1);
        check("empty valid set -> -1 (greedy)", sample_next(lg, 4, [](int) { return false; }, SamplerOptions{}, rng, sd) == -1);
        check("empty valid set -> -1 (stochastic)", sample_next(lg, 4, [](int) { return false; }, stoch(1.f, 5, 1.f), rng, sd) == -1);
    }

    {
        std::vector<float> lg = {3.f, 2.f};
        std::vector<int> counts = {1, 0};
        SamplerOptions o = stoch(0.7f, 1, 1.f);
        o.presence_penalty = 1.5f;
        o.counts = &counts;
        check("presence: a penalised token loses its lead (3.0 - 1.5 < 2.0) -> the other token", draw(lg, o) == 1);
        counts[0] = 0;
        check("presence: with count 0 the lead stands -> the best token", draw(lg, o) == 0);
        std::vector<float> lg2 = {4.f, 1.f};
        std::vector<int> c1 = {1, 0}, c5 = {5, 0};
        o.counts = &c1;
        const int a1 = draw(lg2, o);
        o.counts = &c5;
        const int a5 = draw(lg2, o);
        check("presence is (count > 0), not proportional: a lead of 3.0 survives presence 1.5 at count 1 AND at count 5", a1 == 0 && a5 == 0);
        std::vector<int> shortc = {1};
        o.counts = &shortc;
        check("counts shorter than the vocabulary is safe (ids beyond it count as 0)", draw({1.f, 1.5f, 0.f, 0.2f, 0.1f}, o) == 1);
        std::vector<float> eq = {1.f, 1.f};
        std::vector<int> cc = {1, 0};
        SamplerOptions e = stoch(1.f, 0, 1.f, 11);
        e.presence_penalty = 1.5f;
        e.counts = &cc;
        std::mt19937_64 rng{1};
        bool sd = false;
        int hits = 0;
        const int N = 40000;
        for (int i = 0; i < N; ++i) hits += sample_next(eq, 2, all_valid, e, rng, sd) == 0;
        const double f = double(hits) / N;
        check("presence changes the probabilities: P(penalised) = 0.182 +- 0.01 (measured " + std::to_string(f).substr(0, 6) + ")", std::fabs(f - 0.1824) < 0.01);
    }

    {
        std::mt19937_64 gen{12345};
        std::normal_distribution<float> nd(0.f, 3.f);
        const float temps[] = {0.5f, 0.7f, 1.0f};
        const int ks[] = {0, 1, 5, 20, 40};
        const float ps[] = {0.8f, 0.95f, 1.0f};
        int bad = 0, total = 0;
        for (int trial = 0; trial < 60; ++trial) {
            std::vector<float> lg(512);
            for (auto& v : lg) v = nd(gen);
            const float t = temps[trial % 3];
            const int k = ks[trial % 5];
            const float p = ps[(trial / 3) % 3];
            std::mt19937_64 r_new{1}, r_old{1};
            bool s_new = false, s_old = false;
            std::vector<int> counts(512, 0);
            counts[3] = 2;
            SamplerOptions o = stoch(t, k, p, 100 + trial);
            o.counts = &counts;
            for (int i = 0; i < 50; ++i) {
                const int a = sample_next(lg, 512, [](int x) { return x % 7 != 3; }, o, r_new, s_new);
                const int b = legacy_sample(lg, 512, [](int x) { return x % 7 != 3; }, t, k, p, 100 + trial, r_old, s_old);
                bad += a != b;
                ++total;
            }
        }
        check("compat: presence 0 reproduces the previous sampler's stream (" + std::to_string(total) + " draws over 60 random option sets, frozen legacy copy)", bad == 0);
    }

    {
        std::vector<float> lg(64);
        std::mt19937_64 g{5};
        std::normal_distribution<float> nd(0.f, 2.f);
        for (auto& v : lg) v = nd(g);
        auto stream = [&](std::uint64_t seed) {
            std::mt19937_64 rng{1};
            bool sd = false;
            std::vector<int> out;
            for (int i = 0; i < 200; ++i) out.push_back(sample_next(lg, 64, all_valid, stoch(1.f, 20, 0.95f, seed), rng, sd));
            return out;
        };
        check("determinism: the same seed gives the same stream", stream(41) == stream(41));
        check("determinism: a different seed gives a different stream", stream(41) != stream(42));
    }

    {
        std::vector<float> lg = {5.f, 4.f, 3.f, 2.f, 1.f, 0.f};
        std::mt19937_64 rng{1};
        bool sd = false;
        std::set<int> seen;
        for (int i = 0; i < 5000; ++i) seen.insert(sample_next(lg, 6, all_valid, stoch(1.f, 3, 1.f, 3), rng, sd));
        check("top_k=3 keeps exactly the three best ids (all three appear, none other)", seen == std::set<int>({0, 1, 2}));
        std::vector<float> dom = {8.f, 1.f, 1.f, 1.f, 1.f};
        std::mt19937_64 r2{1};
        bool s2 = false;
        int other = 0;
        for (int i = 0; i < 2000; ++i) other += sample_next(dom, 5, all_valid, stoch(1.f, 0, 0.5f, 3), r2, s2) != 0;
        check("top_p=0.5 cuts the tail: a dominant token is the only survivor", other == 0);
        std::vector<float> two = {std::log(3.f), 0.f};
        std::mt19937_64 r3{1};
        bool s3 = false;
        int top = 0;
        const int N = 40000;
        for (int i = 0; i < N; ++i) top += sample_next(two, 2, all_valid, stoch(1.f, 0, 1.f, 9), r3, s3) == 0;
        const double f = double(top) / N;
        check("softmax: a ln 3 gap at T=1 gives 0.75 +- 0.01 (measured " + std::to_string(f).substr(0, 6) + ")", std::fabs(f - 0.75) < 0.01);
    }

    {
        int wrong = 0, trials = 0;
        std::mt19937_64 g{99};
        for (int t = 0; t < 400; ++t) {
            std::vector<float> lg(64);
            std::uniform_real_distribution<float> u(-1.f, 1.f);
            for (auto& v : lg) v = u(g);
            std::set<int> tied;
            while (tied.size() < 4) tied.insert(int(g() % 64));
            for (int i : tied) lg[i] = 5.f;
            wrong += draw(lg, stoch(1.f, 4, 0.1f)) != *tied.begin();
            ++trials;
        }
        std::vector<float> flat(64, 2.f);
        wrong += draw(flat, stoch(1.f, 8, 0.01f)) != 0;
        check("ties: among exactly tied candidates the lowest id is ordered first (" + std::to_string(trials + 1) + " placements, top_k=4/8 cut to one by top_p)", wrong == 0);
    }


    {
        const std::vector<Cand> lists = {
            {{11, 22, 33, 44, 55, 66, 77}, {2.0f, 1.5f, 1.2f, 0.3f, 0.0f, -0.5f, -1.0f}},
            {{5, 6, 7, 8}, {5.0f, 1.0f, 0.0f, -1.0f}},
            {{101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112}, {1.0f, 0.95f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f, 0.2f, 0.1f, 0.0f}},
            {{9, 4}, {std::log(3.f), 0.f}},
        };
        const float temps[] = {1.0f, 0.8f, 1.0f, 1.0f};
        const float tps[] = {1.0f, 0.9f, 0.95f, 1.0f};
        const int N = 300000;
        double worst_chi = 0;
        bool all_ok = true;
        for (size_t li = 0; li < lists.size(); ++li) {
            SamplerOptions o = stoch(temps[li], 20, tps[li], 77 + li);
            const auto dist = kept_dist(lists[li], temps[li], tps[li]);
            std::map<int, int> cnt;
            for (int i = 0; i < N; ++i) ++cnt[sample_from_ranked_g(lists[li].ids.data(), lists[li].lg.data(), int(lists[li].ids.size()), o, o.seed, std::uint64_t(i))];
            double chi = 0;
            for (auto& [id, pr] : dist) chi += (cnt[id] - N * pr) * (cnt[id] - N * pr) / (N * pr);
            for (auto& [id, c] : cnt)
                if (!dist.count(id)) all_ok = false;
            const double df = double(dist.size()) - 1;
            const double limit = df + 5.0 * std::sqrt(2.0 * df) + 12.0;
            worst_chi = std::max(worst_chi, chi / limit);
            if (!(chi < limit)) all_ok = false;
        }
        check("gumbel: draws follow the kept distribution exactly (chi-square, 4 lists incl. top-p 0.9 / 0.95 cuts; worst chi/limit " + std::to_string(worst_chi).substr(0, 5) + ")", all_ok);

        const Cand tp{{1, 2, 3, 4, 5, 6}, {2.0f, 1.8f, 1.7f, 1.0f, 0.5f, 0.0f}};
        const Cand hq{{2, 1, 3, 7, 8}, {2.2f, 1.9f, 0.8f, 0.7f, 0.1f}};
        const Cand flat_p{{1, 2, 3, 4, 5, 6, 7, 8}, {1.0f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.4f, 0.3f}};
        const Cand flat_q{{3, 1, 2, 5, 4, 8, 7, 6}, {1.0f, 0.95f, 0.8f, 0.75f, 0.6f, 0.5f, 0.45f, 0.2f}};
        struct Pair { const Cand* p; const Cand* q; };
        const Pair pairs[] = {{&tp, &hq}, {&flat_p, &flat_q}, {&tp, &tp}};
        bool match_ok = true;
        double flat_g = 0, flat_c = 0, flat_max = 0;
        for (size_t pi = 0; pi < 3; ++pi) {
            SamplerOptions o = stoch(1.0f, 20, 1.0f, 500 + pi);
            const auto P = kept_dist(*pairs[pi].p, 1.0f, 1.0f), Q = kept_dist(*pairs[pi].q, 1.0f, 1.0f);
            const double want = analytic_race_match(P, Q);
            int mg = 0, mc = 0;
            for (int i = 0; i < N; ++i) {
                mg += sample_from_ranked_g(pairs[pi].p->ids.data(), pairs[pi].p->lg.data(), int(pairs[pi].p->ids.size()), o, o.seed, std::uint64_t(i)) ==
                      sample_from_ranked_g(pairs[pi].q->ids.data(), pairs[pi].q->lg.data(), int(pairs[pi].q->ids.size()), o, o.seed, std::uint64_t(i));
                const double u = unit_uniform(o.seed, std::uint64_t(i));
                mc += sample_from_ranked_u(pairs[pi].p->ids.data(), pairs[pi].p->lg.data(), int(pairs[pi].p->ids.size()), o, u) ==
                      sample_from_ranked_u(pairs[pi].q->ids.data(), pairs[pi].q->lg.data(), int(pairs[pi].q->ids.size()), o, u);
            }
            const double got = double(mg) / N, se = std::sqrt(want * (1 - want) / N + 1e-12);
            if (!(std::fabs(got - want) < 5 * se + 1e-9)) match_ok = false;
            if (pi == 1) { flat_g = got; flat_c = double(mc) / N; flat_max = max_coupling(P, Q); }
        }
        check("gumbel: the head/target match rate equals sum_x 1 / sum_y max(p_y/p_x, q_y/q_x) (3 pairs, 300k indices, 5 sigma; identical lists match always)", match_ok);
        check("gumbel: on a flat pair it beats the inverse-CDF coupling by >= 5 pp and never exceeds the maximal coupling (" + std::to_string(flat_g).substr(0, 5) + " vs " + std::to_string(flat_c).substr(0, 5) +
                  ", ceiling " + std::to_string(flat_max).substr(0, 5) + ")", flat_g >= flat_c + 0.05 && flat_g <= flat_max + 0.005);
        SamplerOptions o = stoch(1.0f, 20, 0.95f, 41);
        const Cand& c = lists[2];
        int same = 0, diff = 0;
        for (int i = 0; i < 2000; ++i) {
            const int a = sample_from_ranked_g(c.ids.data(), c.lg.data(), int(c.ids.size()), o, 41, std::uint64_t(i));
            same += a == sample_from_ranked_g(c.ids.data(), c.lg.data(), int(c.ids.size()), o, 41, std::uint64_t(i));
            diff += a != sample_from_ranked_g(c.ids.data(), c.lg.data(), int(c.ids.size()), o, 41, std::uint64_t(i) + 1);
        }
        check("gumbel: the draw is a pure function of (candidates, seed, index) and moves with the index (2000 indices)", same == 2000 && diff > 1000);
        check("gumbel: sample_from_ranked_c selects the race by default", sample_from_ranked_c(c.ids.data(), c.lg.data(), int(c.ids.size()), o, 41, 1234) ==
                                                                              sample_from_ranked_g(c.ids.data(), c.lg.data(), int(c.ids.size()), o, 41, 1234));
    }

    std::printf("result: %s\n", failures ? (std::to_string(failures) + " failed").c_str() : "all cells passed");
    return failures ? 1 : 0;
}
