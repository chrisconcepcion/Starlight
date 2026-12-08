#include "runtime/tp2/dflash2_walk.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <vector>

namespace walk = starlight::runtime::tp2::walk;

namespace {

constexpr int kBlockP = 8;
constexpr int kTopK   = 16;

int g_failures = 0;
void check(bool ok, const char* what) {
    std::printf("  %-76s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) { ++g_failures; }
}

std::uint16_t f32_to_bf16_bits(float f) {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<std::uint16_t>(u >> 16);
}
float bf16_bits_to_f32(std::uint16_t bits) {
    const std::uint32_t wide = static_cast<std::uint32_t>(bits) << 16;
    float f;
    std::memcpy(&f, &wide, sizeof(f));
    return f;
}

struct Lattice {
    std::vector<std::uint16_t> scores;
    std::vector<std::int32_t> ids;
    int cols = kBlockP;
    Lattice() : scores(static_cast<std::size_t>(kBlockP) * kTopK * kTopK), ids(static_cast<std::size_t>(kBlockP) * kTopK) {}
};

Lattice random_lattice(std::mt19937_64& rng, float scale) {
    Lattice lat;
    std::normal_distribution<float> n(0.0f, 1.0f);
    for (auto& s : lat.scores) { s = f32_to_bf16_bits(n(rng) * scale); }
    for (int col = 0; col < kBlockP; ++col) {
        for (int c = 0; c < kTopK; ++c) {
            lat.ids[static_cast<std::size_t>(col) * kTopK + c] = 1000 * (col + 1) + 7 * c + 3;
        }
    }
    return lat;
}

std::vector<float> softmax_row(const Lattice& lat, int col, int pred, float tau, float top_p) {
    std::vector<float> v(kTopK);
    for (int c = 0; c < kTopK; ++c) {
        v[c] = bf16_bits_to_f32(lat.scores[static_cast<std::size_t>(col) * kTopK * kTopK +
                                           static_cast<std::size_t>(pred) * kTopK + c]);
    }
    std::vector<int> order(kTopK);
    for (int c = 0; c < kTopK; ++c) { order[c] = c; }
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return v[a] > v[b]; });
    std::vector<double> e(kTopK);
    double sum = 0.0;
    for (int r = 0; r < kTopK; ++r) {
        e[r] = std::exp((static_cast<double>(v[order[r]]) - v[order[0]]) / tau);
        sum += e[r];
    }
    int keep = kTopK;
    if (top_p < 1.0f) {
        double cum = 0.0;
        keep       = 0;
        for (int r = 0; r < kTopK; ++r) {
            cum += e[r];
            keep = r + 1;
            if (cum >= top_p * sum) { break; }
        }
    }
    double ksum = 0.0;
    for (int r = 0; r < keep; ++r) { ksum += e[r]; }
    std::vector<float> q(kTopK, 0.0f);
    for (int r = 0; r < keep; ++r) { q[order[r]] = static_cast<float>(e[r] / ksum); }
    return q;
}

struct Walked {
    int produced = 0;
    std::int32_t drafts[kBlockP - 1]{};
    std::int32_t q_ids[(kBlockP - 1) * kTopK];
    float q_probs[(kBlockP - 1) * kTopK];
};

Walked run_sampled(const Lattice& lat, int max_drafts, float tau, float top_p, std::uint64_t seed,
                   int pos_base, float gamma = 0.0f) {
    Walked w;
    for (auto& x : w.q_ids) { x = -1; }
    for (auto& x : w.q_probs) { x = 0.0f; }
    float u[kBlockP - 1];
    for (int step = 1; step < kBlockP; ++step) {
        u[step - 1] = walk::host_uniform(seed, pos_base + step, walk::kHostDraftPurpose);
    }
    w.produced = walk::walk_lane_sampled(lat.scores.data(), lat.ids.data(), 0, kBlockP - 1, kTopK,
                                         max_drafts, w.drafts, w.q_ids, w.q_probs, u, tau, top_p,
                                         gamma, 1.0f);
    return w;
}

void leg_a(std::mt19937_64& rng) {
    std::printf("A. tau_eff<=0 == walk_lane (argmax chain), one-hot rows\n");
    int mismatches = 0, rows_bad = 0, cases = 0;
    for (int it = 0; it < 60000; ++it) {
        Lattice lat = random_lattice(rng, 3.0f);
        const int mode = it % 4;
        if (mode == 1) {
            for (auto& s : lat.scores) { s = static_cast<std::uint16_t>(rng()); }
        } else if (mode == 2) {
            const std::uint16_t v = static_cast<std::uint16_t>(rng());
            for (auto& s : lat.scores) { s = (rng() & 3u) ? v : static_cast<std::uint16_t>(rng()); }
        } else if (mode == 3) {
            for (auto& s : lat.scores) { s = f32_to_bf16_bits(std::round(bf16_bits_to_f32(s))); }
        }
        const int max_drafts = 1 + static_cast<int>(rng() % 7);
        const float gamma    = (it % 5 == 0) ? 0.3f : 0.0f;
        std::int32_t ref[kBlockP - 1]{};
        const int ref_n = walk::walk_lane(lat.scores.data(), lat.ids.data(), 0, kBlockP - 1, kTopK,
                                          max_drafts, ref, gamma, 1.0f);
        const Walked w  = run_sampled(lat, max_drafts, 0.0f, 1.0f, rng(), 100, gamma);
        ++cases;
        if (w.produced != ref_n) { ++mismatches; continue; }
        for (int i = 0; i < ref_n; ++i) {
            if (w.drafts[i] != ref[i]) { ++mismatches; break; }
            int ones = 0, others = 0;
            for (int c = 0; c < kTopK; ++c) {
                const float p = w.q_probs[i * kTopK + c];
                if (p == 1.0f) {
                    ++ones;
                    if (w.q_ids[i * kTopK + c] != ref[i]) { ++rows_bad; }
                } else if (p != 0.0f) {
                    ++others;
                }
            }
            if (ones != 1 || others != 0) { ++rows_bad; }
        }
    }
    std::printf("    cases=%d chain mismatches=%d bad one-hot rows=%d\n", cases, mismatches, rows_bad);
    check(mismatches == 0, "tau_eff=0 chain is bit-identical to walk_lane (incl. NaN/Inf/tie planes)");
    check(rows_bad == 0, "tau_eff=0 rows are one-hot at the drafted slot");
}

void leg_b(std::mt19937_64& rng) {
    std::printf("B. proposal row invariants (tau_eff>0)\n");
    int bad_sum = 0, bad_ids = 0, bad_listed = 0, bad_tail = 0, bad_topp = 0, rows = 0;
    for (int it = 0; it < 40000; ++it) {
        Lattice lat          = random_lattice(rng, 2.0f);
        const int max_drafts = 1 + static_cast<int>(rng() % 7);
        const float tau      = 0.3f + 0.1f * static_cast<float>(rng() % 20);
        const float top_p    = (it % 3 == 0) ? 1.0f : (it % 3 == 1 ? 0.95f : 0.5f);
        const Walked w       = run_sampled(lat, max_drafts, tau, top_p, rng(), 7);
        int pred = 0;
        for (int i = 0; i < w.produced; ++i) {
            ++rows;
            double sum = 0.0;
            bool listed = false;
            for (int c = 0; c < kTopK; ++c) {
                const float p = w.q_probs[i * kTopK + c];
                if (!(p >= 0.0f)) { ++bad_sum; }
                sum += p;
                if (w.q_ids[i * kTopK + c] != lat.ids[static_cast<std::size_t>(i + 1) * kTopK + c]) {
                    ++bad_ids;
                }
                if (w.q_ids[i * kTopK + c] == w.drafts[i] && p > 0.0f) { listed = true; }
            }
            if (std::fabs(sum - 1.0) > 1e-4) { ++bad_sum; }
            if (!listed) { ++bad_listed; }
            const std::vector<float> expect = softmax_row(lat, i + 1, pred, tau, top_p);
            for (int c = 0; c < kTopK; ++c) {
                if (std::fabs(expect[c] - w.q_probs[i * kTopK + c]) > 2e-4f) { ++bad_topp; break; }
            }
            for (int c = 0; c < kTopK; ++c) {
                if (w.q_ids[i * kTopK + c] == w.drafts[i]) { pred = c; }
            }
        }
        for (int i = w.produced; i < kBlockP - 1; ++i) {
            for (int c = 0; c < kTopK; ++c) {
                if (w.q_ids[i * kTopK + c] != -1 || w.q_probs[i * kTopK + c] != 0.0f) { ++bad_tail; }
            }
        }
    }
    std::printf("    rows=%d\n", rows);
    check(bad_sum == 0, "probabilities >= 0 and every row sums to 1");
    check(bad_ids == 0, "row ids are the lattice column's candidate ids");
    check(bad_listed == 0, "the drawn draft is listed with probability > 0");
    check(bad_topp == 0, "row equals softmax(row/tau) truncated to top_p (independent transcription)");
    check(bad_tail == 0, "unproduced rows are untouched (ids -1 / prob 0)");
}

bool draws_follow_row(const Lattice& lat, float tau, float top_p, const std::function<int(float)>& picker,
                      int col, int pred, int n) {
    const std::vector<float> q = softmax_row(lat, col, pred, tau, top_p);
    std::vector<int> count(kTopK, 0);
    for (int t = 0; t < n; ++t) {
        const float u = walk::host_uniform(0xC0FFEEull, t, walk::kHostDraftPurpose);
        ++count[static_cast<std::size_t>(picker(u))];
    }
    bool ok = true;
    for (int c = 0; c < kTopK; ++c) {
        const double p = q[c];
        const double f = static_cast<double>(count[c]) / n;
        const double sigma = std::sqrt(std::max(p * (1.0 - p), 1e-9) / n);
        if (std::fabs(f - p) > 5.0 * sigma + 1e-4) { ok = false; }
    }
    return ok;
}

void leg_c(std::mt19937_64& rng) {
    std::printf("C. draws follow the reported row (z test, N=200000), mutant must fail\n");
    constexpr int N = 200000;
    for (int trial = 0; trial < 3; ++trial) {
        const Lattice lat = random_lattice(rng, 1.5f);
        const float tau   = 0.7f + 0.4f * static_cast<float>(trial);
        const float top_p = trial == 2 ? 0.9f : 1.0f;
        auto real_first = [&](float u) {
            float us[kBlockP - 1];
            for (auto& x : us) { x = u; }
            std::int32_t drafts[kBlockP - 1]{};
            std::int32_t qi[(kBlockP - 1) * kTopK];
            float qp[(kBlockP - 1) * kTopK];
            walk::walk_lane_sampled(lat.scores.data(), lat.ids.data(), 0, kBlockP - 1, kTopK, 1,
                                    drafts, qi, qp, us, tau, top_p);
            for (int c = 0; c < kTopK; ++c) {
                if (lat.ids[static_cast<std::size_t>(1) * kTopK + c] == drafts[0]) { return c; }
            }
            return -1;
        };
        const bool real_ok = draws_follow_row(lat, tau, top_p, real_first, 1, 0, N);
        char label[96];
        std::snprintf(label, sizeof(label), "trial %d tau=%.1f top_p=%.2f: step-1 draws follow the row", trial, tau, top_p);
        check(real_ok, label);

        const std::vector<float> q1 = softmax_row(lat, 1, 0, tau, top_p);
        int forced = 0;
        for (int c = 0; c < kTopK; ++c) { if (q1[c] > q1[forced]) { forced = c; } }
        std::vector<int> order(kTopK);
        {
            std::vector<float> v(kTopK);
            for (int c = 0; c < kTopK; ++c) { v[c] = bf16_bits_to_f32(lat.scores[static_cast<std::size_t>(1) * kTopK * kTopK + c]); }
            for (int c = 0; c < kTopK; ++c) { order[c] = c; }
            std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return v[a] > v[b]; });
        }
        double lo = 0.0;
        for (int r = 0; r < kTopK; ++r) {
            if (order[r] == forced) { break; }
            lo += q1[order[r]];
        }
        const float u1 = static_cast<float>(lo + 0.5 * q1[forced]);
        auto real_second = [&](float u) {
            float us[kBlockP - 1];
            us[0] = u1;
            us[1] = u;
            for (int i = 2; i < kBlockP - 1; ++i) { us[i] = 0.5f; }
            std::int32_t drafts[kBlockP - 1]{};
            std::int32_t qi[(kBlockP - 1) * kTopK];
            float qp[(kBlockP - 1) * kTopK];
            walk::walk_lane_sampled(lat.scores.data(), lat.ids.data(), 0, kBlockP - 1, kTopK, 2,
                                    drafts, qi, qp, us, tau, top_p);
            for (int c = 0; c < kTopK; ++c) {
                if (lat.ids[static_cast<std::size_t>(2) * kTopK + c] == drafts[1]) { return c; }
            }
            return -1;
        };
        const bool second_ok = draws_follow_row(lat, tau, top_p, real_second, 2, forced, N);
        std::snprintf(label, sizeof(label), "trial %d: step-2 draws follow the row of the drawn predecessor", trial);
        check(second_ok, label);

        auto argmax_pick = [&](float) {
            const std::vector<float> q = softmax_row(lat, 1, 0, tau, top_p);
            int best = 0;
            for (int c = 1; c < kTopK; ++c) { if (q[c] > q[best]) { best = c; } }
            return best;
        };
        const bool mutant_caught = !draws_follow_row(lat, tau, top_p, argmax_pick, 1, 0, N);
        std::snprintf(label, sizeof(label), "trial %d MUTANT (argmax picker) is caught by the draw test", trial);
        check(mutant_caught, label);
    }
}

void leg_f(std::mt19937_64& rng) {
    std::printf("F. duplicate candidate ids: the verifier's reading of q(token) matches the draw (z test, N=200000)\n");
    constexpr int N = 200000;
    Lattice lat = random_lattice(rng, 1.5f);
    const float tau = 1.0f, top_p = 1.0f;
    const std::vector<float> slot_q = softmax_row(lat, 1, 0, tau, top_p);
    std::vector<int> by_mass(kTopK);
    for (int c = 0; c < kTopK; ++c) { by_mass[c] = c; }
    std::sort(by_mass.begin(), by_mass.end(), [&](int a, int b) { return slot_q[a] > slot_q[b]; });
    auto dup = [&](int dst, int src) {
        lat.ids[static_cast<std::size_t>(1) * kTopK + dst] = lat.ids[static_cast<std::size_t>(1) * kTopK + src];
    };
    dup(by_mass[1], by_mass[0]);
    dup(by_mass[2], by_mass[0]);
    dup(by_mass[5], by_mass[3]);
    std::map<std::int32_t, int> count;
    std::vector<std::int32_t> row_ids(kTopK);
    std::vector<float> row_probs(kTopK);
    for (int t = 0; t < N; ++t) {
        float us[kBlockP - 1];
        const float u = walk::host_uniform(0xF00Dull, t, walk::kHostDraftPurpose);
        for (auto& x : us) { x = u; }
        std::int32_t drafts[kBlockP - 1]{};
        std::int32_t qi[(kBlockP - 1) * kTopK];
        float qp[(kBlockP - 1) * kTopK];
        walk::walk_lane_sampled(lat.scores.data(), lat.ids.data(), 0, kBlockP - 1, kTopK, 1, drafts, qi, qp, us, tau, top_p);
        ++count[drafts[0]];
        if (t == 0) {
            row_ids.assign(qi, qi + kTopK);
            row_probs.assign(qp, qp + kTopK);
        }
    }
    auto read_q = [&](const std::vector<float>& probs, std::int32_t token) {
        for (int w = 0; w < kTopK; ++w) {
            if (row_ids[static_cast<std::size_t>(w)] == token) { return probs[static_cast<std::size_t>(w)]; }
        }
        return 0.0f;
    };
    std::vector<std::int32_t> distinct = row_ids;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    auto follows = [&](const std::vector<float>& probs) {
        bool ok = true;
        for (std::int32_t token : distinct) {
            const double p     = read_q(probs, token);
            const double f     = static_cast<double>(count[token]) / N;
            const double sigma = std::sqrt(std::max(p * (1.0 - p), 1e-9) / N);
            if (std::fabs(f - p) > 5.0 * sigma + 1e-4) { ok = false; }
        }
        return ok;
    };
    double total = 0.0;
    for (std::int32_t token : distinct) { total += read_q(row_probs, token); }
    check(std::fabs(total - 1.0) < 1e-5, "merged row: q over the distinct tokens sums to 1");
    check(follows(row_probs), "merged row: every token's draw frequency == q read by first match");
    check(!follows(slot_q), "NON-VACUITY: the unmerged slot softmax read by first match is CAUGHT");
}

struct Dist {
    std::vector<std::int32_t> ids;
    std::vector<double> prob;
    double of(std::int32_t id) const {
        for (std::size_t j = 0; j < ids.size(); ++j) { if (ids[j] == id) { return prob[j]; } }
        return 0.0;
    }
};

enum class Rule { Exact, TreatedAsOneHot, ResidualIgnoresQ, AcceptIgnoresQ };

std::pair<std::int32_t, bool> verify_step(const Dist& p, const Dist& q, std::int32_t d, double u1, double u2, Rule rule) {
    const double pd = p.of(d);
    double qd       = q.of(d);
    if (rule == Rule::TreatedAsOneHot || rule == Rule::AcceptIgnoresQ) { qd = 1.0; }
    if (qd > 0.0 && u1 * qd < pd) { return {d, true}; }
    std::vector<double> r(p.ids.size(), 0.0);
    double mass = 0.0;
    for (std::size_t j = 0; j < p.ids.size(); ++j) {
        double x;
        if (rule == Rule::TreatedAsOneHot) {
            x = (p.ids[j] == d) ? 0.0 : p.prob[j];
        } else if (rule == Rule::ResidualIgnoresQ) {
            x = (p.ids[j] == d) ? 0.0 : p.prob[j];
        } else {
            x = std::max(0.0, p.prob[j] - q.of(p.ids[j]));
        }
        r[j] = x;
        mass += x;
    }
    if (!(mass > 0.0)) { return {p.ids[0], false}; }
    double acc = 0.0;
    std::int32_t pick = p.ids.back();
    for (std::size_t j = 0; j < p.ids.size(); ++j) {
        acc += r[j];
        if (r[j] > 0.0) { pick = p.ids[j]; }
        if (u2 * mass < acc && r[j] > 0.0) { pick = p.ids[j]; break; }
    }
    return {pick, false};
}

struct SchemeStats {
    std::vector<double> freq;
    double accept_rate = 0.0;
};

SchemeStats run_scheme(const Dist& p, const Dist& q, Rule rule, int n, std::mt19937_64& rng,
                       const Dist* vq = nullptr) {
    std::vector<int> count(p.ids.size(), 0);
    int accepted = 0;
    std::uniform_real_distribution<double> U(0.0, 1.0);
    for (int t = 0; t < n; ++t) {
        const double ud = U(rng);
        double acc = 0.0;
        std::int32_t d = q.ids.back();
        for (std::size_t j = 0; j < q.ids.size(); ++j) {
            acc += q.prob[j];
            if (q.prob[j] > 0.0) { d = q.ids[j]; }
            if (ud < acc && q.prob[j] > 0.0) { d = q.ids[j]; break; }
        }
        const auto [tok, ok] = verify_step(p, vq != nullptr ? *vq : q, d, U(rng), U(rng), rule);
        accepted += ok ? 1 : 0;
        for (std::size_t j = 0; j < p.ids.size(); ++j) { if (p.ids[j] == tok) { ++count[j]; } }
    }
    SchemeStats s;
    s.freq.resize(p.ids.size());
    for (std::size_t j = 0; j < p.ids.size(); ++j) { s.freq[j] = static_cast<double>(count[j]) / n; }
    s.accept_rate = static_cast<double>(accepted) / n;
    return s;
}

bool matches_p(const Dist& p, const SchemeStats& s, int n) {
    for (std::size_t j = 0; j < p.ids.size(); ++j) {
        const double sigma = std::sqrt(std::max(p.prob[j] * (1.0 - p.prob[j]), 1e-9) / n);
        if (std::fabs(s.freq[j] - p.prob[j]) > 5.0 * sigma + 2e-4) { return false; }
    }
    return true;
}

void leg_de(std::mt19937_64& rng) {
    std::printf("D/E. exactness and acceptance of the scheme (synthetic target p, the walk's q)\n");
    constexpr int N = 400000;
    for (int trial = 0; trial < 4; ++trial) {
        const Lattice lat = random_lattice(rng, 1.2f);
        const float tau   = 1.0f;
        const std::vector<float> qrow = softmax_row(lat, 1, 0, tau, 1.0f);
        Dist q;
        for (int c = 0; c < kTopK; ++c) { q.ids.push_back(lat.ids[static_cast<std::size_t>(1) * kTopK + c]); q.prob.push_back(qrow[c]); }
        std::vector<double> pr(kTopK + 1);
        std::normal_distribution<double> g(0.0, 0.35 * (trial + 1) * 0.5);
        double sum = 0.0;
        for (int c = 0; c < kTopK; ++c) { pr[c] = std::max(1e-9, q.prob[c] * std::exp(g(rng))); sum += pr[c]; }
        pr[kTopK] = 0.02 * sum;
        sum += pr[kTopK];
        Dist p;
        for (int c = 0; c <= kTopK; ++c) {
            p.ids.push_back(c < kTopK ? q.ids[c] : 424242);
            p.prob.push_back(pr[c] / sum);
        }
        char label[128];

        const SchemeStats exact = run_scheme(p, q, Rule::Exact, N, rng);
        std::snprintf(label, sizeof(label), "trial %d: min(1,p/q) + norm(max(0,p-q)) emits p (z test)", trial);
        check(matches_p(p, exact, N), label);

        double overlap = 0.0;
        for (std::size_t j = 0; j < p.ids.size(); ++j) { overlap += std::min(p.prob[j], q.of(p.ids[j])); }
        const double sigma = std::sqrt(overlap * (1.0 - overlap) / N);
        std::snprintf(label, sizeof(label), "trial %d: acceptance %.4f == sum min(p,q) %.4f (5 sigma)", trial, exact.accept_rate, overlap);
        check(std::fabs(exact.accept_rate - overlap) <= 5.0 * sigma + 1e-4, label);

        int am = 0;
        for (int c = 1; c < kTopK; ++c) { if (q.prob[c] > q.prob[am]) { am = c; } }
        const double onehot = p.of(q.ids[am]);
        std::printf("    trial %d: stochastic acceptance %.4f vs one-hot p(argmax q) %.4f\n", trial, overlap, onehot);

        const SchemeStats m1 = run_scheme(p, q, Rule::TreatedAsOneHot, N, rng);
        double qp = 0.0;
        for (std::size_t j = 0; j < p.ids.size(); ++j) { qp += p.prob[j] * q.of(p.ids[j]); }
        const double sig1 = std::sqrt(qp * (1.0 - qp) / N);
        std::snprintf(label, sizeof(label), "trial %d one-hot treatment of a drawn draft: still emits p (exact)", trial);
        check(matches_p(p, m1, N), label);
        std::snprintf(label, sizeof(label), "trial %d one-hot treatment accepts sum q*p=%.4f, not sum min(p,q)=%.4f", trial, qp, overlap);
        check(std::fabs(m1.accept_rate - qp) <= 5.0 * sig1 + 1e-4 && std::fabs(m1.accept_rate - overlap) > 5.0 * sigma, label);
        const SchemeStats m2 = run_scheme(p, q, Rule::ResidualIgnoresQ, N, rng);
        std::snprintf(label, sizeof(label), "trial %d MUTANT (residual ignores q) is caught by the exactness test", trial);
        check(!matches_p(p, m2, N), label);
        const SchemeStats m3 = run_scheme(p, q, Rule::AcceptIgnoresQ, N, rng);
        std::snprintf(label, sizeof(label), "trial %d MUTANT (accept test ignores q, residual uses it) is caught", trial);
        check(!matches_p(p, m3, N), label);
        Dist wrong = q;
        std::reverse(wrong.prob.begin(), wrong.prob.end());
        const SchemeStats m4 = run_scheme(p, q, Rule::Exact, N, rng, &wrong);
        std::snprintf(label, sizeof(label), "trial %d MUTANT (verifier given a different q row) is caught", trial);
        check(!matches_p(p, m4, N), label);
    }

    {
        const Lattice lat = random_lattice(rng, 1.0f);
        const std::vector<float> qrow = softmax_row(lat, 1, 0, 1.0f, 1.0f);
        Dist q, p;
        for (int c = 0; c < kTopK; ++c) {
            q.ids.push_back(lat.ids[static_cast<std::size_t>(1) * kTopK + c]);
            q.prob.push_back(qrow[c]);
        }
        p = q;
        const SchemeStats s = run_scheme(p, q, Rule::Exact, 200000, rng);
        double top1 = 0.0;
        for (double x : p.prob) { top1 = std::max(top1, x); }
        std::printf("    q==p: stochastic acceptance %.4f vs one-hot %.4f\n", s.accept_rate, top1);
        check(s.accept_rate > 0.999, "q == p: acceptance is 1 (a calibrated drafter is never rejected)");
        check(s.accept_rate > top1 + 0.02, "q == p: stochastic acceptance beats the one-hot top-1 mass");
    }
}

void leg_rng() {
    std::printf("R. host_uniform is a uniform [0,1) stream keyed by (seed, position, purpose)\n");
    double sum = 0.0, sum2 = 0.0;
    float lo = 1.0f, hi = 0.0f;
    constexpr int N = 400000;
    for (int i = 0; i < N; ++i) {
        const float u = walk::host_uniform(0x1234ull, i, walk::kHostDraftPurpose);
        sum += u;
        sum2 += static_cast<double>(u) * u;
        lo = std::min(lo, u);
        hi = std::max(hi, u);
    }
    const double mean = sum / N;
    const double var  = sum2 / N - mean * mean;
    check(lo >= 0.0f && hi < 1.0f, "range is [0, 1)");
    check(std::fabs(mean - 0.5) < 0.003 && std::fabs(var - 1.0 / 12.0) < 0.002, "mean 1/2, variance 1/12");
    int differs = 0;
    for (int i = 0; i < 1000; ++i) {
        if (walk::host_uniform(7, i, walk::kHostDraftPurpose) != walk::host_uniform(7, i, 2)) { ++differs; }
    }
    check(differs > 990, "the draft purpose does not alias the device's accept purpose");
    check(walk::host_uniform(9, 5, walk::kHostDraftPurpose) == walk::host_uniform(9, 5, walk::kHostDraftPurpose),
          "pure function of its inputs (graph-replay safe)");

    check(walk::host_uniform(9, 5, walk::kHostDraftPurpose) == walk::host_uniform(9, 5, walk::kHostDraftPurpose, 0u),
          "sub = 0 is the default: the pre-existing (token verification) keying is bit-identical");
    {
        int same = 0, trials = 0;
        for (unsigned l1 = 0; l1 < 2000; ++l1) {
            for (unsigned l2 = l1 + 1; l2 <= l1 + 8; ++l2) {
                for (unsigned p = l2 + 1; p <= l1 + 8; ++p) {
                    ++trials;
                    same += walk::host_uniform(77, static_cast<int>(p), walk::kHostDraftPurpose, l1 + 1) ==
                            walk::host_uniform(77, static_cast<int>(p), walk::kHostDraftPurpose, l2 + 1);
                }
            }
        }
        std::printf("    two rounds drafting the same absolute position: %d equal draws in %d pairs (24-bit chance level: %.1f)\n", same, trials, trials / 16777216.0);
        check(trials > 20000 && same <= 3, "round-keyed draws of two rounds never coincide at a shared position (no reuse across rounds)");
        int legacy_same = 0;
        for (unsigned l1 = 0; l1 < 200; ++l1) {
            for (unsigned l2 = l1 + 1; l2 <= l1 + 8; ++l2) {
                for (unsigned p = l2 + 1; p <= l1 + 8; ++p) {
                    legacy_same += walk::host_uniform(77, static_cast<int>(p), walk::kHostDraftPurpose) == walk::host_uniform(77, static_cast<int>(p), walk::kHostDraftPurpose);
                }
            }
        }
        check(legacy_same > 0, "mutant (the legacy position-only key) reuses the draw across rounds: the check above is not vacuous");
    }
    {
        double sum = 0.0, sum2 = 0.0;
        constexpr int N = 400000;
        for (int i = 0; i < N; ++i) {
            const float u = walk::host_uniform(0x4321ull, 1000 + i / 7 + i % 7, walk::kHostDraftPurpose, static_cast<unsigned>(1000 + i / 7 + 1));
            sum += u;
            sum2 += static_cast<double>(u) * u;
        }
        const double mean = sum / N, var = sum2 / N - mean * mean;
        check(std::fabs(mean - 0.5) < 0.003 && std::fabs(var - 1.0 / 12.0) < 0.002, "the round-keyed stream is uniform too (mean 1/2, variance 1/12)");
    }
}

}

int main() {
    std::mt19937_64 rng(0xD2F1A5ull);
    leg_rng();
    leg_a(rng);
    leg_b(rng);
    leg_c(rng);
    leg_f(rng);
    leg_de(rng);
    std::printf("%s (%d failure%s)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures, g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
