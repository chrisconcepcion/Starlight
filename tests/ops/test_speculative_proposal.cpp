#include "starlight/ops/sampling.h"
#include "starlight/ops/speculative_round.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::test;

namespace {

constexpr int kW         = ops::kSpeculativeProposalWidth;
constexpr int kSupport   = 20;
constexpr int kBatch     = 512;

struct Column {
    std::vector<std::int32_t> ids;
    std::vector<double> p;
    std::vector<std::uint16_t> bf16;
};

struct QRow {
    std::int32_t ids[kW];
    double prob[kW];
};

Column make_column(int V, std::mt19937_64& rng, double spread) {
    Column c;
    std::vector<int> pool(static_cast<std::size_t>(V));
    for (int i = 0; i < V; ++i) pool[static_cast<std::size_t>(i)] = i;
    std::shuffle(pool.begin(), pool.end(), rng);
    c.ids.assign(pool.begin(), pool.begin() + kSupport);
    std::normal_distribution<double> g(0.0, spread);
    std::vector<double> w(kSupport);
    double sum = 0.0;
    for (int j = 0; j < kSupport; ++j) { w[static_cast<std::size_t>(j)] = std::exp(g(rng)); sum += w[static_cast<std::size_t>(j)]; }
    c.bf16.assign(static_cast<std::size_t>(V), f32_to_bf16(-30.0f));
    std::vector<double> lr(kSupport);
    for (int j = 0; j < kSupport; ++j) {
        const std::uint16_t b = f32_to_bf16(static_cast<float>(std::log(w[static_cast<std::size_t>(j)] / sum)));
        c.bf16[static_cast<std::size_t>(c.ids[static_cast<std::size_t>(j)])] = b;
        lr[static_cast<std::size_t>(j)] = bf16_to_f32(b);
    }
    const double m = *std::max_element(lr.begin(), lr.end());
    double z       = 0.0;
    for (double x : lr) z += std::exp(x - m);
    c.p.resize(kSupport);
    for (int j = 0; j < kSupport; ++j) c.p[static_cast<std::size_t>(j)] = std::exp(lr[static_cast<std::size_t>(j)] - m) / z;
    return c;
}

QRow make_qrow(const Column& col, int V, std::mt19937_64& rng, double noise) {
    QRow q{};
    std::vector<int> order(kSupport);
    for (int j = 0; j < kSupport; ++j) order[static_cast<std::size_t>(j)] = j;
    std::shuffle(order.begin(), order.end(), rng);
    std::normal_distribution<double> g(0.0, noise);
    double sum = 0.0;
    for (int w = 0; w < kW - 2; ++w) {
        const int j = order[static_cast<std::size_t>(w)];
        q.ids[w]    = col.ids[static_cast<std::size_t>(j)];
        q.prob[w]   = col.p[static_cast<std::size_t>(j)] * std::exp(g(rng));
        sum += q.prob[w];
    }
    for (int w = kW - 2; w < kW; ++w) {
        int id;
        do { id = static_cast<int>(rng() % static_cast<std::uint64_t>(V)); }
        while (std::find(col.ids.begin(), col.ids.end(), id) != col.ids.end());
        q.ids[w]  = id;
        q.prob[w] = 0.03 * sum;
    }
    sum = 0.0;
    for (int w = 0; w < kW; ++w) sum += q.prob[w];
    for (int w = 0; w < kW; ++w) q.prob[w] /= sum;
    return q;
}

std::int32_t draw_from(const QRow& q, double u) {
    double acc = 0.0;
    std::int32_t pick = q.ids[kW - 1];
    for (int w = 0; w < kW; ++w) {
        acc += q.prob[w];
        if (q.prob[w] > 0.0) pick = q.ids[w];
        if (u < acc && q.prob[w] > 0.0) return q.ids[w];
    }
    return pick;
}

struct Outputs {
    std::vector<std::int32_t> licensed, counts, accepted, lengths, anchors;
    bool operator==(const Outputs& o) const {
        return licensed == o.licensed && counts == o.counts && accepted == o.accepted &&
               lengths == o.lengths && anchors == o.anchors;
    }
};

enum class Mode { None, FromRows, OneHotRows, UnlistedRows, WrongRows };

struct Setup {
    int V = 0, K = 0;
    std::vector<Column> cols;
    std::vector<QRow> qrows;
};

Outputs launch(const Setup& s, const DeviceBuffer& d_logits, const std::vector<std::int32_t>& drafts,
               Mode mode, bool greedy, std::uint64_t seed_base, const std::vector<QRow>* wrong_rows,
               bool block = false, const std::vector<std::int32_t>* lengths_in = nullptr) {
    const int K = s.K, B = kBatch, V = s.V, cols = K + 1;
    std::vector<std::int32_t> pid(static_cast<std::size_t>(kW) * K * B, -1);
    std::vector<float> pprob(static_cast<std::size_t>(kW) * K * B, 0.0f);
    for (int b = 0; b < B; ++b) {
        for (int i = 0; i < K; ++i) {
            const std::size_t base = (static_cast<std::size_t>(b) * K + i) * kW;
            const std::int32_t d   = drafts[static_cast<std::size_t>(b) * K + i];
            switch (mode) {
            case Mode::None: break;
            case Mode::FromRows:
                for (int w = 0; w < kW; ++w) { pid[base + w] = s.qrows[static_cast<std::size_t>(i)].ids[w]; pprob[base + w] = static_cast<float>(s.qrows[static_cast<std::size_t>(i)].prob[w]); }
                break;
            case Mode::WrongRows:
                for (int w = 0; w < kW; ++w) { pid[base + w] = (*wrong_rows)[static_cast<std::size_t>(i)].ids[w]; pprob[base + w] = static_cast<float>((*wrong_rows)[static_cast<std::size_t>(i)].prob[w]); }
                break;
            case Mode::OneHotRows:
                pid[base] = d;
                pprob[base] = 1.0f;
                break;
            case Mode::UnlistedRows:
                for (int w = 0; w < kW; ++w) {
                    std::int32_t id = (d + 1 + w) % V;
                    if (id == d) id = (d + 1 + kW) % V;
                    pid[base + w]   = id;
                    pprob[base + w] = 1.0f / kW;
                }
                break;
            }
        }
    }
    std::vector<ops::SamplingConfig> configs(static_cast<std::size_t>(B));
    for (int b = 0; b < B; ++b) {
        configs[static_cast<std::size_t>(b)].temperature = greedy ? 0.0f : 1.0f;
        configs[static_cast<std::size_t>(b)].top_k       = greedy ? 1 : 20;
        configs[static_cast<std::size_t>(b)].top_p       = 1.0f;
        configs[static_cast<std::size_t>(b)].seed        = seed_base + static_cast<std::uint64_t>(b);
    }
    std::vector<std::int32_t> targets(static_cast<std::size_t>(cols) * B);
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < cols; ++j) {
            const Column& c = s.cols[static_cast<std::size_t>(j)];
            int best = 0;
            for (int t = 1; t < kSupport; ++t) if (c.p[static_cast<std::size_t>(t)] > c.p[static_cast<std::size_t>(best)]) best = t;
            targets[static_cast<std::size_t>(b) * cols + j] = c.ids[static_cast<std::size_t>(best)];
        }
    }
    DeviceBuffer d_targets = to_device(targets);
    DeviceBuffer d_drafts  = to_device(drafts);
    DeviceBuffer d_ext     = to_device(std::vector<std::int32_t>(static_cast<std::size_t>(B), K));
    DeviceBuffer d_len     = to_device(lengths_in != nullptr ? *lengths_in : std::vector<std::int32_t>(static_cast<std::size_t>(B), 1000));
    DeviceBuffer d_anchor  = to_device(std::vector<std::int32_t>(static_cast<std::size_t>(B), -1));
    DeviceBuffer d_lic(static_cast<std::size_t>(cols) * B * sizeof(std::int32_t));
    DeviceBuffer d_cnt(static_cast<std::size_t>(B) * sizeof(std::int32_t));
    DeviceBuffer d_acc(static_cast<std::size_t>(B) * sizeof(std::int32_t));
    DeviceBuffer d_cfg  = to_device(configs);
    DeviceBuffer d_pid  = to_device(pid);
    DeviceBuffer d_pprob = to_device(pprob);

    Tensor t_targets(d_targets.p, DType::I32, {cols, B});
    Tensor t_logits(d_logits.p, DType::BF16, {V, cols, B});
    Tensor t_drafts(d_drafts.p, DType::I32, {K, B});
    Tensor t_ext(d_ext.p, DType::I32, {B});
    Tensor t_len(d_len.p, DType::I32, {B});
    Tensor t_anchor(d_anchor.p, DType::I32, {B});
    Tensor t_lic(d_lic.p, DType::I32, {cols, B});
    Tensor t_cnt(d_cnt.p, DType::I32, {B});
    Tensor t_acc(d_acc.p, DType::I32, {B});
    Tensor t_pid(d_pid.p, DType::I32, {kW, K, B});
    Tensor t_pprob(d_pprob.p, DType::FP32, {kW, K, B});
    const ops::SpeculativeProposal proposal{.ids = &t_pid, .probs = &t_pprob, .block_verify = block};
    const ops::SpeculativeProposal block_only{.ids = nullptr, .probs = nullptr, .block_verify = true};
    WorkspaceArena workspace(std::max<std::size_t>(
        256, ops::speculative_accept_greedy_drafts_workspace_capacity_bytes(V, K, K, B, B)));
    ops::speculative_accept_greedy_drafts(t_targets, t_logits, t_drafts, t_ext, t_len, t_anchor, t_lic, t_cnt,
                                          t_acc, V, static_cast<const ops::SamplingConfig*>(d_cfg.p), workspace,
                                          nullptr, mode == Mode::None ? (block ? &block_only : nullptr) : &proposal);
    cuda_synchronize();
    Outputs o;
    o.licensed = from_device<std::int32_t>(d_lic, static_cast<std::size_t>(cols) * B);
    o.counts   = from_device<std::int32_t>(d_cnt, static_cast<std::size_t>(B));
    o.accepted = from_device<std::int32_t>(d_acc, static_cast<std::size_t>(B));
    o.lengths  = from_device<std::int32_t>(d_len, static_cast<std::size_t>(B));
    o.anchors  = from_device<std::int32_t>(d_anchor, static_cast<std::size_t>(B));
    return o;
}

DeviceBuffer upload_logits(const Setup& s) {
    const std::size_t per = static_cast<std::size_t>(s.V);
    std::vector<std::uint16_t> h(per * (s.K + 1) * kBatch);
    for (int b = 0; b < kBatch; ++b)
        for (int j = 0; j <= s.K; ++j)
            std::copy(s.cols[static_cast<std::size_t>(j)].bf16.begin(), s.cols[static_cast<std::size_t>(j)].bf16.end(),
                      h.begin() + static_cast<std::ptrdiff_t>((static_cast<std::size_t>(b) * (s.K + 1) + j) * per));
    return to_device(h);
}

std::vector<std::int32_t> draw_drafts(const Setup& s, const std::vector<QRow>& rows, std::mt19937_64& rng) {
    std::vector<std::int32_t> d(static_cast<std::size_t>(kBatch) * s.K);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    for (int b = 0; b < kBatch; ++b)
        for (int i = 0; i < s.K; ++i) d[static_cast<std::size_t>(b) * s.K + i] = draw_from(rows[static_cast<std::size_t>(i)], U(rng));
    return d;
}

struct Hist {
    std::vector<std::int64_t> count;
    std::int64_t n = 0;
};

void add(Hist& h, const Column& c, std::int32_t tok) {
    if (h.count.empty()) h.count.assign(kSupport + 1, 0);
    ++h.n;
    for (int j = 0; j < kSupport; ++j) if (c.ids[static_cast<std::size_t>(j)] == tok) { ++h.count[static_cast<std::size_t>(j)]; return; }
    ++h.count[kSupport];
}

bool follows(const Hist& h, const Column& c, const char* label, bool verbose) {
    bool ok = h.n > 1000;
    double worst = 0.0;
    for (int j = 0; j < kSupport; ++j) {
        const double p     = c.p[static_cast<std::size_t>(j)];
        const double f     = static_cast<double>(h.count[static_cast<std::size_t>(j)]) / static_cast<double>(h.n);
        const double sigma = std::sqrt(std::max(p * (1.0 - p), 1e-12) / static_cast<double>(h.n));
        const double z     = std::fabs(f - p) / sigma;
        worst = std::max(worst, z);
        if (z > 5.0 && std::fabs(f - p) > 1e-4) ok = false;
    }
    if (h.count[kSupport] != 0) ok = false;
    if (verbose) std::cout << "    " << label << ": n=" << h.n << " worst z=" << worst
                           << " outside-support=" << h.count[kSupport] << (ok ? "  follows p\n" : "  DOES NOT follow p\n");
    return ok;
}

struct Stats {
    Hist first, second, bonus;
    std::int64_t trials = 0, accepted0 = 0;
};

Stats run_stats(const Setup& s, Mode mode, int launches, std::uint64_t seed_base, std::mt19937_64& rng,
                const std::vector<QRow>* wrong_rows = nullptr) {
    const DeviceBuffer d_logits = upload_logits(s);
    Stats st;
    const int cols = s.K + 1;
    for (int l = 0; l < launches; ++l) {
        const auto drafts = draw_drafts(s, s.qrows, rng);
        const Outputs o   = launch(s, d_logits, drafts, mode, false, seed_base + static_cast<std::uint64_t>(l) * kBatch, wrong_rows);
        for (int b = 0; b < kBatch; ++b) {
            ++st.trials;
            const int acc = o.accepted[static_cast<std::size_t>(b)];
            add(st.first, s.cols[0], o.licensed[static_cast<std::size_t>(b) * cols + 0]);
            if (acc >= 1) {
                ++st.accepted0;
                add(st.second, s.cols[1 % cols], o.licensed[static_cast<std::size_t>(b) * cols + 1]);
            }
            if (acc == s.K) add(st.bonus, s.cols[static_cast<std::size_t>(s.K)], o.licensed[static_cast<std::size_t>(b) * cols + s.K]);
        }
    }
    return st;
}

double overlap_mass(const Column& c, const QRow& q) {
    double sum = 0.0;
    for (int j = 0; j < kSupport; ++j) {
        double qj = 0.0;
        for (int w = 0; w < kW; ++w) if (q.ids[w] == c.ids[static_cast<std::size_t>(j)]) qj = q.prob[w];
        sum += std::min(c.p[static_cast<std::size_t>(j)], qj);
    }
    return sum;
}

int equivalence_leg(const Setup& s, std::mt19937_64& rng, const std::string& tag) {
    int failures = 0;
    const DeviceBuffer d_logits = upload_logits(s);
    for (int trial = 0; trial < 6; ++trial) {
        auto drafts = draw_drafts(s, s.qrows, rng);
        for (auto& d : drafts) if (rng() % 7 == 0) d = static_cast<std::int32_t>(rng() % static_cast<std::uint64_t>(s.V));
        const std::uint64_t seed = 0xABCD0000ull + static_cast<std::uint64_t>(trial) * 7777;
        const Outputs base       = launch(s, d_logits, drafts, Mode::None, false, seed, nullptr);
        const Outputs onehot     = launch(s, d_logits, drafts, Mode::OneHotRows, false, seed, nullptr);
        const Outputs unlisted   = launch(s, d_logits, drafts, Mode::UnlistedRows, false, seed, nullptr);
        if (!(onehot == base)) { std::cerr << tag << ": one-hot rows differ from no-proposal (trial " << trial << ")\n"; ++failures; }
        if (!(unlisted == base)) { std::cerr << tag << ": unlisted-draft rows differ from no-proposal (trial " << trial << ")\n"; ++failures; }
        const Outputs g_none = launch(s, d_logits, drafts, Mode::None, true, seed, nullptr);
        const Outputs g_rows = launch(s, d_logits, drafts, Mode::FromRows, true, seed, nullptr);
        if (!(g_none == g_rows)) { std::cerr << tag << ": greedy config reacted to a proposal (trial " << trial << ")\n"; ++failures; }
    }
    std::cout << "  " << tag << " E (one-hot==none, unlisted==none, greedy ignores): "
              << (failures == 0 ? "ok" : "FAIL") << "\n";
    return failures;
}

int exactness_leg(const Setup& s, std::mt19937_64& rng, const std::string& tag) {
    int failures = 0;
    constexpr int launches = 600;
    const Stats st = run_stats(s, Mode::FromRows, launches, 0x5EED0000ull, rng);
    std::cout << "  " << tag << " X/A (" << st.trials << " trials)\n";
    if (!follows(st.first, s.cols[0], "first emitted ~ p_0", true)) { ++failures; }
    if (s.K >= 1 && !follows(st.second, s.cols[1], "second emitted | draft 0 accepted ~ p_1", true)) { ++failures; }
    if (st.bonus.n > 2000 && !follows(st.bonus, s.cols[static_cast<std::size_t>(s.K)], "bonus | all accepted ~ p_K", true)) { ++failures; }
    const double expect = overlap_mass(s.cols[0], s.qrows[0]);
    const double got    = static_cast<double>(st.accepted0) / static_cast<double>(st.trials);
    const double sigma  = std::sqrt(expect * (1.0 - expect) / static_cast<double>(st.trials));
    std::cout << "    acceptance of draft 0 = " << got << "  expected sum min(p,q) = " << expect << "  (|z|=" << std::fabs(got - expect) / sigma << ")\n";
    if (std::fabs(got - expect) > 5.0 * sigma + 1e-4) { ++failures; }
    int am = 0;
    for (int w = 1; w < kW; ++w) if (s.qrows[0].prob[w] > s.qrows[0].prob[am]) am = w;
    double p_am = 0.0;
    for (int j = 0; j < kSupport; ++j) if (s.cols[0].ids[static_cast<std::size_t>(j)] == s.qrows[0].ids[am]) p_am = s.cols[0].p[static_cast<std::size_t>(j)];
    std::cout << "    (one-hot acceptance on this pair would be p(argmax q) = " << p_am << ")\n";
    return failures;
}

int mutant_leg(const Setup& s, std::mt19937_64& rng, const std::string& tag) {
    int failures = 0;
    constexpr int launches = 600;
    const Stats m1 = run_stats(s, Mode::None, launches, 0x6EED0000ull, rng);
    const bool m1_exact = follows(m1.first, s.cols[0], "M1 first emitted", true);
    double qp = 0.0;
    for (int j = 0; j < kSupport; ++j) {
        for (int w = 0; w < kW; ++w) {
            if (s.qrows[0].ids[w] == s.cols[0].ids[static_cast<std::size_t>(j)]) qp += s.cols[0].p[static_cast<std::size_t>(j)] * s.qrows[0].prob[w];
        }
    }
    const double overlap = overlap_mass(s.cols[0], s.qrows[0]);
    const double got     = static_cast<double>(m1.accepted0) / static_cast<double>(m1.trials);
    const double sigma   = std::sqrt(std::max(qp * (1.0 - qp), 1e-12) / static_cast<double>(m1.trials));
    const bool m1_acc_is_qp   = std::fabs(got - qp) <= 5.0 * sigma + 1e-4;
    const bool m1_gap_visible = std::fabs(got - overlap) > 5.0 * sigma;
    std::cout << "  " << tag << " M1 (drawn drafts verified as one-hot): exact=" << (m1_exact ? "yes" : "NO")
              << " acceptance=" << got << " (sum q*p=" << qp << ", sum min(p,q)=" << overlap << ")  "
              << ((m1_exact && m1_acc_is_qp && m1_gap_visible) ? "caught by the acceptance leg" : "NOT CAUGHT (FAIL)") << "\n";
    if (!(m1_exact && m1_acc_is_qp && m1_gap_visible)) ++failures;
    std::vector<QRow> wrong = s.qrows;
    for (auto& r : wrong) {
        std::reverse(r.prob, r.prob + kW);
    }
    const Stats m2 = run_stats(s, Mode::WrongRows, launches, 0x7EED0000ull, rng, &wrong);
    const bool m2_follows = follows(m2.first, s.cols[0], "MUTANT 2 first emitted", false);
    std::cout << "  " << tag << " M2 (wrong q row handed to the op): " << (m2_follows ? "NOT CAUGHT (FAIL)" : "caught") << "\n";
    if (m2_follows) ++failures;
    return failures;
}

std::uint64_t t_splitmix(std::uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
float t_uniform(std::uint64_t seed, int position, int purpose, unsigned int sub) {
    std::uint64_t key = t_splitmix(seed ^ (static_cast<std::uint64_t>(static_cast<unsigned int>(position)) * 0xD1B54A32D192ED03ull));
    key = t_splitmix(key ^ (static_cast<std::uint64_t>(static_cast<unsigned int>(purpose)) << 21) ^ (static_cast<std::uint64_t>(sub) * 0x2545F4914F6CDD1Dull));
    return static_cast<float>(static_cast<unsigned int>(key >> 40)) * (1.0f / 16777216.0f);
}

std::vector<int> kernel_order(const Column& c) {
    std::vector<int> o(kSupport);
    for (int j = 0; j < kSupport; ++j) o[static_cast<std::size_t>(j)] = j;
    auto logit = [&](int j) { return bf16_to_f32(c.bf16[static_cast<std::size_t>(c.ids[static_cast<std::size_t>(j)])]); };
    std::sort(o.begin(), o.end(), [&](int a, int b) {
        const float la = logit(a), lb = logit(b);
        return la > lb || (la == lb && c.ids[static_cast<std::size_t>(a)] < c.ids[static_cast<std::size_t>(b)]);
    });
    return o;
}

struct HostBlock { int tau = 0; std::int32_t tstar = -1; };

HostBlock host_block(const Setup& s, const std::vector<std::vector<int>>& order, const std::int32_t* drafts, std::uint64_t seed, int L) {
    const int K = s.K;
    double P = 1.0;
    HostBlock hb;
    for (int i = 0; i <= K; ++i) {
        const Column& c = s.cols[static_cast<std::size_t>(i)];
        const std::vector<int>& ord = order[static_cast<std::size_t>(i)];
        double qd = 0.0;
        if (i < K) {
            for (int w = 0; w < kW; ++w) if (s.qrows[static_cast<std::size_t>(i)].ids[w] == drafts[i]) qd = s.qrows[static_cast<std::size_t>(i)].prob[w];
        }
        const bool one_hot = !(qd > 0.0);
        auto q_of = [&](std::int32_t tok) {
            if (one_hot) return tok == drafts[i] ? 1.0 : 0.0;
            for (int w = 0; w < kW; ++w) if (s.qrows[static_cast<std::size_t>(i)].ids[w] == tok) return s.qrows[static_cast<std::size_t>(i)].prob[w];
            return 0.0;
        };
        double mass = 0.0, h = P;
        if (i < K) {
            for (int j = 0; j < kSupport; ++j) mass += std::max(P * c.p[static_cast<std::size_t>(j)] - q_of(c.ids[static_cast<std::size_t>(j)]), 0.0);
            const double denom = mass + 1.0 - P;
            h = denom > 0.0 ? mass / denom : 1.0;
        }
        const float eta = t_uniform(seed, L + i, ops::kSamplePurposeSpeculativeAccept, static_cast<unsigned int>(L + 1));
        if (i == 0 || static_cast<double>(eta) < h) {
            hb.tau = i;
            if (i == K) {
                const double goal = static_cast<double>(t_uniform(seed, L + K + 1, ops::kSamplePurposeSpeculativeBonus, 0u));
                double acc = 0.0;
                std::int32_t pick = c.ids[static_cast<std::size_t>(ord[0])];
                for (int r = 0; r < kSupport; ++r) {
                    const int j = ord[static_cast<std::size_t>(r)];
                    acc += c.p[static_cast<std::size_t>(j)];
                    pick = c.ids[static_cast<std::size_t>(j)];
                    if (goal < acc) break;
                }
                hb.tstar = pick;
            } else {
                const double goal = static_cast<double>(t_uniform(seed, L + i + 1, ops::kSamplePurposeSpeculativeCorrection, 0u)) * mass;
                if (!(mass > 0.0)) {
                    hb.tstar = c.ids[static_cast<std::size_t>(ord[0])];
                } else {
                    double acc = 0.0;
                    std::int32_t pick = c.ids[static_cast<std::size_t>(ord[0])];
                    for (int r = 0; r < kSupport; ++r) {
                        const int j = ord[static_cast<std::size_t>(r)];
                        const double w = std::max(P * c.p[static_cast<std::size_t>(j)] - q_of(c.ids[static_cast<std::size_t>(j)]), 0.0);
                        if (!(w > 0.0)) continue;
                        acc += w;
                        pick = c.ids[static_cast<std::size_t>(j)];
                        if (goal < acc) break;
                    }
                    hb.tstar = pick;
                }
            }
        }
        if (i < K) {
            double pd = 0.0;
            for (int j = 0; j < kSupport; ++j) if (c.ids[static_cast<std::size_t>(j)] == drafts[i]) pd = c.p[static_cast<std::size_t>(j)];
            P = std::min(P * pd / (one_hot ? 1.0 : qd), 1.0);
        }
    }
    return hb;
}

int block_reference_leg(const Setup& s, std::mt19937_64& rng, const std::string& tag, Mode mode) {
    int failures = 0;
    const int K = s.K, cols = K + 1;
    const DeviceBuffer d_logits = upload_logits(s);
    std::vector<std::vector<int>> order;
    for (int j = 0; j <= K; ++j) order.push_back(kernel_order(s.cols[static_cast<std::size_t>(j)]));
    std::int64_t trials = 0, mismatches = 0;
    std::int64_t tau_hist[8] = {0};
    Setup eff = s;
    if (mode == Mode::None) for (auto& r : eff.qrows) for (int w = 0; w < kW; ++w) { r.ids[w] = -1; r.prob[w] = 0.0; }
    for (int l = 0; l < 40; ++l) {
        auto drafts = draw_drafts(s, s.qrows, rng);
        const std::uint64_t seed_base = 0xB10C0000ull + static_cast<std::uint64_t>(l) * kBatch;
        std::vector<std::int32_t> lens(static_cast<std::size_t>(kBatch));
        for (int b = 0; b < kBatch; ++b) lens[static_cast<std::size_t>(b)] = 500 + static_cast<std::int32_t>(rng() % 4000);
        const Outputs o = launch(s, d_logits, drafts, mode, false, seed_base, nullptr, true, &lens);
        for (int b = 0; b < kBatch; ++b) {
            const HostBlock hb = host_block(eff, order, drafts.data() + static_cast<std::size_t>(b) * K, seed_base + static_cast<std::uint64_t>(b), lens[static_cast<std::size_t>(b)]);
            ++trials;
            bool ok = o.accepted[static_cast<std::size_t>(b)] == hb.tau && o.counts[static_cast<std::size_t>(b)] == hb.tau + 1 &&
                      o.anchors[static_cast<std::size_t>(b)] == hb.tstar && o.lengths[static_cast<std::size_t>(b)] == lens[static_cast<std::size_t>(b)] + hb.tau + 1;
            for (int j = 0; ok && j < hb.tau; ++j) ok = o.licensed[static_cast<std::size_t>(b) * cols + j] == drafts[static_cast<std::size_t>(b) * K + j];
            ok = ok && o.licensed[static_cast<std::size_t>(b) * cols + hb.tau] == hb.tstar;
            if (!ok) ++mismatches;
            if (hb.tau < 8) ++tau_hist[hb.tau];
        }
    }
    std::cout << "  " << tag << " B-R (" << (mode == Mode::None ? "no rows" : "q rows") << ", block kernel vs host transcription, " << trials << " trials): " << mismatches
              << " mismatches; tau histogram";
    for (int j = 0; j <= K && j < 8; ++j) std::cout << " " << j << ":" << tau_hist[j];
    std::cout << (mismatches <= 3 ? "  ok\n" : "  FAIL\n");
    if (mismatches > 3) ++failures;
    if (!(tau_hist[0] > 100 && (K == 0 || tau_hist[1] > 100))) { std::cout << "    B-R VACUOUS: tau histogram too narrow\n"; ++failures; }
    return failures;
}

struct StreamStats {
    Hist first, second;
    std::vector<std::int64_t> joint;
    std::int64_t trials = 0, outside = 0;
    double produced_sum = 0.0, produced_sq = 0.0;
};

StreamStats run_stream(const Setup& s1, const Setup& s2, Mode mode, bool block, int launches, std::uint64_t seed_base, std::mt19937_64& rng,
                       const std::vector<QRow>* wrong1 = nullptr, const std::vector<QRow>* wrong2 = nullptr) {
    const DeviceBuffer d_logits1 = upload_logits(s1), d_logits2 = upload_logits(s2);
    StreamStats st;
    st.joint.assign(static_cast<std::size_t>(kSupport) * kSupport, 0);
    const int cols = s1.K + 1;
    for (int l = 0; l < launches; ++l) {
        const std::uint64_t sb = seed_base + static_cast<std::uint64_t>(l) * kBatch;
        const auto drafts1     = draw_drafts(s1, s1.qrows, rng);
        const Outputs o1       = launch(s1, d_logits1, drafts1, mode, false, sb, wrong1, block);
        const auto drafts2     = draw_drafts(s2, s2.qrows, rng);
        const Outputs o2       = launch(s2, d_logits2, drafts2, mode, false, sb, wrong2, block, &o1.lengths);
        for (int b = 0; b < kBatch; ++b) {
            ++st.trials;
            const int produced = o1.counts[static_cast<std::size_t>(b)];
            st.produced_sum += produced;
            st.produced_sq += static_cast<double>(produced) * produced;
            const std::int32_t y1 = o1.licensed[static_cast<std::size_t>(b) * cols + 0];
            const std::int32_t y2 = produced >= 2 ? o1.licensed[static_cast<std::size_t>(b) * cols + 1] : o2.licensed[static_cast<std::size_t>(b) * cols + 0];
            add(st.first, s1.cols[0], y1);
            add(st.second, s1.cols[1], y2);
            int i1 = -1, i2 = -1;
            for (int j = 0; j < kSupport; ++j) {
                if (s1.cols[0].ids[static_cast<std::size_t>(j)] == y1) i1 = j;
                if (s1.cols[1].ids[static_cast<std::size_t>(j)] == y2) i2 = j;
            }
            if (i1 < 0 || i2 < 0) ++st.outside; else ++st.joint[static_cast<std::size_t>(i1) * kSupport + i2];
        }
    }
    return st;
}

double joint_z(const StreamStats& st, const Column& c0, const Column& c1, int* dof_out) {
    double chi2 = 0.0;
    int cells   = 0;
    for (int i = 0; i < kSupport; ++i) {
        for (int j = 0; j < kSupport; ++j) {
            const double expct = c0.p[static_cast<std::size_t>(i)] * c1.p[static_cast<std::size_t>(j)] * static_cast<double>(st.trials);
            if (expct < 10.0) continue;
            const double d = static_cast<double>(st.joint[static_cast<std::size_t>(i) * kSupport + j]) - expct;
            chi2 += d * d / expct;
            ++cells;
        }
    }
    const int dof = std::max(1, cells - 1);
    if (dof_out != nullptr) *dof_out = dof;
    return (chi2 - dof) / std::sqrt(2.0 * dof);
}

bool stream_ok(const StreamStats& st, const Setup& s1, const std::string& what, bool verbose) {
    bool ok = true;
    ok &= follows(st.first, s1.cols[0], (what + ": first token ~ p_0").c_str(), verbose);
    ok &= follows(st.second, s1.cols[1], (what + ": second stream token ~ p_1").c_str(), verbose);
    int dof = 0;
    const double z = joint_z(st, s1.cols[0], s1.cols[1], &dof);
    const bool joint_ok = z < 5.0 && st.outside == 0;
    if (verbose) std::cout << "    " << what << ": joint (y1,y2) ~ p_0 x p_1: chi2 z=" << z << " (dof " << dof << ")  outside-support=" << st.outside << (joint_ok ? "  ok\n" : "  REJECTED\n");
    return ok && joint_ok;
}

int block_stream_leg(const Setup& s_ext, std::mt19937_64& rng, const std::string& tag) {
    int failures = 0;
    const int K = s_ext.K;
    Setup s1 = s_ext, s2 = s_ext;
    s1.cols.assign(s_ext.cols.begin(), s_ext.cols.begin() + K + 1);
    s1.qrows.assign(s_ext.qrows.begin(), s_ext.qrows.begin() + K);
    s2.cols.assign(s_ext.cols.begin() + 1, s_ext.cols.end());
    s2.qrows.assign(s_ext.qrows.begin() + 1, s_ext.qrows.end());
    constexpr int launches = 600;
    const StreamStats blk = run_stream(s1, s2, Mode::FromRows, true, launches, 0xB10C1000ull, rng);
    const StreamStats tok = run_stream(s1, s2, Mode::FromRows, false, launches, 0xB10C2000ull, rng);
    std::cout << "  " << tag << " B-X (block verification, " << blk.trials << " stream trials)\n";
    if (!stream_ok(blk, s1, "block", true)) { std::cout << "    B-X FAIL\n"; ++failures; }
    std::cout << "  " << tag << " B-C (control: token verification through the same harness)\n";
    if (!stream_ok(tok, s1, "token", true)) { std::cout << "    B-C FAIL (the harness rejects the known-exact algorithm)\n"; ++failures; }
    const double mb = blk.produced_sum / static_cast<double>(blk.trials), mt = tok.produced_sum / static_cast<double>(tok.trials);
    const double vb = blk.produced_sq / static_cast<double>(blk.trials) - mb * mb, vt = tok.produced_sq / static_cast<double>(tok.trials) - mt * mt;
    const double sigma = std::sqrt(vb / static_cast<double>(blk.trials) + vt / static_cast<double>(tok.trials));
    std::cout << "  " << tag << " B-G tokens/round: block " << mb << "  token " << mt << "  (+" << 100.0 * (mb / mt - 1.0) << " %, diff/sigma = " << (mb - mt) / sigma << ")\n";
    if (mb - mt < -5.0 * sigma) { std::cout << "    B-G FAIL: block verification commits FEWER tokens than token verification\n"; ++failures; }
    std::vector<QRow> w1 = s1.qrows, w2 = s2.qrows;
    for (auto& r : w1) std::reverse(r.prob, r.prob + kW);
    for (auto& r : w2) std::reverse(r.prob, r.prob + kW);
    const StreamStats mut = run_stream(s1, s2, Mode::WrongRows, true, launches, 0xB10C3000ull, rng, &w1, &w2);
    const bool mut_ok = stream_ok(mut, s1, "MUTANT wrong rows", false);
    std::cout << "  " << tag << " B-M (block verification handed wrong q rows): " << (mut_ok ? "NOT CAUGHT (FAIL)" : "caught") << "\n";
    if (mut_ok) ++failures;
    const StreamStats oh = run_stream(s1, s2, Mode::None, true, 300, 0xB10C4000ull, rng);
    std::cout << "  " << tag << " B-X0 (block verification, no rows = point-mass drafts drawn from q)\n";
    if (!stream_ok(oh, s1, "block/no rows", true)) { std::cout << "    B-X0 FAIL\n"; ++failures; }
    return failures;
}

}

int main() {
    if (cuda_unavailable()) {
        std::cout << "speculative_proposal: SKIP (CUDA unavailable)\n";
        return 77;
    }
    int failures = 0;
    std::mt19937_64 rng(0x57C0A57ull);
    struct Shape { int V, K; };
    for (const Shape sh : {Shape{200, 1}, Shape{200, 3}, Shape{4096, 1}, Shape{4096, 3}}) {
        Setup s;
        s.V = sh.V;
        s.K = sh.K;
        for (int j = 0; j <= sh.K; ++j) s.cols.push_back(make_column(sh.V, rng, 1.1));
        for (int i = 0; i < sh.K; ++i) s.qrows.push_back(make_qrow(s.cols[static_cast<std::size_t>(i)], sh.V, rng, 0.35));
        const std::string tag = "V=" + std::to_string(sh.V) + " K=" + std::to_string(sh.K);
        std::cout << tag << "\n";
        try {
            failures += equivalence_leg(s, rng, tag);
            failures += exactness_leg(s, rng, tag);
            failures += mutant_leg(s, rng, tag);
            failures += block_reference_leg(s, rng, tag, Mode::FromRows);
            failures += block_reference_leg(s, rng, tag, Mode::None);
            {
                Setup se = s;
                se.cols.push_back(make_column(sh.V, rng, 1.1));
                se.qrows.push_back(make_qrow(se.cols[static_cast<std::size_t>(sh.K)], sh.V, rng, 0.35));
                failures += block_stream_leg(se, rng, tag);
            }
        } catch (const std::exception& e) {
            std::cerr << tag << ": exception: " << e.what() << "\n";
            ++failures;
        }
    }
    if (failures != 0) {
        std::cerr << "speculative_proposal failures=" << failures << "\n";
        return 1;
    }
    std::cout << "speculative_proposal: PASS\n";
    return 0;
}
