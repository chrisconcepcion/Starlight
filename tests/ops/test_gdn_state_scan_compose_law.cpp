#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

namespace {

constexpr int kDk = 128;
constexpr int kDv = 128;
constexpr int kBT = 64;

struct Operator {
    std::vector<double> m;
    std::vector<double> b;
};

struct ChunkInputs {
    std::vector<double> w;
    std::vector<double> u;
    std::vector<double> k;
    std::vector<double> g;
};

void literal_step(const ChunkInputs& c, const std::vector<double>& s_in,
                  std::vector<double>& s_out) {
    const double g_end = c.g[kBT - 1];
    const double gamma = std::exp(g_end);
    s_out.assign(static_cast<std::size_t>(kDk) * kDv, 0.0);
    std::vector<double> vnew(static_cast<std::size_t>(kBT) * kDv, 0.0);
    for (int t = 0; t < kBT; ++t) {
        const double dec = std::exp(g_end - c.g[t]);
        for (int v = 0; v < kDv; ++v) {
            double g = 0.0;
            for (int kk = 0; kk < kDk; ++kk) { g += c.w[t * kDk + kk] * s_in[kk * kDv + v]; }
            vnew[static_cast<std::size_t>(t) * kDv + v] = c.u[t * kDv + v] - g;
        }
    }
    for (int t = 0; t < kBT; ++t) {
        const double dec = std::exp(g_end - c.g[t]);
        for (int kk = 0; kk < kDk; ++kk) {
            const double kv = c.k[t * kDk + kk] * dec;
            if (kv == 0.0) { continue; }
            const double* row = &vnew[static_cast<std::size_t>(t) * kDv];
            double* out = &s_out[static_cast<std::size_t>(kk) * kDv];
            for (int v = 0; v < kDv; ++v) { out[v] += kv * row[v]; }
        }
    }
    for (std::size_t i = 0; i < s_out.size(); ++i) { s_out[i] += gamma * s_in[i]; }
}

Operator derive_operator(const ChunkInputs& c) {
    Operator op;
    op.m.assign(static_cast<std::size_t>(kDk) * kDv, 0.0);
    op.b.assign(static_cast<std::size_t>(kDk) * kDv, 0.0);
    const double g_end = c.g[kBT - 1];
    const double gamma = std::exp(g_end);
    for (int t = 0; t < kBT; ++t) {
        const double dec = std::exp(g_end - c.g[t]);
        for (int kk = 0; kk < kDk; ++kk) {
            const double kv = c.k[t * kDk + kk] * dec;
            if (kv == 0.0) { continue; }
            double* m_row = &op.m[static_cast<std::size_t>(kk) * kDv];
            double* b_row = &op.b[static_cast<std::size_t>(kk) * kDv];
            for (int v = 0; v < kDv; ++v) {
                m_row[v] -= kv * c.w[t * kDk + v];
                b_row[v] += kv * c.u[t * kDv + v];
            }
        }
    }
    for (int kk = 0; kk < kDk; ++kk) {
        op.m[static_cast<std::size_t>(kk) * kDv + kk] += gamma;
    }
    return op;
}

void apply_operator(const Operator& op, const std::vector<double>& s,
                    std::vector<double>& s_out) {
    s_out.assign(s.size(), 0.0);
    for (int kk = 0; kk < kDk; ++kk) {
        const double* m_row = &op.m[static_cast<std::size_t>(kk) * kDv];
        double* out = &s_out[static_cast<std::size_t>(kk) * kDv];
        for (int j = 0; j < kDk; ++j) { out[j] += op.b[static_cast<std::size_t>(kk) * kDv + j]; }
        for (int r = 0; r < kDk; ++r) {
            const double m = m_row[r];
            if (m == 0.0) { continue; }
            const double* s_row = &s[static_cast<std::size_t>(r) * kDv];
            for (int j = 0; j < kDk; ++j) { out[j] += m * s_row[j]; }
        }
    }
}

Operator compose(const Operator& op2, const Operator& op1) {
    Operator out;
    out.m.assign(static_cast<std::size_t>(kDk) * kDv, 0.0);
    out.b.assign(static_cast<std::size_t>(kDk) * kDv, 0.0);
    for (int i = 0; i < kDk; ++i) {
        const double* m2_row = &op2.m[static_cast<std::size_t>(i) * kDk];
        double* m_row = &out.m[static_cast<std::size_t>(i) * kDk];
        double* b_row = &out.b[static_cast<std::size_t>(i) * kDk];
        for (int j = 0; j < kDv; ++j) { b_row[j] += op2.b[static_cast<std::size_t>(i) * kDv + j]; }
        for (int r = 0; r < kDk; ++r) {
            const double m2 = m2_row[r];
            if (m2 == 0.0) { continue; }
            const double* m1_row = &op1.m[static_cast<std::size_t>(r) * kDk];
            const double* b1_row = &op1.b[static_cast<std::size_t>(r) * kDk];
            for (int j = 0; j < kDv; ++j) {
                m_row[j] += m2 * m1_row[j];
                b_row[j] += m2 * b1_row[j];
            }
        }
    }
    return out;
}

std::vector<Operator> prefix_scan(const std::vector<Operator>& ops) {
    const std::size_t n = ops.size();
    std::vector<Operator> cur = ops;
    for (std::size_t d = 1; d < n; d <<= 1) {
        std::vector<Operator> next = cur;
        for (std::size_t i = d; i < n; ++i) { next[i] = compose(cur[i], cur[i - d]); }
        cur = std::move(next);
    }
    return cur;
}

struct Case {
    const char* name;
    int nt;
    std::uint32_t seed;
    double entry_scale;
    double g_lo;
};

double rel_l2(const std::vector<double>& a, const std::vector<double>& b) {
    double num = 0.0;
    double den = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double d  = a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return std::sqrt(num) / std::sqrt(den + 1e-300);
}

ChunkInputs random_chunk(std::mt19937_64& rng, double entry_scale, double g_lo) {
    std::normal_distribution<double> entry(0.0, entry_scale);
    std::uniform_real_distribution<double> log_decay(g_lo, 0.0);
    ChunkInputs c;
    c.w.resize(static_cast<std::size_t>(kBT) * kDk);
    c.u.resize(static_cast<std::size_t>(kBT) * kDv);
    c.k.resize(static_cast<std::size_t>(kBT) * kDk);
    c.g.resize(kBT);
    for (double& x : c.w) { x = entry(rng); }
    for (double& x : c.u) { x = entry(rng); }
    for (double& x : c.k) { x = entry(rng); }
    double cum = 0.0;
    for (double& x : c.g) {
        cum += log_decay(rng);
        x = cum;
    }
    return c;
}

bool run_case(const Case& test_case) {
    std::mt19937_64 rng(test_case.seed);
    std::vector<ChunkInputs> chunks;
    chunks.reserve(test_case.nt);
    for (int i = 0; i < test_case.nt; ++i) {
        chunks.push_back(random_chunk(rng, test_case.entry_scale, test_case.g_lo));
    }
    std::normal_distribution<double> entry(0.0, 0.5);
    std::vector<double> s0_a(static_cast<std::size_t>(kDk) * kDv);
    std::vector<double> s0_b(static_cast<std::size_t>(kDk) * kDv);
    for (double& x : s0_a) { x = entry(rng); }
    for (double& x : s0_b) { x = entry(rng); }

    std::vector<std::vector<double>> walk_a(test_case.nt + 1);
    std::vector<std::vector<double>> walk_b(test_case.nt + 1);
    walk_a[0] = s0_a;
    walk_b[0] = s0_b;
    for (int i = 0; i < test_case.nt; ++i) {
        literal_step(chunks[i], walk_a[i], walk_a[i + 1]);
        literal_step(chunks[i], walk_b[i], walk_b[i + 1]);
    }

    double worst_step = 0.0;
    for (int i = 0; i < test_case.nt; ++i) {
        const Operator op = derive_operator(chunks[i]);
        std::vector<double> got_a, got_b;
        apply_operator(op, walk_a[i], got_a);
        apply_operator(op, walk_b[i], got_b);
        worst_step = std::max(worst_step, rel_l2(got_a, walk_a[i + 1]));
        worst_step = std::max(worst_step, rel_l2(got_b, walk_b[i + 1]));
    }

    std::vector<Operator> ops;
    ops.reserve(test_case.nt);
    for (int i = 0; i < test_case.nt; ++i) { ops.push_back(derive_operator(chunks[i])); }
    const std::vector<Operator> prefixes = prefix_scan(ops);
    double worst_scan = 0.0;
    std::vector<double> got_a, got_b;
    for (int i = 0; i < test_case.nt; ++i) {
        apply_operator(prefixes[i], s0_a, got_a);
        apply_operator(prefixes[i], s0_b, got_b);
        worst_scan = std::max(worst_scan, rel_l2(got_a, walk_a[i + 1]));
        worst_scan = std::max(worst_scan, rel_l2(got_b, walk_b[i + 1]));
    }

    const bool pass = worst_step < 1e-9 && worst_scan < 1e-9;
    std::printf("%-28s nt=%3d  single-step relL2=%.3e  scan relL2=%.3e  %s\n", test_case.name,
                test_case.nt, worst_step, worst_scan, pass ? "PASS" : "FAIL");
    return pass;
}

}

int main() {
    const std::vector<Case> cases = {
        {"unit/decay", 1, 0x5ced0001u, 0.10, -0.20},
        {"unit/pair", 2, 0x5ced0002u, 0.10, -0.20},
        {"unit/odd-3", 3, 0x5ced0003u, 0.10, -0.20},
        {"unit/serving-shape", 20, 0x5ced0004u, 0.10, -0.20},
        {"unit/non-pow2-33", 33, 0x5ced0005u, 0.10, -0.20},
        {"near-unity-gamma/serving", 20, 0x5ced0006u, 0.10, -0.005},
        {"near-unity-gamma/33", 33, 0x5ced0007u, 0.10, -0.005},
        {"aggressive/serving", 20, 0x5ced0008u, 0.30, -0.20},
        {"aggressive/non-pow2-33", 33, 0x5ced0009u, 0.30, -0.20},
    };
    bool all_pass = true;
    for (const Case& test_case : cases) { all_pass = run_case(test_case) && all_pass; }
    if (all_pass) {
        std::printf("compose law: ALL PASS\n");
        return 0;
    }
    std::printf("compose law: FAILURES PRESENT\n");
    return 1;
}
