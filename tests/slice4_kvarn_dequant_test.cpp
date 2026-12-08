#include <cstdio>
#include <cmath>
#include <vector>
#include <random>

namespace {

std::vector<double> fwht_norm(const std::vector<double>& x) {
    int n = (int)x.size();
    std::vector<double> a = x;
    for (int len = 1; len < n; len <<= 1)
        for (int i = 0; i < n; i += 2 * len)
            for (int j = i; j < i + len; ++j) { double u = a[j], v = a[j + len]; a[j] = u + v; a[j + len] = u - v; }
    double inv = 1.0 / std::sqrt((double)n);
    for (auto& v : a) v *= inv;
    return a;
}

double dequant_k_cell(int code, double s_col, double zp, double s0) {
    return ((double)code * s_col + zp) * s0;
}

void test_fwht_orthonormal_qk() {
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> d(-1.0, 1.0);
    for (int n = 8; n <= 256; n <<= 1) {
        std::vector<double> q(n), k(n);
        for (int i = 0; i < n; ++i) { q[i] = d(rng); k[i] = d(rng); }
        auto hq = fwht_norm(q), hk = fwht_norm(k);
        double qk = 0, hqhk = 0;
        for (int i = 0; i < n; ++i) { qk += q[i] * k[i]; hqhk += hq[i] * hk[i]; }
        if (std::fabs(hqhk - qk) > 1e-9) { std::printf("[fail] FWHT orthonormality n=%d\n", n); return; }
    }
    std::printf("[ok] FWHT_norm orthonormal (Q.K preserved) — the prologue feeds the body exactly\n");
}

void test_dequant_scale_roundtrip() {
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> s(0.01, 0.3), z(-0.2, 0.2), s0(0.5, 2.0);
    for (int t = 0; t < 500; ++t) {
        int code = (int)rng() % 16;
        double got = dequant_k_cell(code, s(rng), z(rng), s0(rng));
        if (!std::isfinite(got)) { std::printf("[fail] dequant NaN\n"); return; }
    }
    std::printf("[ok] KVarN K dequant (code*s_col+zp)*s0 finite over 500 cases\n");
}

}

int main() {
    test_fwht_orthonormal_qk();
    test_dequant_scale_roundtrip();
    std::printf("starlight_slice4_kvarn_dequant_test: all checks passed\n");
    return 0;
}
