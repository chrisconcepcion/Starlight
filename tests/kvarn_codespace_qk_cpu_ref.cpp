#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <random>
#include <vector>

static constexpr int D = 256;
static constexpr int N = 64;
static constexpr int T = 4;

static void hadamard256(float* a) {
    for (int h = 1; h < D; h <<= 1)
        for (int i = 0; i < D; i += h << 1)
            for (int j = i; j < i + h; ++j) {
                float x = a[j], y = a[j + h];
                a[j] = x + y; a[j + h] = x - y;
            }
}
static void rot_q(float* q) { hadamard256(q); for (int d = 0; d < D; ++d) q[d] /= 16.0f; }

static float bf16_round(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t r = (u + 0x8000u + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&x, &r, 4); return x;
}

int main() {
    std::mt19937 rng(20260827u);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::uniform_int_distribution<int> nib(0, 15);

    double worstA = 0.0, worstB = 0.0;
    const int TRIALS = 200;
    for (int t = 0; t < TRIALS; ++t) {
        std::vector<float> kc0(D), kzp(D), sr(N);
        for (int d = 0; d < D; ++d) { kc0[d] = 0.02f + 0.01f * std::fabs(uni(rng)); kzp[d] = 0.05f * uni(rng); }
        for (int g = 0; g < N; ++g) sr[g] = 0.03f + 0.01f * std::fabs(uni(rng));
        std::vector<int> code(N * D);
        for (auto& c : code) c = nib(rng);
        std::vector<float> qrot(T * D);
        for (int i = 0; i < T * D; ++i) qrot[i] = uni(rng);

        double a_err2 = 0.0, a_ref2 = 0.0;
        for (int q = 0; q < T; ++q) {
            const float* qr = &qrot[q * D];
            std::vector<float> qpp(D); float c0 = 0.f;
            for (int d = 0; d < D; ++d) { qpp[d] = qr[d] * kc0[d]; c0 += qr[d] * kzp[d]; }
            for (int g = 0; g < N; ++g) {
                double dot_cs = 0.0;
                double score_dq = 0.0;
                for (int d = 0; d < D; ++d) {
                    double cv = code[g * D + d];
                    dot_cs += (double)qpp[d] * cv;
                    double kval = (cv * kc0[d] + kzp[d]) * sr[g];
                    score_dq += (double)qr[d] * kval;
                }
                double score_cs = (double)sr[g] * (dot_cs + (double)c0);
                double e = score_cs - score_dq;
                a_err2 += e * e; a_ref2 += score_dq * score_dq;
            }
        }
        worstA = std::max(worstA, std::sqrt(a_err2 / (a_ref2 + 1e-12)));

        std::vector<float> V(N * D), vrot(N * D);
        for (int g = 0; g < N; ++g) {
            for (int d = 0; d < D; ++d) V[g * D + d] = uni(rng);
            std::memcpy(&vrot[g * D], &V[g * D], D * sizeof(float));
            hadamard256(&vrot[g * D]);
            for (int d = 0; d < D; ++d) vrot[g * D + d] /= 16.0f;
        }
        for (int q = 0; q < T; ++q) {
            const float* qr = &qrot[q * D];
            std::vector<float> qpp(D); float c0 = 0.f;
            for (int d = 0; d < D; ++d) { qpp[d] = qr[d] * kc0[d]; c0 += qr[d] * kzp[d]; }
            std::vector<float> s_ref(N), s_cs(N);
            for (int g = 0; g < N; ++g) {
                double dot_cs = 0.0, dq = 0.0;
                for (int d = 0; d < D; ++d) {
                    double cv = code[g * D + d];
                    dot_cs += (double)qpp[d] * cv;
                    dq += (double)qr[d] * ((cv * kc0[d] + kzp[d]) * sr[g]);
                }
                s_ref[g] = (float)dq;
                s_cs[g]  = (float)((double)sr[g] * (dot_cs + (double)c0));
            }
            auto softmax = [](std::vector<float>& s) {
                float m = *std::max_element(s.begin(), s.end()); double l = 0;
                for (auto& x : s) { x = (float)std::exp((double)(x - m)); l += x; }
                for (auto& x : s) x /= (float)l;
            };
            softmax(s_ref); softmax(s_cs);
            std::vector<float> out_ref(D, 0.f), acc(D, 0.f);
            for (int g = 0; g < N; ++g)
                for (int d = 0; d < D; ++d) {
                    out_ref[d] += s_ref[g] * V[g * D + d];
                    acc[d]     += s_cs[g]  * vrot[g * D + d];
                }
            hadamard256(acc.data());
            for (int d = 0; d < D; ++d) acc[d] /= 16.0f;
            double nr = 0, nd = 0;
            for (int d = 0; d < D; ++d) { double e = acc[d] - out_ref[d]; nr += e * e; nd += (double)out_ref[d] * out_ref[d]; }
            worstB = std::max(worstB, std::sqrt(nr / (nd + 1e-12)));
        }
    }

    std::printf("M1 code-space QK CPU validation (%d trials, D=%d N=%d T=%d)\n", TRIALS, D, N, T);
    std::printf("  Test A  folding identity  score_cs == score_dq : worst rel_err = %.3e\n", worstA);
    std::printf("  Test B  end-to-end code-space attn == dequant  : worst rel_l2  = %.3e\n", worstB);
    bool passA = worstA < 1e-5;
    bool passB = worstB < 1e-5;
    std::printf("  %s\n", (passA && passB) ? "M1 PASS" : "M1 FAIL");
    return (passA && passB) ? 0 : 1;
}
