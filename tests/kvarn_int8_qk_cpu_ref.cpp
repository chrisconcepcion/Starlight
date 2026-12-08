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

static float bf16_round(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t r = (u + 0x8000u + ((u >> 16) & 1u)) & 0xFFFF0000u;
    std::memcpy(&x, &r, 4); return x;
}
static int8_t s8_round(float v) {
    float r = std::nearbyintf(v);
    if (r > 127.f) r = 127.f; if (r < -128.f) r = -128.f;
    return (int8_t)r;
}

int main() {
    std::mt19937 rng(20260828u);
    std::normal_distribution<float> nrm(0.f, 1.f);
    std::uniform_real_distribution<float> uni(-1.f, 1.f);
    std::uniform_int_distribution<int> nib(0, 15);

    double worst_i8_score = 0, worst_bf16_score = 0;
    double worst_i8_attn = 0, worst_bf16_attn = 0;
    const int TRIALS = 400;
    for (int t = 0; t < TRIALS; ++t) {
        std::vector<float> kc0(D), kzp(D), sr(N);
        for (int d = 0; d < D; ++d) { kc0[d] = 0.02f + 0.01f * std::fabs(uni(rng)); kzp[d] = 0.05f * uni(rng); }
        for (int g = 0; g < N; ++g) sr[g] = 0.03f + 0.01f * std::fabs(uni(rng));
        std::vector<int> code(N * D);
        for (auto& c : code) c = nib(rng);
        std::vector<float> qrot(T * D);
        for (auto& v : qrot) v = nrm(rng);

        double i8_e2 = 0, i8_r2 = 0, bf_e2 = 0, bf_r2 = 0;
        for (int q = 0; q < T; ++q) {
            const float* qr = &qrot[q * D];
            std::vector<float> qpp(D); float c0 = 0.f;
            float mx = 0.f;
            for (int d = 0; d < D; ++d) { qpp[d] = qr[d] * kc0[d]; c0 += qr[d] * kzp[d]; mx = std::max(mx, std::fabs(qpp[d])); }
            float qs = mx / 127.f; if (qs <= 0) qs = 1e-9f;
            std::vector<int8_t> q8(D);
            for (int d = 0; d < D; ++d) q8[d] = s8_round(qpp[d] / qs);
            for (int g = 0; g < N; ++g) {
                long long dot_i8 = 0; double dot_cs = 0.0, dq_bf = 0.0;
                for (int d = 0; d < D; ++d) {
                    double cv = code[g * D + d];
                    dot_i8 += (long long)q8[d] * (long long)((int)cv);
                    dot_cs += (double)qpp[d] * cv;
                    double kval = (cv * kc0[d] + kzp[d]) * sr[g];
                    dq_bf += (double)bf16_round(qr[d]) * bf16_round((float)kval);
                }
                double ref = (double)sr[g] * (dot_cs + (double)c0);
                double i8  = (double)sr[g] * ((double)qs * (double)dot_i8 + (double)c0);
                double e1 = i8 - ref;  i8_e2 += e1 * e1;  i8_r2 += ref * ref;
                double e2 = dq_bf - ref; bf_e2 += e2 * e2; bf_r2 += ref * ref;
            }
        }
        worst_i8_score = std::max(worst_i8_score, std::sqrt(i8_e2 / (i8_r2 + 1e-12)));
        worst_bf16_score = std::max(worst_bf16_score, std::sqrt(bf_e2 / (bf_r2 + 1e-12)));

        std::vector<float> V(N * D);
        for (auto& v : V) v = nrm(rng);
        for (int q = 0; q < T; ++q) {
            const float* qr = &qrot[q * D];
            std::vector<float> qpp(D); float c0 = 0.f; float mx = 0.f;
            for (int d = 0; d < D; ++d) { qpp[d] = qr[d] * kc0[d]; c0 += qr[d] * kzp[d]; mx = std::max(mx, std::fabs(qpp[d])); }
            float qs = mx / 127.f; if (qs <= 0) qs = 1e-9f;
            std::vector<int8_t> q8(D);
            for (int d = 0; d < D; ++d) q8[d] = s8_round(qpp[d] / qs);
            std::vector<float> s_ref(N), s_i8(N), s_bf(N);
            for (int g = 0; g < N; ++g) {
                long long dot_i8 = 0; double dot_cs = 0.0, dq_bf = 0.0;
                for (int d = 0; d < D; ++d) {
                    double cv = code[g * D + d];
                    dot_i8 += (long long)q8[d] * (long long)((int)cv);
                    dot_cs += (double)qpp[d] * cv;
                    dq_bf += (double)bf16_round(qr[d]) * bf16_round((float)((cv * kc0[d] + kzp[d]) * sr[g]));
                }
                s_ref[g] = (float)((double)sr[g] * (dot_cs + (double)c0));
                s_i8[g]  = (float)((double)sr[g] * ((double)qs * (double)dot_i8 + (double)c0));
                s_bf[g]  = (float)dq_bf;
            }
            auto softmax = [](std::vector<float>& s) {
                float m = *std::max_element(s.begin(), s.end()); double l = 0;
                for (auto& x : s) { x = (float)std::exp((double)(x - m)); l += x; }
                for (auto& x : s) x /= (float)l;
            };
            softmax(s_ref); softmax(s_i8); softmax(s_bf);
            std::vector<float> o_ref(D, 0), o_i8(D, 0), o_bf(D, 0);
            for (int g = 0; g < N; ++g)
                for (int d = 0; d < D; ++d) {
                    o_ref[d] += s_ref[g] * V[g * D + d];
                    o_i8[d]  += s_i8[g]  * V[g * D + d];
                    o_bf[d]  += s_bf[g]  * V[g * D + d];
                }
            double ni = 0, nb = 0, nr = 0;
            for (int d = 0; d < D; ++d) {
                double ei = o_i8[d] - o_ref[d]; ni += ei * ei;
                double eb = o_bf[d] - o_ref[d]; nb += eb * eb;
                nr += (double)o_ref[d] * o_ref[d];
            }
            worst_i8_attn = std::max(worst_i8_attn, std::sqrt(ni / (nr + 1e-12)));
            worst_bf16_attn = std::max(worst_bf16_attn, std::sqrt(nb / (nr + 1e-12)));
        }
    }
    std::printf("lever-1 INT8 code-space QK CPU gate (%d trials, D=%d N=%d T=%d)\n", TRIALS, D, N, T);
    std::printf("  score rel-RMS   int8 = %.3e   bf16-baseline = %.3e\n", worst_i8_score, worst_bf16_score);
    std::printf("  attn  rel-l2    int8 = %.3e   bf16-baseline = %.3e\n", worst_i8_attn, worst_bf16_attn);
    bool pass = worst_i8_attn <= 2.0 * worst_bf16_attn && worst_i8_attn < 1e-2;
    std::printf("  gate: int8 attn <= 2x bf16 baseline AND < 1e-2 : %s\n", pass ? "PASS" : "FAIL");
    std::printf("  %s\n", pass ? "LEVER-1 NUMERICALLY SAFE" : "LEVER-1 NUMERIC RISK (int8 worse than tolerated)");
    return pass ? 0 : 1;
}
