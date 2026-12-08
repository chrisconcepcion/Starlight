#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int D      = 256;
constexpr int GroupW = 64;
constexpr int Groups = D / GroupW;

template <int Drop>
float rne_narrow(float x) {
    if (!std::isfinite(x) || x == 0.0f) { return x; }
    std::uint32_t u;
    std::memcpy(&u, &x, sizeof(u));
    const std::uint32_t lsb     = (u >> Drop) & 1u;
    const std::uint32_t rounding = ((1u << (Drop - 1)) + lsb);
    u += rounding;
    u &= ~((1u << Drop) - 1u);
    float r;
    std::memcpy(&r, &u, sizeof(r));
    return r;
}
float to_bf16(float x) { return rne_narrow<15>(x); }
float to_f16(float x)  { return rne_narrow<13>(x); }

int q8(float x, float inv) {
    if (inv == 0.0f) { return 0; }
    double v   = static_cast<double>(x) * static_cast<double>(inv);
    long  q    = std::lrint(v);
    return static_cast<int>(std::max(-127L, std::min(127L, q)));
}

struct Rng {
    std::uint64_t s;
    explicit Rng(std::uint64_t seed) : s(seed ? seed : 1) {}
    float next() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<float>(static_cast<double>((s >> 40) & 0xFFFFFF) *
                                  (2.0 / 16777216.0) - 1.0);
    }
    int code8() {
        s = s * 6364136223846793005ULL + 1442695040888963407ULL;
        return static_cast<int>((s >> 33) & 0xFF) - 128 < -127 ? -127
               : static_cast<int>(((s >> 33) & 0xFF)) - 128 > 127 ? 127
                                                                  : static_cast<int>((s >> 33) & 0xFF) - 128;
    }
};

struct Result {
    double max_abs = 0.0, mean_abs = 0.0;
    double max_rel_above_floor = 0.0;
    double max_abs_vs_exact = 0.0, max_abs_bf16_vs_exact = 0.0;
    long   worst_i = -1, worst_j = -1;
    double worst_a = 0.0, worst_b = 0.0;
};

constexpr double kRelFloor = 0.25;

void run_case(int rows, int keys, std::uint64_t seed, const char* label, Result& agg) {
    Rng rng(seed);
    std::vector<float> q(static_cast<std::size_t>(rows) * D);
    for (auto& v : q) { v = to_bf16(rng.next()); }
    std::vector<int> k8(static_cast<std::size_t>(keys) * D);
    for (auto& v : k8) { v = rng.code8(); }
    std::vector<float> ks(static_cast<std::size_t>(keys) * Groups);
    for (auto& v : ks) { v = to_f16(0.004f + 0.002f * rng.next()); }

    std::vector<int> q8v(static_cast<std::size_t>(rows) * D);
    std::vector<float> qs(static_cast<std::size_t>(rows) * Groups);
    for (int r = 0; r < rows; ++r) {
        for (int g = 0; g < Groups; ++g) {
            float amax = 0.0f;
            for (int i = 0; i < GroupW; ++i) {
                amax = std::max(amax, std::fabs(q[static_cast<std::size_t>(r) * D + g * GroupW + i]));
            }
            const float scale = amax > 0.0f ? amax / 127.0f : 0.0f;
            const float inv   = scale > 0.0f ? 1.0f / scale : 0.0f;
            qs[static_cast<std::size_t>(r) * Groups + g] = scale;
            for (int i = 0; i < GroupW; ++i) {
                const int d = g * GroupW + i;
                q8v[static_cast<std::size_t>(r) * D + d] =
                    q8(q[static_cast<std::size_t>(r) * D + d], inv);
            }
        }
    }

    double sum_abs = 0.0, local_max = 0.0;
    long pairs     = 0;
    for (int r = 0; r < rows; ++r) {
        for (int j = 0; j < keys; ++j) {
            double s_bf16 = 0.0;
            double s_s8 = 0.0;
            double s_exact = 0.0;
            for (int g = 0; g < Groups; ++g) {
                long c = 0;
                for (int i = 0; i < GroupW; ++i) {
                    const int d = g * GroupW + i;
                    const std::size_t qi = static_cast<std::size_t>(r) * D + d;
                    const std::size_t ki = static_cast<std::size_t>(j) * D + d;
                    const float k_bf16 = to_bf16(static_cast<float>(k8[ki]) * ks[static_cast<std::size_t>(j) * Groups + g]);
                    s_bf16 += static_cast<double>(q[qi]) * static_cast<double>(k_bf16);
                    s_exact += static_cast<double>(q[qi]) * static_cast<double>(k8[ki]) *
                               static_cast<double>(ks[static_cast<std::size_t>(j) * Groups + g]);
                    c += static_cast<long>(q8v[qi]) * static_cast<long>(k8[ki]);
                }
                s_s8 += static_cast<double>(qs[static_cast<std::size_t>(r) * Groups + g]) *
                        static_cast<double>(ks[static_cast<std::size_t>(j) * Groups + g]) *
                        static_cast<double>(static_cast<float>(c));
            }
            const double diff = std::fabs(s_s8 - s_bf16);
            sum_abs += diff;
            ++pairs;
            if (diff > agg.max_abs) { agg.max_abs = diff; agg.worst_i = r; agg.worst_j = j;
                                      agg.worst_a = s_s8; agg.worst_b = s_bf16; }
            if (diff > local_max) { local_max = diff; }
            if (std::fabs(s_bf16) > kRelFloor) { agg.max_rel_above_floor = std::max(agg.max_rel_above_floor, diff / std::fabs(s_bf16)); }
            agg.max_abs_vs_exact    = std::max(agg.max_abs_vs_exact, std::fabs(s_s8 - s_exact));
            agg.max_abs_bf16_vs_exact = std::max(agg.max_abs_bf16_vs_exact, std::fabs(s_bf16 - s_exact));
            if (diff > agg.mean_abs) { agg.mean_abs = diff; }
        }
    }
    agg.mean_abs = sum_abs / static_cast<double>(pairs);
    std::printf("  %-22s rows=%-3d keys=%-5d  |s8-bf16| max=%.3e mean=%.3e  rel(|ref|>%.2f)=%.3e\n",
                label, rows, keys, agg.max_abs, agg.mean_abs, kRelFloor, agg.max_rel_above_floor);
    std::printf("      error vs fp64 exact:  s8=%.3e   bf16=%.3e   -> s8 is %.1fx the bf16 path\n",
                agg.max_abs_vs_exact, agg.max_abs_bf16_vs_exact,
                agg.max_abs_bf16_vs_exact > 0 ? agg.max_abs_vs_exact / agg.max_abs_bf16_vs_exact : 0.0);
}

}

int main() {
    std::printf("s8-QK vs bf16-QK CPU reference (D=%d, group=%d, groups=%d)\n", D, GroupW, Groups);
    std::printf("scale semantics: Q symmetric per (row,group), qs = max|q|/127; K codes int8 with __half per-group scale\n\n");
    Result a, b, c;
    run_case(6, 32, 0x1234, "T=1 decode (6 rows)", a);
    run_case(24, 64, 0x2345, "T=4 verify (24 rows)", b);
    run_case(36, 256, 0x3456, "T=6 wide window", c);

    const double sanity = 1.0e-1;
    bool ok = (a.max_abs_vs_exact < sanity) && (b.max_abs_vs_exact < sanity) &&
              (c.max_abs_vs_exact < sanity);
    std::printf("\nsanity: max|s8 - fp64 exact| < %.1e for all cases : %s\n", sanity,
                ok ? "PASS" : "FAIL");
    std::printf("This is a REFERENCE for the port, not a product gate. The kernel must still\n");
    std::printf("reproduce these numbers on device (tests/slice3_i8_test.cu oracle), and the\n");
    std::printf("bf16-vs-s8 delta above is the reason a cross-scheme byte-identity check is not\n");
    std::printf("a valid acceptance criterion for this port.\n");
    return ok ? 0 : 1;
}
