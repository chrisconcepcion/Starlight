#include "ops/linear/q2/q2_encode_law_v2.h"
#include "ops/linear/q2/q2_rowsplit_storage.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace starlight::ops::detail;

int g_failures = 0;

void report(const char* name, bool ok, const char* detail) {
    std::printf("  %-62s %s  %s\n", name, ok ? "PASS" : "FAIL", detail ? detail : "");
    if (!ok) ++g_failures;
}

bool has_positive_maxabs(const std::vector<float>& w) {
    float best = 0.f;
    for (float v : w) if (std::fabs(v) > best) best = std::fabs(v);
    for (float v : w) if (std::fabs(v) == best) return v > 0.f;
    return false;
}

double sse_v2(const std::vector<float>& w) {
    std::int8_t codes[64];
    std::uint16_t sf = 0;
    q2_quantize_group_v2(w.data(), codes, &sf);
    const float scale = q2_f16_to_f32_host(sf);
    double s = 0.0;
    for (int i = 0; i < 64; ++i) {
        const double d = static_cast<double>(w[i]) / scale - codes[i];
        s += d * d;
    }
    return s;
}

double sse_shipped(const std::vector<float>& w) {
    std::uint8_t codes16[16];
    std::uint16_t sf = 0;
    q2_quantize_group(w.data(), codes16, &sf);
    const float scale = q2_f16_to_f32_host(sf);
    double s = 0.0;
    for (int i = 0; i < 64; ++i) {
        const float v = q2_decode_one(codes16, i, 1.0f);
        const double d = static_cast<double>(w[i]) / scale - v;
        s += d * d;
    }
    return s;
}

void gate_exhaustive_code_roundtrip() {
    int bad = 0;
    const float scales[3] = {1.0f, 0.03125f, 7.5f};
    for (float sc : scales) {
        for (int c = -128; c <= 127; ++c) {
            const std::int8_t code = static_cast<std::int8_t>(c);
            const float got = q2_decode_v2(code, sc);
            const float ref = static_cast<float>(c) * sc;
            if (std::memcmp(&got, &ref, sizeof(float)) != 0) ++bad;
        }
        for (int c = -2; c <= 2; ++c) {
            if (q2_decode_v2(static_cast<std::int8_t>(c), sc) != static_cast<float>(c) * sc) ++bad;
        }
    }
    report("gate1 exhaustive int8 code round-trip (256 values x 3 scales)", bad == 0,
           bad ? "encode/decode disagree on some code" : "");
}

void gate_against_independent_reference() {
    std::mt19937 gen(1812026u);
    std::normal_distribution<float> nd(0.0f, 0.55f);
    int bad = 0;
    for (int t = 0; t < 20000; ++t) {
        std::vector<float> w(64);
        for (float& v : w) v = nd(gen);
        std::int8_t codes[64];
        std::uint16_t sf = 0;
        q2_quantize_group_v2(w.data(), codes, &sf);
        float max_abs = 0.f;
        for (float v : w) max_abs = std::fabs(v) > max_abs ? std::fabs(v) : max_abs;
        const float expected_scale = q2_f16_to_f32_host(q2_f32_to_f16_host(max_abs / 2.0f));
        if (std::fabs(q2_f16_to_f32_host(sf) - expected_scale) > 1e-9f * (expected_scale + 1.f)) ++bad;
        for (int i = 0; i < 64; ++i) {
            const int c = codes[i];
            if (c < -2 || c > 2) { ++bad; continue; }
            const double q = std::round(static_cast<double>(w[i]) /
                                        static_cast<double>(max_abs / 2.0f));
            const int ref = q > 2.0 ? 2 : (q < -2.0 ? -2 : static_cast<int>(q));
            if (c != ref) ++bad;
        }
    }
    report("gate2 20000 groups: shared law == independent reference, all codes in [-2,+2]",
           bad == 0, bad ? "shared/reference disagreement or out-of-range code" : "");
}

void gate_repair_beats_shipped_on_exposed_groups() {
    std::mt19937 gen(904u);
    std::normal_distribution<float> nd(0.0f, 0.55f);
    long exposed = 0, total = 0, v2_better = 0;
    double sum_shipped = 0.0, sum_v2 = 0.0;
    double worst_reg = 0.0;
    for (int t = 0; t < 20000; ++t) {
        std::vector<float> w(64);
        for (float& v : w) v = nd(gen);
        ++total;
        const double a = sse_shipped(w), b = sse_v2(w);
        if (has_positive_maxabs(w)) {
            ++exposed;
            sum_shipped += a; sum_v2 += b;
            if (b < a - 1e-12) ++v2_better;
        } else {
            worst_reg = std::max(worst_reg, b - a);
        }
    }
    const double exposure = 100.0 * static_cast<double>(exposed) / static_cast<double>(total);
    const double gain = sum_v2 / (sum_shipped + 1e-12);
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "exposure %.1f%% of groups (iid model; A4 measured 39.6%% on real weights), "
                  "V2 strictly better on %ld/%ld exposed, exposed-SSE ratio %.4f, "
                  "max non-exposed regression %.2e",
                  exposure, v2_better, exposed, gain, worst_reg);
    const bool real_signal = exposed > total / 20;
    report("gate3 repair strictly beats shipped on exposed groups, not materially worse elsewhere",
           real_signal && v2_better == exposed && gain < 1.0 && worst_reg <= 1e-3, buf);
}

void gate_size_consequence_is_declared() {
    const bool v2_wider = Q2EncodeLawV2::kBpw > 2.25;
    const bool id_admits_it = std::strstr(kQ2EncodeLawV2Id, "NOT-SHIPPED-SIZE") != nullptr;
    const bool note_names_it = std::strstr(kQ2EncodeLawV2Note, "NOT a drop-in") != nullptr;
    char buf[128];
    std::snprintf(buf, sizeof(buf), "V2 = %.2f bpw vs shipped 2.25 bpw (%.2fx)",
                  Q2EncodeLawV2::kBpw, Q2EncodeLawV2::kBpw / 2.25);
    report("gate4 corrected law's bit-width cost is declared in its own identity",
           v2_wider && id_admits_it && note_names_it, buf);
}

void gate_shipped_law_still_frozen() {
    std::vector<float> w(64, 0.0f);
    w[0] = 1.0f;
    w[1] = -0.5f;
    std::uint8_t codes16[16];
    std::uint16_t sf = 0;
    q2_quantize_group(w.data(), codes16, &sf);
    const float scale = q2_f16_to_f32_host(sf);
    const float decoded_w0 = q2_decode_one(codes16, 0, scale);
    char buf[160];
    std::snprintf(buf, sizeof(buf),
                  "shipped encodes +max as %.4f (defect present, by design: frozen-comparable); "
                  "V2 encodes it as %.4f", decoded_w0, 1.0f);
    report("gate5 shipped asymmetric clamp still present (freeze defended by test)",
           std::fabs(decoded_w0 - 0.5f) < 1e-6f, buf);
}

void gate_scale_inconsistency_measured() {
    std::mt19937 gen(5150u);
    std::normal_distribution<float> nd(0.0f, 0.55f);
    double max_rel = 0.0, sum_rel = 0.0;
    long groups = 0;
    for (int t = 0; t < 20000; ++t) {
        std::vector<float> w(64);
        for (float& v : w) v = nd(gen);
        float max_abs = 0.f;
        for (float v : w) max_abs = std::fabs(v) > max_abs ? std::fabs(v) : max_abs;
        const float raw = max_abs / 2.0f;
        const float stored = q2_f16_to_f32_host(q2_f32_to_f16_host(raw));
        if (raw > 0.f) {
            const double rel = std::fabs(static_cast<double>(stored) - raw) / raw;
            max_rel = std::max(max_rel, rel);
            sum_rel += rel;
            ++groups;
        }
    }
    char buf[160];
    std::snprintf(buf, sizeof(buf), "fp16 scale vs raw: max rel %.3e, mean %.3e over %ld groups",
                  max_rel, groups ? sum_rel / groups : 0.0, groups);
    report("gate6 encode/decode scale mismatch quantified (pre-existing, not from V2)",
           groups > 0 && max_rel < 5e-4, buf);
}


void gate_repair_at_equal_bits() {
    struct P { float x, y; };
    std::mt19937 gen(1811u);
    std::normal_distribution<float> nd(0.0f, 0.55f);
    std::vector<std::vector<float>> cal;
    for (int t = 0; t < 4000; ++t) {
        std::vector<float> w(64);
        for (float& v : w) v = nd(gen);
        if (has_positive_maxabs(w)) cal.push_back(w);
    }
    std::vector<P> c(16);
    { int k = 0;
      for (auto& w : cal) {
          float ma = 0.f; for (float v : w) ma = std::fabs(v) > ma ? std::fabs(v) : ma;
          const float sc = ma / 2.0f;
          for (int p = 0; p < 32 && k < 16; ++p) c[k++] = {w[2*p]/sc, w[2*p+1]/sc};
      } }
    std::vector<double> sx(16), sy(16); std::vector<int> cnt(16);
    for (int it = 0; it < 40; ++it) {
        std::fill(sx.begin(), sx.end(), 0.0); std::fill(sy.begin(), sy.end(), 0.0);
        std::fill(cnt.begin(), cnt.end(), 0);
        for (auto& w : cal) {
            float ma = 0.f; for (float v : w) ma = std::fabs(v) > ma ? std::fabs(v) : ma;
            const float sc = ma / 2.0f;
            for (int p = 0; p < 32; ++p) {
                const float x = w[2*p]/sc, y = w[2*p+1]/sc;
                float best = 1e30f; int bi = 0;
                for (int e = 0; e < 16; ++e) {
                    const float dx = x - c[e].x, dy = y - c[e].y, v = dx*dx + dy*dy;
                    if (v < best) { best = v; bi = e; }
                }
                sx[bi] += x; sy[bi] += y; ++cnt[bi];
            }
        }
        for (int e = 0; e < 16; ++e) if (cnt[e]) c[e] = {static_cast<float>(sx[e]/cnt[e]), static_cast<float>(sy[e]/cnt[e])};
    }
    double acc_sh = 0.0, acc_v2 = 0.0, acc_cb_bits = 0.0; long groups = 0;
    for (int t = 0; t < 4000; ++t) {
        std::vector<float> w(64);
        for (float& v : w) v = nd(gen);
        if (!has_positive_maxabs(w)) continue;
        float ma = 0.f; for (float v : w) ma = std::fabs(v) > ma ? std::fabs(v) : ma;
        const float sc = ma / 2.0f;
        acc_sh += sse_shipped(w); acc_v2 += sse_v2(w);
        double cb = 0.0;
        for (int p = 0; p < 32; ++p) {
            const float x = w[2*p]/sc, y = w[2*p+1]/sc;
            float best = 1e30f;
            for (int e = 0; e < 16; ++e) {
                const float dx = x-c[e].x, dy = y-c[e].y, v = dx*dx+dy*dy;
                if (v < best) best = v;
            }
            cb += best;
        }
        acc_cb_bits += cb; ++groups;
    }
    char buf[224];
    std::snprintf(buf, sizeof(buf),
                  "exposed groups n=%ld | per-weight SSE: shipped %.5f | V2 %.5f | pair-codebook %.5f"
                  "  (cb/shipped %.3f, cb/V2 %.3f at %.2f vs %.2f bpw)",
                  groups, acc_sh/(groups*64.0), acc_v2/(groups*64.0), acc_cb_bits/(groups*64.0),
                  (acc_cb_bits/acc_sh), (acc_cb_bits/acc_v2), 2.25, Q2EncodeLawV2::kBpw);
    report("gate7 equal-bits repair form: measured, no winner asserted",
           groups > 100 && acc_sh > 0.0 && acc_cb_bits > 0.0, buf);
}

}

int main() {
    std::printf("Q2 encode law V2 (defect-181 repair, POLICY-181-A new class) — host acceptance\n");
    gate_exhaustive_code_roundtrip();
    gate_against_independent_reference();
    gate_repair_beats_shipped_on_exposed_groups();
    gate_size_consequence_is_declared();
    gate_shipped_law_still_frozen();
    gate_scale_inconsistency_measured();
    gate_repair_at_equal_bits();
    std::printf("%s\n", g_failures == 0 ? "ALL V2 ACCEPTANCE GATES PASSED" : "V2 GATES FAILING");
    return g_failures == 0 ? 0 : 1;
}
