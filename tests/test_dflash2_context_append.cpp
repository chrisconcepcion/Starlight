#include "runtime/tp2/dflash2_context_append.cuh"

#include <cmath>
#include <cstdio>
#include <vector>

namespace starlight::runtime::tp2 {

HostCtxKV dflash2_context_append_host_ref(const std::vector<float>& c_t,
                                          const std::vector<float>& wk,
                                          const std::vector<float>& wv,
                                          const std::vector<float>& k_norm,
                                          int position) {
    using D2Cfg = targets::qwen3_6_27b::detail::DFlash2Config;
    constexpr int C = D2Cfg::hidden;
    constexpr int KV = D2Cfg::heads_kv * D2Cfg::head_dim;
    constexpr int HD = D2Cfg::head_dim;
    constexpr int HKV = D2Cfg::heads_kv;

    HostCtxKV out;
    out.k.assign(KV, 0.0f);
    out.v.assign(KV, 0.0f);
    for (int r = 0; r < KV; ++r) {
        float s = 0.0f;
        for (int d = 0; d < C; ++d) { s += wk[static_cast<size_t>(r) * C + d] * c_t[d]; }
        out.k[r] = s;
        float t = 0.0f;
        for (int d = 0; d < C; ++d) { t += wv[static_cast<size_t>(r) * C + d] * c_t[d]; }
        out.v[r] = t;
    }
    for (int h = 0; h < HKV; ++h) {
        double ss = 0.0;
        for (int d = 0; d < HD; ++d) {
            const float v = out.k[static_cast<size_t>(h) * HD + d];
            ss += static_cast<double>(v) * v;
        }
        const float inv = static_cast<float>(1.0 / std::sqrt(ss / HD + 1e-6));
        for (int d = 0; d < HD; ++d) {
            out.k[static_cast<size_t>(h) * HD + d] *= inv * k_norm[d];
        }
    }
    for (int h = 0; h < HKV; ++h) {
        for (int i = 0; i < HD / 2; ++i) {
            const float inv = std::pow(1e7f, -2.0f * static_cast<float>(i) / static_cast<float>(HD));
            const float x = out.k[static_cast<size_t>(h) * HD + i];
            const float y = out.k[static_cast<size_t>(h) * HD + i + HD / 2];
            out.k[static_cast<size_t>(h) * HD + i] = x * inv - y * inv;
            out.k[static_cast<size_t>(h) * HD + i + HD / 2] = x * inv + y * inv;
        }
        (void)position;
    }
    return out;
}

}

int main() {
    using namespace starlight::runtime::tp2;
    using D2Cfg = starlight::targets::qwen3_6_27b::detail::DFlash2Config;
    constexpr int C = D2Cfg::hidden, KV = D2Cfg::heads_kv * D2Cfg::head_dim, HD = D2Cfg::head_dim;
    std::vector<float> c_t(C, 0.5f), wk(static_cast<size_t>(KV) * C, 0.0f),
        wv(static_cast<size_t>(KV) * C, 0.02f), kn(HD, 1.0f);
    for (size_t r = 0; r < static_cast<size_t>(KV); ++r) {
        for (int d = 0; d < C; ++d) {
            wk[r * C + d] = 0.01f * (1.0f + static_cast<float>((r * 7 + d) % 13) / 13.0f);
        }
    }
    auto z = dflash2_context_append_host_ref(c_t, wk, wv, kn, 7);
    int fails = 0;
    if (z.k.size() != KV || z.v.size() != KV) { std::printf("FAIL: shape\n"); ++fails; }
    for (float v : z.k) { if (!std::isfinite(v)) { std::printf("FAIL: non-finite k\n"); ++fails; break; } }
    for (float v : z.v) { if (!std::isfinite(v)) { std::printf("FAIL: non-finite v\n"); ++fails; break; } }
    for (float v : z.v) { if (v == 0.0f) { std::printf("FAIL: nonzero c_t must give nonzero v_ctx\n"); ++fails; break; } }
    std::vector<float> c2 = c_t;
    c2[0] = 0.9f; c2[1] = 0.1f;
    auto z2 = dflash2_context_append_host_ref(c2, wk, wv, kn, 7);
    if (z2.k == z.k) { std::printf("FAIL: k_ctx INSENSITIVE to c_t shape — dead projection\n"); ++fails; }
    double v0_exact = 0.0;
    for (int d = 0; d < C; ++d) { v0_exact += 0.02 * c2[static_cast<size_t>(d)] * C / C; }
    v0_exact = 0.02 * (0.9 + 0.1 + 0.5 * (C - 2));
    if (std::abs(z2.v[0] - static_cast<float>(v0_exact)) > 1e-2f) {
        std::printf("FAIL: v_ctx[0] != exact projection (%g vs %g)\n", z2.v[0], v0_exact); ++fails; }
    if (!(z2.k[0] != z.k[0])) { std::printf("FAIL: k_ctx[0] invariant to c_t shape — dead projection\n"); ++fails; }
    std::printf("%s\n", fails == 0 ? "HOST-REF SELFTEST PASS" : "FAILURES PRESENT");
    return fails == 0 ? 0 : 1;
}
