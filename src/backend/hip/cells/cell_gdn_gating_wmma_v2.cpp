#include "backend/hip/bf16_gdn_gating.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>

using namespace cell;
using namespace starlight;
namespace dd = starlight::ops::detail;

namespace {

constexpr int H = 48, K = 5120;

struct Fixture {
    std::vector<std::uint16_t> aw, bw;
    std::vector<float> A_log, dt;
    std::uint16_t *d_aw = nullptr, *d_bw = nullptr;
    float *d_A = nullptr, *d_dt = nullptr;
    void* d_ws = nullptr;
    Weight wa{}, wb{};
};

Fixture make_fixture(Rng& r) {
    Fixture f;
    f.aw.resize(std::size_t(H) * K);
    f.bw.resize(std::size_t(H) * K);
    f.A_log.resize(H);
    f.dt.resize(H);
    for (auto& v : f.aw) { v = f32_to_bf16(r.pm1() * ((r.next() & 7) == 0 ? 4.0f : 0.05f)); }
    for (auto& v : f.bw) { v = f32_to_bf16(r.pm1() * ((r.next() & 7) == 0 ? 4.0f : 0.05f)); }
    for (int h = 0; h < H; ++h) { f.A_log[h] = -2.0f + 0.017f * h; f.dt[h] = -0.8f + 0.031f * h; }
    f.d_aw = dev_upload(f.aw);
    f.d_bw = dev_upload(f.bw);
    f.d_A = dev_upload(f.A_log);
    f.d_dt = dev_upload(f.dt);
    CELL_HIP(hipMalloc(&f.d_ws, 1));
    f.wa.qtype = QType::BF16_CTRL;
    f.wa.layout = QuantLayout::Contiguous;
    f.wa.ndim = 2;
    f.wa.n = H;
    f.wa.k = K;
    f.wa.shape[0] = H;
    f.wa.shape[1] = K;
    f.wa.padded_shape[0] = H;
    f.wa.padded_shape[1] = K;
    f.wa.payload = f.d_aw;
    f.wa.qdata = f.d_aw;
    f.wa.payload_bytes = f.aw.size() * 2;
    f.wb = f.wa;
    f.wb.payload = f.d_bw;
    f.wb.qdata = f.d_bw;
    f.wb.payload_bytes = f.bw.size() * 2;
    return f;
}

struct Out {
    std::vector<float> g, b;
};

std::size_t out_diff(const Out& a, const Out& b) {
    auto cnt = [](const std::vector<float>& x, const std::vector<float>& y) {
        if (x.size() != y.size()) { return x.size() + y.size(); }
        std::size_t n = 0;
        for (std::size_t i = 0; i < x.size(); ++i) {
            if (std::isnan(x[i]) && std::isnan(y[i])) { continue; }
            if (std::memcmp(&x[i], &y[i], 4) != 0) { ++n; }
        }
        return n;
    };
    return cnt(a.g, b.g) + cnt(a.b, b.b);
}

void poison(float* d_g, float* d_b, int tokens) {
    CELL_HIP(hipMemset(d_g, 0xff, std::size_t(H) * tokens * 4));
    CELL_HIP(hipMemset(d_b, 0xff, std::size_t(H) * tokens * 4));
}
Out fetch(float* d_g, float* d_b, int tokens) {
    CELL_HIP(hipDeviceSynchronize());
    return {dev_download(d_g, std::size_t(H) * tokens), dev_download(d_b, std::size_t(H) * tokens)};
}
bool all_finite(const Out& o) {
    for (float v : o.g) { if (!std::isfinite(v)) { return false; } }
    for (float v : o.b) { if (!std::isfinite(v)) { return false; } }
    return true;
}

Out run_legacy(const Fixture& f, const std::uint16_t* d_x, int tokens, float* d_g, float* d_b) {
    poison(d_g, d_b, tokens);
    hipLaunchKernelGGL(dd::bf16_gdn_gating_wmma_kernel, dim3((2 * H) / 32, static_cast<unsigned>((tokens + 31) / 32)), dim3(128), 0, 0,
                       d_x, f.d_aw, f.d_bw, f.d_A, f.d_dt, d_g, d_b, tokens);
    return fetch(d_g, d_b, tokens);
}

template <int MUT>
Out run_v2(const Fixture& f, const std::uint16_t* d_x, int tokens, float* d_g, float* d_b) {
    poison(d_g, d_b, tokens);
    hipLaunchKernelGGL((dd::bf16_gdn_gating_wmma_v2_kernel<MUT>), dim3(static_cast<unsigned>((tokens + 15) / 16)), dim3(192), 0, 0,
                       d_x, f.d_aw, f.d_bw, f.d_A, f.d_dt, d_g, d_b, tokens);
    return fetch(d_g, d_b, tokens);
}

Out run_dispatch(const Fixture& f, const std::uint16_t* d_x, int tokens, float* d_g, float* d_b) {
    poison(d_g, d_b, tokens);
    Tensor xt(const_cast<std::uint16_t*>(d_x), DType::BF16, {K, tokens});
    Tensor At(f.d_A, DType::FP32, {H});
    Tensor dtT(f.d_dt, DType::FP32, {H});
    Tensor gt(d_g, DType::FP32, {H, tokens});
    Tensor bt(d_b, DType::FP32, {H, tokens});
    WorkspaceArena ws{DeviceSpan{f.d_ws, 1}};
    dd::bf16_gdn_gating_dispatch(xt, f.wa, f.wb, At, dtT, ws, gt, bt, nullptr);
    return fetch(d_g, d_b, tokens);
}

enum class Regime { Normal, Wild, Poisoned };

std::vector<std::uint16_t> make_x(Rng& r, int tokens, Regime reg) {
    std::vector<std::uint16_t> x(std::size_t(K) * tokens);
    for (auto& v : x) {
        switch (reg) {
        case Regime::Normal:
            v = f32_to_bf16(r.pm1() * ((r.next() & 15) == 0 ? 8.0f : 1.0f));
            break;
        case Regime::Wild: {
            const std::uint32_t k = r.next();
            const float mag = std::ldexp(1.0f, static_cast<int>(k % 61u) - 30);
            v = (k & 0x40u) != 0u && (k % 11u) == 0u ? std::uint16_t(0) : f32_to_bf16(r.pm1() * mag);
            break;
        }
        case Regime::Poisoned: {
            const std::uint32_t k = r.next();
            if ((k & 63u) == 0u) {
                static const std::uint16_t sp[4] = {0x7f80, 0xff80, 0x7fc0, 0x7f81};
                v = sp[(k >> 8) & 3u];
            } else {
                v = f32_to_bf16(r.pm1());
            }
            break;
        }
        }
    }
    return x;
}

double median_us(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}

int main() {
    Rng r(0x4b32ull);
    Fixture f = make_fixture(r);
    const bool flag_on = dd::gdn_gating_v2_wanted();
    std::printf("[k32] STARLIGHT_HIP_GDN_GATING_V2 %s -> dispatcher route under test: %s\n", flag_on ? "on (default)" : "OFF",
                flag_on ? "wmma_v2" : "legacy wmma");

    const int Ts[] = {9, 10, 12, 15, 16, 17, 18, 31, 32, 33, 47, 64, 100, 129, 255, 256, 257, 511, 513, 1000, 1024, 1031, 2048, 2049, 4096};
    const Regime regimes[] = {Regime::Normal, Regime::Wild, Regime::Poisoned};
    const char* rnames[] = {"normal", "wild", "poisoned"};
    float *d_g = nullptr, *d_b = nullptr;
    CELL_HIP(hipMalloc(&d_g, std::size_t(H) * 4096 * 4));
    CELL_HIP(hipMalloc(&d_b, std::size_t(H) * 4096 * 4));

    int v1_bad = 0, v1_cases = 0, v1_unwritten = 0;
    for (int ri = 0; ri < 3; ++ri) {
        for (int T : Ts) {
            auto x = make_x(r, T, regimes[ri]);
            auto* d_x = dev_upload(x);
            const Out lg = run_legacy(f, d_x, T, d_g, d_b);
            const Out v2 = run_v2<0>(f, d_x, T, d_g, d_b);
            const std::size_t d = out_diff(lg, v2);
            ++v1_cases;
            if (d != 0) {
                ++v1_bad;
                std::printf("  V1 DIFF regime=%s T=%d: %zu differing elements\n", rnames[ri], T, d);
            }
            if (regimes[ri] != Regime::Poisoned && !all_finite(v2)) { ++v1_unwritten; }
            dfree(d_x);
        }
    }
    {
        char msg[160];
        std::snprintf(msg, sizeof msg, "V1 v2 == legacy bitwise over %d (regime x T) cases (%d differing cases)", v1_cases, v1_bad);
        check(v1_bad == 0, msg);
        check(v1_unwritten == 0, "V1 every output element written and finite (0xff poison, normal + wild regimes)");
    }

    {
        int bad = 0;
        const auto before = dd::gdn_gating_v2_launches().load();
        for (int T : {17, 100, 1024, 2049}) {
            auto x = make_x(r, T, Regime::Normal);
            auto* d_x = dev_upload(x);
            const Out lg = run_legacy(f, d_x, T, d_g, d_b);
            const Out ds = run_dispatch(f, d_x, T, d_g, d_b);
            if (out_diff(lg, ds) != 0) { ++bad; std::printf("  V2 DIFF T=%d\n", T); }
            dfree(d_x);
        }
        const auto took = dd::gdn_gating_v2_launches().load() - before;
        check(bad == 0, "V2 the real dispatcher == the legacy kernel bitwise at T = 17, 100, 1024, 2049");
        char msg[160];
        std::snprintf(msg, sizeof msg, "V2 ROUTE WITNESS: %llu of 4 dispatches took the v2 kernel (flag %s: %s required)", took,
                      flag_on ? "on" : "OFF", flag_on ? "4" : "0");
        check(took == (flag_on ? 4ull : 0ull), msg);
        if (!flag_on) { check(took == 4ull, "V2 (RED ARM) the v2 route is the shipped default - STARLIGHT_HIP_GDN_GATING_V2=0 reverts it"); }
    }

    {
        const int T = 64;
        auto x = make_x(r, T, Regime::Normal);
        auto* d_x = dev_upload(x);
        const Out lg = run_legacy(f, d_x, T, d_g, d_b);
        const Out mu = run_v2<1>(f, d_x, T, d_g, d_b);
        const std::size_t d = out_diff(lg, mu);
        char msg[160];
        std::snprintf(msg, sizeof msg, "V3 WITNESS: a swapped-k-step mutant differs from legacy in %zu elements (>= 1 required)", d);
        check(d >= 1, msg);
        dfree(d_x);
    }

    {
        alignas(16) static unsigned char buf[64];
        const void* a16 = buf;
        const void* a8 = buf + 8;
        check(dd::gdn_gating_v2_route(true, a16, a16, a16), "V4 flag on + all 16-byte aligned -> v2");
        check(!dd::gdn_gating_v2_route(false, a16, a16, a16), "V4 flag off -> legacy");
        check(!dd::gdn_gating_v2_route(true, a8, a16, a16), "V4 misaligned activations -> legacy");
        check(!dd::gdn_gating_v2_route(true, a16, a8, a16), "V4 misaligned a-weight -> legacy");
        check(!dd::gdn_gating_v2_route(true, a16, a16, a8), "V4 misaligned b-weight -> legacy");
    }

    {
        const int T = 100;
        auto x = make_x(r, T, Regime::Normal);
        std::vector<std::uint16_t> xs(x.size() + 4);
        std::copy(x.begin(), x.end(), xs.begin() + 4);
        auto* d_xs = dev_upload(xs);
        const Out lg = run_legacy(f, d_xs + 4, T, d_g, d_b);
        const auto before = dd::gdn_gating_v2_launches().load();
        const Out ds = run_dispatch(f, d_xs + 4, T, d_g, d_b);
        const auto took = dd::gdn_gating_v2_launches().load() - before;
        check(out_diff(lg, ds) == 0 && all_finite(ds), "V5 misaligned activation base: dispatcher == legacy kernel bitwise (fallback is safe)");
        check(took == 0, "V5 misaligned activation base did NOT take the v2 route (16-byte vector loads would be undefined)");
        dfree(d_xs);
    }

    {
        const int T = 1031;
        auto x = make_x(r, T, Regime::Normal);
        auto* d_x = dev_upload(x);
        const Out a = run_v2<0>(f, d_x, T, d_g, d_b);
        const Out b = run_v2<0>(f, d_x, T, d_g, d_b);
        const Out c = run_v2<0>(f, d_x, T, d_g, d_b);
        check(out_diff(a, b) == 0 && out_diff(b, c) == 0, "V6 three v2 launches are byte-identical (T=1031)");
        dfree(d_x);
    }

    {
        const int T = 1024;
        auto x = make_x(r, T, Regime::Normal);
        auto* d_x = dev_upload(x);
        hipEvent_t e0, e1;
        CELL_HIP(hipEventCreate(&e0));
        CELL_HIP(hipEventCreate(&e1));
        auto time_one = [&](bool v2) {
            std::vector<double> us;
            for (int rep = 0; rep < 21; ++rep) {
                CELL_HIP(hipEventRecord(e0, nullptr));
                for (int i = 0; i < 20; ++i) {
                    if (v2) {
                        hipLaunchKernelGGL((dd::bf16_gdn_gating_wmma_v2_kernel<0>), dim3((T + 15) / 16), dim3(192), 0, 0, d_x, f.d_aw, f.d_bw,
                                           f.d_A, f.d_dt, d_g, d_b, T);
                    } else {
                        hipLaunchKernelGGL(dd::bf16_gdn_gating_wmma_kernel, dim3((2 * H) / 32, (T + 31) / 32), dim3(128), 0, 0, d_x, f.d_aw,
                                           f.d_bw, f.d_A, f.d_dt, d_g, d_b, T);
                    }
                }
                CELL_HIP(hipEventRecord(e1, nullptr));
                CELL_HIP(hipEventSynchronize(e1));
                float ms = 0.f;
                CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
                us.push_back(double(ms) * 1000.0 / 20.0);
            }
            return median_us(us);
        };
        (void)time_one(false);
        (void)time_one(true);
        const double leg = time_one(false), nw = time_one(true);
        std::printf("[k32-speed] T=%d legacy %.1f us/call, v2 %.1f us/call, speedup %.2fx (serial launches, median of 21 x 20)\n", T, leg, nw,
                    leg / nw);
        check(nw <= 0.5 * leg, "V7 v2 <= 0.5x the legacy kernel at T=1024");
        dfree(d_x);
    }

    dfree(d_g);
    dfree(d_b);
    return finish();
}
