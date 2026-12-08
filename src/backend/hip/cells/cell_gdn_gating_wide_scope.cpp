#include "backend/hip/bf16_gdn_gating.cpp"
#include "cell_common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <thread>

using namespace cell;
using namespace starlight;
namespace dd = starlight::ops::detail;

namespace {

struct ProdAdapter {
    using Scope = starlight::ops::GdnGatingSmallTScope;
    static int get() { return starlight::ops::gdn_gating_small_t_limit(); }
    static void reset() {}
};

struct MutNoRestore {
    static inline thread_local int v = 8;
    struct Scope {
        explicit Scope(int n) { v = std::clamp(n, 8, 32); }
        ~Scope() {}
    };
    static int get() { return v; }
    static void reset() { v = 8; }
};
struct MutGlobal {
    static inline int v = 8;
    struct Scope {
        int prev;
        explicit Scope(int n) : prev(v) { v = std::clamp(n, 8, 32); }
        ~Scope() { v = prev; }
    };
    static int get() { return v; }
    static void reset() { v = 8; }
};
struct MutNoLowClamp {
    static inline thread_local int v = 8;
    struct Scope {
        int prev;
        explicit Scope(int n) : prev(v) { v = std::min(n, 32); }
        ~Scope() { v = prev; }
    };
    static int get() { return v; }
    static void reset() { v = 8; }
};
struct MutNoHighClamp {
    static inline thread_local int v = 8;
    struct Scope {
        int prev;
        explicit Scope(int n) : prev(v) { v = std::max(n, 8); }
        ~Scope() { v = prev; }
    };
    static int get() { return v; }
    static void reset() { v = 8; }
};
struct MutRestoreBase {
    static inline thread_local int v = 8;
    struct Scope {
        explicit Scope(int n) { v = std::clamp(n, 8, 32); }
        ~Scope() { v = 8; }
    };
    static int get() { return v; }
    static void reset() { v = 8; }
};
struct MutHighOffByOne {
    static inline thread_local int v = 8;
    struct Scope {
        int prev;
        explicit Scope(int n) : prev(v) { v = std::clamp(n, 8, 31); }
        ~Scope() { v = prev; }
    };
    static int get() { return v; }
    static void reset() { v = 8; }
};
struct MutOpenOffByOne {
    static inline thread_local int v = 8;
    struct Scope {
        int prev;
        explicit Scope(int n) : prev(v) { v = std::clamp(n - 1, 8, 32); }
        ~Scope() { v = prev; }
    };
    static int get() { return v; }
    static void reset() { v = 8; }
};

template <class A, class S>
unsigned scope_failures() {
    unsigned bad = 0;
    auto expect = [&](bool ok, unsigned bit) { if (!ok) { bad |= bit; } };
    A::reset();
    expect(A::get() == 8, 1u << 0);
    { S s(16); expect(A::get() == 16, 1u << 1); }
    expect(A::get() == 8, 1u << 2);
    {
        S a(16);
        { S b(12); expect(A::get() == 12, 1u << 3); }
        expect(A::get() == 16, 1u << 4);
    }
    expect(A::get() == 8, 1u << 5);
    { S s(4); expect(A::get() == 8, 1u << 6); }
    { S s(0); expect(A::get() == 8, 1u << 6); }
    { S s(-5); expect(A::get() == 8, 1u << 6); }
    { S s(1000); expect(A::get() == 32, 1u << 7); }
    {
        S s(16);
        int other = -1;
        std::thread t([&] { other = A::get(); });
        t.join();
        expect(other == 8, 1u << 8);
    }
    {
        S s(16);
        int inner = -1;
        std::thread t([&] { S q(24); inner = A::get(); });
        t.join();
        expect(A::get() == 16 && inner == 24, 1u << 9);
    }
    A::reset();
    return bad;
}

template <class M>
struct MutAdapter {
    using Scope = typename M::Scope;
    static int get() { return M::get(); }
    static void reset() { M::reset(); }
};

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

Out dispatch_prod(const Fixture& f, std::uint16_t* d_x, int tokens, float* d_g, float* d_b) {
    CELL_HIP(hipMemset(d_g, 0xff, std::size_t(H) * tokens * 4));
    CELL_HIP(hipMemset(d_b, 0xff, std::size_t(H) * tokens * 4));
    Tensor xt(d_x, DType::BF16, {K, tokens});
    Tensor At(f.d_A, DType::FP32, {H});
    Tensor dtT(f.d_dt, DType::FP32, {H});
    Tensor gt(d_g, DType::FP32, {H, tokens});
    Tensor bt(d_b, DType::FP32, {H, tokens});
    WorkspaceArena ws{DeviceSpan{f.d_ws, 1}};
    dd::bf16_gdn_gating_dispatch(xt, f.wa, f.wb, At, dtT, ws, gt, bt, nullptr);
    CELL_HIP(hipDeviceSynchronize());
    return {dev_download(d_g, std::size_t(H) * tokens), dev_download(d_b, std::size_t(H) * tokens)};
}

Out legacy_chunked(const Fixture& f, std::uint16_t* d_x, int tokens, float* d_g, float* d_b) {
    CELL_HIP(hipMemset(d_g, 0xff, std::size_t(H) * tokens * 4));
    CELL_HIP(hipMemset(d_b, 0xff, std::size_t(H) * tokens * 4));
    for (int begin = 0; begin < tokens; begin += 8) {
        const int n = std::min(8, tokens - begin);
        hipLaunchKernelGGL(dd::bf16_gdn_gating_small_t_kernel, dim3((2 * H + 7) / 8), dim3(dd::BLOCK), 0, 0,
                           d_x + std::size_t(begin) * K, f.d_aw, f.d_bw, f.d_A, f.d_dt, d_g + std::size_t(begin) * H,
                           d_b + std::size_t(begin) * H, n);
    }
    CELL_HIP(hipDeviceSynchronize());
    return {dev_download(d_g, std::size_t(H) * tokens), dev_download(d_b, std::size_t(H) * tokens)};
}

std::size_t out_diff(const Out& a, const Out& b) { return diff_count(a.g, b.g) + diff_count(a.b, b.b); }

bool all_finite(const Out& o) {
    for (float v : o.g) { if (!std::isfinite(v)) { return false; } }
    for (float v : o.b) { if (!std::isfinite(v)) { return false; } }
    return true;
}

double softplus_d(double x) { return x > 20.0 ? x : std::log1p(std::exp(x)); }

double oracle_worst(const Fixture& f, const std::vector<std::uint16_t>& x, int tokens, const Out& o) {
    double worst = 0.0;
    for (int t = 0; t < tokens; ++t) {
        for (int h : {0, 1, 7, 8, 15, 16, 23, 31, 32, 47}) {
            double a = 0.0, b = 0.0;
            for (int k = 0; k < K; ++k) {
                const double xv = bf16_to_f32(x[std::size_t(t) * K + k]);
                a += double(bf16_to_f32(f.aw[std::size_t(h) * K + k])) * xv;
                b += double(bf16_to_f32(f.bw[std::size_t(h) * K + k])) * xv;
            }
            const double g_ref = -std::exp(double(f.A_log[h])) * softplus_d(a + double(f.dt[h]));
            const double b_ref = 1.0 / (1.0 + std::exp(-b));
            const double g_got = o.g[std::size_t(t) * H + h], b_got = o.b[std::size_t(t) * H + h];
            worst = std::max(worst, std::abs(g_got - g_ref) / (2.0e-4 + 2.0e-3 * std::abs(g_ref)));
            worst = std::max(worst, std::abs(b_got - b_ref) / (2.0e-4 + 2.0e-3 * std::abs(b_ref)));
        }
    }
    return worst;
}

double time_us(const std::function<void()>& fn, int iters) {
    for (int i = 0; i < 30; ++i) { fn(); }
    CELL_HIP(hipDeviceSynchronize());
    hipEvent_t e0, e1;
    CELL_HIP(hipEventCreate(&e0));
    CELL_HIP(hipEventCreate(&e1));
    CELL_HIP(hipEventRecord(e0, 0));
    for (int i = 0; i < iters; ++i) { fn(); }
    CELL_HIP(hipEventRecord(e1, 0));
    CELL_HIP(hipEventSynchronize(e1));
    float ms = 0.0f;
    CELL_HIP(hipEventElapsedTime(&ms, e0, e1));
    (void)hipEventDestroy(e0);
    (void)hipEventDestroy(e1);
    return double(ms) * 1000.0 / iters;
}

}

int main() {
    std::puts("K22 GDN gating wide-verify scope: T=9..16 on the decode route inside ops::GdnGatingSmallTScope");
    const char* wide_env = std::getenv("STARLIGHT_HIP_GDN_GATING_WIDE");
    const bool red_arm = wide_env != nullptr && wide_env[0] == '0';
    std::printf("  arm: %s\n", red_arm ? "STARLIGHT_HIP_GDN_GATING_WIDE=0 (pre-scope route table: the RED capture)" : "shipped");

    {
        const unsigned prod = scope_failures<ProdAdapter, ProdAdapter::Scope>();
        char msg[96];
        std::snprintf(msg, sizeof msg, "S1 shipped GdnGatingSmallTScope passes all 10 properties (failure mask 0x%x)", prod);
        check(prod == 0, msg);
        struct Named {
            const char* name;
            unsigned bad;
        };
        const Named muts[] = {
            {"no restore on exit", scope_failures<MutAdapter<MutNoRestore>, MutNoRestore::Scope>()},
            {"process-global instead of thread-local", scope_failures<MutAdapter<MutGlobal>, MutGlobal::Scope>()},
            {"no lower clamp (scope(4) narrows below 8)", scope_failures<MutAdapter<MutNoLowClamp>, MutNoLowClamp::Scope>()},
            {"no upper clamp", scope_failures<MutAdapter<MutNoHighClamp>, MutNoHighClamp::Scope>()},
            {"restores the base instead of the enclosing scope", scope_failures<MutAdapter<MutRestoreBase>, MutRestoreBase::Scope>()},
            {"upper clamp off by one (31)", scope_failures<MutAdapter<MutHighOffByOne>, MutHighOffByOne::Scope>()},
            {"open off by one (limit = n-1)", scope_failures<MutAdapter<MutOpenOffByOne>, MutOpenOffByOne::Scope>()},
        };
        for (const Named& m : muts) {
            std::snprintf(msg, sizeof msg, "S1 mutant '%s' is caught (failure mask 0x%x)", m.name, m.bad);
            check(m.bad != 0, msg);
        }
        check(starlight::ops::gdn_gating_small_t_limit() == 8, "S1 the main thread is back at the base limit after every scope above");
    }

    Rng r(0x22c0ffee22ull);
    Fixture f = make_fixture(r);
    constexpr int kMaxT = 40;
    float *d_g = nullptr, *d_b = nullptr, *d_g2 = nullptr, *d_b2 = nullptr;
    CELL_HIP(hipMalloc(&d_g, std::size_t(H) * kMaxT * 4));
    CELL_HIP(hipMalloc(&d_b, std::size_t(H) * kMaxT * 4));
    CELL_HIP(hipMalloc(&d_g2, std::size_t(H) * kMaxT * 4));
    CELL_HIP(hipMalloc(&d_b2, std::size_t(H) * kMaxT * 4));
    std::vector<std::uint16_t> x(std::size_t(K) * kMaxT);
    for (auto& v : x) { v = f32_to_bf16(r.pm1() * ((r.next() & 15) == 0 ? 8.0f : 1.0f)); }
    std::uint16_t* d_x = dev_upload(x);
    auto x_prefix = [&](int t) { return std::vector<std::uint16_t>(x.begin(), x.begin() + std::size_t(K) * t); };

    {
        std::size_t total_diff = 0;
        bool finite = true;
        for (int T = 9; T <= 16; ++T) {
            const Out gold = legacy_chunked(f, d_x, T, d_g2, d_b2);
            Out got;
            {
                starlight::ops::GdnGatingSmallTScope scope(16);
                got = dispatch_prod(f, d_x, T, d_g, d_b);
            }
            const std::size_t d = out_diff(gold, got);
            total_diff += d;
            finite = finite && all_finite(got);
            char msg[128];
            std::snprintf(msg, sizeof msg, "D1 T=%d inside scope(16): byte-identical to the legacy chunks (%zu elements differ)", T, d);
            check(d == 0, msg);
        }
        check(finite, "F every (head, token) output written and finite (0xff poison replaced) for T = 9..16");
        (void)total_diff;
    }

    for (int L : {9, 12, 16}) {
        const Out gold_in = legacy_chunked(f, d_x, L, d_g2, d_b2);
        const Out gold_out = legacy_chunked(f, d_x, L + 1, d_g2, d_b2);
        Out in_scope, out_scope;
        {
            starlight::ops::GdnGatingSmallTScope scope(L);
            in_scope = dispatch_prod(f, d_x, L, d_g, d_b);
            out_scope = dispatch_prod(f, d_x, L + 1, d_g, d_b);
        }
        char msg[160];
        std::snprintf(msg, sizeof msg, "D2 scope(%d): T=%d is on the wave route (byte-identical to legacy chunks)", L, L);
        check(out_diff(gold_in, in_scope) == 0, msg);
        const std::size_t d = out_diff(gold_out, out_scope);
        std::snprintf(msg, sizeof msg, "D2 scope(%d): T=%d is OFF the wave route (WMMA; %zu elements differ from the legacy chunks)", L, L + 1, d);
        check(d > 0, msg);
    }

    {
        std::size_t differ_total = 0;
        double worst = 0.0;
        for (int T = 9; T <= 16; ++T) {
            const Out wave = legacy_chunked(f, d_x, T, d_g2, d_b2);
            const Out got = dispatch_prod(f, d_x, T, d_g, d_b);
            differ_total += out_diff(wave, got);
            worst = std::max(worst, oracle_worst(f, x_prefix(T), T, got));
        }
        char msg[160];
        std::snprintf(msg, sizeof msg, "D3 no scope: T=9..16 (WMMA route) within the fp64 oracle tolerance (worst %.3f of budget)", worst);
        check(worst <= 1.0, msg);
        std::snprintf(msg, sizeof msg, "D3 WITNESS: outside the scope T=9..16 is NOT byte-identical to the wave route (%zu elements differ)", differ_total);
        check(differ_total > 0, msg);
    }

    {
        bool same = true;
        for (int T = 1; T <= 8; ++T) {
            const Out plain = dispatch_prod(f, d_x, T, d_g, d_b);
            Out scoped;
            {
                starlight::ops::GdnGatingSmallTScope scope(16);
                scoped = dispatch_prod(f, d_x, T, d_g, d_b);
            }
            same = same && out_diff(plain, scoped) == 0;
        }
        check(same, "D4 T=1..8 inside scope(16) is byte-identical to the same dispatch outside any scope");
    }

    {
        starlight::ops::GdnGatingSmallTScope scope(16);
        const Out a = dispatch_prod(f, d_x, 16, d_g, d_b);
        const Out b = dispatch_prod(f, d_x, 16, d_g, d_b);
        const Out c = dispatch_prod(f, d_x, 16, d_g, d_b);
        check(out_diff(a, b) == 0 && out_diff(a, c) == 0, "D5 three T=16 dispatches inside the scope are byte-identical");
    }

    {
        Tensor At(f.d_A, DType::FP32, {H});
        Tensor dtT(f.d_dt, DType::FP32, {H});
        WorkspaceArena ws{DeviceSpan{f.d_ws, 1}};
        auto run = [&](int T) {
            Tensor xt(d_x, DType::BF16, {K, T});
            Tensor gt(d_g, DType::FP32, {H, T});
            Tensor bt(d_b, DType::FP32, {H, T});
            dd::bf16_gdn_gating_dispatch(xt, f.wa, f.wb, At, dtT, ws, gt, bt, nullptr);
        };
        const double t8 = time_us([&] { run(8); }, 400);
        double t16_scope = 0.0;
        {
            starlight::ops::GdnGatingSmallTScope scope(16);
            t16_scope = time_us([&] { run(16); }, 400);
        }
        const double t16_plain = time_us([&] { run(16); }, 400);
        std::printf("  D6 timing (us/call, hot): T=8 %.2f | T=16 in scope %.2f | T=16 no scope (WMMA) %.2f\n", t8, t16_scope, t16_plain);
        char msg[160];
        std::snprintf(msg, sizeof msg, "D6 T=16 inside the scope costs %.2fx a T=8 dispatch (<= 3.0x)", t16_scope / t8);
        check(t16_scope <= 3.0 * t8, msg);
        check(t16_plain >= t16_scope, "D6 the scope is never slower than the WMMA route it replaces (T=16)");
    }

    {
        Out a = legacy_chunked(f, d_x, 12, d_g2, d_b2);
        Out b = a;
        std::uint32_t bits;
        std::memcpy(&bits, &b.g[17], 4);
        bits ^= 1u;
        std::memcpy(&b.g[17], &bits, 4);
        check(out_diff(a, b) == 1, "F one flipped output bit is seen as exactly one differing element");
    }

    dfree(d_x);
    dfree(d_g);
    dfree(d_b);
    dfree(d_g2);
    dfree(d_b2);
    return finish();
}
