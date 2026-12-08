#include "core/device.h"
#include "ops/dflash2/dflash2_attention.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace d2 = starlight::ops::dflash2;

namespace {

#define CK(x)                                                                                    \
    do {                                                                                         \
        cudaError_t e_ = (x);                                                                    \
        if (e_ != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #x, __FILE__, __LINE__,         \
                         cudaGetErrorString(e_));                                                \
            std::exit(2);                                                                        \
        }                                                                                        \
    } while (0)

int g_failures = 0;

void expect(bool condition, const std::string& what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++g_failures;
    }
}

void leg_a_rule() {
    constexpr int kHkv = d2::kDFlash2HeadsKV;
    for (int T = 1; T <= d2::kDFlash2MaxBlock; ++T) {
        for (int lanes = 1; lanes <= d2::kDFlash2MaxLanes; ++lanes) {
            int previous = 8;
            for (int sm = 1; sm <= 300; ++sm) {
                const int w = d2::block_attention_warps_per_cta(T, lanes, sm);
                expect(w == 1 || w == 2 || w == 4 || w == 8, "pick is one of {1,2,4,8}");
                const int nq = d2::kDFlash2Group * T;
                const auto active = [&](int warps) { return static_cast<long>(kHkv) * lanes * ((nq + warps - 1) / warps); };
                if (w != 1) {
                    expect(active(w) * 100 >= static_cast<long>(sm) * 85,
                           "chosen warps must cover >= 85% of the SMs (T=" + std::to_string(T) + " lanes=" +
                               std::to_string(lanes) + " sm=" + std::to_string(sm) + ")");
                }
                for (const int bigger : {8, 4, 2}) {
                    if (bigger > w) {
                        expect(active(bigger) * 100 < static_cast<long>(sm) * 85,
                               "a larger warps value also covers the SMs, pick is not maximal (T=" + std::to_string(T) +
                                   " lanes=" + std::to_string(lanes) + " sm=" + std::to_string(sm) + ")");
                    }
                }
                expect(w <= previous, "warps must not grow with the SM count (T=" + std::to_string(T) + " sm=" +
                                          std::to_string(sm) + ")");
                previous = w;
            }
        }
    }
    expect(d2::block_attention_warps_per_cta(8, 1, 36) == 8, "36-SM part (RTX 5060 Ti) keeps the 8-warp CTAs");
    expect(d2::block_attention_warps_per_cta(8, 1, 70) == 4, "70-SM part (RTX 5070 Ti) takes 4-warp CTAs (64 CTAs)");
    expect(d2::block_attention_warps_per_cta(8, 1, 170) == 1, "170-SM part takes 1-warp CTAs (256 CTAs)");
    std::printf("LEG A rule: property sweep over T=1..8 x lanes=1..2 x sm=1..300 + SKU pins (36->8, 70->4, 170->1) %s\n",
                g_failures == 0 ? "GREEN" : "RED");
}

std::uint16_t f2b(float f) {
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    std::uint16_t bits;
    std::memcpy(&bits, &b, 2);
    return bits;
}

struct Problem {
    int T, lanes;
    int window = d2::kDFlash2Window;
    std::vector<__nv_bfloat16*> hist_k, hist_v;
    __nv_bfloat16 *q = nullptr, *k_blk = nullptr, *v_blk = nullptr, *out = nullptr;
    std::int32_t *positions = nullptr, *lo = nullptr, *hi = nullptr;
};

std::vector<std::uint16_t> random_bf16(std::size_t n, unsigned seed, float amplitude) {
    std::vector<std::uint16_t> v(n);
    unsigned s = seed;
    for (auto& x : v) {
        s = s * 1664525u + 1013904223u;
        x = f2b((static_cast<float>(static_cast<int>(s >> 8) % 2001) - 1000.0f) * (amplitude / 1000.0f));
    }
    return v;
}

Problem make_problem(int T, int lanes, int pools, int window = d2::kDFlash2Window) {
    Problem p;
    p.T = T;
    p.lanes = lanes;
    p.window = window;
    const std::size_t pool_elems = static_cast<std::size_t>(d2::kDFlash2HeadDim) * d2::kDFlash2Window *
                                   d2::kDFlash2HeadsKV * lanes;
    const std::size_t q_elems  = static_cast<std::size_t>(d2::kDFlash2HeadDim) * d2::kDFlash2HeadsQ * T * lanes;
    const std::size_t kv_elems = static_cast<std::size_t>(d2::kDFlash2HeadDim) * d2::kDFlash2HeadsKV * T * lanes;
    for (int i = 0; i < pools; ++i) {
        __nv_bfloat16 *k = nullptr, *v = nullptr;
        CK(cudaMalloc(&k, pool_elems * 2));
        CK(cudaMalloc(&v, pool_elems * 2));
        const auto hk = random_bf16(pool_elems, 11u + i, 1.0f);
        const auto hv = random_bf16(pool_elems, 29u + i, 1.0f);
        CK(cudaMemcpy(k, hk.data(), pool_elems * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(v, hv.data(), pool_elems * 2, cudaMemcpyHostToDevice));
        p.hist_k.push_back(k);
        p.hist_v.push_back(v);
    }
    CK(cudaMalloc(&p.q, q_elems * 2));
    CK(cudaMalloc(&p.out, q_elems * 2));
    CK(cudaMalloc(&p.k_blk, kv_elems * 2));
    CK(cudaMalloc(&p.v_blk, kv_elems * 2));
    const auto hq = random_bf16(q_elems, 3u, 1.0f);
    const auto hkb = random_bf16(kv_elems, 5u, 1.0f);
    const auto hvb = random_bf16(kv_elems, 7u, 1.0f);
    CK(cudaMemcpy(p.q, hq.data(), q_elems * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(p.k_blk, hkb.data(), kv_elems * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(p.v_blk, hvb.data(), kv_elems * 2, cudaMemcpyHostToDevice));
    std::vector<std::int32_t> positions(static_cast<std::size_t>(T) * lanes), lo(lanes), hi(lanes);
    for (int lane = 0; lane < lanes; ++lane) {
        const int block_first = 10000 + 137 * lane;
        for (int t = 0; t < T; ++t) { positions[static_cast<std::size_t>(lane) * T + t] = block_first + t; }
        lo[lane] = block_first - window;
        hi[lane] = block_first;
    }
    CK(cudaMalloc(&p.positions, positions.size() * 4));
    CK(cudaMalloc(&p.lo, lanes * 4));
    CK(cudaMalloc(&p.hi, lanes * 4));
    CK(cudaMemcpy(p.positions, positions.data(), positions.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(p.lo, lo.data(), lanes * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(p.hi, hi.data(), lanes * 4, cudaMemcpyHostToDevice));
    return p;
}

void free_problem(Problem& p) {
    for (auto* x : p.hist_k) { cudaFree(x); }
    for (auto* x : p.hist_v) { cudaFree(x); }
    cudaFree(p.q); cudaFree(p.out); cudaFree(p.k_blk); cudaFree(p.v_blk);
    cudaFree(p.positions); cudaFree(p.lo); cudaFree(p.hi);
}

void launch(const Problem& p, int pool, cudaStream_t stream) {
    d2::launch_block_attention(p.q, p.k_blk, p.v_blk, p.hist_k[pool], p.hist_v[pool], p.positions, p.lo, p.hi,
                               0.08838834764831844055f, p.out, p.T, p.lanes, stream, nullptr);
}

std::vector<std::uint16_t> run_once(const Problem& p, int warps, bool lanekey, cudaStream_t stream) {
    const std::string w = std::to_string(warps);
    ::setenv("STARLIGHT_DFLASH2_ATTN_WARPS", w.c_str(), 1);
    ::setenv("STARLIGHT_DFLASH2_ATTN_KERNEL", lanekey ? "lanekey" : "perkey", 1);
    const std::size_t q_elems = static_cast<std::size_t>(d2::kDFlash2HeadDim) * d2::kDFlash2HeadsQ * p.T * p.lanes;
    CK(cudaMemsetAsync(p.out, 0xff, q_elems * 2, stream));
    launch(p, 0, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<std::uint16_t> host(q_elems);
    CK(cudaMemcpy(host.data(), p.out, q_elems * 2, cudaMemcpyDeviceToHost));
    return host;
}

void leg_b_bit_identity(cudaStream_t stream) {
    for (const bool lanekey : {false, true}) {
        for (const int lanes : {1, 2}) {
            for (const int T : {1, 4, 8}) {
                Problem p = make_problem(T, lanes, 1);
                const auto fixture = run_once(p, 8, lanekey, stream);
                int nonfinite = 0;
                for (const std::uint16_t bits : fixture) { nonfinite += ((bits & 0x7f80u) == 0x7f80u) ? 1 : 0; }
                expect(nonfinite == 0, "fixture output has NaN/Inf (T=" + std::to_string(T) + ")");
                for (const int warps : {4, 2, 1}) {
                    const auto got = run_once(p, warps, lanekey, stream);
                    const bool same = got.size() == fixture.size() &&
                                      std::memcmp(got.data(), fixture.data(), fixture.size() * 2) == 0;
                    expect(same, std::string("warps=") + std::to_string(warps) + " is NOT bit-identical to the 8-warp " +
                                     (lanekey ? "lanekey" : "per-key") + " variant (T=" + std::to_string(T) +
                                     " lanes=" + std::to_string(lanes) + ")");
                    std::printf("  %-7s T=%d lanes=%d warps=%d vs warps=8: %zu bf16 outputs bit-identical: %s\n",
                                lanekey ? "lanekey" : "per-key", T, lanes, warps, fixture.size(), same ? "YES" : "NO");
                }
                free_problem(p);
            }
        }
    }
    ::unsetenv("STARLIGHT_DFLASH2_ATTN_WARPS");
    ::unsetenv("STARLIGHT_DFLASH2_ATTN_KERNEL");
    std::printf("LEG B bit-identity across warps {8,4,2,1} within each softmax mode, T in {1,4,8}, lanes in {1,2}: %s\n",
                g_failures == 0 ? "GREEN" : "RED");
}

float b2f(std::uint16_t bits) {
    __nv_bfloat16 b;
    std::memcpy(&b, &bits, 2);
    return __bfloat162float(b);
}

struct Host {
    std::vector<std::uint16_t> q, k_blk, v_blk, hk, hv;
    std::vector<std::int32_t> positions, lo, hi;
};

Host download(const Problem& p) {
    Host h;
    const std::size_t pool_elems = static_cast<std::size_t>(d2::kDFlash2HeadDim) * d2::kDFlash2Window *
                                   d2::kDFlash2HeadsKV * p.lanes;
    const std::size_t q_elems  = static_cast<std::size_t>(d2::kDFlash2HeadDim) * d2::kDFlash2HeadsQ * p.T * p.lanes;
    const std::size_t kv_elems = static_cast<std::size_t>(d2::kDFlash2HeadDim) * d2::kDFlash2HeadsKV * p.T * p.lanes;
    h.q.resize(q_elems); h.k_blk.resize(kv_elems); h.v_blk.resize(kv_elems); h.hk.resize(pool_elems);
    h.hv.resize(pool_elems); h.positions.resize(static_cast<std::size_t>(p.T) * p.lanes); h.lo.resize(p.lanes);
    h.hi.resize(p.lanes);
    CK(cudaMemcpy(h.q.data(), p.q, q_elems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.k_blk.data(), p.k_blk, kv_elems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.v_blk.data(), p.v_blk, kv_elems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.hk.data(), p.hist_k[0], pool_elems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.hv.data(), p.hist_v[0], pool_elems * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.positions.data(), p.positions, h.positions.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.lo.data(), p.lo, p.lanes * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h.hi.data(), p.hi, p.lanes * 4, cudaMemcpyDeviceToHost));
    return h;
}

std::vector<double> oracle(const Problem& p, const Host& h) {
    constexpr int HD = d2::kDFlash2HeadDim, HQ = d2::kDFlash2HeadsQ, HKV = d2::kDFlash2HeadsKV, GRP = d2::kDFlash2Group;
    constexpr int W = d2::kDFlash2Window;
    constexpr double kScale = 0.08838834764831844055;
    std::vector<double> ref(h.q.size(), 0.0);
    std::vector<double> kk, vv, sc;
    for (int lane = 0; lane < p.lanes; ++lane) {
        const int block_first = h.positions[static_cast<std::size_t>(lane) * p.T];
        for (int kvh = 0; kvh < HKV; ++kvh) {
            for (int hq = 0; hq < GRP; ++hq) {
                for (int t = 0; t < p.T; ++t) {
                    const int col = lane * p.T + t;
                    const int qpos = h.positions[col];
                    const int headq = kvh * GRP + hq;
                    const std::size_t qo = static_cast<std::size_t>(HD) * headq + static_cast<std::size_t>(HD) * HQ * col;
                    std::vector<const std::uint16_t*> kp, vp;
                    for (int pa = h.lo[lane]; pa < h.hi[lane]; ++pa) {
                        if (!(pa > qpos - W && pa < block_first)) { continue; }
                        const int slot = pa & (W - 1);
                        const std::size_t off = static_cast<std::size_t>(HD) *
                                                (static_cast<std::size_t>(slot) + static_cast<std::size_t>(W) * (kvh + HKV * lane));
                        kp.push_back(&h.hk[off]);
                        vp.push_back(&h.hv[off]);
                    }
                    for (int j = 0; j < p.T; ++j) {
                        const std::size_t off = static_cast<std::size_t>(HD) * (kvh + static_cast<std::size_t>(HKV) * (lane * p.T + j));
                        kp.push_back(&h.k_blk[off]);
                        vp.push_back(&h.v_blk[off]);
                    }
                    sc.assign(kp.size(), 0.0);
                    double m = -1e300;
                    for (std::size_t i = 0; i < kp.size(); ++i) {
                        double d = 0.0;
                        for (int e = 0; e < HD; ++e) { d += static_cast<double>(b2f(h.q[qo + e])) * static_cast<double>(b2f(kp[i][e])); }
                        sc[i] = d * kScale;
                        m = std::max(m, sc[i]);
                    }
                    double l = 0.0;
                    for (std::size_t i = 0; i < kp.size(); ++i) { sc[i] = std::exp(sc[i] - m); l += sc[i]; }
                    for (int e = 0; e < HD; ++e) {
                        double a = 0.0;
                        for (std::size_t i = 0; i < kp.size(); ++i) { a += sc[i] * static_cast<double>(b2f(vp[i][e])); }
                        ref[qo + e] = a / l;
                    }
                }
            }
        }
    }
    return ref;
}

struct OracleStat { double worst_ratio = 0.0; std::size_t elems = 0, bad = 0; };

OracleStat check_vs_oracle(const std::vector<std::uint16_t>& got, const std::vector<double>& ref) {
    OracleStat st;
    st.elems = got.size();
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(b2f(got[i]));
        const double bound = 5.0e-3 * std::fabs(ref[i]) + 2.0e-6;
        const double err = std::fabs(g - ref[i]);
        st.worst_ratio = std::max(st.worst_ratio, err / bound);
        if (!(err <= bound)) { ++st.bad; }
    }
    return st;
}

void leg_c_oracle(cudaStream_t stream) {
    struct Shape { int T, lanes, window; const char* what; };
    const Shape shapes[] = {
        {8, 1, 2048, "full 2048 window (per-query edge masks the first t keys)"},
        {8, 1, 768,  "engine lookback 768"},
        {3, 2, 997,  "short history, not a multiple of the 32-key tile, 2 lanes"},
        {1, 1, 2048, "T=1 full window"},
        {8, 1, 33,   "one tile + 1 key"},
        {8, 1, 0,    "EMPTY history: in-block keys only"},
    };
    for (const Shape& sh : shapes) {
        Problem p = make_problem(sh.T, sh.lanes, 1, sh.window);
        const Host h = download(p);
        const std::vector<double> ref = oracle(p, h);
        std::vector<std::uint16_t> per_key, lanekey;
        for (const bool b : {false, true}) {
            auto got = run_once(p, 4, b, stream);
            int nonfinite = 0;
            for (const std::uint16_t bits : got) { nonfinite += ((bits & 0x7f80u) == 0x7f80u) ? 1 : 0; }
            expect(nonfinite == 0, std::string("NaN/Inf in ") + (b ? "lanekey" : "per-key") + " output (" + sh.what + ")");
            const OracleStat st = check_vs_oracle(got, ref);
            expect(st.bad == 0, std::string(b ? "lanekey" : "per-key") + " exceeds the FP64-oracle bound at " +
                                    std::to_string(st.bad) + " of " + std::to_string(st.elems) + " elements (" + sh.what + ")");
            std::printf("  %-7s T=%d lanes=%d window=%4d  worst |err|/bound = %.3f  (%zu/%zu elements out of bound)  [%s]\n",
                        b ? "lanekey" : "per-key", sh.T, sh.lanes, sh.window, st.worst_ratio, st.bad, st.elems, sh.what);
            (b ? lanekey : per_key) = std::move(got);
        }
        std::size_t differ = 0;
        for (std::size_t i = 0; i < per_key.size(); ++i) { differ += per_key[i] != lanekey[i] ? 1 : 0; }
        std::printf("          lanekey vs per-key: %zu of %zu bf16 outputs differ (%.3f%%) -- fp32 association only\n", differ,
                    per_key.size(), 100.0 * static_cast<double>(differ) / static_cast<double>(per_key.size()));
        free_problem(p);
    }
    ::unsetenv("STARLIGHT_DFLASH2_ATTN_WARPS");
    ::unsetenv("STARLIGHT_DFLASH2_ATTN_KERNEL");
    std::printf("LEG C FP64-oracle bound, both softmax modes, 6 history shapes: %s\n", g_failures == 0 ? "GREEN" : "RED");
}

void rates(cudaStream_t stream, int reps, int sm_count) {
    constexpr int kPools = 5;
    constexpr int kLaunches = 40;
    const int rule = d2::block_attention_warps_per_cta(8, 1, sm_count);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    for (const int window : {768, 2048}) {
        Problem p = make_problem(8, 1, kPools, window);
        struct Variant { bool lanekey; int warps; };
        std::vector<Variant> variants;
        for (const bool b : {false, true}) { for (const int w : {8, 4, 2, 1}) { variants.push_back({b, w}); } }
        std::vector<std::vector<double>> all(variants.size());
        for (int rep = 0; rep < reps; ++rep) {
            for (std::size_t v = 0; v < variants.size(); ++v) {
                ::setenv("STARLIGHT_DFLASH2_ATTN_WARPS", std::to_string(variants[v].warps).c_str(), 1);
                ::setenv("STARLIGHT_DFLASH2_ATTN_KERNEL", variants[v].lanekey ? "lanekey" : "perkey", 1);
                for (int i = 0; i < 4; ++i) { launch(p, i % kPools, stream); }
                CK(cudaStreamSynchronize(stream));
                CK(cudaEventRecord(e0, stream));
                for (int i = 0; i < kLaunches; ++i) { launch(p, i % kPools, stream); }
                CK(cudaEventRecord(e1, stream));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                all[v].push_back(1000.0 * ms / kLaunches);
            }
        }
        ::unsetenv("STARLIGHT_DFLASH2_ATTN_WARPS");
        ::unsetenv("STARLIGHT_DFLASH2_ATTN_KERNEL");
        for (auto& a : all) { std::sort(a.begin(), a.end()); }
        const double fixture_med = all[0][all[0].size() / 2];
        std::printf("RATE block_attn T=8 lanes=1 history=%d keys on %d SMs (%d reps x %d launches, %d rotating pools, interleaved):\n",
                    window, sm_count, reps, kLaunches, kPools);
        for (std::size_t v = 0; v < variants.size(); ++v) {
            const double med = all[v][all[v].size() / 2];
            std::printf("   %-7s warps=%d grid=%dx1x%-2d median %7.1f us/call  min %7.1f   vs per-key/8w fixture: %.2fx%s\n",
                        variants[v].lanekey ? "lanekey" : "per-key", variants[v].warps, d2::kDFlash2HeadsKV,
                        32 / variants[v].warps, med, all[v].front(), fixture_med / med,
                        variants[v].lanekey && variants[v].warps == rule ? "   <- the launcher's default on this device" : "");
        }
        free_problem(p);
    }
}

}

int main(int argc, char** argv) {
    bool want_rates = false;
    int reps = 9;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--rates") { want_rates = true; }
        else if (a == "--reps" && i + 1 < argc) { reps = std::atoi(argv[++i]); }
        else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
    leg_a_rule();

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("%s dflash2 block_attn warps cell (host leg only; SKIP device legs: no CUDA device)\n",
                    g_failures == 0 ? "OK" : "FAIL");
        return g_failures == 0 ? 77 : 1;
    }
    starlight::DeviceContext ctx(0);
    const int sm_count = starlight::effective_sm_count(0);
    std::printf("DEV %s SMs(effective)=%d\n", ctx.props.name, sm_count);
    leg_b_bit_identity(ctx.stream);
    leg_c_oracle(ctx.stream);
    if (want_rates) { rates(ctx.stream, reps, sm_count); }
    std::printf("%s dflash2 block_attn warps cell\n", g_failures == 0 ? "OK" : "FAIL");
    return g_failures == 0 ? 0 : 1;
}
