#define STARLIGHT_GDN_SEQ_WITNESS 1
#include "backend/hip/gated_delta_net_recurrent.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace cell;

namespace starlight::ops::detail::gated_delta_net {
namespace k38cell {

constexpr int kMaxTokens = 1024;
constexpr std::uint64_t kPinnedGolden = 0x48c90678a707540aull;

enum Regime { kNormal = 0, kWild = 1, kPoison = 2 };
const char* regime_name(int r) { return r == kNormal ? "normal" : r == kWild ? "wild" : "poisoned"; }

struct Inputs {
    int tokens = 0;
    bool norm = false;
    int regime = kNormal;
    std::vector<std::uint16_t> q, k, v;
    std::vector<float> g, beta, state;
};

std::uint16_t bf16_inf_nan(int which) { return which == 0 ? 0x7f80 : which == 1 ? 0xff80 : 0x7fc1; }

Inputs make_inputs(int tokens, bool norm, int regime, std::uint64_t seed) {
    Rng r(seed);
    Inputs in;
    in.tokens = tokens;
    in.norm = norm;
    in.regime = regime;
    const std::size_t qk_n = static_cast<std::size_t>(tokens) * QK_HEADS * D;
    const std::size_t v_n = static_cast<std::size_t>(tokens) * V_HEADS * D;
    in.q.resize(qk_n);
    in.k.resize(qk_n);
    in.v.resize(v_n);
    in.g.resize(static_cast<std::size_t>(tokens) * V_HEADS);
    in.beta.resize(static_cast<std::size_t>(tokens) * V_HEADS);
    in.state.resize(static_cast<std::size_t>(V_HEADS) * D * D);
    auto wild = [&](float x) {
        const int e = static_cast<int>(r.next() % 25) - 12;
        return (r.next() & 7) == 0 ? 0.0f : std::ldexp(x, e);
    };
    for (auto* vec : {&in.q, &in.k}) {
        for (int t = 0; t < tokens; ++t) {
            for (int h = 0; h < QK_HEADS; ++h) {
                std::vector<float> row(D);
                double n2 = 0.0;
                for (int c = 0; c < D; ++c) {
                    row[c] = regime == kWild ? wild(r.pm1() * 2.0f) : r.pm1() * 2.0f;
                    n2 += static_cast<double>(row[c]) * row[c];
                }
                const float inv = (!norm && n2 > 0.0) ? static_cast<float>(1.0 / std::sqrt(n2)) : 1.0f;
                for (int c = 0; c < D; ++c) {
                    (*vec)[(static_cast<std::size_t>(t) * QK_HEADS + h) * D + c] = f32_to_bf16(row[c] * inv);
                }
            }
        }
    }
    for (auto& x : in.v) { x = f32_to_bf16(regime == kWild ? wild(r.pm1() * 2.0f) : r.pm1() * 2.0f); }
    for (auto& x : in.g) {
        if (regime == kWild) {
            const int pick = static_cast<int>(r.next() % 5);
            x = pick == 0 ? -1.0e-6f : pick == 1 ? -5.0f : pick == 2 ? -20.0f : pick == 3 ? 0.0f : -(0.001f + r.uni() * 3.0f);
        } else {
            x = -(0.001f + r.uni() * 3.0f);
        }
    }
    for (auto& x : in.beta) { x = 0.05f + 0.9f * r.uni(); }
    for (auto& x : in.state) { x = regime == kWild ? wild(r.pm1() * 0.3f) : r.pm1() * 0.3f; }
    if (regime == kPoison) {
        auto plant = [&](auto& vec, auto value) { vec[r.next() % vec.size()] = value; };
        plant(in.v, bf16_inf_nan(0));
        plant(in.k, bf16_inf_nan(2));
        plant(in.q, bf16_inf_nan(1));
        plant(in.g, INFINITY);
        plant(in.beta, NAN);
        plant(in.state, -INFINITY);
    }
    return in;
}

struct Dev {
    std::uint16_t *q = nullptr, *k = nullptr, *v = nullptr, *out = nullptr;
    float *g = nullptr, *beta = nullptr, *state_in = nullptr, *state_out = nullptr;
};

Dev dev_alloc() {
    Dev d;
    CELL_HIP(hipMalloc(&d.q, static_cast<std::size_t>(kMaxTokens) * QK_HEADS * D * 2 + 64));
    CELL_HIP(hipMalloc(&d.k, static_cast<std::size_t>(kMaxTokens) * QK_HEADS * D * 2 + 64));
    CELL_HIP(hipMalloc(&d.v, static_cast<std::size_t>(kMaxTokens) * V_HEADS * D * 2 + 64));
    CELL_HIP(hipMalloc(&d.out, static_cast<std::size_t>(kMaxTokens) * V_HEADS * D * 2 + 64));
    CELL_HIP(hipMalloc(&d.g, static_cast<std::size_t>(kMaxTokens) * V_HEADS * 4));
    CELL_HIP(hipMalloc(&d.beta, static_cast<std::size_t>(kMaxTokens) * V_HEADS * 4));
    CELL_HIP(hipMalloc(&d.state_in, static_cast<std::size_t>(V_HEADS) * D * D * 4));
    CELL_HIP(hipMalloc(&d.state_out, static_cast<std::size_t>(V_HEADS) * D * D * 4));
    return d;
}

void dev_free(Dev& d) {
    for (void* p : {static_cast<void*>(d.q), static_cast<void*>(d.k), static_cast<void*>(d.v), static_cast<void*>(d.out), static_cast<void*>(d.g),
                    static_cast<void*>(d.beta), static_cast<void*>(d.state_in), static_cast<void*>(d.state_out)}) {
        dfree(p);
    }
}

struct Result {
    std::vector<std::uint16_t> out;
    std::vector<float> state;
};

void upload(Dev& d, const Inputs& in, int q_shift = 0) {
    CELL_HIP(hipMemcpy(d.q + q_shift, in.q.data(), in.q.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.k, in.k.data(), in.k.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.v, in.v.data(), in.v.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.g, in.g.data(), in.g.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.beta, in.beta.data(), in.beta.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.state_in, in.state.data(), in.state.size() * 4, hipMemcpyHostToDevice));
    const std::size_t out_n = static_cast<std::size_t>(in.tokens) * V_HEADS * D;
    CELL_HIP(hipMemset(d.out, 0xab, out_n * 2));
    CELL_HIP(hipMemset(d.state_out, 0xcd, static_cast<std::size_t>(V_HEADS) * D * D * 4));
}

template <bool N>
void launch_arm(Dev& d, int tokens, int which, bool inplace, const std::uint16_t* qptr) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const float* s_in = d.state_in;
    float* s_out = inplace ? d.state_in : d.state_out;
#define K38_LAUNCH(KERNEL)                                                                                                                              \
    hipLaunchKernelGGL(KERNEL, dim3(V_HEADS), dim3(D), 0, nullptr, qptr, d.k, d.v, d.g, d.beta, s_in, s_out, d.out, tokens, scale)
    switch (which) {
        case 1: K38_LAUNCH((gdn_recurrent_sequence_kernel<N>)); break;
        case 3: K38_LAUNCH((gdn_recurrent_sequence_kernel_v3<N, 0>)); break;
        case 101: K38_LAUNCH((gdn_recurrent_sequence_kernel_v3<N, 1>)); break;
        case 102: K38_LAUNCH((gdn_recurrent_sequence_kernel_v3<N, 2>)); break;
        case 103: K38_LAUNCH((gdn_recurrent_sequence_kernel_v3<N, 3>)); break;
        case 104: K38_LAUNCH((gdn_recurrent_sequence_kernel_v3<N, 4>)); break;
        case 105: K38_LAUNCH((gdn_recurrent_sequence_kernel_v3<N, 5>)); break;
        default: std::puts("cell bug: unknown arm"); std::exit(2);
    }
#undef K38_LAUNCH
    CELL_HIP(hipGetLastError());
}

Result run_arm(Dev& d, const Inputs& in, int which, bool inplace) {
    upload(d, in);
    if (in.norm) { launch_arm<true>(d, in.tokens, which, inplace, d.q); } else { launch_arm<false>(d, in.tokens, which, inplace, d.q); }
    CELL_HIP(hipDeviceSynchronize());
    Result r;
    r.out = dev_download(d.out, static_cast<std::size_t>(in.tokens) * V_HEADS * D);
    r.state = dev_download(inplace ? d.state_in : d.state_out, static_cast<std::size_t>(V_HEADS) * D * D);
    return r;
}

Result run_dispatch(Dev& d, const Inputs& in, int mode, int q_shift = 0) {
    upload(d, in, q_shift);
    const int T = in.tokens;
    Tensor q_t(d.q + q_shift, DType::BF16, {D, QK_HEADS, T, 1});
    Tensor k_t(d.k, DType::BF16, {D, QK_HEADS, T, 1});
    Tensor v_t(d.v, DType::BF16, {D, V_HEADS, T, 1});
    Tensor g_t(d.g, DType::FP32, {V_HEADS, T});
    Tensor beta_t(d.beta, DType::FP32, {V_HEADS, T});
    Tensor sin_t(d.state_in, DType::FP32, {D, D, V_HEADS});
    Tensor sout_t(d.state_out, DType::FP32, {D, D, V_HEADS});
    Tensor out_t(d.out, DType::BF16, {D, V_HEADS, T, 1});
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    if (mode == 0) {
        launch_recurrent_inout(q_t, k_t, v_t, g_t, beta_t, scale, in.norm, sin_t, sout_t, out_t, nullptr);
    } else {
        launch_recurrent(q_t, k_t, v_t, g_t, beta_t, scale, in.norm, sin_t, out_t, nullptr);
    }
    CELL_HIP(hipDeviceSynchronize());
    Result r;
    r.out = dev_download(d.out, static_cast<std::size_t>(T) * V_HEADS * D);
    r.state = dev_download(mode == 0 ? d.state_out : d.state_in, static_cast<std::size_t>(V_HEADS) * D * D);
    return r;
}

std::size_t diff_total(const Result& a, const Result& b) { return diff_count(a.out, b.out) + diff_count(a.state, b.state); }

std::uint64_t fnv(std::uint64_t h, const void* p, std::size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * 0x100000001b3ull; }
    return h;
}

int route_count(int arm) { return g_seq_route_launches[arm]; }
void route_reset() { for (int& c : g_seq_route_launches) { c = 0; } }

void set_env(const char* name, const char* value) {
    if (value == nullptr) { unsetenv(name); } else { setenv(name, value, 1); }
}

double median_us(Dev& d, int tokens, bool norm, int which) {
    const Inputs in = make_inputs(tokens, norm, kNormal, 9000 + tokens);
    upload(d, in);
    hipEvent_t a, b;
    CELL_HIP(hipEventCreate(&a));
    CELL_HIP(hipEventCreate(&b));
    std::vector<double> t;
    for (int rep = 0; rep < 24; ++rep) {
        CELL_HIP(hipMemcpy(d.state_in, in.state.data(), in.state.size() * 4, hipMemcpyHostToDevice));
        CELL_HIP(hipDeviceSynchronize());
        CELL_HIP(hipEventRecord(a));
        if (norm) { launch_arm<true>(d, tokens, which, false, d.q); } else { launch_arm<false>(d, tokens, which, false, d.q); }
        CELL_HIP(hipEventRecord(b));
        CELL_HIP(hipEventSynchronize(b));
        float ms = 0.0f;
        CELL_HIP(hipEventElapsedTime(&ms, a, b));
        if (rep >= 4) { t.push_back(ms * 1000.0); }
    }
    CELL_HIP(hipEventDestroy(a));
    CELL_HIP(hipEventDestroy(b));
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

}
}

int main() {
    using namespace starlight;
    using namespace starlight::ops::detail::gated_delta_net;
    using namespace starlight::ops::detail::gated_delta_net::k38cell;
    std::puts("K38 cell: gdn_recurrent_sequence_kernel_v3 (state row in registers) == gdn_recurrent_sequence_kernel (v1), bitwise");
    const char* env_v1 = std::getenv("STARLIGHT_HIP_GDN_SEQ_V1");
    const char* env_v2 = std::getenv("STARLIGHT_HIP_GDN_SEQ_V2");
    std::printf("route env: STARLIGHT_HIP_GDN_SEQ_V1=%s STARLIGHT_HIP_GDN_SEQ_V2=%s\n", env_v1 ? env_v1 : "(unset)", env_v2 ? env_v2 : "(unset)");
    const std::string saved_v1 = env_v1 ? env_v1 : "";
    const bool had_v1 = env_v1 != nullptr;
    const std::string saved_v2 = env_v2 ? env_v2 : "";
    const bool had_v2 = env_v2 != nullptr;
    Dev d = dev_alloc();

    {
        const int counts[] = {1, 2, 3, 5, 8, 15, 16, 17, 24, 31, 32, 33, 47, 48, 63, 64, 65, 100, 129, 257, 600, 1024};
        std::size_t bad = 0, cases = 0, nonfinite_cases = 0;
        std::size_t worst = 0;
        for (const bool norm : {true, false}) {
            for (const int regime : {kNormal, kWild, kPoison}) {
                for (const int T : counts) {
                    const Inputs in = make_inputs(T, norm, regime, 100 + 17 * T + 3 * regime + (norm ? 1 : 0));
                    for (const bool inplace : {false, true}) {
                        if (inplace && !(T == 31 || T == 64 || T == 129 || T == 1024)) { continue; }
                        const Result a = run_arm(d, in, 1, inplace);
                        const Result b = run_arm(d, in, 3, inplace);
                        const std::size_t df = diff_total(a, b);
                        ++cases;
                        if (df != 0) {
                            ++bad;
                            worst = std::max(worst, df);
                            std::printf("    DIFF norm=%d regime=%s T=%d inplace=%d: %zu elements differ\n", norm ? 1 : 0, regime_name(regime), T, inplace ? 1 : 0, df);
                        }
                        bool finite = true;
                        for (const std::uint16_t x : a.out) { finite = finite && (x & 0x7f80) != 0x7f80; }
                        if (!finite) { ++nonfinite_cases; }
                    }
                }
            }
        }
        std::printf("  V1: %zu cases (%zu with a non-finite output element), %zu differ (worst %zu elements)\n", cases, nonfinite_cases, bad, worst);
        check(bad == 0, "V1 IDENTITY: v3 == v1 bitwise (out + state) over every token count x NormalizeQK x regime (normal / wild / poisoned) x separate / in-place state");
        check(nonfinite_cases >= 6, "V1 the poisoned regime really reaches non-finite outputs (the cell compares NaN / Inf behavior too, not only finite values)");
    }

    {
        set_env("STARLIGHT_HIP_GDN_SEQ_V1", nullptr);
        set_env("STARLIGHT_HIP_GDN_SEQ_V2", nullptr);
        if (had_v1) { set_env("STARLIGHT_HIP_GDN_SEQ_V1", saved_v1.c_str()); }
        route_reset();
        std::size_t bad = 0;
        int launches = 0;
        for (const bool norm : {true, false}) {
            for (const int T : {17, 31, 100}) {
                const Inputs in = make_inputs(T, norm, kNormal, 500 + T + (norm ? 7 : 0));
                const Result ref = run_arm(d, in, 1, false);
                const Result got0 = run_dispatch(d, in, 0);
                bad += diff_total(ref, got0) != 0;
                ++launches;
                const Result refi = run_arm(d, in, 1, true);
                const Result got1 = run_dispatch(d, in, 1);
                bad += diff_total(refi, got1) != 0;
                ++launches;
            }
        }
        std::printf("  V2: %d dispatches, %zu differ from v1; route witness v1/v2/v3 launches = %d / %d / %d\n", launches, bad, route_count(1), route_count(2),
                    route_count(3));
        check(bad == 0, "V2 DISPATCH: launch_recurrent_inout / launch_recurrent == v1 bitwise (NormalizeQK on / off, T = 17 / 31 / 100)");
        check(route_count(3) == launches && route_count(1) == 0 && route_count(2) == 0,
              "V2 ROUTE: every dispatch took the v3 kernel (route witness; RED when STARLIGHT_HIP_GDN_SEQ_V1=1 serves v1)");
    }

    {
        const Inputs in = make_inputs(31, true, kNormal, 777);
        const Result ref = run_arm(d, in, 1, false);
        const Result served = run_arm(d, in, 3, false);
        check(diff_total(ref, served) == 0, "V3 mutant 0 (the served v3) == v1 on the mutant case");
        const char* names[] = {"prediction chain reversed", "output chain reversed", "non-fused update", "k_inv left out of the update", "fast exp"};
        for (int m = 1; m <= 5; ++m) {
            const Result mut = run_arm(d, in, 100 + m, false);
            const std::size_t df = diff_total(ref, mut);
            std::printf("    mutant %d (%s): %zu differing elements\n", m, names[m - 1], df);
            check(df >= 1, (std::string("V3 mutant ") + std::to_string(m) + " (" + names[m - 1] + ") is seen by the comparator").c_str());
        }
        Result flipped = served;
        flipped.out[12345] ^= 0x0001;
        check(diff_total(ref, flipped) == 1, "W1 one flipped bit in a bit-identical result is seen exactly once");
    }

    {
        const Inputs in = make_inputs(31, true, kNormal, 888);
        const Result ref = run_arm(d, in, 1, false);
        set_env("STARLIGHT_HIP_GDN_SEQ_V1", "1");
        set_env("STARLIGHT_HIP_GDN_SEQ_V2", nullptr);
        route_reset();
        const Result r1 = run_dispatch(d, in, 0);
        const int v1_route = route_count(1), v3_route_under_v1 = route_count(3);
        set_env("STARLIGHT_HIP_GDN_SEQ_V1", nullptr);
        set_env("STARLIGHT_HIP_GDN_SEQ_V2", "1");
        route_reset();
        const Result r2 = run_dispatch(d, in, 0);
        const int v2_route = route_count(2), v3_route_under_v2 = route_count(3);
        check(diff_total(ref, r1) == 0 && v1_route == 1 && v3_route_under_v1 == 0, "V4 ROLLBACK: STARLIGHT_HIP_GDN_SEQ_V1=1 serves v1 (route witness) and equals it");
        check(diff_total(ref, r2) == 0 && v2_route == 1 && v3_route_under_v2 == 0, "V4 FIXTURE: STARLIGHT_HIP_GDN_SEQ_V2=1 serves the R-g2 kernel (route witness) and equals v1");
        set_env("STARLIGHT_HIP_GDN_SEQ_V2", had_v2 ? saved_v2.c_str() : nullptr);
        set_env("STARLIGHT_HIP_GDN_SEQ_V1", had_v1 ? saved_v1.c_str() : nullptr);
    }

    {
        set_env("STARLIGHT_HIP_GDN_SEQ_V1", nullptr);
        set_env("STARLIGHT_HIP_GDN_SEQ_V2", nullptr);
        const Inputs in = make_inputs(31, true, kNormal, 999);
        upload(d, in, 4);
        launch_arm<true>(d, in.tokens, 1, false, d.q + 4);
        CELL_HIP(hipDeviceSynchronize());
        Result ref;
        ref.out = dev_download(d.out, static_cast<std::size_t>(in.tokens) * V_HEADS * D);
        ref.state = dev_download(d.state_out, static_cast<std::size_t>(V_HEADS) * D * D);
        route_reset();
        const Result got = run_dispatch(d, in, 0, 4);
        check(diff_total(ref, got) == 0 && route_count(1) == 1 && route_count(3) == 0,
              "V5 FALLBACK: a q misaligned by 8 bytes is served by v1 (route witness) and equals it bit for bit");
        set_env("STARLIGHT_HIP_GDN_SEQ_V1", had_v1 ? saved_v1.c_str() : nullptr);
        set_env("STARLIGHT_HIP_GDN_SEQ_V2", had_v2 ? saved_v2.c_str() : nullptr);
    }

    {
        const Inputs in = make_inputs(63, true, kNormal, 1234);
        const Result a = run_arm(d, in, 3, false);
        const Result b = run_arm(d, in, 3, false);
        const Result c = run_arm(d, in, 3, false);
        check(diff_total(a, b) == 0 && diff_total(a, c) == 0, "V6 DETERMINISM: three v3 launches are byte-identical");
    }

    {
        bool fast = true;
        for (const int T : {31, 63}) {
            for (const bool norm : {true, false}) {
                const double t1 = median_us(d, T, norm, 1);
                const double t3 = median_us(d, T, norm, 3);
                std::printf("[k38-speed] T=%d NormalizeQK=%d: v1 %.1f us, v3 %.1f us (%.1fx)\n", T, norm ? 1 : 0, t1, t3, t1 / t3);
                fast = fast && t3 <= 0.25 * t1;
            }
        }
        check(fast, "V7 SPEED: v3 <= 0.25x the v1 time at T = 31 and 63 (both NormalizeQK arms)");
    }

    {
        std::uint64_t h = 0xcbf29ce484222325ull;
        for (const bool norm : {true, false}) {
            for (const int T : {1, 31, 64, 100}) {
                const Inputs in = make_inputs(T, norm, kNormal, 4242 + T + (norm ? 1 : 0));
                const Result a = run_arm(d, in, 1, false);
                h = fnv(h, a.out.data(), a.out.size() * 2);
                h = fnv(h, a.state.data(), a.state.size() * 4);
            }
        }
        std::printf("  V8: FNV-1a/64 of the v1 outputs over the golden case set = 0x%016llx (pinned 0x%016llx)\n", static_cast<unsigned long long>(h),
                    static_cast<unsigned long long>(kPinnedGolden));
        check(h == kPinnedGolden, "V8 GOLDEN: the v1 reference output hash equals the pinned value");
    }

    dev_free(d);
    return finish();
}
