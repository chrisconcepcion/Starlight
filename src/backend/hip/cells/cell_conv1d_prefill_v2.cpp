#define STARLIGHT_CONV1D_WITNESS 1
#include "backend/hip/causal_conv1d_sequence.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace cell;

namespace starlight::ops::detail {
namespace k39cell {

constexpr int kMaxTokens = 2048;
constexpr int kMaxChannels = 10240;
constexpr std::uint64_t kPinnedGolden = 0x8a1aedfad90c8d8full;

enum Regime { kNormal = 0, kWild = 1, kPoison = 2 };
const char* regime_name(int r) { return r == kNormal ? "normal" : r == kWild ? "wild" : "poisoned"; }

struct Inputs {
    int channels = 0, tokens = 0, regime = kNormal;
    std::vector<std::uint16_t> x, w, state;
};

Inputs make_inputs(int channels, int tokens, int regime, std::uint64_t seed) {
    Rng r(seed);
    Inputs in;
    in.channels = channels;
    in.tokens = tokens;
    in.regime = regime;
    in.x.resize(static_cast<std::size_t>(channels) * tokens);
    in.w.resize(static_cast<std::size_t>(channels) * 4);
    in.state.resize(static_cast<std::size_t>(channels) * 3);
    auto wild = [&](float v) {
        const int e = static_cast<int>(r.next() % 25) - 12;
        return (r.next() & 7) == 0 ? 0.0f : std::ldexp(v, e);
    };
    for (auto& v : in.x) { v = f32_to_bf16(regime == kWild ? wild(r.pm1() * 3.0f) : r.pm1() * 3.0f); }
    for (auto& v : in.w) { v = f32_to_bf16(regime == kWild ? wild(r.pm1()) : r.pm1() * 0.7f); }
    for (auto& v : in.state) { v = f32_to_bf16(regime == kWild ? wild(r.pm1() * 3.0f) : r.pm1() * 3.0f); }
    if (regime == kPoison) {
        auto plant = [&](std::vector<std::uint16_t>& vec, std::uint16_t value) { vec[r.next() % vec.size()] = value; };
        plant(in.x, 0x7f80);
        plant(in.x, 0x7fc1);
        plant(in.x, 0xff80);
        plant(in.w, 0x7fc1);
        plant(in.state, 0x7f80);
        plant(in.state, 0xff80);
    }
    return in;
}

struct Dev {
    std::uint16_t *x = nullptr, *w = nullptr, *state_in = nullptr, *state_out = nullptr, *out = nullptr;
};

Dev dev_alloc() {
    Dev d;
    CELL_HIP(hipMalloc(&d.x, static_cast<std::size_t>(kMaxTokens) * kMaxChannels * 2 + 64));
    CELL_HIP(hipMalloc(&d.w, static_cast<std::size_t>(kMaxChannels) * 4 * 2));
    CELL_HIP(hipMalloc(&d.state_in, static_cast<std::size_t>(kMaxChannels) * 3 * 2));
    CELL_HIP(hipMalloc(&d.state_out, static_cast<std::size_t>(kMaxChannels) * 3 * 2));
    CELL_HIP(hipMalloc(&d.out, static_cast<std::size_t>(kMaxTokens) * kMaxChannels * 2 + 64));
    return d;
}

void dev_free(Dev& d) {
    for (void* p : {static_cast<void*>(d.x), static_cast<void*>(d.w), static_cast<void*>(d.state_in), static_cast<void*>(d.state_out),
                    static_cast<void*>(d.out)}) {
        dfree(p);
    }
}

struct Result {
    std::vector<std::uint16_t> out, state;
};

void upload(Dev& d, const Inputs& in, int x_shift = 0) {
    CELL_HIP(hipMemcpy(d.x + x_shift, in.x.data(), in.x.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.w, in.w.data(), in.w.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.state_in, in.state.data(), in.state.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemset(d.out, 0xab, in.x.size() * 2));
    CELL_HIP(hipMemset(d.state_out, 0xcd, in.state.size() * 2));
}

void launch_arm(Dev& d, const Inputs& in, int which, const std::uint16_t* xptr) {
    const int C = in.channels, T = in.tokens;
    if (which == 1) {
        const std::int64_t elements = static_cast<std::int64_t>(C) * T;
        hipLaunchKernelGGL(causal_conv1d_prefill_kernel, dim3(static_cast<unsigned>((elements + 255) / 256)), dim3(256), 0, nullptr, xptr, d.w, d.state_in, d.out, C, T);
    } else {
        const dim3 grid(static_cast<unsigned>(((C / 8) + 127) / 128), static_cast<unsigned>((T + 15) / 16));
#define K39_LAUNCH(KERNEL) hipLaunchKernelGGL(KERNEL, grid, dim3(128), 0, nullptr, xptr, d.w, d.state_in, d.out, C, T)
        switch (which) {
            case 2: K39_LAUNCH((causal_conv1d_prefill_kernel_v2<0>)); break;
            case 101: K39_LAUNCH((causal_conv1d_prefill_kernel_v2<1>)); break;
            case 102: K39_LAUNCH((causal_conv1d_prefill_kernel_v2<2>)); break;
            case 103: K39_LAUNCH((causal_conv1d_prefill_kernel_v2<3>)); break;
            case 104: K39_LAUNCH((causal_conv1d_prefill_kernel_v2<4>)); break;
            default: std::puts("cell bug: unknown arm"); std::exit(2);
        }
#undef K39_LAUNCH
    }
    CELL_HIP(hipGetLastError());
}

Result run_arm(Dev& d, const Inputs& in, int which) {
    upload(d, in);
    launch_arm(d, in, which, d.x);
    CELL_HIP(hipDeviceSynchronize());
    Result r;
    r.out = dev_download(d.out, in.x.size());
    return r;
}

Result run_dispatch(Dev& d, const Inputs& in, int entry, int x_shift = 0) {
    upload(d, in, x_shift);
    const int C = in.channels, T = in.tokens;
    Tensor x_t(d.x + x_shift, DType::BF16, {C, T});
    Tensor w_t(d.w, DType::BF16, {C, 4});
    Tensor sin_t(d.state_in, DType::BF16, {C, 3});
    Tensor sout_t(d.state_out, DType::BF16, {C, 3});
    Tensor out_t(d.out, DType::BF16, {C, T});
    if (entry == 0) { causal_conv1d_prefill_launch(x_t, w_t, sin_t, sout_t, out_t, nullptr); }
    else if (entry == 1) { causal_conv1d_sequence_launch(x_t, w_t, sin_t, sout_t, out_t, nullptr); }
    else { causal_conv1d_smallt_launch(x_t, w_t, sin_t, sout_t, out_t, nullptr); }
    CELL_HIP(hipDeviceSynchronize());
    Result r;
    r.out = dev_download(d.out, in.x.size());
    r.state = dev_download(d.state_out, in.state.size());
    return r;
}

Result run_v1_full(Dev& d, const Inputs& in, int x_shift = 0) {
    upload(d, in, x_shift);
    const int C = in.channels, T = in.tokens;
    const std::int64_t elements = static_cast<std::int64_t>(C) * T;
    hipLaunchKernelGGL(causal_conv1d_prefill_kernel, dim3(static_cast<unsigned>((elements + 255) / 256)), dim3(256), 0, nullptr, d.x + x_shift, d.w, d.state_in, d.out, C, T);
    hipLaunchKernelGGL(causal_conv1d_publish_state_kernel, dim3((C + 255) / 256), dim3(256), 0, nullptr, d.x + x_shift, d.state_in, d.state_out, C, T);
    CELL_HIP(hipGetLastError());
    CELL_HIP(hipDeviceSynchronize());
    Result r;
    r.out = dev_download(d.out, in.x.size());
    r.state = dev_download(d.state_out, in.state.size());
    return r;
}

std::size_t diff_total(const Result& a, const Result& b) { return diff_count(a.out, b.out) + diff_count(a.state, b.state); }

std::uint64_t fnv(std::uint64_t h, const void* p, std::size_t n) {
    const auto* b = static_cast<const unsigned char*>(p);
    for (std::size_t i = 0; i < n; ++i) { h = (h ^ b[i]) * 0x100000001b3ull; }
    return h;
}

int route_count(int arm) { return g_conv_route_launches[arm]; }
void route_reset() { for (int& c : g_conv_route_launches) { c = 0; } }

void set_env(const char* name, const char* value) {
    if (value == nullptr) { unsetenv(name); } else { setenv(name, value, 1); }
}

double median_us(Dev& d, int C, int T, int which) {
    const Inputs in = make_inputs(C, T, kNormal, 9000 + T);
    upload(d, in);
    hipEvent_t a, b;
    CELL_HIP(hipEventCreate(&a));
    CELL_HIP(hipEventCreate(&b));
    std::vector<double> t;
    for (int rep = 0; rep < 32; ++rep) {
        CELL_HIP(hipDeviceSynchronize());
        CELL_HIP(hipEventRecord(a));
        launch_arm(d, in, which, d.x);
        CELL_HIP(hipEventRecord(b));
        CELL_HIP(hipEventSynchronize(b));
        float ms = 0.0f;
        CELL_HIP(hipEventElapsedTime(&ms, a, b));
        if (rep >= 6) { t.push_back(ms * 1000.0); }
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
    using namespace starlight::ops::detail;
    using namespace starlight::ops::detail::k39cell;
    std::puts("K39 cell: causal_conv1d_prefill_kernel_v2 (slab kernel) == causal_conv1d_prefill_kernel (v1), bitwise");
    const char* env_v1 = std::getenv("STARLIGHT_HIP_CONV1D_V1");
    std::printf("route env: STARLIGHT_HIP_CONV1D_V1=%s\n", env_v1 ? env_v1 : "(unset)");
    const std::string saved_v1 = env_v1 ? env_v1 : "";
    const bool had_v1 = env_v1 != nullptr;
    Dev d = dev_alloc();

    {
        const int channel_counts[] = {8, 24, 2056, 10240};
        const int token_counts[] = {2, 3, 4, 5, 15, 16, 17, 31, 32, 33, 64, 100, 255, 513};
        std::size_t bad = 0, cases = 0, nonfinite_cases = 0, worst = 0;
        for (const int regime : {kNormal, kWild, kPoison}) {
            for (const int C : channel_counts) {
                for (const int T : token_counts) {
                    if (C == 10240 && regime != kNormal && !(T == 17 || T == 100 || T == 513)) { continue; }
                    const Inputs in = make_inputs(C, T, regime, 100 + 31 * T + 7 * C + 3 * regime);
                    const Result a = run_arm(d, in, 1);
                    const Result b = run_arm(d, in, 2);
                    const std::size_t df = diff_count(a.out, b.out);
                    ++cases;
                    if (df != 0) {
                        ++bad;
                        worst = std::max(worst, df);
                        std::printf("    DIFF regime=%s C=%d T=%d: %zu elements differ\n", regime_name(regime), C, T, df);
                    }
                    bool finite = true;
                    for (const std::uint16_t v : a.out) { finite = finite && (v & 0x7f80) != 0x7f80; }
                    if (!finite) { ++nonfinite_cases; }
                }
            }
        }
        std::printf("  V1: %zu cases (%zu with a non-finite output element), %zu differ (worst %zu elements)\n", cases, nonfinite_cases, bad, worst);
        check(bad == 0, "V1 IDENTITY: v2 == v1 bitwise over every channel count x token count x regime (normal / wild / poisoned)");
        check(nonfinite_cases >= 6, "V1 the poisoned regime really reaches non-finite outputs (the cell compares NaN / Inf behavior too, not only finite values)");
    }

    {
        set_env("STARLIGHT_HIP_CONV1D_V1", nullptr);
        if (had_v1) { set_env("STARLIGHT_HIP_CONV1D_V1", saved_v1.c_str()); }
        route_reset();
        std::size_t bad = 0;
        int launches = 0;
        for (const int T : {17, 100, 513}) {
            const Inputs in = make_inputs(10240, T, kNormal, 500 + T);
            const Result ref = run_v1_full(d, in);
            for (int entry = 0; entry < 3; ++entry) {
                const Result got = run_dispatch(d, in, entry);
                bad += diff_total(ref, got) != 0;
                ++launches;
            }
        }
        std::printf("  V2: %d dispatches, %zu differ from the v1 route (out + published state); route witness v1/v2 launches = %d / %d\n", launches, bad, route_count(1),
                    route_count(2));
        check(bad == 0, "V2 DISPATCH: the three public entry points == the v1 route bitwise (conv output and published state)");
        check(route_count(2) == launches && route_count(1) == 0, "V2 ROUTE: every dispatch took the v2 kernel (route witness; RED when STARLIGHT_HIP_CONV1D_V1=1 serves v1)");
    }

    {
        const Inputs in = make_inputs(10240, 513, kWild, 777);
        const Result ref = run_arm(d, in, 1);
        const Result served = run_arm(d, in, 2);
        check(diff_count(ref.out, served.out) == 0, "V3 mutant 0 (the served v2) == v1 on the mutant case");
        const char* names[] = {"taps descending", "pairwise-reassociated sum", "fast silu", "slab halo one row early"};
        for (int m = 1; m <= 4; ++m) {
            const Result mut = run_arm(d, in, 100 + m);
            const std::size_t df = diff_count(ref.out, mut.out);
            std::printf("    mutant %d (%s): %zu differing elements\n", m, names[m - 1], df);
            check(df >= 1, (std::string("V3 mutant ") + std::to_string(m) + " (" + names[m - 1] + ") is seen by the comparator").c_str());
        }
        Result flipped = served;
        flipped.out[12345] ^= 0x0001;
        check(diff_count(ref.out, flipped.out) == 1, "W1 one flipped bit in a bit-identical result is seen exactly once");
    }

    {
        const Inputs in = make_inputs(10240, 100, kNormal, 888);
        const Result ref = run_v1_full(d, in);
        set_env("STARLIGHT_HIP_CONV1D_V1", "1");
        route_reset();
        const Result r1 = run_dispatch(d, in, 0);
        check(diff_total(ref, r1) == 0 && route_count(1) == 1 && route_count(2) == 0, "V4 ROLLBACK: STARLIGHT_HIP_CONV1D_V1=1 serves v1 (route witness) and equals it");
        set_env("STARLIGHT_HIP_CONV1D_V1", had_v1 ? saved_v1.c_str() : nullptr);
    }

    {
        set_env("STARLIGHT_HIP_CONV1D_V1", nullptr);
        {
            const Inputs in = make_inputs(2056, 33, kNormal, 999);
            const Result ref = run_v1_full(d, in, 4);
            route_reset();
            const Result got = run_dispatch(d, in, 0, 4);
            check(diff_total(ref, got) == 0 && route_count(1) == 1 && route_count(2) == 0, "V5 FALLBACK: an x misaligned by 8 bytes is served by v1 (route witness) and equals it bit for bit");
        }
        {
            const Inputs in = make_inputs(1026, 33, kNormal, 1001);
            const Result ref = run_v1_full(d, in);
            route_reset();
            const Result got = run_dispatch(d, in, 0);
            check(diff_total(ref, got) == 0 && route_count(1) == 1 && route_count(2) == 0, "V5 FALLBACK: channels = 1,026 (not a multiple of 8) is served by v1 (route witness) and equals it bit for bit");
        }
        set_env("STARLIGHT_HIP_CONV1D_V1", had_v1 ? saved_v1.c_str() : nullptr);
    }

    {
        const Inputs in = make_inputs(10240, 100, kNormal, 1234);
        const Result a = run_arm(d, in, 2);
        const Result b = run_arm(d, in, 2);
        const Result c = run_arm(d, in, 2);
        check(diff_count(a.out, b.out) == 0 && diff_count(a.out, c.out) == 0, "V6 DETERMINISM: three v2 launches are byte-identical");
    }

    {
        bool fast = true;
        for (const int T : {512, 2048}) {
            const double t1 = median_us(d, 10240, T, 1);
            const double t2 = median_us(d, 10240, T, 2);
            std::printf("[k39-speed] C=10240 T=%d: v1 %.1f us, v2 %.1f us (%.2fx)\n", T, t1, t2, t1 / t2);
            fast = fast && t2 <= 0.8 * t1;
        }
        check(fast, "V7 SPEED: v2 <= 0.8x the v1 time at the served chunk (T = 512) and T = 2,048");
    }

    {
        std::uint64_t h = 0xcbf29ce484222325ull;
        for (const int C : {8, 2056}) {
            for (const int T : {2, 17, 100}) {
                const Inputs in = make_inputs(C, T, kNormal, 4242 + T + C);
                const Result a = run_arm(d, in, 1);
                h = fnv(h, a.out.data(), a.out.size() * 2);
            }
        }
        std::printf("  V8: FNV-1a/64 of the v1 outputs over the golden case set = 0x%016llx (pinned 0x%016llx)\n", static_cast<unsigned long long>(h),
                    static_cast<unsigned long long>(kPinnedGolden));
        check(h == kPinnedGolden, "V8 GOLDEN: the v1 reference output hash equals the pinned value");
    }

    dev_free(d);
    return finish();
}
