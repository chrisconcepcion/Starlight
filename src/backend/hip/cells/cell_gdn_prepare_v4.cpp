#define STARLIGHT_GDN_PREPARE_WITNESS 1
#include "backend/hip/gated_delta_net_recurrent.cpp"
#include "cell_common.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

using namespace cell;

namespace starlight::ops::detail::gated_delta_net {
namespace k40cell {

constexpr int kMaxChunks = 16;
constexpr std::size_t kGuard = 256;
constexpr std::uint64_t kPinnedGolden = 0xd8c271533838e6fdull;

enum Regime { kServed = 0, kStrongDecay = 1, kWild = 2, kPoison = 3, kRegimeCount = 4 };
const char* regime_name(int r) { return r == kServed ? "served" : r == kStrongDecay ? "strong-decay" : r == kWild ? "wild" : "poisoned"; }

struct Inputs {
    int chunks = 0;
    int regime = kServed;
    std::vector<std::uint16_t> k, v;
    std::vector<float> g, beta;
};

std::uint16_t bf16_inf_nan(int which) { return which == 0 ? 0x7f80 : which == 1 ? 0xff80 : 0x7fc1; }

Inputs make_inputs(int chunks, int regime, std::uint64_t seed) {
    Rng r(seed);
    Inputs in;
    in.chunks = chunks;
    in.regime = regime;
    const int tokens = chunks * CHUNK;
    in.k.resize(static_cast<std::size_t>(tokens) * QK_HEADS * D);
    in.v.resize(static_cast<std::size_t>(tokens) * V_HEADS * D);
    in.g.resize(static_cast<std::size_t>(tokens) * V_HEADS);
    in.beta.resize(static_cast<std::size_t>(tokens) * V_HEADS);
    auto wild = [&](float x) {
        const int e = static_cast<int>(r.next() % 25) - 12;
        return (r.next() & 7) == 0 ? 0.0f : std::ldexp(x, e);
    };
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < QK_HEADS; ++h) {
            std::vector<float> row(D);
            double n2 = 0.0;
            for (int c = 0; c < D; ++c) {
                row[c] = regime == kWild ? wild(r.pm1() * 2.0f) : r.pm1() * 2.0f;
                n2 += static_cast<double>(row[c]) * row[c];
            }
            const float inv = (regime != kWild && n2 > 0.0) ? static_cast<float>(1.0 / std::sqrt(n2)) : 1.0f;
            for (int c = 0; c < D; ++c) { in.k[(static_cast<std::size_t>(t) * QK_HEADS + h) * D + c] = f32_to_bf16(row[c] * inv); }
        }
    }
    for (auto& x : in.v) { x = f32_to_bf16(regime == kWild ? wild(r.pm1() * 2.0f) : r.pm1() * 2.0f); }
    for (auto& x : in.g) {
        if (regime == kWild) {
            const int pick = static_cast<int>(r.next() % 5);
            x = pick == 0 ? -1.0e-6f : pick == 1 ? -5.0f : pick == 2 ? -20.0f : pick == 3 ? 0.0f : -(0.001f + r.uni() * 3.0f);
        } else if (regime == kStrongDecay) {
            x = -(1.0f + r.uni() * 6.0f);
        } else {
            x = -(0.001f + r.uni() * 3.0f);
        }
    }
    for (auto& x : in.beta) { x = 0.05f + 0.9f * r.uni(); }
    if (regime == kPoison) {
        auto plant = [&](auto& vec, auto value) { vec[r.next() % vec.size()] = value; };
        plant(in.v, bf16_inf_nan(0));
        plant(in.k, bf16_inf_nan(2));
        plant(in.g, INFINITY);
        plant(in.beta, NAN);
    }
    return in;
}

struct Dev {
    std::uint16_t *k = nullptr, *v = nullptr, *W = nullptr, *U = nullptr;
    float *g = nullptr, *beta = nullptr, *gcum = nullptr;
};

Dev dev_alloc() {
    Dev d;
    const std::size_t T = static_cast<std::size_t>(kMaxChunks) * CHUNK;
    CELL_HIP(hipMalloc(&d.k, T * QK_HEADS * D * 2 + 64));
    CELL_HIP(hipMalloc(&d.v, T * V_HEADS * D * 2 + 64));
    CELL_HIP(hipMalloc(&d.W, T * V_HEADS * D * 2 + kGuard));
    CELL_HIP(hipMalloc(&d.U, T * V_HEADS * D * 2 + kGuard));
    CELL_HIP(hipMalloc(&d.g, T * V_HEADS * 4));
    CELL_HIP(hipMalloc(&d.beta, T * V_HEADS * 4));
    CELL_HIP(hipMalloc(&d.gcum, T * V_HEADS * 4 + kGuard));
    return d;
}

void dev_free(Dev& d) {
    for (void* p : {static_cast<void*>(d.k), static_cast<void*>(d.v), static_cast<void*>(d.W), static_cast<void*>(d.U), static_cast<void*>(d.g),
                    static_cast<void*>(d.beta), static_cast<void*>(d.gcum)}) {
        dfree(p);
    }
}

struct Result {
    std::vector<std::uint8_t> gcum, W, U;
};

template <bool kUT>
void launch(int which, const Dev& d, int chunks) {
    switch (which) {
        case 0: launch_prepare_v3<0, kUT>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        case 1: launch_prepare_v4<0, kUT>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        case 2: launch_prepare_served<kUT>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        default: break;
    }
}

void launch_mutant(int m, const Dev& d, int chunks) {
    switch (m) {
        case 1: launch_prepare_v4<1>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        case 2: launch_prepare_v4<2>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        case 3: launch_prepare_v4<3>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        case 4: launch_prepare_v4<4>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        case 5: launch_prepare_v4<5>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        case 6: launch_prepare_v4<6>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        case 7: launch_prepare_v4<7>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        case 8: launch_prepare_v4<8>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
        default: launch_prepare_v4<0>(d.k, d.v, d.g, d.beta, d.gcum, d.W, d.U, chunks, nullptr); break;
    }
}

void upload(const Dev& d, const Inputs& in) {
    CELL_HIP(hipMemcpy(d.k, in.k.data(), in.k.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.v, in.v.data(), in.v.size() * 2, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.g, in.g.data(), in.g.size() * 4, hipMemcpyHostToDevice));
    CELL_HIP(hipMemcpy(d.beta, in.beta.data(), in.beta.size() * 4, hipMemcpyHostToDevice));
}

void poison_outputs(const Dev& d) {
    const std::size_t T = static_cast<std::size_t>(kMaxChunks) * CHUNK;
    CELL_HIP(hipMemset(d.W, 0xA5, T * V_HEADS * D * 2 + kGuard));
    CELL_HIP(hipMemset(d.U, 0xA5, T * V_HEADS * D * 2 + kGuard));
    CELL_HIP(hipMemset(d.gcum, 0xA5, T * V_HEADS * 4 + kGuard));
}

template <typename Launch>
Result run(const Dev& d, const Inputs& in, Launch&& fn) {
    poison_outputs(d);
    fn();
    CELL_HIP(hipDeviceSynchronize());
    const std::size_t tokens = static_cast<std::size_t>(in.chunks) * CHUNK;
    Result r;
    r.gcum = dev_download(reinterpret_cast<const std::uint8_t*>(d.gcum), tokens * V_HEADS * 4 + kGuard);
    r.W = dev_download(reinterpret_cast<const std::uint8_t*>(d.W), tokens * V_HEADS * D * 2 + kGuard);
    r.U = dev_download(reinterpret_cast<const std::uint8_t*>(d.U), tokens * V_HEADS * D * 2 + kGuard);
    return r;
}

std::size_t differing_bytes(const Result& a, const Result& b) {
    return diff_count(a.gcum, b.gcum) + diff_count(a.W, b.W) + diff_count(a.U, b.U);
}

void fnv(std::uint64_t& h, const std::vector<std::uint8_t>& v) {
    for (const std::uint8_t b : v) { h = (h ^ b) * 0x100000001b3ull; }
}

void set_env(const char* name, const char* value) {
    if (value == nullptr) { unsetenv(name); } else { setenv(name, value, 1); }
}

double median_us(const Dev& d, int chunks, bool ut, int which) {
    std::vector<double> t;
    hipEvent_t a, b;
    CELL_HIP(hipEventCreate(&a));
    CELL_HIP(hipEventCreate(&b));
    for (int rep = 0; rep < 41; ++rep) {
        CELL_HIP(hipEventRecord(a));
        for (int i = 0; i < 4; ++i) {
            if (ut) { launch<true>(which, d, chunks); } else { launch<false>(which, d, chunks); }
        }
        CELL_HIP(hipEventRecord(b));
        CELL_HIP(hipEventSynchronize(b));
        float ms = 0;
        CELL_HIP(hipEventElapsedTime(&ms, a, b));
        t.push_back(ms * 1000.0 / 4.0);
    }
    CELL_HIP(hipEventDestroy(a));
    CELL_HIP(hipEventDestroy(b));
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
}

}
}

int main() {
    using namespace starlight::ops::detail::gated_delta_net;
    using namespace starlight::ops::detail::gated_delta_net::k40cell;
    std::printf("K40 cell: gdn_chunk_prepare_kernel_v4 (LDS diet: 2 CTAs per CU) == gdn_chunk_prepare_kernel_v3, bitwise\n");
    const char* env_v3 = std::getenv("STARLIGHT_HIP_GDN_PREPARE_V3");
    std::printf("route env: STARLIGHT_HIP_GDN_PREPARE_V3=%s\n", env_v3 ? env_v3 : "(unset)");
    const std::string saved_v3 = env_v3 ? env_v3 : "";
    const bool had_v3 = env_v3 != nullptr;

    Dev d = dev_alloc();

    {
        const int chunk_counts[] = {1, 2, 3, 5, 16};
        std::size_t worst = 0;
        int cases = 0, bad = 0;
        for (const int chunks : chunk_counts) {
            for (int regime = 0; regime < kRegimeCount; ++regime) {
                for (int seed = 1; seed <= 2; ++seed) {
                    const Inputs in = make_inputs(chunks, regime, 1000u * chunks + 10u * regime + seed);
                    upload(d, in);
                    for (const bool ut : {false, true}) {
                        const Result ref = run(d, in, [&] { if (ut) { launch<true>(0, d, chunks); } else { launch<false>(0, d, chunks); } });
                        const Result got = run(d, in, [&] { if (ut) { launch<true>(1, d, chunks); } else { launch<false>(1, d, chunks); } });
                        const std::size_t n = differing_bytes(ref, got);
                        ++cases;
                        if (n != 0) {
                            ++bad;
                            worst = std::max(worst, n);
                            std::printf("    DIFF chunks=%d regime=%s seed=%d ut=%d: %zu differing bytes\n", chunks, regime_name(regime), seed, ut ? 1 : 0, n);
                        }
                    }
                }
            }
        }
        std::printf("  V1: %d cases, %d differ (worst %zu bytes)\n", cases, bad, worst);
        check(bad == 0, "V1 IDENTITY: v4 == v3 bitwise (g_cumsum + W + U + guard bytes) over every chunk count x U layout x regime x seed");
    }

    {
        const Inputs in = make_inputs(3, kServed, 4242);
        upload(d, in);
        const Result ref = run(d, in, [&] { launch<false>(0, d, 3); });
        const Result refu = run(d, in, [&] { launch<true>(0, d, 3); });
        std::size_t diffs = 0;
        g_prepare_route_launches[1] = g_prepare_route_launches[2] = 0;
        for (int i = 0; i < 3; ++i) {
            diffs += differing_bytes(ref, run(d, in, [&] { launch<false>(2, d, 3); }));
            diffs += differing_bytes(refu, run(d, in, [&] { launch<true>(2, d, 3); }));
        }
        std::printf("  V2: 6 dispatches, %zu differing bytes vs v3; route witness v3/v4 launches = %d / %d\n", diffs, g_prepare_route_launches[1], g_prepare_route_launches[2]);
        check(diffs == 0, "V2 DISPATCH: launch_prepare_served == v3 bitwise (both U layouts)");
        check(g_prepare_route_launches[2] == 6 && g_prepare_route_launches[1] == 0, "V2 ROUTE: every dispatch took the v4 kernel (route witness; RED when STARLIGHT_HIP_GDN_PREPARE_V3=1 serves v3)");
        set_env("STARLIGHT_HIP_GDN_PREPARE_V3", "1");
        g_prepare_route_launches[1] = g_prepare_route_launches[2] = 0;
        std::size_t diffs3 = differing_bytes(ref, run(d, in, [&] { launch<false>(2, d, 3); }));
        check(diffs3 == 0 && g_prepare_route_launches[1] == 1 && g_prepare_route_launches[2] == 0, "V2 ROLLBACK: STARLIGHT_HIP_GDN_PREPARE_V3=1 serves v3 (route witness) and equals it");
        set_env("STARLIGHT_HIP_GDN_PREPARE_V3", had_v3 ? saved_v3.c_str() : nullptr);
    }

    {
        const Inputs in = make_inputs(16, kWild, 777);
        upload(d, in);
        const Result ref = run(d, in, [&] { launch<false>(0, d, 16); });
        const char* names[] = {"v4 (the served one)", "Gram chain reversed", "inversion sum reversed", "U / W chain reversed", "W coefficient re-associated",
                               "unfused multiply-add", "triangle row base one entry off", "half-1 slices staged for half 0", "unit diagonal written as 0.0f"};
        const std::size_t base = differing_bytes(ref, run(d, in, [&] { launch_mutant(0, d, 16); }));
        check(base == 0, "V3 mutant 0 (the served v4) == v3 on the mutant case");
        for (int m = 1; m <= 8; ++m) {
            const std::size_t n = differing_bytes(ref, run(d, in, [&] { launch_mutant(m, d, 16); }));
            std::printf("    mutant %d (%s): %zu differing bytes\n", m, names[m], n);
            const std::string what = std::string("V3 mutant ") + std::to_string(m) + " (" + names[m] + ") is seen by the comparator";
            check(n >= 1, what.c_str());
        }
        Result flipped = ref;
        flipped.W[flipped.W.size() / 2] ^= 0x10;
        check(differing_bytes(ref, flipped) == 1, "W1 one flipped bit in a bit-identical result is seen exactly once");
    }

    {
        const Inputs in = make_inputs(16, kServed, 99);
        upload(d, in);
        const Result first = run(d, in, [&] { launch<true>(1, d, 16); });
        std::size_t bad = 0;
        for (int i = 0; i < 19; ++i) { bad += differing_bytes(first, run(d, in, [&] { launch<true>(1, d, 16); })) != 0 ? 1 : 0; }
        std::printf("  V4: 20 launches, %zu differ from the first\n", bad);
        check(bad == 0, "V4 DETERMINISM: 20 v4 launches on one 16-chunk input are byte-identical");
    }

    {
        const Inputs in = make_inputs(16, kServed, 55);
        upload(d, in);
        (void)median_us(d, 16, true, 0);
        for (const bool ut : {true, false}) {
            std::vector<double> r3, r4;
            for (int round = 0; round < 3; ++round) {
                r3.push_back(median_us(d, 16, ut, 0));
                r4.push_back(median_us(d, 16, ut, 1));
            }
            std::sort(r3.begin(), r3.end());
            std::sort(r4.begin(), r4.end());
            const double t3 = r3[1], t4 = r4[1];
            std::printf("[k40-speed] 16 chunks (1024 tokens) %s: v3 %.1f us, v4 %.1f us (%.2fx)\n", ut ? "U token-contiguous (K29 layout)" : "U row-major (K17 layout)", t3, t4, t3 / t4);
            const std::string what = std::string("V5 SPEED: v4 <= 0.90x the v3 time, ") + (ut ? "K29 layout" : "K17 layout");
            check(t4 <= 0.90 * t3, what.c_str());
        }
    }

    {
        std::uint64_t h = 0xcbf29ce484222325ull;
        for (const int chunks : {1, 3, 16}) {
            for (int regime = 0; regime < kRegimeCount; ++regime) {
                const Inputs in = make_inputs(chunks, regime, 31u * chunks + regime);
                upload(d, in);
                const Result ref = run(d, in, [&] { launch<false>(0, d, chunks); });
                fnv(h, ref.gcum);
                fnv(h, ref.W);
                fnv(h, ref.U);
            }
        }
        std::printf("  V6: FNV-1a/64 of the v3 outputs over the golden case set = 0x%016llx (pinned 0x%016llx)\n", static_cast<unsigned long long>(h),
                    static_cast<unsigned long long>(kPinnedGolden));
        check(h == kPinnedGolden, "V6 GOLDEN: the v3 reference output hash equals the pinned value");
    }

    dev_free(d);
    set_env("STARLIGHT_HIP_GDN_PREPARE_V3", had_v3 ? saved_v3.c_str() : nullptr);
    return finish();
}
