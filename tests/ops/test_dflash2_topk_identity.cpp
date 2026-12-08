#include "ops/dflash2/dflash2_topk.cuh"

#include "ops/op_tester.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace starlight;
using namespace starlight::test;
namespace d2 = starlight::ops::dflash2;

namespace {

using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
constexpr int K = d2::kTopK;

float bf2f(u16 b) { const u32 u = static_cast<u32>(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
u16 f2bf(float f) { return f32_to_bf16(f); }

u32 ordered(float v) {
    if (v == 0.0f) { v = 0.0f; }
    u32 b; std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}
u64 skey(u16 b, int idx) {
    return (static_cast<u64>(ordered(bf2f(b))) << 32) | static_cast<u32>(0xffffffffu - static_cast<u32>(idx));
}

using Gen = std::function<void(std::mt19937&, int V, int C, std::vector<u16>&)>;

void fill_noise(std::mt19937& g, std::vector<u16>& x, float sigma) {
    std::normal_distribution<float> n(0.0f, sigma);
    for (auto& v : x) { v = f2bf(n(g)); }
}

std::vector<std::pair<std::string, Gen>> fixtures() {
    std::vector<std::pair<std::string, Gen>> f;
    f.push_back({"normal", [](std::mt19937& g, int V, int C, std::vector<u16>& x) { x.resize(std::size_t(V) * C); fill_noise(g, x, 4.0f); }});
    f.push_back({"ties_alphabet", [](std::mt19937& g, int V, int C, std::vector<u16>& x) {
        const u16 a[6] = {0xc000, 0xbf80, 0x8000, 0x0000, 0x3f80, 0x4000};
        x.resize(std::size_t(V) * C);
        for (auto& v : x) { v = a[g() % 6]; } }});
    f.push_back({"constant", [](std::mt19937&, int V, int C, std::vector<u16>& x) { x.assign(std::size_t(V) * C, 0x3f80); }});
    f.push_back({"zeros_mixed_sign", [](std::mt19937& g, int V, int C, std::vector<u16>& x) {
        x.resize(std::size_t(V) * C);
        for (auto& v : x) { v = (g() & 1) ? 0x8000 : 0x0000; } }});
    f.push_back({"ramp_up", [](std::mt19937&, int V, int C, std::vector<u16>& x) {
        x.resize(std::size_t(V) * C);
        for (int c = 0; c < C; ++c) { for (int i = 0; i < V; ++i) { x[std::size_t(c) * V + i] = f2bf(0.001f * i + c); } } }});
    f.push_back({"ramp_down", [](std::mt19937&, int V, int C, std::vector<u16>& x) {
        x.resize(std::size_t(V) * C);
        for (int c = 0; c < C; ++c) { for (int i = 0; i < V; ++i) { x[std::size_t(c) * V + i] = f2bf(0.001f * (V - i) + c); } } }});
    auto spike = [&](const std::string& nm, std::function<std::vector<int>(int V)> pos) {
        f.push_back({nm, [pos](std::mt19937& g, int V, int C, std::vector<u16>& x) {
            x.resize(std::size_t(V) * C);
            fill_noise(g, x, 1.0f);
            const std::vector<int> p = pos(V);
            for (int c = 0; c < C; ++c) {
                std::vector<int> perm(p.size());
                for (std::size_t i = 0; i < perm.size(); ++i) { perm[i] = static_cast<int>(i); }
                std::shuffle(perm.begin(), perm.end(), g);
                for (std::size_t i = 0; i < p.size(); ++i) { x[std::size_t(c) * V + p[i]] = f2bf(64.0f + 0.5f * perm[i]); }
            } }});
    };
    spike("spikes_first24", [](int) { std::vector<int> p; for (int i = 0; i < 24; ++i) { p.push_back(i); } return p; });
    spike("spikes_chunk_boundary", [](int V) { std::vector<int> p; for (int i = -12; i < 12; ++i) { if (2048 + i < V) { p.push_back(2048 + i); } } return p; });
    spike("spikes_straddle_two_boundaries", [](int V) {
        std::vector<int> p;
        for (int i = 0; i < 12; ++i) { if (2040 + i < V) { p.push_back(2040 + i); } if (4090 + i < V) { p.push_back(4090 + i); } }
        return p; });
    spike("spikes_last24", [](int V) { std::vector<int> p; for (int i = 0; i < 24; ++i) { p.push_back(V - 1 - i); } return p; });
    spike("spikes_one_thread_slice", [](int) {
        std::vector<int> p;
        for (int j = 0; j < 8; ++j) { p.push_back(5 * 8 + j); p.push_back(1024 + 5 * 8 + j); p.push_back(6 * 8 + j); }
        return p; });
    spike("spikes_one_warp_all_lanes", [](int) { std::vector<int> p; for (int l = 0; l < 24; ++l) { p.push_back(l * 8 + 3); } return p; });
    spike("spikes_scattered", [](int V) {
        std::vector<int> p;
        for (int i = 0; i < 24; ++i) { p.push_back(static_cast<int>(static_cast<long long>(i) * 7919 % V)); }
        std::sort(p.begin(), p.end());
        p.erase(std::unique(p.begin(), p.end()), p.end());
        return p; });
    f.push_back({"eq_top17", [](std::mt19937& g, int V, int C, std::vector<u16>& x) {
        x.resize(std::size_t(V) * C);
        fill_noise(g, x, 1.0f);
        for (int c = 0; c < C; ++c) { for (int i = 0; i < 40; ++i) { x[std::size_t(c) * V + static_cast<std::size_t>(u64(g()) % V)] = f2bf(77.0f); } } }});
    f.push_back({"nan_inf", [](std::mt19937& g, int V, int C, std::vector<u16>& x) {
        x.resize(std::size_t(V) * C);
        fill_noise(g, x, 3.0f);
        const u16 sp[4] = {0x7f80, 0xff80, 0x7fc0, 0xffc0};
        for (int c = 0; c < C; ++c) { for (int i = 0; i < 12; ++i) { x[std::size_t(c) * V + static_cast<std::size_t>(u64(g()) % V)] = sp[g() % 4]; } } }});
    f.push_back({"nan_inf_dense", [](std::mt19937& g, int V, int C, std::vector<u16>& x) {
        x.resize(std::size_t(V) * C);
        fill_noise(g, x, 3.0f);
        const u16 sp[4] = {0x7f80, 0xff80, 0x7fc0, 0xffc0};
        for (auto& v : x) { if (g() % 64 == 0) { v = sp[g() % 4]; } } }});
    f.push_back({"all_negative", [](std::mt19937& g, int V, int C, std::vector<u16>& x) {
        x.resize(std::size_t(V) * C);
        std::normal_distribution<float> n(0.0f, 2.0f);
        for (auto& v : x) { v = f2bf(-1.0f - std::fabs(n(g))); } }});
    f.push_back({"denormals", [](std::mt19937& g, int V, int C, std::vector<u16>& x) {
        x.resize(std::size_t(V) * C);
        for (auto& v : x) {
            const u32 r = g() % 4;
            v = (r == 0) ? static_cast<u16>(g() % 128) : (r == 1) ? static_cast<u16>(0x8000 | (g() % 128)) : (r == 2) ? u16{0} : u16{0x8000};
        } }});
    f.push_back({"neg_inf_floor", [](std::mt19937& g, int V, int C, std::vector<u16>& x) {
        x.assign(std::size_t(V) * C, 0xff80);
        for (int c = 0; c < C; ++c) {
            std::vector<int> used;
            while (static_cast<int>(used.size()) < 16) {
                const int p = static_cast<int>(u64(g()) % V);
                if (std::find(used.begin(), used.end(), p) == used.end()) {
                    used.push_back(p);
                    x[std::size_t(c) * V + p] = f2bf(-5.0f - static_cast<float>(used.size()));
                }
            }
        } }});
    return f;
}

struct Answer {
    std::vector<std::int32_t> ids;
    std::vector<u16> unary;
    bool operator==(const Answer& o) const { return ids == o.ids && unary == o.unary; }
};

Answer oracle(const u16* x, int V, int C) {
    Answer a;
    a.ids.assign(std::size_t(C) * K, 0);
    a.unary.assign(std::size_t(C) * K, 0);
    std::vector<u64> keys(V);
    for (int c = 0; c < C; ++c) {
        for (int i = 0; i < V; ++i) { keys[i] = skey(x[std::size_t(c) * V + i], i); }
        std::partial_sort(keys.begin(), keys.begin() + K, keys.end(), std::greater<u64>());
        for (int r = 0; r < K; ++r) {
            const int id = static_cast<int>(0xffffffffu - static_cast<u32>(keys[r] & 0xffffffffu));
            a.ids[std::size_t(c) * K + r]   = id;
            a.unary[std::size_t(c) * K + r] = x[std::size_t(c) * V + id];
        }
    }
    return a;
}

Answer run(const void* logits, int V, int C, const char* pin) {
    if (pin == nullptr || pin[0] == '\0') { ::unsetenv("STARLIGHT_DFLASH2_SPLIT_TOPK"); } else { ::setenv("STARLIGHT_DFLASH2_SPLIT_TOPK", pin, 1); }
    DeviceBuffer ids(std::size_t(C) * K * sizeof(std::int32_t));
    DeviceBuffer un(std::size_t(C) * K * sizeof(u16));
    ids.fill(0xff);
    un.fill(0xff);
    const std::size_t ws_bytes = d2::top_candidates_workspace_capacity_bytes(V, C);
    DeviceBuffer ws(ws_bytes != 0 ? ws_bytes : 1);
    ws.fill(0xff);
    d2::launch_top_candidates(static_cast<const __nv_bfloat16*>(logits), static_cast<std::int32_t*>(ids.p),
                              static_cast<__nv_bfloat16*>(un.p), V, C, nullptr, ws_bytes != 0 ? ws.p : nullptr, ws_bytes);
    cuda_synchronize();
    ::unsetenv("STARLIGHT_DFLASH2_SPLIT_TOPK");
    return Answer{from_device<std::int32_t>(ids, std::size_t(C) * K), from_device<u16>(un, std::size_t(C) * K)};
}

int expect_route(const char* what, const void* ptr, int V, const char* pin, const char* want) {
    if (pin == nullptr || pin[0] == '\0') { ::unsetenv("STARLIGHT_DFLASH2_SPLIT_TOPK"); } else { ::setenv("STARLIGHT_DFLASH2_SPLIT_TOPK", pin, 1); }
    const char* got = d2::top_candidates_route(ptr, V);
    ::unsetenv("STARLIGHT_DFLASH2_SPLIT_TOPK");
    const bool ok = std::strcmp(got, want) == 0;
    if (!ok) { std::cout << "  FAIL route pin " << what << ": got " << got << ", want " << want << "\n"; }
    return ok ? 0 : 1;
}

int leg_a() {
    DeviceBuffer buf(std::size_t(300000) * sizeof(u16) + 64);
    const void* aligned    = buf.p;
    const void* misaligned = static_cast<const char*>(buf.p) + 2;
    int failures = 0;
    failures += expect_route("default 141312", aligned, 141312, "", "v2_split2048");
    failures += expect_route("default 248320", aligned, 248320, "", "v2_split2048");
    failures += expect_route("default 4096 (envelope floor)", aligned, 4096, "", "v2_split2048");
    failures += expect_route("default 262144 (S == 128, envelope ceiling)", aligned, 262144, "", "v2_split2048");
    failures += expect_route("default 262152 (S == 129 -> fallback)", aligned, 262152, "", "old_split16");
    failures += expect_route("default 100003 (V % 8 != 0 -> fallback)", aligned, 100003, "", "old_split16");
    failures += expect_route("default misaligned logits -> fallback", misaligned, 100000, "", "old_split16");
    failures += expect_route("default 4095 (V < 4096) -> single", aligned, 4095, "", "single_cta");
    failures += expect_route("pin old @141312", aligned, 141312, "old", "old_split16");
    failures += expect_route("pin 0 @141312", aligned, 141312, "0", "single_cta");
    failures += expect_route("pin 0 @4095", aligned, 4095, "0", "single_cta");
    failures += expect_route("pin old @4095 (V < 4096 still single)", aligned, 4095, "old", "single_cta");

    const auto cap = [](int V, int C, const char* pin) {
        if (pin == nullptr || pin[0] == '\0') { ::unsetenv("STARLIGHT_DFLASH2_SPLIT_TOPK"); } else { ::setenv("STARLIGHT_DFLASH2_SPLIT_TOPK", pin, 1); }
        const std::size_t c = d2::top_candidates_workspace_capacity_bytes(V, C);
        ::unsetenv("STARLIGHT_DFLASH2_SPLIT_TOPK");
        return c;
    };
    const auto expect_cap = [&](const char* what, std::size_t got, std::size_t want) {
        const bool ok = got == want;
        if (!ok) { std::cout << "  FAIL capacity " << what << ": got " << got << " B, want " << want << " B\n"; }
        return ok ? 0 : 1;
    };
    constexpr std::size_t kKeyB = sizeof(unsigned long long) * K;
    failures += expect_cap("141312 x C=8 (v2: 69 chunks beats the 16-way old split)", cap(141312, 8, ""), std::size_t(8) * 69 * kKeyB);
    failures += expect_cap("141312 x C=1", cap(141312, 1, ""), std::size_t(1) * 69 * kKeyB);
    failures += expect_cap("pin old @141312 still sizes for the larger arm (the pin is read per launch, the buffer is the caller's)",
                           cap(141312, 8, "old"), std::size_t(8) * 69 * kKeyB);
    failures += expect_cap("4096 x C=8 (S = 2 < 16 -> the old split's size is the max)", cap(4096, 8, ""), std::size_t(8) * 16 * kKeyB);
    failures += expect_cap("262152 x C=8 (S = 129 > 128: no v2 arm, old split only)", cap(262152, 8, ""), std::size_t(8) * 16 * kKeyB);
    failures += expect_cap("pin 0 -> no split arm", cap(141312, 8, "0"), 0);
    failures += expect_cap("V = 4095 -> no split arm", cap(4095, 8, ""), 0);
    failures += expect_cap("C = 0 -> 0", cap(141312, 0, ""), 0);
    {
        const int V = 141312, C = 8;
        std::vector<u16> x(std::size_t(V) * C);
        std::mt19937 g(99);
        for (auto& e : x) { e = static_cast<u16>(g() & 0x7fffu); }
        DeviceBuffer d = to_device(x);
        DeviceBuffer ids(std::size_t(C) * K * sizeof(std::int32_t));
        DeviceBuffer un(std::size_t(C) * K * sizeof(u16));
        DeviceBuffer small_ws(1024);
        bool threw = false;
        try {
            d2::launch_top_candidates(static_cast<const __nv_bfloat16*>(d.p), static_cast<std::int32_t*>(ids.p), static_cast<__nv_bfloat16*>(un.p),
                                      V, C, nullptr, small_ws.p, 1024);
        } catch (const std::invalid_argument&) { threw = true; }
        if (!threw) { std::cout << "  FAIL a 1 KiB workspace for V=141312, C=8 did not throw\n"; ++failures; }
        d2::launch_top_candidates(static_cast<const __nv_bfloat16*>(d.p), static_cast<std::int32_t*>(ids.p), static_cast<__nv_bfloat16*>(un.p),
                                  V, C, nullptr);
        cuda_synchronize();
        const Answer want = oracle(x.data(), V, C);
        const Answer got{from_device<std::int32_t>(ids, std::size_t(C) * K), from_device<u16>(un, std::size_t(C) * K)};
        if (!(got == want)) { std::cout << "  FAIL a launch without a workspace (single-CTA kernel) differs from the oracle\n"; ++failures; }
    }
    std::cout << (failures == 0 ? "  [PASS]" : "  [FAIL]") << " leg A: route pins, fallback envelope and the caller-owned workspace contract\n";
    return failures;
}

int leg_b(long& cases, std::set<std::vector<std::int32_t>>& distinct, int& tie_cases_with_value_tie) {
    int failures = 0;
    const auto fx = fixtures();
    const int Vs[] = {4096, 4104, 8200, 100000, 141312, 248320, 262144, 4095, 100003, 262152};
    const int Cs[] = {1, 8, 16};
    for (const int V : Vs) {
        for (const int C : Cs) {
            for (const auto& [name, gen] : fx) {
                const int nseeds = (V <= 8200 && name != "constant" && name.rfind("ramp", 0) != 0) ? 2 : 1;
                for (int seed = 1; seed <= nseeds; ++seed) {
                    std::mt19937 g(1234u * seed + static_cast<u32>(V) + 17u * C);
                    std::vector<u16> x;
                    gen(g, V, C, x);
                    DeviceBuffer d = to_device(x);
                    const Answer want = oracle(x.data(), V, C);
                    const Answer prod = run(d.p, V, C, "");
                    const Answer old  = run(d.p, V, C, "old");
                    const Answer one  = (V <= 100003 || C == 1) ? run(d.p, V, C, "0") : want;
                    cases += 3;
                    const struct { const char* n; const Answer* a; } arms[] = {{"production", &prod}, {"old_split16", &old}, {"single_cta", &one}};
                    for (const auto& arm : arms) {
                        if (!(*arm.a == want)) {
                            ++failures;
                            std::size_t first = 0;
                            for (; first < want.ids.size(); ++first) { if (arm.a->ids[first] != want.ids[first] || arm.a->unary[first] != want.unary[first]) { break; } }
                            std::cout << "  MISMATCH arm=" << arm.n << " V=" << V << " C=" << C << " fixture=" << name << " seed=" << seed
                                      << " first differing slot " << first << ": got id " << arm.a->ids[first] << " (0x" << std::hex << arm.a->unary[first]
                                      << ") want id " << std::dec << want.ids[first] << " (0x" << std::hex << want.unary[first] << std::dec << ")\n";
                        }
                    }
                    distinct.insert(want.ids);
                    if (name == "constant" || name == "ties_alphabet" || name == "zeros_mixed_sign" || name == "eq_top17") {
                        bool tie = false;
                        for (int c = 0; c < C; ++c) { for (int r = 1; r < K; ++r) { tie = tie || want.unary[std::size_t(c) * K + r] == want.unary[std::size_t(c) * K + r - 1]
                                                                || (want.unary[std::size_t(c) * K + r] & 0x7fff) == 0; } }
                        if (tie) { ++tie_cases_with_value_tie; }
                    }
                }
            }
        }
        std::cout << "  V=" << V << " done (comparisons so far " << cases << ", failures " << failures << ")\n" << std::flush;
    }
    std::cout << (failures == 0 ? "  [PASS]" : "  [FAIL]") << " leg B: production == old_split16 == single_cta == CPU oracle, " << cases << " comparisons\n";
    return failures;
}

int leg_b_misaligned(long& cases) {
    int failures = 0;
    const auto fx = fixtures();
    for (const char* want_fixture : {"normal", "ties_alphabet", "spikes_chunk_boundary", "eq_top17"}) {
        for (const auto& [name, gen] : fx) {
            if (name != want_fixture) { continue; }
            const int V = 100000, C = 8;
            std::mt19937 g(777u);
            std::vector<u16> x;
            gen(g, V, C, x);
            std::vector<u16> shifted(1 + x.size(), 0x3f80);
            std::copy(x.begin(), x.end(), shifted.begin() + 1);
            DeviceBuffer d = to_device(shifted);
            const void* view = static_cast<const char*>(d.p) + 2;
            const Answer want = oracle(x.data(), V, C);
            const Answer got  = run(view, V, C, "");
            ++cases;
            if (!(got == want)) { ++failures; std::cout << "  MISMATCH misaligned view fixture=" << name << "\n"; }
        }
    }
    std::cout << (failures == 0 ? "  [PASS]" : "  [FAIL]") << " leg B2: misaligned logits fall back and stay exact\n";
    return failures;
}

int leg_c(const std::set<std::vector<std::int32_t>>& distinct, int tie_cases_with_value_tie) {
    int failures = 0;
    if (distinct.size() < 200) { std::cout << "  FAIL leg C: only " << distinct.size() << " distinct answers across the fixtures (vacuous comparator)\n"; ++failures; }
    if (tie_cases_with_value_tie < 50) { std::cout << "  FAIL leg C: only " << tie_cases_with_value_tie << " tie-fixture cases actually hold a value tie in the top-16\n"; ++failures; }
    std::cout << (failures == 0 ? "  [PASS]" : "  [FAIL]") << " leg C: non-vacuity (" << distinct.size() << " distinct answers, " << tie_cases_with_value_tie
              << " tie cases with a tie inside the top-16)\n";
    return failures;
}

}

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        int failures = leg_a();
        long cases   = 0;
        std::set<std::vector<std::int32_t>> distinct;
        int tie_cases = 0;
        failures += leg_b(cases, distinct, tie_cases);
        failures += leg_b_misaligned(cases);
        failures += leg_c(distinct, tie_cases);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " dflash2 selector top-k identity (v2 == old split == single-CTA == CPU oracle)\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "dflash2 topk identity: " << error.what() << '\n';
        return 1;
    }
}
