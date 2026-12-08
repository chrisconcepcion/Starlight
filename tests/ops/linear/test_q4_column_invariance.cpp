#include "ops/linear/linear_test_common.h"

#include "ops/common/small_t_mma_band.h"
#include "ops/linear/q4/q4_launch.h"
#include "ops/linear/w8/w8_launch.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace starlight;
namespace lt = starlight::test::linear;
namespace dt = starlight::ops::detail;
namespace qw = starlight::test::quantized_weight;

struct Planes {
    qw::PackedWeight packed;
    std::unique_ptr<starlight::DeviceBuffer> dev;
    Weight weight{};
};

std::uint16_t f32_to_f16_bits(float v) {
    std::uint32_t b;
    std::memcpy(&b, &v, sizeof(b));
    const std::uint32_t sign = (b >> 16) & 0x8000u;
    int e                    = static_cast<int>((b >> 23) & 0xffu) - 127 + 15;
    std::uint32_t mant       = b & 0x7fffffu;
    if (e <= 0) { return static_cast<std::uint16_t>(sign); }
    if (e >= 31) { return static_cast<std::uint16_t>(sign | 0x7bffu); }
    return static_cast<std::uint16_t>(sign | (static_cast<std::uint32_t>(e) << 10) | (mant >> 13));
}

Planes make_planes(int n, int k, std::uint32_t seed) {
    Planes p;
    p.packed = lt::make_q4g64_f16s_weight(n, k, seed);
    std::mt19937 rng(seed * 2246822519u + 7u);
    const std::size_t code_bytes = static_cast<std::size_t>(n) * k / 2;
    for (std::size_t i = 0; i < code_bytes; ++i) { p.packed.payload[i] = static_cast<std::uint8_t>(rng() & 0xffu); }
    const std::size_t scale_off = static_cast<std::size_t>(p.packed.scale_plane_offset);
    const std::size_t groups    = static_cast<std::size_t>(n) * (k / 64);
    std::uniform_real_distribution<float> mag(-7.f, 0.f);
    std::uniform_int_distribution<int> sgn(0, 1);
    for (std::size_t g = 0; g < groups; ++g) {
        const float v        = std::exp2(mag(rng)) * (sgn(rng) ? -1.f : 1.f);
        const std::uint16_t h = f32_to_f16_bits(v);
        std::memcpy(&p.packed.payload[scale_off + g * 2], &h, 2);
    }
    p.dev = std::make_unique<starlight::DeviceBuffer>(p.packed.payload.size());
    p.dev->copy_from_host(p.packed.payload.data(), p.packed.payload.size());
    p.weight = p.packed.device_weight(p.dev->p);
    return p;
}

Planes make_fixture(qw::PackedWeight (*gen)(std::int32_t, std::int32_t, std::uint32_t), int n, int k, std::uint32_t seed) {
    Planes p;
    p.packed = gen(n, k, seed);
    p.dev    = std::make_unique<starlight::DeviceBuffer>(p.packed.payload.size());
    p.dev->copy_from_host(p.packed.payload.data(), p.packed.payload.size());
    p.weight = p.packed.device_weight(p.dev->p);
    return p;
}

using LaunchFn = std::function<void(const Tensor&, const Weight&, Tensor&, cudaStream_t)>;

struct Door {
    std::string name;
    LaunchFn fn;
    bool band_scope;
    qw::PackedWeight (*gen)(std::int32_t, std::int32_t, std::uint32_t) = nullptr;
};

std::vector<std::uint16_t> run(const Door& door, const Weight& w, starlight::DeviceBuffer& dx, int n, int k, int t,
                               starlight::DeviceBuffer& dout) {
    Tensor x(dx.p, DType::BF16, {k, t});
    Tensor out(dout.p, DType::BF16, {n, t});
    dout.fill(0xff);
    if (door.band_scope) {
        const dt::Q4DrafterBandScope scope;
        door.fn(x, w, out, nullptr);
    } else {
        door.fn(x, w, out, nullptr);
    }
    starlight::test::cuda_synchronize();
    std::vector<std::uint16_t> h(static_cast<std::size_t>(n) * t);
    dout.copy_to_host(h.data(), h.size() * 2);
    return h;
}

struct Cell {
    int n;
    int k;
    std::vector<int> ts;
};

int run_cells(const Door& door, const std::vector<Cell>& cells, std::uint32_t seed_base) {
    int failures = 0;
    for (const Cell& c : cells) {
        const std::uint32_t seed = seed_base + static_cast<std::uint32_t>(c.n) + static_cast<std::uint32_t>(c.k);
        const Planes p           = door.gen != nullptr ? make_fixture(door.gen, c.n, c.k, seed) : make_planes(c.n, c.k, seed);
        const int tmax = *std::max_element(c.ts.begin(), c.ts.end());
        std::mt19937 rng(20261107u + static_cast<std::uint32_t>(c.n));
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        std::vector<std::uint16_t> xbits(static_cast<std::size_t>(c.k) * tmax);
        for (std::size_t i = 0; i < xbits.size(); ++i) { xbits[i] = starlight::test::f32_to_bf16(dist(rng)); }
        starlight::DeviceBuffer dx(xbits.size() * 2);
        dx.copy_from_host(xbits.data(), dx.bytes);
        starlight::DeviceBuffer dout(static_cast<std::size_t>(c.n) * tmax * 2);
        const int tref                               = c.ts.back();
        const std::vector<std::uint16_t> ref          = run(door, p.weight, dx, c.n, c.k, tref, dout);
        std::string line;
        for (const int t : c.ts) {
            if (t == tref) { continue; }
            const std::vector<std::uint16_t> got = run(door, p.weight, dx, c.n, c.k, t, dout);
            const int cols                       = std::min(t, tref);
            long long mism                       = 0;
            for (int col = 0; col < cols; ++col) {
                for (int row = 0; row < c.n; ++row) {
                    mism += got[static_cast<std::size_t>(col) * c.n + row] != ref[static_cast<std::size_t>(col) * c.n + row];
                }
            }
            line += " T" + std::to_string(t) + ":" + std::to_string(mism);
            if (mism != 0) { ++failures; }
        }
        std::printf("%-26s n=%-6d k=%-6d mismatching outputs against T=%d:%s\n", door.name.c_str(), c.n, c.k, tref, line.c_str());
    }
    return failures;
}


std::vector<std::uint16_t> run_padded(const Door& door, const Weight& w, const std::vector<std::uint16_t>& xbits, int n, int k, int width, int real,
                                      starlight::DeviceBuffer& dout) {
    std::vector<std::uint16_t> xp(static_cast<std::size_t>(k) * width);
    for (int c = 0; c < width; ++c) {
        const int src = c < real ? c : 0;
        std::memcpy(&xp[static_cast<std::size_t>(c) * k], &xbits[static_cast<std::size_t>(src) * k], static_cast<std::size_t>(k) * 2u);
    }
    starlight::DeviceBuffer dx(xp.size() * 2);
    dx.copy_from_host(xp.data(), dx.bytes);
    return run(door, w, dx, n, k, width, dout);
}

long long mismatches(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b, int n, int cols) {
    long long mism = 0;
    for (int col = 0; col < cols; ++col) {
        for (int row = 0; row < n; ++row) { mism += a[static_cast<std::size_t>(col) * n + row] != b[static_cast<std::size_t>(col) * n + row]; }
    }
    return mism;
}

int run_padded_head(const Door& door, int n, int k, const std::vector<int>& widths, std::uint32_t seed_base) {
    int failures = 0;
    const std::uint32_t seed = seed_base + static_cast<std::uint32_t>(n) + static_cast<std::uint32_t>(k);
    const Planes p           = door.gen != nullptr ? make_fixture(door.gen, n, k, seed) : make_planes(n, k, seed);
    const int wmax           = *std::max_element(widths.begin(), widths.end());
    std::mt19937 rng(20261108u + static_cast<std::uint32_t>(n));
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    std::vector<std::uint16_t> xbits(static_cast<std::size_t>(k) * wmax);
    for (std::size_t i = 0; i < xbits.size(); ++i) { xbits[i] = starlight::test::f32_to_bf16(dist(rng)); }
    starlight::DeviceBuffer dout(static_cast<std::size_t>(n) * wmax * 2);
    std::vector<std::uint16_t> ref_first;
    int first_width = 0;
    for (const int width : widths) {
        const std::vector<std::uint16_t> ref = run_padded(door, p.weight, xbits, n, k, width, width, dout);
        std::string line;
        for (int real = 1; real < width; ++real) {
            const std::vector<std::uint16_t> got = run_padded(door, p.weight, xbits, n, k, width, real, dout);
            const long long mism                 = mismatches(got, ref, n, real);
            line += " R" + std::to_string(real) + ":" + std::to_string(mism);
            if (mism != 0) { ++failures; }
        }
        std::printf("%-26s n=%-6d k=%-6d width %d, real columns 1..%d against all %d real, mismatching outputs:%s\n", door.name.c_str(), n, k, width, width - 1, width,
                    line.c_str());
        if (first_width == 0) { first_width = width; ref_first = ref; }
        else {
            std::printf("%-26s (not asserted) width %d against width %d, the first %d columns: %lld outputs differ\n", door.name.c_str(), first_width, width, first_width,
                        mismatches(ref_first, ref, n, first_width));
        }
    }
    const std::vector<std::uint16_t> one = run_padded(door, p.weight, xbits, n, k, 1, 1, dout);
    std::printf("%-26s (not asserted) a one-column launch against the width-%d launch, column 0: %lld outputs differ (why the engine pads)\n", door.name.c_str(), first_width,
                mismatches(one, ref_first, n, 1));
    return failures;
}

}

int main() {
    try {
        if (!lt::cuda_available()) {
            std::cout << "SKIP: no usable CUDA device\n";
            return 77;
        }
        starlight::test::cuda_check(cudaSetDevice(0), "cudaSetDevice");
        int failures = 0;
        const std::vector<Cell> drafter = {{1280, 5120, {8, 16, 24}},  {4096, 5120, {8, 16, 24}},  {1024, 5120, {8, 16, 24}}, {5120, 4096, {8, 16, 24}},
                                           {17408, 5120, {8, 16, 24}}, {5120, 17408, {8, 16, 24}}, {5120, 25600, {8, 16, 24}}};
        const Door via_door{"drafter ops::linear", [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t s) { ops::linear(x, w, o, s); }, true};
        failures += run_cells(via_door, drafter, 1000u);
        const std::vector<int> widths = {4, 5, 8};
        const Door head_door{"mtp draft head", [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t s) { dt::launch_q4_simt_r8_c4(x, w, o, s); }, false};
        failures += run_padded_head(head_door, 70656, 5120, widths, 3000u);
        const Door head_lin{"mtp draft head linear", [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t s) { ops::linear(x, w, o, s); }, false};
        failures += run_padded_head(head_lin, 70656, 5120, widths, 4000u);
        const Door head_q6{"mtp draft head (Q6)", [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t s) { ops::linear(x, w, o, s); }, false, &lt::make_q6g64_f16s_weight};
        failures += run_padded_head(head_q6, 70656, 5120, widths, 5000u);
        const Door head_w8{"mtp draft head (W8)", [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t s) { ops::linear(x, w, o, s); }, false, &lt::make_w8g32_f16s_weight};
        failures += run_padded_head(head_w8, 70656, 5120, widths, 6000u);
        const Door head_w8_direct{"mtp draft head (W8 direct)", [](const Tensor& x, const Weight& w, Tensor& o, cudaStream_t s) { dt::launch_w8_simt_r8_c4(x, w, o, s); }, false, &lt::make_w8g32_f16s_weight};
        failures += run_padded_head(head_w8_direct, 70656, 5120, widths, 7000u);
        if (failures == 0) {
            std::printf("OK q4_column_invariance: every column is the same bits whatever the number of columns in the launch\n");
            return 0;
        }
        std::printf("FAIL q4_column_invariance: %d cells give a column other bits when the launch holds other columns\n", failures);
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "test_q4_column_invariance: %s\n", e.what());
        return 2;
    }
}
