#include "starlight/ops/gdn_gating_proj.h"

#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::test;

namespace {

constexpr std::int32_t kHidden = 5120;
constexpr std::int32_t kHeads  = 48;
constexpr std::int32_t kMaxT   = 8;

struct Outputs {
    std::vector<float> g;
    std::vector<float> beta;
};

Weight bf16_parent(void* data, std::int32_t rows, std::int32_t hidden) {
    Weight weight{};
    weight.qtype           = QType::BF16_CTRL;
    weight.layout          = QuantLayout::Contiguous;
    weight.payload         = data;
    weight.payload_bytes   = static_cast<std::uint64_t>(rows) * hidden * sizeof(std::uint16_t);
    weight.qdata           = data;
    weight.ndim            = 2;
    weight.shape[0]        = rows;
    weight.shape[1]        = hidden;
    weight.padded_shape[0] = rows;
    weight.padded_shape[1] = hidden;
    weight.n               = rows;
    weight.k               = hidden;
    return weight;
}

std::vector<std::uint16_t> bf16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> bits(values.size());
    for (std::size_t i = 0; i < values.size(); ++i) { bits[i] = f32_to_bf16(values[i]); }
    return bits;
}

struct Fixture {
    DeviceBuffer x;
    DeviceBuffer weight;
    DeviceBuffer a_log;
    DeviceBuffer dt_bias;
};

Fixture make_fixture(std::uint32_t seed) {
    std::vector<float> x(static_cast<std::size_t>(kHidden) * kMaxT);
    std::vector<float> w(static_cast<std::size_t>(2 * kHeads) * kHidden);
    std::vector<float> a_log(kHeads), dt_bias(kHeads);
    fill_uniform(x, seed, -1.0F, 1.0F);
    fill_uniform(w, seed + 1U, -0.015F, 0.015F);
    fill_uniform(a_log, seed + 2U, -2.0F, 1.0F);
    fill_uniform(dt_bias, seed + 3U, -1.0F, 1.0F);
    round_to_bf16(x);
    round_to_bf16(w);
    return Fixture{to_device(bf16_bits(x)), to_device(bf16_bits(w)), to_device(a_log), to_device(dt_bias)};
}

Outputs run(const Fixture& f, std::int32_t col0, std::int32_t t) {
    const std::size_t out = static_cast<std::size_t>(kHeads) * t;
    DeviceBuffer g(out * sizeof(float));
    DeviceBuffer beta(out * sizeof(float));
    g.fill(0xff);
    beta.fill(0xff);
    const auto* x_base = static_cast<const std::uint16_t*>(f.x.p) + static_cast<std::size_t>(col0) * kHidden;
    Tensor x(const_cast<std::uint16_t*>(x_base), DType::BF16, {kHidden, t});
    Tensor a_log(f.a_log.p, DType::FP32, {kHeads});
    Tensor dt_bias(f.dt_bias.p, DType::FP32, {kHeads});
    Tensor tg(g.p, DType::FP32, {kHeads, t});
    Tensor tbeta(beta.p, DType::FP32, {kHeads, t});
    const std::size_t bytes = ops::gdn_gating_proj_workspace_capacity_bytes(kHeads, kHidden, t, t);
    WorkspaceArena workspace(std::max<std::size_t>(256, bytes));
    Weight parent = bf16_parent(f.weight.p, 2 * kHeads, kHidden);
    ops::gdn_gating_proj(x, parent, a_log, dt_bias, workspace, tg, tbeta, nullptr);
    cuda_synchronize();
    return Outputs{from_device<float>(g, out), from_device<float>(beta, out)};
}

std::size_t differing_bits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) { return std::max(a.size(), b.size()); }
    std::size_t n = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        std::uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        n += ua != ub ? 1 : 0;
    }
    return n;
}

bool sane(const std::vector<float>& v) {
    bool finite = true;
    float lo = v.empty() ? 0.0F : v[0], hi = lo;
    for (float x : v) {
        finite = finite && std::isfinite(x);
        lo     = std::min(lo, x);
        hi     = std::max(hi, x);
    }
    return finite && hi > lo;
}

int run_seed(std::uint32_t seed) {
    int failures = 0;
    const Fixture f = make_fixture(seed);
    for (std::int32_t t = 2; t <= kMaxT; ++t) {
        ::unsetenv("STARLIGHT_GDN_GATING_SMALLT");
        const Outputs production = run(f, 0, t);
        ::setenv("STARLIGHT_GDN_GATING_SMALLT", "percol", 1);
        const Outputs fixture = run(f, 0, t);
        ::unsetenv("STARLIGHT_GDN_GATING_SMALLT");
        const std::size_t da = differing_bits(production.g, fixture.g);
        const std::size_t db = differing_bits(production.beta, fixture.beta);
        std::cout << "  seed " << seed << " T=" << t << ": batched vs per-column  g differing " << da << "/" << production.g.size()
                  << ", beta differing " << db << "/" << production.beta.size()
                  << (da + db == 0 ? "  (bit-identical)" : "  <-- MISMATCH") << '\n';
        failures += da + db == 0 ? 0 : 1;
        if (!sane(production.g) || !sane(production.beta)) {
            std::cerr << "  seed " << seed << " T=" << t << ": outputs not finite / constant\n";
            ++failures;
        }
        std::size_t col_diff = 0;
        for (std::int32_t c = 0; c < t; ++c) {
            const Outputs one = run(f, c, 1);
            for (std::int32_t h = 0; h < kHeads; ++h) {
                std::uint32_t ua = 0, ub = 0;
                std::memcpy(&ua, &production.g[static_cast<std::size_t>(c) * kHeads + h], 4);
                std::memcpy(&ub, &one.g[h], 4);
                col_diff += ua != ub ? 1 : 0;
                std::memcpy(&ua, &production.beta[static_cast<std::size_t>(c) * kHeads + h], 4);
                std::memcpy(&ub, &one.beta[h], 4);
                col_diff += ua != ub ? 1 : 0;
            }
        }
        std::cout << "  seed " << seed << " T=" << t << ": every column vs the T=1 decode kernel, differing words " << col_diff
                  << (col_diff == 0 ? "  (bit-identical, D-21)" : "  <-- MISMATCH") << '\n';
        failures += col_diff == 0 ? 0 : 1;
    }
    return failures;
}

}

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 1) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        int failures = 0;
        failures += run_seed(1717U);
        failures += run_seed(2929U);
        const Fixture a = make_fixture(1717U);
        const Fixture b = make_fixture(2929U);
        if (differing_bits(run(a, 0, 4).g, run(b, 0, 4).g) == 0) {
            std::cerr << "different seeds produced identical gates: the fixture is degenerate\n";
            ++failures;
        }
        std::cout << (failures == 0 ? "OK" : "FAIL") << " gdn_gating_proj small-T identity (batched == per-column == T=1 decode)\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gdn gating smallt identity: " << error.what() << '\n';
        return 1;
    }
}
