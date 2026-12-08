#include "starlight/ops/gdn_input_proj.h"

#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_plan.h"
#include "ops/input_projection_test_common.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::test;
using namespace starlight::test::input_projection;

namespace {

constexpr std::int32_t kHidden    = 5120;
constexpr std::int32_t kQueryRows = 2048;
constexpr std::int32_t kKeyRows   = 2048;
constexpr std::int32_t kValueRows = 6144;
constexpr std::int32_t kZRows     = 6144;
constexpr std::int32_t kChannels  = kQueryRows + kKeyRows + kValueRows;
constexpr std::int32_t kRows      = 16384;
constexpr const char* kPinVar     = "STARLIGHT_GDN_CONV_POST_WARPS";

struct Outputs {
    std::vector<std::uint16_t> q, k, v, z, plane;
};

std::vector<std::uint16_t> make_bits(std::size_t n, std::uint32_t seed, float lo, float hi) {
    std::vector<float> values(n);
    fill_uniform(values, seed, lo, hi);
    round_to_bf16(values);
    return bf16_bits(values);
}

bool differs(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    return a.size() != b.size() || !std::equal(a.begin(), a.end(), b.begin());
}

bool constant(const std::vector<std::uint16_t>& v) {
    return v.empty() || std::all_of(v.begin(), v.end(), [&](std::uint16_t x) { return x == v[0]; });
}

void pin(bool wide) {
    if (wide) {
        ::setenv(kPinVar, "32", 1);
    } else {
        ::unsetenv(kPinVar);
    }
}

Outputs run(DevicePackedWeight& parent, bool record, std::int32_t width, std::int32_t valid, ops::LinearPolicy policy,
            std::uint32_t seed, bool wide) {
    const std::int32_t slots = width + 2;
    const std::vector<float> activation = make_bf16_activation(kHidden, width, seed);
    const std::vector<std::uint16_t> conv_weight_bits = make_bits(static_cast<std::size_t>(kChannels) * 4, seed + 1, -0.02F, 0.02F);
    const std::vector<std::uint16_t> state_before = make_bits(static_cast<std::size_t>(kChannels) * 3 * slots, seed + 2, -0.05F, 0.05F);
    const std::vector<std::int32_t> initial_slots{width};
    const std::vector<std::int32_t> snapshot_bases{0};
    const std::vector<std::int32_t> valid_columns{valid};

    DeviceBuffer device_x           = to_device_bf16(activation);
    DeviceBuffer device_conv_weight = to_device(conv_weight_bits);
    DeviceBuffer device_state       = to_device(state_before);
    DeviceBuffer device_valid       = to_device(valid_columns);
    DeviceBuffer device_initial     = to_device(initial_slots);
    DeviceBuffer device_snapshot    = to_device(snapshot_bases);
    GuardedBf16Tensor q(kQueryRows, width), k(kKeyRows, width), v(kValueRows, width), z(kZRows, width), conv_record(kChannels, width);

    Tensor x(device_x.p, DType::BF16, {kHidden, width, 1});
    Tensor conv_weight(device_conv_weight.p, DType::BF16, {kChannels, 4});
    Tensor state(device_state.p, DType::BF16, {kChannels, 3, slots});
    Tensor valid_t(device_valid.p, DType::I32, {1});
    Tensor initial(device_initial.p, DType::I32, {1});
    Tensor snapshot_base(device_snapshot.p, DType::I32, {1});
    Tensor q_t(q.data(), DType::BF16, {kQueryRows, width, 1});
    Tensor k_t(k.data(), DType::BF16, {kKeyRows, width, 1});
    Tensor v_t(v.data(), DType::BF16, {kValueRows, width, 1});
    Tensor z_t(z.data(), DType::BF16, {kZRows, width, 1});
    Tensor record_t(conv_record.data(), DType::BF16, {kChannels, width, 1});

    const std::size_t bytes =
        record ? ops::gdn_input_proj_conv_record_workspace_capacity_bytes(QType::NVFP4, kRows, kHidden, policy, 1, width, width)
               : ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(QType::NVFP4, kRows, kHidden, policy, 1, width, width);
    WorkspaceArena workspace(std::max<std::size_t>(256, bytes));

    pin(wide);
    if (record) {
        ops::gdn_input_proj_conv_record(x, parent.view(), conv_weight, state, valid_t, initial, record_t, q_t, k_t, v_t, z_t, policy,
                                        workspace, nullptr);
    } else {
        ops::gdn_input_proj_conv_snapshot(x, parent.view(), conv_weight, state, valid_t, initial, snapshot_base, q_t, k_t, v_t, z_t,
                                          policy, workspace, nullptr);
    }
    cuda_synchronize();
    pin(false);

    Outputs out;
    out.q = q.bits();
    out.k = k.bits();
    out.v = v.bits();
    out.z = z.bits();
    out.plane = record ? conv_record.bits() : from_device<std::uint16_t>(device_state, state_before.size());
    return out;
}

int leg_a() {
    int failures = 0;
    pin(false);
    for (std::int32_t t = 1; t <= 4096; t = t < 16 ? t + 1 : t * 2) {
        const std::int32_t expected = t <= 8 ? 1 : 32;
        if (ops::detail::nvfp4_gdn_conv_post_warps_per_cta(t) != expected) {
            std::cerr << "LEG A: default arm tokens=" << t << " -> warps " << ops::detail::nvfp4_gdn_conv_post_warps_per_cta(t)
                      << ", expected " << expected << '\n';
            ++failures;
        }
    }
    pin(true);
    for (std::int32_t t = 1; t <= 4096; t = t < 16 ? t + 1 : t * 2) {
        if (ops::detail::nvfp4_gdn_conv_post_warps_per_cta(t) != 32) {
            std::cerr << "LEG A: pinned arm tokens=" << t << " is not 32 warps\n";
            ++failures;
        }
    }
    pin(false);
    std::cout << "LEG A route pins: tokens<=8 -> 1 warp/CTA, wider -> 32; STARLIGHT_GDN_CONV_POST_WARPS=32 -> 32 everywhere: "
              << (failures == 0 ? "GREEN" : "RED") << '\n';
    return failures;
}

int leg_b() {
    quantized_weight::PatternedWeightOptions options;
    options.weight_scale_divisor = 0.125F;
    options.input_scale_divisor  = 3.5F;
    DevicePackedWeight parent(quantized_weight::make_patterned_weight(QType::NVFP4, kRows, kHidden, 1601U, options));

    int failures = 0;
    int cells    = 0;
    std::uint32_t seed = 4100U;
    for (const bool record : {true, false}) {
        for (const ops::LinearPolicy policy : {ops::LinearPolicy::A16Only, ops::LinearPolicy::AllowA4}) {
            for (const std::int32_t width : {2, 3, 4, 5, 6, 7, 8, 9, 12, 16}) {
                for (const bool partial : {false, true}) {
                    const std::int32_t valid = partial ? std::max(1, width - 3) : width;
                    seed += 7U;
                    const Outputs production = run(parent, record, width, valid, policy, seed, false);
                    const Outputs fixture    = run(parent, record, width, valid, policy, seed, true);
                    const bool same = !differs(production.q, fixture.q) && !differs(production.k, fixture.k) &&
                                      !differs(production.v, fixture.v) && !differs(production.z, fixture.z) &&
                                      !differs(production.plane, fixture.plane);
                    const bool sane = !constant(production.q) && !constant(production.v) && !constant(production.plane);
                    std::cout << "  " << (record ? "record  " : "snapshot") << (policy == ops::LinearPolicy::AllowA4 ? " A4 " : " A16") << " T="
                              << width << " valid=" << valid << ": 1-warp(default) vs 32-warp(pinned) "
                              << (same ? "bit-identical" : "<-- MISMATCH") << (sane ? "" : "  <-- degenerate outputs") << '\n';
                    failures += same ? 0 : 1;
                    failures += sane ? 0 : 1;
                    ++cells;
                }
            }
        }
    }
    failures += parent.verify_preserved("NVFP4 conv-post parent weight");
    std::cout << "LEG B/C: " << cells << " (op, policy, width, valid) cells compared: " << (failures == 0 ? "GREEN" : "RED") << '\n';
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
        failures += leg_b();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " gdn conv-post launch-shape identity (1-warp == 32-warp)\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "gdn conv post identity: " << error.what() << '\n';
        return 1;
    }
}
