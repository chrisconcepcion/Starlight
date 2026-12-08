#include "core/arena.h"
#include "starlight/ops/gdn_input_proj.h"
#include "starlight/ops/linear.h"
#include "starlight/ops/linear_add.h"
#include "ops/linear/linear_test_common.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/op_tester.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

using namespace starlight;
using namespace starlight::ops::detail;

template <int T>
constexpr bool head_pin() {
    using Production = typename Nvfp4LinearSmallTProductionSchedule<Nvfp4OutputHeadGeometry, T>::Type;
    using Generic    = typename Nvfp4GenericSmallTSchedule<Nvfp4OutputHeadGeometry, T>::Type;
    constexpr auto kUnpack = T >= 4 && T <= 6 ? Nvfp4ActUnpack::Shift : Nvfp4ActUnpack::Cvt;
    using Tuned = Nvfp4SmallTSchedule<4, 1, 4, 16, T, 1, Nvfp4SmallTActivationAccess::TokenPacked, Nvfp4ScaleAccess::Direct,
                                      Nvfp4CodeCache::Default, 2, Nvfp4SmallTBlockOrder::RowsContiguous, 1, kUnpack>;
    if constexpr (T >= 5 && T <= 8) {
        return std::is_same_v<Production, Tuned> && !std::is_same_v<Production, Generic>;
    } else {
        return std::is_same_v<Production, Nvfp4WithActUnpack<Generic, kUnpack>>;
    }
}

template <int... Ts>
constexpr bool all_head_pins(std::integer_sequence<int, Ts...>) {
    return (head_pin<Ts + kNvfp4FirstSmallT>() && ...);
}

static_assert(all_head_pins(std::make_integer_sequence<int, kNvfp4LastSmallT - kNvfp4FirstSmallT + 1>{}),
              "LM-head small-T route pins: tuned exactly for T=5..8 (Shift unpack T=4..6), generic elsewhere");

static_assert(!std::is_same_v<Nvfp4LinearSmallTProductionSchedule<Nvfp4GdnInputGeometry, 4>::Type,
                              Nvfp4GenericSmallTSchedule<Nvfp4GdnInputGeometry, 4>::Type>,
              "GdnInput small-T tuning was lost");
static_assert(!std::is_same_v<Nvfp4LinearSmallTProductionSchedule<Nvfp4Residual17408Geometry, 8>::Type,
                              Nvfp4GenericSmallTSchedule<Nvfp4Residual17408Geometry, 8>::Type>,
              "Residual17408 small-T tuning was lost");
static_assert(std::is_same_v<Nvfp4LinearSmallTProductionSchedule<Nvfp4AttnInputGeometry, 8>::Type,
                             Nvfp4GenericSmallTSchedule<Nvfp4AttnInputGeometry, 8>::Type>,
              "AttnInput must stay on the generic small-T schedule");

template <class Geometry, int T>
constexpr bool shift_expected() {
    if constexpr (std::is_same_v<Geometry, Nvfp4OutputHeadGeometry>) {
        return T >= 4 && T <= 6;
    } else if constexpr (std::is_same_v<Geometry, Nvfp4GdnInputGeometry> ||
                         std::is_same_v<Geometry, Nvfp4Residual6144Geometry> ||
                         std::is_same_v<Geometry, Nvfp4Residual17408Geometry>) {
        return T <= 4;
    } else {
        return false;
    }
}

template <class Geometry, int... Ts>
constexpr bool unpack_pins(std::integer_sequence<int, Ts...>) {
    return ((Nvfp4LinearSmallTProductionSchedule<Geometry, Ts + kNvfp4FirstSmallT>::Type::kActUnpack ==
             (shift_expected<Geometry, Ts + kNvfp4FirstSmallT>() ? Nvfp4ActUnpack::Shift : Nvfp4ActUnpack::Cvt)) &&
            ...);
}

template <class Geometry>
constexpr bool unpack_pins_for() {
    return unpack_pins<Geometry>(std::make_integer_sequence<int, kNvfp4LastSmallT - kNvfp4FirstSmallT + 1>{});
}

static_assert(unpack_pins_for<Nvfp4OutputHeadGeometry>(), "head: Shift unpack exactly at T=4..6");
static_assert(unpack_pins_for<Nvfp4GdnInputGeometry>(), "GdnInput: Shift unpack exactly at T<=4");
static_assert(unpack_pins_for<Nvfp4Residual6144Geometry>(), "Residual6144: Shift unpack exactly at T<=4");
static_assert(unpack_pins_for<Nvfp4Residual17408Geometry>(), "Residual17408: Shift unpack exactly at T<=4");
static_assert(unpack_pins_for<Nvfp4AttnInputGeometry>(), "AttnInput: no Shift unpack");
static_assert(unpack_pins_for<Nvfp4MlpGateUpGeometry>(), "MlpGateUp: no Shift unpack");
static_assert(unpack_pins_for<Nvfp4OutputHeadLocalGeometry>(), "TP2 head shard: no Shift unpack");
static_assert(unpack_pins_for<Nvfp4Residual17408LocalGeometry>(), "TP2 Residual17408 shard: no Shift unpack");

template <class Production>
constexpr bool twin_differs_only_in_unpack() {
    using Twin = Nvfp4WithActUnpack<Production, Nvfp4ActUnpack::Cvt>;
    return Twin::kActUnpack == Nvfp4ActUnpack::Cvt && Production::kActUnpack == Nvfp4ActUnpack::Shift &&
           !std::is_same_v<Twin, Production> &&
           std::is_same_v<Nvfp4WithActUnpack<Twin, Nvfp4ActUnpack::Shift>, Production> &&
           Twin::kWarpsPerCta == Production::kWarpsPerCta && Twin::kWarpsPerRow == Production::kWarpsPerRow &&
           Twin::kRowsPerWarp == Production::kRowsPerWarp && Twin::kValuesPerLane == Production::kValuesPerLane &&
           Twin::kTokenTile == Production::kTokenTile && Twin::kAccumulatorChains == Production::kAccumulatorChains &&
           Twin::kActivationAccess == Production::kActivationAccess &&
           Twin::kScaleAccess == Production::kScaleAccess && Twin::kCodeCache == Production::kCodeCache &&
           Twin::kPhaseUnroll == Production::kPhaseUnroll && Twin::kBlockOrder == Production::kBlockOrder &&
           Twin::kMinBlocksPerSm == Production::kMinBlocksPerSm;
}

using HeadT4      = Nvfp4LinearSmallTProductionSchedule<Nvfp4OutputHeadGeometry, 4>::Type;
using HeadT5      = Nvfp4LinearSmallTProductionSchedule<Nvfp4OutputHeadGeometry, 5>::Type;
using HeadT8      = Nvfp4LinearSmallTProductionSchedule<Nvfp4OutputHeadGeometry, 8>::Type;
using Residual17T4 = Nvfp4LinearSmallTProductionSchedule<Nvfp4Residual17408Geometry, 4>::Type;
using Residual61T3 = Nvfp4LinearSmallTProductionSchedule<Nvfp4Residual6144Geometry, 3>::Type;
using GdnInT4     = Nvfp4LinearSmallTProductionSchedule<Nvfp4GdnInputGeometry, 4>::Type;
static_assert(twin_differs_only_in_unpack<HeadT4>() && twin_differs_only_in_unpack<HeadT5>() &&
                  twin_differs_only_in_unpack<Residual17T4>() && twin_differs_only_in_unpack<Residual61T3>() &&
                  twin_differs_only_in_unpack<GdnInT4>(),
              "the cvt fixture twin must differ from a Shift production schedule in the unpack flavor only");

template <class Production>
Nvfp4ActUnpack served_unpack() {
    Nvfp4ActUnpack served = Nvfp4ActUnpack::Cvt;
    nvfp4_with_unpack_arm<Production>([&](auto schedule) { served = decltype(schedule)::type::kActUnpack; });
    return served;
}

int check_pin_routes() {
    int failures = 0;
    const auto expect = [&](const char* what, Nvfp4ActUnpack got, Nvfp4ActUnpack want) {
        if (got != want) {
            std::cerr << "  pin route: " << what << " served " << (got == Nvfp4ActUnpack::Shift ? "shift" : "cvt")
                      << ", expected " << (want == Nvfp4ActUnpack::Shift ? "shift" : "cvt") << '\n';
            ++failures;
        }
    };
    ::unsetenv("STARLIGHT_NVFP4_ACT_UNPACK");
    expect("head T=4 default", served_unpack<HeadT4>(), Nvfp4ActUnpack::Shift);
    expect("head T=5 default", served_unpack<HeadT5>(), Nvfp4ActUnpack::Shift);
    expect("head T=8 default", served_unpack<HeadT8>(), Nvfp4ActUnpack::Cvt);
    expect("Residual17408 T=4 default", served_unpack<Residual17T4>(), Nvfp4ActUnpack::Shift);
    expect("GdnInput T=4 default", served_unpack<GdnInT4>(), Nvfp4ActUnpack::Shift);
    ::setenv("STARLIGHT_NVFP4_ACT_UNPACK", "cvt", 1);
    expect("head T=4 cvt-pinned", served_unpack<HeadT4>(), Nvfp4ActUnpack::Cvt);
    expect("head T=5 cvt-pinned", served_unpack<HeadT5>(), Nvfp4ActUnpack::Cvt);
    expect("head T=8 cvt-pinned (no-op)", served_unpack<HeadT8>(), Nvfp4ActUnpack::Cvt);
    expect("Residual17408 T=4 cvt-pinned", served_unpack<Residual17T4>(), Nvfp4ActUnpack::Cvt);
    expect("Residual6144 T=3 cvt-pinned", served_unpack<Residual61T3>(), Nvfp4ActUnpack::Cvt);
    expect("GdnInput T=4 cvt-pinned", served_unpack<GdnInT4>(), Nvfp4ActUnpack::Cvt);
    ::setenv("STARLIGHT_NVFP4_ACT_UNPACK", "shift", 1);
    expect("head T=4 other-value", served_unpack<HeadT4>(), Nvfp4ActUnpack::Shift);
    ::unsetenv("STARLIGHT_NVFP4_ACT_UNPACK");
    std::cout << "LEG A2 pin routes (host runtime): " << (failures == 0 ? "GREEN" : "RED") << '\n';
    return failures;
}

enum class Route { Linear, LinearAdd, GdnInput };

struct Shape {
    const char* name;
    std::int32_t n;
    std::int32_t k;
    bool linear_add;
    bool gdn_input;
    std::uint32_t seed;
};

constexpr std::int32_t kFirstT = 2;
constexpr std::int32_t kLastT  = 8;

std::vector<std::uint16_t> run_route(Route route, const Weight& weight, const Shape& shape, const DeviceBuffer& activation,
                                     const std::vector<std::uint16_t>& residual_bits, std::int32_t t) {
    const std::int32_t n = shape.n;
    const std::int32_t k = shape.k;
    Tensor input(activation.p, DType::BF16, {k, t});
    if (route == Route::GdnInput) {
        constexpr std::int32_t kQkvRows = 10240;
        constexpr std::int32_t kZRows   = 6144;
        DeviceBuffer qkv(static_cast<std::size_t>(kQkvRows) * t * sizeof(std::uint16_t));
        DeviceBuffer z(static_cast<std::size_t>(kZRows) * t * sizeof(std::uint16_t));
        qkv.fill(0xff);
        z.fill(0xff);
        Tensor qkv_tensor(qkv.p, DType::BF16, {kQkvRows, t});
        Tensor z_tensor(z.p, DType::BF16, {kZRows, t});
        const std::size_t capacity = ops::gdn_input_proj_workspace_capacity_bytes(
            weight.qtype, n, k, ops::LinearPolicy::A16Only, t, t);
        DeviceArena workspace(std::max<std::size_t>(capacity, 256));
        ops::gdn_input_proj(input, weight, qkv_tensor, z_tensor, ops::LinearPolicy::A16Only, workspace, nullptr);
        test::cuda_check(cudaDeviceSynchronize(), "synchronize gdn_input_proj");
        std::vector<std::uint16_t> host(static_cast<std::size_t>(kQkvRows + kZRows) * t);
        qkv.copy_to_host(host.data(), qkv.bytes);
        z.copy_to_host(host.data() + static_cast<std::size_t>(kQkvRows) * t, z.bytes);
        return host;
    }
    DeviceBuffer output(static_cast<std::size_t>(n) * t * sizeof(std::uint16_t));
    if (route == Route::LinearAdd) {
        output.copy_from_host(residual_bits.data(), output.bytes);
    } else {
        output.fill(0xff);
    }
    Tensor destination(output.p, DType::BF16, {n, t});
    if (route == Route::LinearAdd) {
        const std::size_t capacity =
            ops::linear_add_workspace_capacity_bytes(weight.qtype, n, k, ops::LinearPolicy::A16Only, t, t);
        DeviceArena workspace(std::max<std::size_t>(capacity, 256));
        ops::linear_add(input, weight, destination, ops::LinearPolicy::A16Only, workspace, nullptr);
    } else {
        const std::size_t capacity =
            ops::linear_workspace_capacity_bytes(weight.qtype, n, k, ops::LinearPolicy::A16Only, t, t);
        DeviceArena workspace(std::max<std::size_t>(capacity, 256));
        ops::linear(input, weight, destination, ops::LinearPolicy::A16Only, workspace, nullptr);
    }
    test::cuda_check(cudaDeviceSynchronize(), "synchronize route");
    std::vector<std::uint16_t> host(static_cast<std::size_t>(n) * t);
    output.copy_to_host(host.data(), output.bytes);
    return host;
}

const char* route_name(Route route) {
    switch (route) {
    case Route::Linear:
        return "linear";
    case Route::LinearAdd:
        return "linear_add";
    case Route::GdnInput:
        return "gdn_input_proj";
    }
    return "?";
}

std::size_t count_differing(const std::vector<std::uint16_t>& a, const std::vector<std::uint16_t>& b) {
    std::size_t differ = a.size() == b.size() ? 0 : std::max(a.size(), b.size());
    for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i) { differ += a[i] != b[i] ? 1 : 0; }
    return differ;
}

int compare_arm(Route route, const Shape& shape, const Weight& weight, const DeviceBuffer& activation,
                const std::vector<std::uint16_t>& residual_bits, std::int32_t t, const std::vector<std::uint16_t>& production,
                const char* env_name, const char* env_value, const char* arm_label) {
    ::setenv(env_name, env_value, 1);
    const std::vector<std::uint16_t> arm = run_route(route, weight, shape, activation, residual_bits, t);
    ::unsetenv(env_name);
    const std::size_t differ = count_differing(production, arm);
    std::cout << "  " << shape.name << " " << shape.n << "x" << shape.k << " " << route_name(route) << " T=" << t
              << ": production vs " << arm_label << " " << production.size() << " bf16 outputs, differing: " << differ
              << (differ == 0 ? "  (bit-identical)" : "  <-- MISMATCH") << '\n';
    return differ == 0 ? 0 : 1;
}

int run_shape(const Shape& shape) {
    int failures = 0;
    test::quantized_weight::PackedWeight host_weight = test::linear::make_nvfp4_weight(shape.n, shape.k, shape.seed);
    DeviceBuffer device_weight(host_weight.payload.size());
    device_weight.copy_from_host(host_weight.payload.data(), device_weight.bytes);
    const Weight weight = host_weight.device_weight(device_weight.p);

    std::mt19937 rng(20261009U + shape.seed);
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(shape.k) * kLastT);
    for (auto& b : bits) {
        const float v = (static_cast<int>(rng() & 0xffU) - 128) * (1.0F / 128.0F);
        b             = test::f32_to_bf16(v);
    }
    DeviceBuffer activation(bits.size() * sizeof(std::uint16_t));
    activation.copy_from_host(bits.data(), activation.bytes);
    std::vector<std::uint16_t> residual_bits(static_cast<std::size_t>(shape.n) * kLastT);
    for (auto& b : residual_bits) {
        const float v = (static_cast<int>(rng() & 0xffU) - 128) * (1.0F / 64.0F);
        b             = test::f32_to_bf16(v);
    }

    for (std::int32_t t = kFirstT; t <= kLastT; ++t) {
        ::unsetenv("STARLIGHT_NVFP4_SMALL_T_SCHEDULE");
        ::unsetenv("STARLIGHT_NVFP4_ACT_UNPACK");
        {
            const std::vector<std::uint16_t> production =
                run_route(Route::Linear, weight, shape, activation, residual_bits, t);
            failures += compare_arm(Route::Linear, shape, weight, activation, residual_bits, t, production,
                                    "STARLIGHT_NVFP4_SMALL_T_SCHEDULE", "generic", "generic-pinned");
            failures += compare_arm(Route::Linear, shape, weight, activation, residual_bits, t, production,
                                    "STARLIGHT_NVFP4_ACT_UNPACK", "cvt", "cvt-pinned");
            std::size_t poison = 0;
            for (std::uint16_t v : production) { poison += v == 0xffffU ? 1 : 0; }
            if (poison != 0) {
                std::cerr << "  " << shape.name << " T=" << t << ": " << poison << " output elements never written\n";
                ++failures;
            }
        }
        if (shape.linear_add) {
            const std::vector<std::uint16_t> production =
                run_route(Route::LinearAdd, weight, shape, activation, residual_bits, t);
            failures += compare_arm(Route::LinearAdd, shape, weight, activation, residual_bits, t, production,
                                    "STARLIGHT_NVFP4_ACT_UNPACK", "cvt", "cvt-pinned");
            const std::vector<std::uint16_t> plain = run_route(Route::Linear, weight, shape, activation, residual_bits, t);
            if (count_differing(production, plain) == 0) {
                std::cerr << "  " << shape.name << " T=" << t << ": linear_add output equals linear output (add missing?)\n";
                ++failures;
            }
        }
        if (shape.gdn_input) {
            const std::vector<std::uint16_t> production =
                run_route(Route::GdnInput, weight, shape, activation, residual_bits, t);
            failures += compare_arm(Route::GdnInput, shape, weight, activation, residual_bits, t, production,
                                    "STARLIGHT_NVFP4_ACT_UNPACK", "cvt", "cvt-pinned");
        }
    }
    return failures;
}

int run() {
    int failures = check_pin_routes();
    const Shape shapes[] = {
        {"head", 141312, 5120, false, false, 811U},
        {"residual17408", 5120, 17408, true, false, 812U},
        {"residual6144", 5120, 6144, true, false, 813U},
        {"gdn_input", 16384, 5120, false, true, 814U},
    };
    for (const Shape& shape : shapes) { failures += run_shape(shape); }
    return failures;
}

}

int main() {
    if (!starlight::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::cout << "LEG A route pins (compile-time): GREEN (static_asserts held at build)\n";
    try {
        const int failures = run();
        std::cout << (failures == 0 ? "OK" : "FAIL")
                  << " NVFP4 small-T schedule + unpack pins (LEG A2 pin routes, LEG B generic bit-identity, LEG B2 unpack bit-identity)\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "NVFP4 head schedule: " << error.what() << '\n';
        return 1;
    }
}
