#include "ops/linear/linear_test_common.h"

#include "core/arena.h"
#include "core/device.h"
#include "starlight/ops/linear.h"
#include "ops/common/small_t_mma_band.h"
#include "ops/linear/q3/q3_linear_small_t_mma.h"
#include "ops/linear/q3/q3_mma_catalog.h"
#include "ops/op_tester.h"
#include "ops/shape/tier_shape_table.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>

void q3lin_launch_wrong_epilogue(int which, const void* x, const void* codes, const void* scales, void* out, int n, int k);

namespace {

using namespace starlight;
namespace lt  = starlight::test::linear;
namespace dt  = starlight::ops::detail;
namespace tst = starlight::test;
namespace qw  = starlight::test::quantized_weight;

int fail_count = 0;
void report(bool ok, const std::string& what) {
    std::printf("%s  %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) { ++fail_count; }
}

#define CK(expr) tst::cuda_check((expr), #expr)

constexpr tst::ReductionCriterion kA16{1.0 / 256.0, 1.0 / 256.0, 2.0 / 256.0};
constexpr int kTMax = 16;

struct Variant {
    const char* name;
    int rows;
    int stages;
};
constexpr std::array<Variant, 4> kVariants{{{"r16s1", 16, 1}, {"r16s2", 16, 2}, {"r32s1", 32, 1}, {"r32s2", 32, 2}}};

struct Fixture {
    int n = 0;
    int k = 0;
    int tmax = kTMax;
    qw::PackedWeight host;
    std::vector<float> oracle_w;
    std::vector<std::uint16_t> xbits;
    std::vector<float> xf;
    std::vector<double> ref;
    DeviceBuffer dev_w;
    DeviceBuffer dev_x;
    Weight weight{};

    Fixture(int n_, int k_, std::uint32_t seed, int tmax_ = kTMax) : n(n_), k(k_), tmax(tmax_) {
        host = lt::make_q3g64_f16s_weight(n, k, seed);
        std::vector<std::int32_t> rows(static_cast<std::size_t>(n));
        for (int r = 0; r < n; ++r) { rows[static_cast<std::size_t>(r)] = r; }
        oracle_w = qw::materialize_rows_fp32(host, rows);
        std::mt19937 rng(seed * 2654435761u + 17u);
        std::uniform_real_distribution<float> dist(-1.f, 1.f);
        xbits.resize(static_cast<std::size_t>(k) * tmax);
        xf.resize(xbits.size());
        for (std::size_t i = 0; i < xbits.size(); ++i) {
            xbits[i] = tst::f32_to_bf16(dist(rng));
            xf[i]    = tst::bf16_to_f32(xbits[i]);
        }
        ref.resize(static_cast<std::size_t>(n) * tmax);
        lt::cpu_linear_gemm_fp64(oracle_w.data(), xf.data(), ref.data(), n, k, tmax);
        dev_w = DeviceBuffer(host.payload.size());
        dev_w.copy_from_host(host.payload.data(), host.payload.size());
        dev_x = DeviceBuffer(xbits.size() * sizeof(std::uint16_t));
        dev_x.copy_from_host(xbits.data(), dev_x.bytes);
        weight = host.device_weight(dev_w.p);
    }

    std::span<const double> reference(int t) const {
        return std::span<const double>(ref.data(), static_cast<std::size_t>(n) * t);
    }
};

struct Output {
    std::vector<std::uint16_t> bits;
    std::vector<double> value;
    std::size_t poison = 0;
};

template <class Launch>
Output run_launch(const Fixture& f, int t, Launch&& launch) {
    DeviceBuffer dout(static_cast<std::size_t>(f.n) * t * sizeof(std::uint16_t));
    dout.fill(0xff);
    Tensor input(f.dev_x.p, DType::BF16, {f.k, t});
    Tensor output(dout.p, DType::BF16, {f.n, t});
    launch(input, output);
    tst::cuda_synchronize();
    Output out;
    out.bits.resize(static_cast<std::size_t>(f.n) * t);
    dout.copy_to_host(out.bits.data(), out.bits.size() * sizeof(std::uint16_t));
    out.value.resize(out.bits.size());
    for (std::size_t i = 0; i < out.bits.size(); ++i) {
        out.value[i] = static_cast<double>(tst::bf16_to_f32(out.bits[i]));
        if (out.bits[i] == 0xffffu) { ++out.poison; }
    }
    return out;
}

Output run_variant(const Fixture& f, int t, int rows, int stages) {
    return run_launch(f, t, [&](const Tensor& in, Tensor& out) {
        dt::launch_q3_linear_small_t_mma_variant(in, f.weight, out, nullptr, rows, stages);
    });
}

Output run_door(const Fixture& f, int t) {
    return run_launch(f, t, [&](const Tensor& in, Tensor& out) {
        const std::size_t cap = ops::linear_workspace_capacity_bytes(f.weight.qtype, f.n, f.k,
                                                                    ops::LinearPolicy::A16Only, t, t);
        DeviceArena workspace(std::max<std::size_t>(cap, 256));
        ops::linear(in, f.weight, out, ops::LinearPolicy::A16Only, workspace, nullptr);
    });
}

Output run_sliced(const Fixture& f, int t) {
    const dt::Q3LinearSmallTVariant sv = dt::q3_linear_small_t_mma_serve_variant(f.n, f.k, ops::small_t_mma_max_t());
    return run_launch(f, t, [&](const Tensor& in, Tensor& out) {
        dt::launch_q3_linear_small_t_mma_sliced(in, f.weight, out, nullptr, sv.rows, sv.stages);
    });
}

Output run_sliced_wrong_offset(const Fixture& f, int t) {
    const dt::Q3LinearSmallTVariant sv = dt::q3_linear_small_t_mma_serve_variant(f.n, f.k, ops::small_t_mma_max_t());
    return run_launch(f, t, [&](const Tensor& in, Tensor& out) {
        const int half_t = t / 2;
        auto* xb = static_cast<std::uint16_t*>(in.data);
        auto* ob = static_cast<std::uint16_t*>(out.data);
        const Tensor x0(xb, DType::BF16, {f.k, half_t});
        Tensor o0(ob, DType::BF16, {f.n, half_t});
        dt::launch_q3_linear_small_t_mma_variant(x0, f.weight, o0, nullptr, sv.rows, sv.stages);
        const Tensor x1(xb + static_cast<std::size_t>(half_t + 1) * f.k, DType::BF16, {f.k, half_t});
        Tensor o1(ob + static_cast<std::size_t>(half_t) * f.n, DType::BF16, {f.n, half_t});
        dt::launch_q3_linear_small_t_mma_variant(x1, f.weight, o1, nullptr, sv.rows, sv.stages);
    });
}

std::size_t count_diff(const Output& a, const Output& b) {
    std::size_t d = 0;
    for (std::size_t i = 0; i < a.bits.size(); ++i) { d += (a.bits[i] != b.bits[i]) ? 1u : 0u; }
    return d;
}

std::string shape_label(int n, int k) { return "[" + std::to_string(n) + "," + std::to_string(k) + "]"; }

Output run_wrong(const Fixture& f, int which) {
    return run_launch(f, 8, [&](const Tensor& in, Tensor& out) {
        q3lin_launch_wrong_epilogue(which, in.data, f.weight.qdata, f.weight.scales, out.data, f.n, f.k);
    });
}

struct Shape {
    int n;
    int k;
};

std::vector<Shape> table_shapes() {
    std::vector<Shape> out;
    const auto add = [&](int n, int k) {
        for (const Shape& s : out) {
            if (s.n == n && s.k == k) { return; }
        }
        out.push_back({n, k});
    };
    for (const auto& s : starlight::ops::shape_table::kQ3LinearAddShards) { add(s.rows, s.k); }
    for (const auto& s : starlight::ops::shape_table::kQ3LinearAddVerifyShards) { add(s.rows, s.k); }
    return out;
}

bool arm_admits_shape(int n, int k) { return n % 32 == 0 && k % 512 == 0; }

bool door_hands_to_arm(int n, int k) {
    if (!arm_admits_shape(n, k)) { return false; }
    if (dt::q3_mma_c16pair_admits(n, k) || dt::q3_mma_pair_ksplit_admits(n, k)) { return false; }
    if (dt::q3_mma_prefill_admits(n, k) && !dt::q3_linear_small_t_over_prefill_switch_on()) { return false; }
    return true;
}

bool door_hands_to_sliced(int n, int k, int t) {
    if (!arm_admits_shape(n, k)) { return false; }
    if (static_cast<long long>(n) * k > dt::kQ3LinearSmallTSlicedMaxWeightElems || t > dt::kQ3LinearSmallTSlicedMaxT) { return false; }
    if (dt::q3_mma_c16pair_admits(n, k) || dt::q3_mma_pair_ksplit_admits(n, k)) { return false; }
    if (dt::q3_mma_prefill_admits(n, k)) { return false; }
    if (dt::q3_mma_c128_verify_admits_t(n, k, t)) { return false; }
    return true;
}

std::size_t g_door_diff = 0;
int g_door_cells        = 0;

void run_shape_cells(int n, int k, std::initializer_list<int> ts_all_variants, std::initializer_list<int> ts_serve,
                     std::uint32_t seed) {
    Fixture f(n, k, seed);
    const std::string shape = shape_label(n, k);
    for (const int t : ts_all_variants) {
        Output first;
        bool identical = true;
        for (std::size_t vi = 0; vi < kVariants.size(); ++vi) {
            const Variant& v = kVariants[vi];
            const Output out = run_variant(f, t, v.rows, v.stages);
            const int rc = tst::verify_reduction("q3lin " + shape + " T=" + std::to_string(t) + " " + v.name,
                                                 out.value, f.reference(t), kA16);
            report(out.poison == 0 && rc == 0, "A  arm " + shape + " T=" + std::to_string(t) + " " + v.name +
                                                   " vs fp64 oracle, all " + std::to_string(n) + " rows" +
                                                   (out.poison == 0 ? "" : " (UNWRITTEN ELEMENTS)"));
            if (vi == 0) {
                first = out;
            } else if (count_diff(first, out) != 0) {
                identical = false;
            }
        }
        report(identical, "A  arm " + shape + " T=" + std::to_string(t) + " four schedules bit-identical");
    }
    for (const int t : ts_serve) {
        const dt::Q3LinearSmallTVariant sv = dt::q3_linear_small_t_mma_serve_variant(n, k, t);
        const Output arm = run_variant(f, t, sv.rows, sv.stages);
        const int rc = tst::verify_reduction("q3lin-serve " + shape + " T=" + std::to_string(t), arm.value,
                                             f.reference(t), kA16);
        report(arm.poison == 0 && rc == 0, "A  serve variant r" + std::to_string(sv.rows) + "s" +
                                               std::to_string(sv.stages) + " " + shape + " T=" + std::to_string(t) +
                                               " vs fp64 oracle, all rows");
        if (door_hands_to_arm(n, k)) {
            const Output door      = run_door(f, t);
            const std::size_t diff = count_diff(arm, door);
            std::printf("      door %s T=%d: %zu of %zu elements differ from the arm's own launch\n", shape.c_str(), t,
                        diff, arm.bits.size());
            g_door_diff += diff;
            g_door_cells += 1;
        }
    }
}

void run_sliced_cells(int n, int k, std::initializer_list<int> ts, int falsifier_t, std::uint32_t seed) {
    int tmax = falsifier_t + 1;
    for (const int t : ts) { tmax = std::max(tmax, t); }
    Fixture f(n, k, seed, tmax);
    const std::string shape = shape_label(n, k);
    for (const int t : ts) {
        const Output arm = run_sliced(f, t);
        const int rc = tst::verify_reduction("q3lin-sliced " + shape + " T=" + std::to_string(t), arm.value, f.reference(t), kA16);
        report(arm.poison == 0 && rc == 0, "A' sliced arm " + shape + " T=" + std::to_string(t) + " vs fp64 oracle, all " +
                                               std::to_string(n) + " rows x " + std::to_string(t) + " columns" +
                                               (arm.poison == 0 ? "" : " (UNWRITTEN ELEMENTS)"));
        if (door_hands_to_sliced(n, k, t)) {
            const Output door      = run_door(f, t);
            const std::size_t diff = count_diff(arm, door);
            std::printf("      door %s T=%d: %zu of %zu elements differ from the sliced arm's own launch\n", shape.c_str(), t, diff,
                        arm.bits.size());
            g_door_diff += diff;
            g_door_cells += 1;
        }
    }
    if (falsifier_t > 0) {
        const Output bad = run_sliced_wrong_offset(f, falsifier_t);
        const bool seen  = bad.poison != 0 ||
                          tst::verify_reduction("falsifier wrong slice offset (expected to fail)", bad.value, f.reference(falsifier_t), kA16) != 0;
        report(seen, "B' falsifier: a slice read one column off " + shape + " T=" + std::to_string(falsifier_t) + " is detected");
    }
}

Weight fake_weight(int n, int k) {
    Weight w{};
    void* const fake  = reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x100000));
    w.qtype            = QType::Q3G64_F16S;
    w.layout           = QuantLayout::RowSplit;
    w.scale_dtype      = DType::FP16;
    w.payload          = fake;
    w.payload_bytes    = 1;
    w.high_plane_bytes = 0;
    w.qdata            = fake;
    w.qhigh            = nullptr;
    w.scales           = static_cast<std::uint8_t*>(fake) + 0x10000;
    w.group_size       = 64;
    w.group            = 64;
    w.ndim             = 2;
    w.shape[0] = w.padded_shape[0] = n;
    w.shape[1] = w.padded_shape[1] = k;
    w.shape[2] = w.padded_shape[2] = 1;
    w.shape[3] = w.padded_shape[3] = 1;
    w.n = n;
    w.k = k;
    return w;
}

void part_c() {
    void* const fx = reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x400000));
    void* const fo = reinterpret_cast<void*>(static_cast<std::uintptr_t>(0x800000));
    const int tmax = ops::small_t_mma_max_t();
    int checked    = 0;
    int wrong      = 0;
    for (const Shape& s : table_shapes()) {
        const Weight w = fake_weight(s.n, s.k);
        for (const int t : {1, 2, 3, 8, 9, 16, 17, 33, 512, 4096, 4097}) {
            const Tensor x(fx, DType::BF16, {s.k, t});
            const Tensor o(fo, DType::BF16, {s.n, t});
            const bool sliced_ok = t <= dt::kQ3LinearSmallTSlicedMaxT &&
                                   static_cast<long long>(s.n) * s.k <= dt::kQ3LinearSmallTSlicedMaxWeightElems;
            const bool expect = arm_admits_shape(s.n, s.k) && t >= 2 && (t <= tmax || sliced_ok);
            const auto got    = dt::q3_linear_small_t_mma_admits(x, w, o);
            ++checked;
            if (got.ok != expect) {
                ++wrong;
                std::printf("      admission mismatch %s T=%d: arm says %s (%s), closed predicate says %s\n",
                            shape_label(s.n, s.k).c_str(), t, got.ok ? "ok" : "decline",
                            got.why != nullptr ? got.why : "-", expect ? "ok" : "decline");
            }
        }
    }
    report(wrong == 0, "C  admission == closed predicate at every Q3 table shape x T in {1,2,3,8,9,16,17,33,512,4096,4097} (" +
                           std::to_string(checked) + " cells)");

    const auto expect_decline = [&](const char* label, const Tensor& x, const Weight& w, const Tensor& o,
                                    const char* why) {
        const auto got = dt::q3_linear_small_t_mma_admits(x, w, o);
        report(!got.ok && got.why != nullptr && std::strcmp(got.why, why) == 0,
               std::string("C  refuses ") + label + " with why=" + why +
                   (got.why != nullptr ? std::string(" (got ") + got.why + ")" : std::string(" (admitted!)")));
    };
    {
        const Weight w = fake_weight(5120, 4352);
        expect_decline("k=4352 (not a multiple of 512)", Tensor(fx, DType::BF16, {4352, 8}), w,
                       Tensor(fo, DType::BF16, {5120, 8}), "geometry");
    }
    {
        const Weight w = fake_weight(17408, 5120);
        expect_decline("fp16 output", Tensor(fx, DType::BF16, {5120, 8}), w, Tensor(fo, DType::FP16, {17408, 8}),
                       "dtype");
        expect_decline("misaligned activation", Tensor(static_cast<std::uint8_t*>(fx) + 2, DType::BF16, {5120, 8}), w,
                       Tensor(fo, DType::BF16, {17408, 8}), "plane_alignment");
        expect_decline("T=1 (GEMV band)", Tensor(fx, DType::BF16, {5120, 1}), w, Tensor(fo, DType::BF16, {17408, 1}),
                       "t_out_of_band");
        expect_decline("T=17 (above the band)", Tensor(fx, DType::BF16, {5120, 17}), w,
                       Tensor(fo, DType::BF16, {17408, 17}), "t_out_of_band");
        expect_decline("out/weight row mismatch", Tensor(fx, DType::BF16, {5120, 8}), w,
                       Tensor(fo, DType::BF16, {17400, 8}), "shape_mismatch");
    }
    {
        const Weight small = fake_weight(1024, 5120);
        expect_decline("small weight above the sliced T cap (T=4097)", Tensor(fx, DType::BF16, {5120, 4097}), small,
                       Tensor(fo, DType::BF16, {1024, 4097}), "t_out_of_band");
        const auto got = dt::q3_linear_small_t_mma_admits(Tensor(fx, DType::BF16, {5120, 512}), small,
                                                           Tensor(fo, DType::BF16, {1024, 512}));
        report(got.ok && got.sliced, "C  small weight (1024x5120) at T=512 is admitted through the sliced extension (sliced flag set)");
        const auto direct = dt::q3_linear_small_t_mma_admits(Tensor(fx, DType::BF16, {5120, 8}), small,
                                                              Tensor(fo, DType::BF16, {1024, 8}));
        report(direct.ok && !direct.sliced, "C  the same weight at T=8 is admitted directly (sliced flag clear)");
    }
}

int part_e() {
    using lt::Comparison;
    constexpr std::array<lt::Invocation, 12> kBand{{{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {12}, {16}, {17}}};
    constexpr std::array<lt::Invocation, 11> kBandNo1{{{2}, {3}, {4}, {5}, {6}, {7}, {8}, {9}, {12}, {16}, {17}}};
    int failures = 0;
    failures += lt::run_shape("Q3_LINEAR_SMALL_T_1024", lt::ActivationCompute::A16, lt::make_q3g64_f16s_weight,
                              {1024, 5120, 4101U, Comparison::Full, true, kBand});
    constexpr std::array<lt::Invocation, 6> kSliced{{{17}, {18}, {31}, {33}, {100}, {512}}};
    failures += lt::run_shape("Q3_LINEAR_SMALL_T_1024_SLICED", lt::ActivationCompute::A16, lt::make_q3g64_f16s_weight,
                              {1024, 5120, 4106U, Comparison::Full, true, kSliced});
    failures += lt::run_shape("Q3_LINEAR_SMALL_T_4096", lt::ActivationCompute::A16, lt::make_q3g64_f16s_weight,
                              {4096, 5120, 4102U, Comparison::Full, true, kBand});
    failures += lt::run_shape("Q3_LINEAR_SMALL_T_17408", lt::ActivationCompute::A16, lt::make_q3g64_f16s_weight,
                              {17408, 5120, 4103U, Comparison::Sampled, true, kBandNo1});
    failures += lt::run_shape("Q3_LINEAR_SMALL_T_5120x17408", lt::ActivationCompute::A16, lt::make_q3g64_f16s_weight,
                              {5120, 17408, 4104U, Comparison::Sampled, true, kBand});
    failures += lt::run_shape("Q3_LINEAR_SMALL_T_5120x1536", lt::ActivationCompute::A16, lt::make_q3g64_f16s_weight,
                              {5120, 1536, 4105U, Comparison::Full, true, kBand});
    return failures;
}

}

int main(int argc, char** argv) {
    bool door_simt = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--door=simt") {
            door_simt = true;
        } else if (a == "--door=arm") {
            door_simt = false;
        } else {
            std::fprintf(stderr, "usage: %s [--door=arm|simt]\n", argv[0]);
            return 64;
        }
    }
    if (tst::cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::printf("arm switch STARLIGHT_Q3_LINEAR_SMALL_T_MMA = %s, T band max = %d, leg = --door=%s\n",
                dt::q3_linear_small_t_mma_switch_on() ? "ON" : "OFF", ops::small_t_mma_max_t(),
                door_simt ? "simt" : "arm");

    part_c();

    run_shape_cells(1024, 5120, {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16}, {8, 16}, 4201U);
    run_shape_cells(4096, 5120, {2, 5, 8, 9, 16}, {8, 16}, 4202U);
    run_shape_cells(17408, 5120, {3, 8, 12, 16}, {8, 16}, 4203U);
    run_shape_cells(5120, 17408, {2, 8, 16}, {8, 16}, 4204U);

    for (const Shape& s : table_shapes()) {
        const bool done = (s.n == 1024 || s.n == 4096 || s.n == 17408) && s.k == 5120;
        const bool deep = s.n == 5120 && s.k == 17408;
        if (done || deep || !arm_admits_shape(s.n, s.k)) { continue; }
        run_shape_cells(s.n, s.k, {}, {8, 16}, 4300U + static_cast<std::uint32_t>(s.n % 997));
    }

    run_sliced_cells(1024, 5120, {17, 18, 31, 33, 100, 130, 512}, 32, 4501U);
    run_sliced_cells(4096, 5120, {17, 33, 100}, 0, 4502U);

    {
        Fixture f(1024, 5120, 4401U);
        const Output good = run_variant(f, 8, 32, 2);
        report(tst::verify_reduction("falsifier control (correct arm)", good.value, f.reference(8), kA16) == 0 &&
                   good.poison == 0,
               "B  falsifier control: the correct arm passes the same comparator");
        const Output swapped = run_wrong(f, 0);
        const bool swapped_seen =
            swapped.poison != 0 ||
            tst::verify_reduction("falsifier swapped halves (expected to fail)", swapped.value, f.reference(8), kA16) != 0;
        report(swapped_seen, "B  falsifier: halves swapped in the epilogue is detected");
        const Output strided = run_wrong(f, 1);
        const bool strided_seen =
            strided.poison != 0 ||
            tst::verify_reduction("falsifier wrong column stride (expected to fail)", strided.value, f.reference(8), kA16) != 0;
        report(strided_seen, "B  falsifier: wrong column stride in the epilogue is detected");
    }

    std::printf("D  door cells compared: %d, elements differing from the arm's own launch: %zu\n", g_door_cells,
                g_door_diff);
    if (!door_simt) {
        report(g_door_cells > 0 && g_door_diff == 0,
               "D  the public door IS the arm at every shape it must hand over (bit-identical to the arm's own launch)");
    } else {
        report(g_door_cells > 0 && g_door_diff > 0 && !dt::q3_linear_small_t_mma_switch_on(),
               "D  falsifier leg: with the arm switched off the door is NOT the arm and the identity is visibly broken");
    }

    try {
        const int failures = part_e();
        report(failures == 0, "E  public door through the linear harness (guards, poison, preservation, fp64 oracle)");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        report(false, "E  public door raised an exception");
    }

    std::printf("%s Q3_LINEAR_SMALL_T_MMA (%d failure%s)\n", fail_count == 0 ? "OK" : "FAIL", fail_count,
                fail_count == 1 ? "" : "s");
    return fail_count == 0 ? 0 : 1;
}
