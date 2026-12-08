#include "starlight/ops/gdn_gating_proj.h"

#include "ops/common/small_t_mma_band.h"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.h"
#include "ops/op_tester.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using namespace starlight;
using namespace starlight::test;

namespace {

constexpr std::int32_t kHidden = 5120;
constexpr std::int32_t kHeads  = 48;
constexpr int kBand            = 16;
constexpr int kWide            = 24;
constexpr int kBlocks          = 6;

Weight bf16_weight(void* data, std::int32_t rows, std::int32_t hidden) {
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

std::uint32_t bits_of(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, sizeof(u));
    return u;
}

}

int main() {
    if (cuda_unavailable()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    try {
        std::vector<float> a_weight(static_cast<std::size_t>(kHeads) * kHidden);
        std::vector<float> b_weight(a_weight.size());
        std::vector<float> a_log(kHeads), dt_bias(kHeads);
        fill_uniform(a_weight, 0x6101u, -0.015F, 0.015F);
        fill_uniform(b_weight, 0x6102u, -0.015F, 0.015F);
        fill_uniform(a_log, 0x6103u, -2.0F, 1.0F);
        fill_uniform(dt_bias, 0x6104u, -1.0F, 1.0F);
        round_to_bf16(a_weight);
        round_to_bf16(b_weight);

        DeviceBuffer device_a = to_device(bf16_bits(a_weight));
        DeviceBuffer device_b = to_device(bf16_bits(b_weight));
        DeviceBuffer device_a_log   = to_device(a_log);
        DeviceBuffer device_dt_bias = to_device(dt_bias);
        const Weight weight_a = bf16_weight(device_a.p, kHeads, kHidden);
        const Weight weight_b = bf16_weight(device_b.p, kHeads, kHidden);
        const Tensor tensor_a_log(device_a_log.p, DType::FP32, {kHeads});
        const Tensor tensor_dt_bias(device_dt_bias.p, DType::FP32, {kHeads});

        const std::size_t ws_bytes =
            ops::gdn_gating_proj_workspace_capacity_bytes(kHeads, kHidden, 1, kWide);
        WorkspaceArena workspace(std::max<std::size_t>(256, ws_bytes));

        DeviceBuffer device_x(static_cast<std::size_t>(kHidden) * kWide * sizeof(std::uint16_t));
        DeviceBuffer device_g(static_cast<std::size_t>(kHeads) * kWide * sizeof(float));
        DeviceBuffer device_beta(static_cast<std::size_t>(kHeads) * kWide * sizeof(float));

        auto call = [&](int s, int t) {
            Tensor x(static_cast<char*>(device_x.p) + static_cast<std::size_t>(s) * kHidden * 2,
                     DType::BF16, {kHidden, t});
            Tensor g(device_g.p, DType::FP32, {kHeads, t});
            Tensor beta(device_beta.p, DType::FP32, {kHeads, t});
            ops::gdn_gating_proj(x, weight_a, weight_b, tensor_a_log, tensor_dt_bias, workspace, g,
                                 beta, nullptr);
            cuda_synchronize();
        };

        long long compared[kWide + 1]   = {};
        long long mismatched[kWide + 1] = {};
        long long bad_windows[kWide + 1] = {};
        long long windows[kWide + 1]     = {};
        long long control_mismatched[kWide + 1] = {};
        long long control_windows[kWide + 1]    = {};

        std::vector<float> x(static_cast<std::size_t>(kHidden) * kWide);
        std::vector<float> ref_g(static_cast<std::size_t>(kHeads) * kWide);
        std::vector<float> ref_beta(ref_g.size());
        for (int blk = 0; blk < kBlocks; ++blk) {
            fill_uniform(x, 0x6200u + static_cast<std::uint32_t>(blk), -1.0F, 1.0F);
            round_to_bf16(x);
            device_x.copy_from_host(bf16_bits(x).data(), device_x.bytes);

            for (int c = 0; c < kWide; ++c) {
                call(c, 1);
                const std::vector<float> g    = from_device<float>(device_g, kHeads);
                const std::vector<float> beta = from_device<float>(device_beta, kHeads);
                std::copy(g.begin(), g.end(), ref_g.begin() + static_cast<std::ptrdiff_t>(c) * kHeads);
                std::copy(beta.begin(), beta.end(),
                          ref_beta.begin() + static_cast<std::ptrdiff_t>(c) * kHeads);
            }

            for (int s = 0; s < kBand; ++s) {
                for (int t = 2; s + t <= kBand; ++t) {
                    call(s, t);
                    const std::size_t n = static_cast<std::size_t>(kHeads) * t;
                    const std::vector<float> g    = from_device<float>(device_g, n);
                    const std::vector<float> beta = from_device<float>(device_beta, n);
                    long long mism = 0;
                    for (int col = 0; col < t; ++col) {
                        for (int h = 0; h < kHeads; ++h) {
                            const std::size_t o = static_cast<std::size_t>(col) * kHeads + h;
                            const std::size_t r = static_cast<std::size_t>(s + col) * kHeads + h;
                            mism += (bits_of(g[o]) != bits_of(ref_g[r]));
                            mism += (bits_of(beta[o]) != bits_of(ref_beta[r]));
                        }
                    }
                    compared[t] += 2LL * kHeads * t;
                    mismatched[t] += mism;
                    windows[t] += 1;
                    bad_windows[t] += (mism != 0);
                }
            }
        }

        long long total_mismatch = 0;
        std::printf("%-3s %8s %8s %10s   (bitwise g/beta vs the T=1 per-column reference)\n", "T",
                    "windows", "bad_win", "mismatches");
        for (int t = 2; t <= kBand; ++t) {
            std::printf("%-3d %8lld %8lld %10lld\n", t, windows[t], bad_windows[t], mismatched[t]);
            total_mismatch += mismatched[t];
        }

        long long wide_mismatch = 0, control_total = 0, control_win_total = 0;
        std::printf("%-3s %8s %8s %10s   %10s %10s   (T in [17,24]: in a SmallTBandScope | control outside)\n", "T",
                    "windows", "bad_win", "mismatches", "ctl_win", "ctl_mism");
        for (int blk = 0; blk < kBlocks; ++blk) {
            fill_uniform(x, 0x6200u + static_cast<std::uint32_t>(blk), -1.0F, 1.0F);
            round_to_bf16(x);
            device_x.copy_from_host(bf16_bits(x).data(), device_x.bytes);
            for (int c = 0; c < kWide; ++c) {
                call(c, 1);
                const std::vector<float> g    = from_device<float>(device_g, kHeads);
                const std::vector<float> beta = from_device<float>(device_beta, kHeads);
                std::copy(g.begin(), g.end(), ref_g.begin() + static_cast<std::ptrdiff_t>(c) * kHeads);
                std::copy(beta.begin(), beta.end(), ref_beta.begin() + static_cast<std::ptrdiff_t>(c) * kHeads);
            }
            for (int s = 0; s + 17 <= kWide; ++s) {
                for (int t = 17; s + t <= kWide; ++t) {
                    for (int in_scope = 1; in_scope >= 0; --in_scope) {
                        if (in_scope != 0) {
                            const starlight::ops::SmallTBandScope band_scope;
                            call(s, t);
                        } else {
                            call(s, t);
                        }
                        const std::size_t n = static_cast<std::size_t>(kHeads) * t;
                        const std::vector<float> g    = from_device<float>(device_g, n);
                        const std::vector<float> beta = from_device<float>(device_beta, n);
                        long long mism = 0;
                        for (int col = 0; col < t; ++col) {
                            for (int h = 0; h < kHeads; ++h) {
                                const std::size_t o = static_cast<std::size_t>(col) * kHeads + h;
                                const std::size_t r = static_cast<std::size_t>(s + col) * kHeads + h;
                                mism += (bits_of(g[o]) != bits_of(ref_g[r]));
                                mism += (bits_of(beta[o]) != bits_of(ref_beta[r]));
                            }
                        }
                        if (in_scope != 0) {
                            compared[t] += 2LL * kHeads * t;
                            mismatched[t] += mism;
                            windows[t] += 1;
                            bad_windows[t] += (mism != 0);
                        } else {
                            control_mismatched[t] += mism;
                            control_windows[t] += 1;
                        }
                    }
                }
            }
        }
        for (int t = 17; t <= kWide; ++t) {
            std::printf("%-3d %8lld %8lld %10lld   %10lld %10lld\n", t, windows[t], bad_windows[t], mismatched[t],
                        control_windows[t], control_mismatched[t]);
            wide_mismatch += mismatched[t];
            control_total += control_mismatched[t];
            control_win_total += control_windows[t];
        }

        const char* kTokpar = "gdn_gating_proj.bf16.tokpar_gemv";
        const char* kMma    = "gdn_gating_proj.bf16.mma.unsplit";
        bool routing_ok = true;
        for (const int t : {17, 20, 24, 25}) {
            const char* outside = ops::detail::bf16_gdn_gating_schedule_name(
                ops::detail::bf16_gdn_gating_resolve_plan({kHeads, kHidden, t}).schedule);
            const starlight::ops::SmallTBandScope band_scope;
            const char* inside = ops::detail::bf16_gdn_gating_schedule_name(
                ops::detail::bf16_gdn_gating_resolve_plan({kHeads, kHidden, t}).schedule);
            const bool ok = std::string(outside) == kMma && std::string(inside) == (t <= 24 ? kTokpar : kMma);
            routing_ok = routing_ok && ok;
            std::printf("route T=%-2d outside scope: %-34s inside scope: %-34s %s\n", t, outside, inside, ok ? "ok" : "WRONG");
        }
        std::printf("control (outside a scope, T in [17,24]): %lld/%lld windows' elements differ from the T=1 chain "
                    "(MmaUnsplit is a different accumulation order; reported, not graded)\n",
                    control_total, control_win_total);

        const bool green = total_mismatch == 0 && wide_mismatch == 0 && routing_ok;
        std::cout << (green ? "OK" : "FAIL")
                  << " gdn_gating_proj verify-band (T=2..16) and scoped three-chat band (T=17..24) column invariance vs T=1\n";
        return green ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "gdn_gating column invariance: " << e.what() << '\n';
        return 1;
    }
}
