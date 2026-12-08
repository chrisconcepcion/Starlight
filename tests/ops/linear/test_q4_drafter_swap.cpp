#include "ops/linear/q4/q4_dispatch.h"
#include "ops/linear/q4/q4_launch.h"

#ifndef STARLIGHT_Q4_DRAFTER_SWAP_HOST_LEG_ONLY
#include "core/arena.h"
#include "ops/linear/linear_test_common.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"
#endif

#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace starlight;
namespace detail = starlight::ops::detail;
#ifndef STARLIGHT_Q4_DRAFTER_SWAP_HOST_LEG_ONLY
namespace linear = starlight::test::linear;
#endif

struct Shape {
    std::int32_t n;
    std::int32_t k;
    const char* tag;
};

constexpr Shape kDrafterShapes[] = {
    {17408, 5120, "mlp gate/up"}, {5120, 17408, "mlp down"}, {5120, 25600, "fc"},
    {4096, 5120, "attn q"},       {5120, 4096, "attn o"},    {1024, 5120, "attn k/v"},
};

constexpr Shape kTargetK5120Shapes[] = {
    {1024, 5120, "t:n1024"},   {4096, 5120, "t:n4096"},   {6144, 5120, "t:n6144"},
    {7168, 5120, "t:n7168"},   {20480, 5120, "t:n20480"}, {34816, 5120, "t:n34816"},
    {40960, 5120, "t:n40960"},
};

int g_failures = 0;

void fail(const std::string& message) {
    std::cerr << "FAIL: " << message << '\n';
    ++g_failures;
}

void check_table_row(const Shape& shape) {
    for (std::int32_t t = 2; t <= 8; ++t) {
        const detail::Q4Launch launch = detail::select_q4_a16_launch(shape.n, shape.k, t);
        if (launch == &detail::launch_q4_simt_r8_c8) {
            fail(std::string(shape.tag) + " [" + std::to_string(shape.n) + "," +
                 std::to_string(shape.k) + "] T=" + std::to_string(t) +
                 ": dispatch names raw launch_q4_simt_r8_c8 inside the small-T MMA band — the SIMT-only "
                 "holdout (swap seam bypassed)");
        }
        if (launch == &detail::launch_q4_simt_r8_c5) {
            fail(std::string(shape.tag) + " T=" + std::to_string(t) + ": raw launch_q4_simt_r8_c5");
        }
    }
    for (std::int32_t lanes = 1; lanes <= 3; ++lanes) {
        const std::int32_t t = 8 * lanes;
        if (detail::select_q4_a16_launch(shape.n, shape.k, t) == &detail::launch_q4_mma_r64_c128) {
            fail(std::string(shape.tag) + " [" + std::to_string(shape.n) + "," + std::to_string(shape.k) + "] T=" +
                 std::to_string(t) + " (" + std::to_string(lanes) +
                 " multibatch chats x 8 drafter columns): the table hands an admitted lane count to the generic "
                 "128-column prefill tile (the drafter-band propagation gap)");
        }
    }
    if (detail::select_q4_a16_launch(shape.n, shape.k, 128) != &detail::launch_q4_mma_r64_c128) {
        fail(std::string(shape.tag) + " T=128: prefill route changed");
    }
}

void leg_a_host_pins() {
    for (const Shape& s : kDrafterShapes) { check_table_row(s); }
    for (const Shape& s : kTargetK5120Shapes) { check_table_row(s); }
#ifndef STARLIGHT_Q4_DRAFTER_SWAP_HOST_LEG_ONLY
    for (const Shape& s : kDrafterShapes) {
        if (!detail::q4_small_t_serve_supports_k(s.k)) {
            fail(std::string(s.tag) + ": k=" + std::to_string(s.k) + " missing from the serve catalog");
        }
    }
    for (const std::int32_t bad : {1152, 2048, 3072, 6144, 8192, 12288}) {
        if (detail::q4_small_t_serve_supports_k(bad)) {
            fail("k=" + std::to_string(bad) + " must NOT be in the serve catalog (not instantiated)");
        }
    }
    for (const Shape& s : kDrafterShapes) {
        for (std::int32_t t = 17; t <= 24; ++t) {
            if (detail::select_q4_a16_launch(s.n, s.k, t) != &detail::launch_q4_drafter_band) {
                fail(std::string(s.tag) + " T=" + std::to_string(t) + ": the table does not name launch_q4_drafter_band");
            }
            if (!detail::q4_drafter_band_admits(s.n, s.k, t)) {
                fail(std::string(s.tag) + " T=" + std::to_string(t) + ": q4_drafter_band_admits refuses a drafter row");
            }
        }
        for (const std::int32_t t : {2, 8, 16, 25, 32, 128}) {
            if (detail::q4_drafter_band_admits(s.n, s.k, t)) {
                fail(std::string(s.tag) + " T=" + std::to_string(t) + ": q4_drafter_band_admits outside [17,24]");
            }
        }
    }
    for (const Shape& s : kTargetK5120Shapes) {
        for (const std::int32_t t : {17, 24}) {
            if (detail::select_q4_a16_launch(s.n, s.k, t) != &detail::launch_q4_drafter_band) {
                fail(std::string(s.tag) + " T=" + std::to_string(t) + ": the table does not name launch_q4_drafter_band");
            }
        }
    }
    if (detail::q4_drafter_band_admits(17408, 3072, 24) || detail::q4_drafter_band_admits(17400, 5120, 24)) {
        fail("q4_drafter_band_admits must refuse k outside the catalog and n % 16 != 0");
    }
#endif
}

#ifndef STARLIGHT_Q4_DRAFTER_SWAP_HOST_LEG_ONLY
class StderrCapture {
public:
    StderrCapture() {
        std::fflush(stderr);
        saved_ = ::dup(2);
        file_  = std::tmpfile();
        ::dup2(::fileno(file_), 2);
    }
    std::string finish() {
        std::fflush(stderr);
        ::dup2(saved_, 2);
        ::close(saved_);
        std::string text;
        std::rewind(file_);
        char buf[512];
        std::size_t got = 0;
        while ((got = std::fread(buf, 1, sizeof buf, file_)) > 0) { text.append(buf, got); }
        std::fclose(file_);
        return text;
    }

private:
    int saved_   = -1;
    std::FILE* file_ = nullptr;
};

struct LaunchResult {
    std::string banner;
    std::vector<float> sampled;
};

constexpr int kSampledRows = 64;

std::vector<std::int32_t> sampled_rows(std::int32_t n) {
    std::vector<std::int32_t> rows;
    for (int i = 0; i < kSampledRows; ++i) {
        rows.push_back(static_cast<std::int32_t>((static_cast<std::int64_t>(i) * 2654435761LL % n + n) % n));
    }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
    return rows;
}

LaunchResult run_linear(const Weight& weight, const void* device_x, std::int32_t n, std::int32_t k,
                        std::int32_t t, const std::vector<std::int32_t>& rows) {
    DeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
    cudaMemset(out.p, 0xff, out.bytes);
    Tensor input(const_cast<void*>(device_x), DType::BF16, {k, t});
    Tensor destination(out.p, DType::BF16, {n, t});
    StderrCapture capture;
    std::string banner;
    try {
        ops::linear(input, weight, destination, nullptr);
        test::cuda_check(cudaDeviceSynchronize(), "synchronize linear");
        banner = capture.finish();
    } catch (...) {
        (void)capture.finish();
        throw;
    }
    std::vector<std::uint16_t> host(static_cast<std::size_t>(n) * t);
    out.copy_to_host(host.data(), out.bytes);
    LaunchResult result;
    result.banner = banner;
    for (std::int32_t col = 0; col < t; ++col) {
        for (const std::int32_t row : rows) {
            result.sampled.push_back(test::bf16_to_f32(host[static_cast<std::size_t>(col) * n + row]));
        }
    }
    return result;
}

bool contains(const std::string& text, const std::string& needle) {
    return text.find(needle) != std::string::npos;
}

enum class Config { V2On, V2Off, MmaOff };

const char* config_name(Config c) {
    switch (c) {
    case Config::V2On:   return "swap v2 ON (default)";
    case Config::V2Off:  return "STARLIGHT_Q4_SWAP_V2=0 (pre-v2 routing)";
    case Config::MmaOff: return "STARLIGHT_Q4_DECODE_MMA=0 (SIMT fixture)";
    }
    return "?";
}

void apply_config(Config c) {
    ::unsetenv("STARLIGHT_Q4_SWAP_V2");
    ::unsetenv("STARLIGHT_Q4_DECODE_MMA");
    if (c == Config::V2Off) { ::setenv("STARLIGHT_Q4_SWAP_V2", "0", 1); }
    if (c == Config::MmaOff) { ::setenv("STARLIGHT_Q4_DECODE_MMA", "0", 1); }
}

bool expected_banner(Config c, std::int32_t n, std::int32_t k, std::int32_t t, std::string& line) {
    const std::string at = "n=" + std::to_string(n) + " k=" + std::to_string(k) + " T=" + std::to_string(t) + " ";
    const bool via_c4    = t <= 4 || (k == 5120 && n == 1024);
    if (c == Config::MmaOff) {
        line = at + (via_c4 ? "arm=simt mma_swap=off" : "arm=simt_c8 mma_swap=off");
        return true;
    }
    if (c == Config::V2Off) {
        if (!via_c4) { return false; }
        if (k != 5120) {
            line = at + "arm=simt mma_swap=on rows32=off why=k_not_in_catalog";
            return true;
        }
    }
    if (k == 5120 && detail::q4_serve_mma_switch_on()) {
        detail::Q4ServeMmaVariant v = detail::q4_serve_mma_variant(n, t);
        if (v.rows == 32 && c != Config::V2Off && !detail::q4_rows32_fills_machine(n)) {
            v = detail::Q4ServeMmaVariant{16, 1};
        }
        line = at + "arm=serve_mma rows=" + std::to_string(v.rows) + " stages=" + std::to_string(v.stages) +
               " mma_swap=on";
        return true;
    }
    if (c == Config::V2Off) {
        line = at + (n % 32 == 0 ? "arm=gateup_rows32 mma_swap=on rows32=on" : "arm=small_t_mma mma_swap=on rows32=off");
        return true;
    }
    const bool rows32 = (n % 32) == 0 && detail::q4_rows32_fills_machine(n);
    line = at + (rows32 ? "arm=gateup_rows32 mma_swap=on rows32=on" : "arm=small_t_mma mma_swap=on rows32=off");
    return true;
}

void leg_b_device() {
    const std::int32_t ts[] = {2, 5, 8};
    std::set<std::string> printed_banners;
    for (const Shape& s : kDrafterShapes) {
        auto host_weight = linear::make_q4g64_f16s_weight(s.n, s.k, 9001U + static_cast<unsigned>(s.n));
        DeviceBuffer device_weight(host_weight.payload.size());
        device_weight.copy_from_host(host_weight.payload.data(), device_weight.bytes);
        const Weight weight = host_weight.device_weight(device_weight.p);
        const std::vector<std::int32_t> rows = sampled_rows(s.n);
        const std::vector<float> oracle_weight =
            starlight::test::quantized_weight::materialize_rows_fp32(host_weight, rows);

        const std::int32_t tmax = 8;
        std::vector<std::uint16_t> xbits(static_cast<std::size_t>(s.k) * tmax);
        for (std::size_t i = 0; i < xbits.size(); ++i) {
            const std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U ^ 0x9e3779b9U;
            xbits[i] = test::f32_to_bf16(static_cast<float>(static_cast<int>(h >> 24) - 128) / 128.0F);
        }
        DeviceBuffer device_x(xbits.size() * 2);
        device_x.copy_from_host(xbits.data(), device_x.bytes);

        for (const std::int32_t t : ts) {
            std::vector<double> reference(rows.size() * static_cast<std::size_t>(t));
            std::vector<float> xf(static_cast<std::size_t>(s.k) * t);
            for (std::size_t i = 0; i < xf.size(); ++i) { xf[i] = test::bf16_to_f32(xbits[i]); }
            linear::cpu_linear_gemm_fp64(oracle_weight.data(), xf.data(), reference.data(),
                                         static_cast<std::int32_t>(rows.size()), s.k, t);
            double energy = 0.0;
            for (const double v : reference) { energy += std::fabs(v); }
            const std::string where = std::string(s.tag) + " [" + std::to_string(s.n) + "," +
                                      std::to_string(s.k) + "] T=" + std::to_string(t);
            if (!(energy > 1.0)) { fail(where + ": oracle energy ~0 — blind cell"); }

            LaunchResult results[3];
            const Config configs[3] = {Config::V2On, Config::V2Off, Config::MmaOff};
            for (int ci = 0; ci < 3; ++ci) {
                apply_config(configs[ci]);
                results[ci] = run_linear(weight, device_x.p, s.n, s.k, t, rows);
                apply_config(Config::V2On);
                std::string want;
                if (expected_banner(configs[ci], s.n, s.k, t, want)) {
                    if (printed_banners.count(want) != 0) {
                        if (contains(results[ci].banner, "q4: ACCEPT") && !contains(results[ci].banner, want)) {
                            fail(where + " [" + config_name(configs[ci]) + "]: expected the already-printed route '" +
                                 want + "', got a different one: '" + results[ci].banner + "'");
                        }
                    } else if (!contains(results[ci].banner, want)) {
                        fail(where + " [" + config_name(configs[ci]) + "]: expected banner '" + want +
                             "', got: '" + results[ci].banner + "'");
                    } else {
                        printed_banners.insert(want);
                    }
                } else if (contains(results[ci].banner, "q4: ACCEPT")) {
                    fail(where + " [" + config_name(configs[ci]) + "]: expected a silent raw-SIMT launch, got: " +
                         results[ci].banner);
                }
                double worst = 0.0;
                for (std::size_t i = 0; i < reference.size(); ++i) {
                    worst = std::max(worst, std::fabs(results[ci].sampled[i] - reference[i]) /
                                                std::max(1.0, std::fabs(reference[i])));
                }
                if (!(worst < 0.02)) {
                    fail(where + " [" + config_name(configs[ci]) + "]: outside the bf16 class vs fp64 oracle (" +
                         std::to_string(worst) + ")");
                }
            }
            std::size_t diffs = 0;
            double worst_cross = 0.0;
            for (std::size_t i = 0; i < reference.size(); ++i) {
                diffs += (results[0].sampled[i] != results[2].sampled[i]) ? 1 : 0;
                worst_cross = std::max(worst_cross, std::fabs(results[0].sampled[i] - results[2].sampled[i]) /
                                                        std::max(1.0, std::fabs(reference[i])));
            }
            std::printf("  %-12s n=%-5d k=%-5d T=%d | v2-ON vs SIMT fixture: diffs=%zu/%zu max-rel=%.5f | "
                        "v2-OFF vs v2-ON: %s\n",
                        s.tag, s.n, s.k, t, diffs, reference.size(), worst_cross,
                        results[0].sampled == results[1].sampled ? "identical" : "differs");
            if (worst_cross >= 0.02) { fail(where + ": swap arm diverges from SIMT beyond the bf16 class"); }
        }
    }
}

struct FullResult {
    std::string banner;
    std::vector<std::uint16_t> bits;
};

FullResult run_linear_full(const Weight& weight, const void* device_x, std::int32_t n, std::int32_t k,
                           std::int32_t t, bool in_scope) {
    DeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
    cudaMemset(out.p, 0xff, out.bytes);
    Tensor input(const_cast<void*>(device_x), DType::BF16, {k, t});
    Tensor destination(out.p, DType::BF16, {n, t});
    StderrCapture capture;
    std::string banner;
    try {
        if (in_scope) {
            const detail::Q4DrafterBandScope scope;
            ops::linear(input, weight, destination, nullptr);
        } else {
            ops::linear(input, weight, destination, nullptr);
        }
        test::cuda_check(cudaDeviceSynchronize(), "synchronize linear");
        banner = capture.finish();
    } catch (...) {
        (void)capture.finish();
        throw;
    }
    FullResult r;
    r.banner = banner;
    r.bits.resize(static_cast<std::size_t>(n) * t);
    out.copy_to_host(r.bits.data(), out.bytes);
    return r;
}

std::vector<std::uint16_t> run_direct(detail::Q4Launch launch, const Weight& weight, const void* device_x,
                                      std::int32_t n, std::int32_t k, std::int32_t t) {
    DeviceBuffer out(static_cast<std::size_t>(n) * t * 2);
    cudaMemset(out.p, 0xff, out.bytes);
    Tensor input(const_cast<void*>(device_x), DType::BF16, {k, t});
    Tensor destination(out.p, DType::BF16, {n, t});
    launch(input, weight, destination, nullptr);
    test::cuda_check(cudaDeviceSynchronize(), "synchronize direct launch");
    std::vector<std::uint16_t> host(static_cast<std::size_t>(n) * t);
    out.copy_to_host(host.data(), out.bytes);
    return host;
}

void leg_c_drafter_band() {
    std::set<std::string> printed_banners;
    for (const Shape& s : kDrafterShapes) {
        auto host_weight = linear::make_q4g64_f16s_weight(s.n, s.k, 9101U + static_cast<unsigned>(s.n));
        DeviceBuffer device_weight(host_weight.payload.size());
        device_weight.copy_from_host(host_weight.payload.data(), device_weight.bytes);
        const Weight weight = host_weight.device_weight(device_weight.p);
        const std::vector<std::int32_t> rows = sampled_rows(s.n);
        const std::vector<float> oracle_weight =
            starlight::test::quantized_weight::materialize_rows_fp32(host_weight, rows);

        const std::int32_t tmax = 24;
        std::vector<std::uint16_t> xbits(static_cast<std::size_t>(s.k) * tmax);
        for (std::size_t i = 0; i < xbits.size(); ++i) {
            const std::uint32_t h = static_cast<std::uint32_t>(i) * 2654435761U ^ 0x7f4a7c15U;
            xbits[i] = test::f32_to_bf16(static_cast<float>(static_cast<int>(h >> 24) - 128) / 128.0F);
        }
        DeviceBuffer device_x(xbits.size() * 2);
        device_x.copy_from_host(xbits.data(), device_x.bytes);

        for (const std::int32_t t : {17, 21, 24}) {
            const std::string where = std::string(s.tag) + " [" + std::to_string(s.n) + "," + std::to_string(s.k) +
                                      "] T=" + std::to_string(t);
            const FullResult inside  = run_linear_full(weight, device_x.p, s.n, s.k, t, true);
            const FullResult outside = run_linear_full(weight, device_x.p, s.n, s.k, t, false);
            const std::vector<std::uint16_t> band = run_direct(&detail::launch_q4_serve_mma_wide, weight, device_x.p, s.n, s.k, t);
            const std::vector<std::uint16_t> tile = run_direct(&detail::launch_q4_mma_r64_c128, weight, device_x.p, s.n, s.k, t);

            const std::string want = "n=" + std::to_string(s.n) + " k=" + std::to_string(s.k) + " T=" + std::to_string(t) +
                                     " arm=serve_mma_wide";
            if (!contains(inside.banner, want)) {
                fail(where + ": scope open, expected banner '" + want + "', got: '" + inside.banner + "'");
            } else {
                printed_banners.insert(want);
            }
            if (inside.bits != band) { fail(where + ": scope open, output is not bit for bit the three-N-tile kernel"); }
            if (contains(outside.banner, "serve_mma_wide")) {
                fail(where + ": scope closed, the band arm served: '" + outside.banner + "'");
            }
            if (outside.bits != tile) { fail(where + ": scope closed, output is not bit for bit the generic 128-column tile"); }
            std::vector<double> reference(rows.size() * static_cast<std::size_t>(t));
            std::vector<float> xf(static_cast<std::size_t>(s.k) * t);
            for (std::size_t i = 0; i < xf.size(); ++i) { xf[i] = test::bf16_to_f32(xbits[i]); }
            linear::cpu_linear_gemm_fp64(oracle_weight.data(), xf.data(), reference.data(),
                                         static_cast<std::int32_t>(rows.size()), s.k, t);
            for (const auto* got : {&inside.bits, &outside.bits}) {
                double worst = 0.0;
                std::size_t idx = 0;
                for (std::int32_t col = 0; col < t; ++col) {
                    for (const std::int32_t row : rows) {
                        const double ref = reference[idx++];
                        const double v   = test::bf16_to_f32((*got)[static_cast<std::size_t>(col) * s.n + row]);
                        worst = std::max(worst, std::fabs(v - ref) / std::max(1.0, std::fabs(ref)));
                    }
                }
                if (!(worst < 0.02)) { fail(where + ": outside the bf16 class vs fp64 oracle (" + std::to_string(worst) + ")"); }
            }
        }
    }
}

#endif

}

int main() {
    leg_a_host_pins();
#ifdef STARLIGHT_Q4_DRAFTER_SWAP_HOST_LEG_ONLY
    std::cout << (g_failures == 0 ? "GREEN" : "RED") << " q4 drafter route pins (host leg only, " << g_failures
              << " failures)\n";
    return g_failures == 0 ? 0 : 1;
#else
    if (!linear::cuda_available()) {
        std::cout << (g_failures == 0 ? "OK" : "FAIL") << " q4 drafter swap (host-only leg; no CUDA device)\n";
        return g_failures == 0 ? 77 : 1;
    }
    try {
        leg_b_device();
        leg_c_drafter_band();
    } catch (const std::exception& error) {
        std::cerr << "q4 drafter swap: " << error.what() << '\n';
        return 1;
    }
    std::cout << (g_failures == 0 ? "OK" : "FAIL") << " q4 drafter swap (" << g_failures << " failures)\n";
    return g_failures == 0 ? 0 : 1;
#endif
}
