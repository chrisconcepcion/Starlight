#include "core/arena.h"
#include "starlight/ops/linear_swiglu.h"
#include "ops/common/small_t_mma_band.h"
#include "ops/linear_swiglu/linear_swiglu_test_common.h"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_kernels.h"
#include "ops/op_tester.h"
#include "ops/quantized_weight.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <iostream>
#include <set>
#include <string>
#include <vector>

namespace {

using namespace starlight;
namespace detail = starlight::ops::detail;

constexpr std::int32_t kGateUpRows = 34816;
constexpr std::int32_t kInputRows  = 5120;
constexpr std::int32_t kOutputRows = 17408;
constexpr std::int32_t kMaxT       = 32;

int g_failures = 0;

void expect(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++g_failures;
    }
}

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
    int saved_       = -1;
    std::FILE* file_ = nullptr;
};

void leg_a_switch_semantics() {
    ::unsetenv("STARLIGHT_Q3_SMALL_T_ATOM_MAGIC");
    expect(detail::q3_small_t_atom_magic_switch_on(), "switch unset must be ON (promoted default)");
    ::setenv("STARLIGHT_Q3_SMALL_T_ATOM_MAGIC", "1", 1);
    expect(detail::q3_small_t_atom_magic_switch_on(), "switch =1 must be ON");
    ::setenv("STARLIGHT_Q3_SMALL_T_ATOM_MAGIC", "0", 1);
    expect(!detail::q3_small_t_atom_magic_switch_on(), "switch =0 must be OFF (fixture arm)");
    ::unsetenv("STARLIGHT_Q3_SMALL_T_ATOM_MAGIC");
}

std::vector<std::uint16_t> dense_activation(std::int32_t tokens, std::uint32_t seed) {
    std::vector<std::uint16_t> bits(static_cast<std::size_t>(kInputRows) * tokens);
    std::uint32_t state = seed;
    for (auto& value : bits) {
        state = state * 1664525U + 1013904223U;
        const float f = (static_cast<float>(static_cast<std::int32_t>(state >> 8) % 2001) - 1000.0F) * 5.0e-4F;
        value         = test::f32_to_bf16(f);
    }
    return bits;
}

const std::string kBannerPrefix = "q3 linear_swiglu small_t: ACCEPT";

std::string expected_banner(bool magic) {
    return std::string(kBannerPrefix) + " decode_atom=" + (magic ? "magic" : "bytes") +
           " (STARLIGHT_Q3_SMALL_T_ATOM_MAGIC=" + (magic ? "1" : "0") + ")";
}

bool exact_arm_serves(std::int32_t t) {
    return detail::q3_swiglu_small_t_mma_switch_on() && t >= 2 && t <= starlight::ops::small_t_mma_max_t();
}

void check_banner(const std::string& text, bool magic, std::set<std::string>& printed, std::int32_t t) {
    int accept_lines = 0;
    std::size_t pos  = 0;
    while ((pos = text.find(kBannerPrefix, pos)) != std::string::npos) {
        ++accept_lines;
        pos += kBannerPrefix.size();
    }
    if (exact_arm_serves(t)) {
        expect(accept_lines == 0, "T=" + std::to_string(t) +
                                      ": the exact tensor-core arm serves this T, so the legacy decode-atom banner must "
                                      "not print (got: '" + text + "')");
        return;
    }
    const std::string want = expected_banner(magic);
    const bool first_time  = printed.insert(want).second;
    const bool has_want    = text.find(want) != std::string::npos;
    if (first_time) {
        expect(has_want && accept_lines == 1,
               "T=" + std::to_string(t) + ": first launch of the arm must print exactly the line '" + want +
                   "' (got: '" + text + "')");
    } else {
        expect(accept_lines == 0, "T=" + std::to_string(t) + ": route banner must be deduped (got: '" + text + "')");
    }
}

void leg_b_device_bit_identity() {
    test::quantized_weight::PackedWeight host_weight =
        test::quantized_weight::make_patterned_weight(QType::Q3G64_F16S, kGateUpRows, kInputRows, 5309U);
    test::GuardedDeviceBuffer device_weight(host_weight.payload.size());
    device_weight.copy_from_host(host_weight.payload.data(), host_weight.payload.size());
    const Weight weight = host_weight.device_weight(device_weight.data());

    const std::vector<std::uint16_t> host_x = dense_activation(kMaxT, 8801U);
    test::GuardedDeviceBuffer device_x(host_x.size() * sizeof(std::uint16_t));
    device_x.copy_from_host(host_x.data(), host_x.size() * sizeof(std::uint16_t));

    const std::size_t workspace_bytes = ops::linear_swiglu_workspace_capacity_bytes(
        QType::Q3G64_F16S, kGateUpRows, kInputRows, ops::LinearPolicy::A16Only, 1, kMaxT);
    WorkspaceArena workspace(std::max<std::size_t>(workspace_bytes, 256));

    std::set<std::string> printed;
    std::int32_t first_poison_t = 0;
    std::printf("  mode: exact tensor-core arm %s (STARLIGHT_Q3_SWIGLU_SMALL_T_MMA), band T in [2,%d]; the legacy "
                "decode-atom launcher serves %s\n",
                detail::q3_swiglu_small_t_mma_switch_on() ? "ON" : "OFF", starlight::ops::small_t_mma_max_t(),
                detail::q3_swiglu_small_t_mma_switch_on() ? "the rest of [2,32]" : "the whole [2,32]");
    for (std::int32_t t = 2; t <= kMaxT; ++t) {
        std::vector<std::uint16_t> result[2];
        for (int arm = 0; arm < 2; ++arm) {
            const bool magic = (arm == 1);
            ::setenv("STARLIGHT_Q3_SMALL_T_ATOM_MAGIC", magic ? "1" : "0", 1);
            const std::size_t elements = static_cast<std::size_t>(kOutputRows) * t;
            test::GuardedDeviceBuffer output(elements * sizeof(std::uint16_t));
            output.fill(0xff);
            Tensor x(device_x.data(), DType::BF16, {kInputRows, t});
            Tensor destination(output.data(), DType::BF16, {kOutputRows, t});
            workspace.reset();
            StderrCapture capture;
            std::string banner;
            try {
                ops::linear_swiglu(x, weight, destination, ops::LinearPolicy::A16Only, workspace, nullptr);
                test::cuda_check(cudaDeviceSynchronize(), "synchronize LinearSwiGLU");
                banner = capture.finish();
            } catch (const std::exception& error) {
                (void)capture.finish();
                std::cerr << "FAIL: T=" << t << " arm=" << (magic ? "magic" : "bytes")
                          << ": unexpected exception: " << error.what() << '\n';
                ++g_failures;
                continue;
            }
            if (arm == 0 && exact_arm_serves(t)) {
                expect(banner.find("arm=swiglu_small_t_mma") != std::string::npos,
                       "T=" + std::to_string(t) + ": exact arm must announce itself on its first launch (got: '" +
                           banner + "')");
            }
            check_banner(banner, magic, printed, t);
            g_failures += output.verify_guards("T=" + std::to_string(t) + (magic ? " magic" : " bytes"));
            result[arm].resize(elements);
            output.copy_to_host(result[arm].data(), elements * sizeof(std::uint16_t));
            for (const std::uint16_t bits : result[arm]) {
                if (bits == 0xffffU && first_poison_t == 0) { first_poison_t = t; }
            }
        }
        if (result[0].size() == result[1].size() && !result[0].empty()) {
            const bool same =
                std::memcmp(result[0].data(), result[1].data(), result[0].size() * sizeof(std::uint16_t)) == 0;
            expect(same, "T=" + std::to_string(t) + ": magic-atom output is NOT bit-identical to the bytes fixture");
            std::printf("  T=%2d: %zu bf16 outputs, bytes vs magic bit-identical: %s\n", t, result[0].size(),
                        same ? "YES" : "NO");
        }
    }
    expect(first_poison_t == 0, "NaN poison survived in an output (first at T=" + std::to_string(first_poison_t) + ")");
    ::unsetenv("STARLIGHT_Q3_SMALL_T_ATOM_MAGIC");
    g_failures += device_weight.verify_guards("q3 small_t atom weight");
    g_failures += device_x.verify_guards("q3 small_t atom activation");
}

void leg_c_oracle_both_arms() {
    using namespace starlight::test::linear_swiglu;
    constexpr std::array<std::int32_t, 7> kCases{2, 3, 4, 5, 8, 16, 32};
    for (int arm = 0; arm < 2; ++arm) {
        const bool magic = (arm == 1);
        ::setenv("STARLIGHT_Q3_SMALL_T_ATOM_MAGIC", magic ? "1" : "0", 1);
        const std::string label = std::string("LinearSwiGLU Q3_A16 small_t atom=") + (magic ? "magic" : "bytes");
        const int failures = run_profile(
            label, {QType::Q3G64_F16S, kGateUpRows, kInputRows, kOutputRows, 1411U + static_cast<unsigned>(arm),
                    ActivationCompute::A16},
            kCases);
        expect(failures == 0, label + " vs fp64 oracle");
        std::printf("  %s, T in {2,3,4,5,8,16,32}: %s\n", label.c_str(), failures == 0 ? "within the oracle class" : "FAIL");
    }
    ::unsetenv("STARLIGHT_Q3_SMALL_T_ATOM_MAGIC");
}

}

int main() {
    try {
        leg_a_switch_semantics();
        if (test::cuda_unavailable()) {
            std::cout << (g_failures == 0 ? "OK" : "FAIL") << " q3 small_t atom (host leg only; SKIP device legs: no usable CUDA device)\n";
            return g_failures == 0 ? 77 : 1;
        }
        leg_b_device_bit_identity();
        leg_c_oracle_both_arms();
    } catch (const std::exception& error) {
        std::cerr << "q3 small_t atom test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << (g_failures == 0 ? "OK" : "FAIL") << " q3 small_t atom: bit-identity at T=2..32 + oracle, both arms\n";
    return g_failures == 0 ? 0 : 1;
}
