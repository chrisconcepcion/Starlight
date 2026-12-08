#include "ops/linear/linear_test_common.h"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>

namespace {

using namespace starlight::test::linear;

constexpr Invocation a16(std::int32_t t) { return {t}; }

int m2_large_t_adjudication() {
    int failures = 0;
    constexpr std::array kBig{ a16(512), a16(2048) };
    failures += run_shape("Q3_M2_LARGE_T", ActivationCompute::A16, make_q3g64_f16s_weight,
                          {5120, 6144, 271U, Comparison::Sampled, false, kBig});
    constexpr std::array kMid{ a16(512) };
    failures += run_shape("Q3_M2_LARGE_T", ActivationCompute::A16, make_q3g64_f16s_weight,
                          {5120, 17408, 277U, Comparison::Sampled, false, kMid});
    return failures;
}

}

int main() {
    if (!starlight::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    std::cout << "arm_state: STARLIGHT_Q3_MMA_PREFILL="
              << [] {
                     const char* v = getenv("STARLIGHT_Q3_MMA_PREFILL");
                     if (!v) return "ON(default, post-ruling)";
                     return (v[0] == '1' || v[0] == 'y' || v[0] == 'Y' || v[0] == 't' ||
                             v[0] == 'T')
                                ? "ON(explicit)"
                                : "OFF(control, pre-ruling SIMT path)";
                 }()
              << '\n';
    try {
        const int failures = m2_large_t_adjudication();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q3_M2_LARGE_T\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q3_M2_LARGE_T: " << error.what() << '\n';
        return 1;
    }
}
