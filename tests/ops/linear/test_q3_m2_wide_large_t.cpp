#include "ops/linear/linear_test_common.h"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>

namespace {

using namespace starlight::test::linear;

constexpr Invocation a16(std::int32_t t) { return {t}; }

int wide_golden_adjudication() {
    constexpr std::array kT512{ a16(512) };
    int failures = 0;
    failures += run_shape("Q3_M2_WIDE_T", ActivationCompute::A16, make_q3g64_f16s_weight,
                          {5120, 6144, 271U, Comparison::Sampled, false, kT512});
    return failures;
}

}

int main() {
    if (!starlight::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (std::getenv("STARLIGHT_Q3_MMA_PREFILL_WIDE") == nullptr) {
        setenv("STARLIGHT_Q3_MMA_PREFILL_WIDE", "1", 1);
    }
    const char* wide = std::getenv("STARLIGHT_Q3_MMA_PREFILL_WIDE");
    const bool wide_on = wide[0] == '1' || wide[0] == 'y' || wide[0] == 'Y' || wide[0] == 't' ||
                         wide[0] == 'T';
    std::cout << "arm_state: STARLIGHT_Q3_MMA_PREFILL_WIDE="
              << (wide_on ? "ON (wide BN=32 golden leg; route=linear.q3.mma_r64c32_s2.pingpong.store.wide)"
                          : "OFF (shipped R64C16 control leg)")
              << '\n';
    try {
        const int failures = wide_golden_adjudication();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q3_M2_WIDE_T\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q3_M2_WIDE_T: " << error.what() << '\n';
        return 1;
    }
}
