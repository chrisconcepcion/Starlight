#include "ops/linear_swiglu/linear_swiglu_test_common.h"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>

int main() {
    using namespace starlight;
    using namespace starlight::test::linear_swiglu;

    const char* arm = std::getenv("STARLIGHT_Q3_SWIGLU_MMA");
    const bool armed = arm && (arm[0] == '1' || arm[0] == 'y' || arm[0] == 'Y' ||
                               arm[0] == 't' || arm[0] == 'T');
    std::cout << "arm_state: STARLIGHT_Q3_SWIGLU_MMA="
              << (armed ? "ON(191 MMA golden pass)" : "OFF(decode-leg pass; run with "
                                                          "STARLIGHT_Q3_SWIGLU_MMA=1 for the "
                                                          "MMA golden)")
              << '\n';

    try {
        if (armed) {
            constexpr std::array<std::int32_t, 3> kMmaCases{1, 128, 129};
            const int failures = run_profile(
                "LinearSwiGLU Q3_A16_MMA",
                {QType::Q3G64_F16S, 34816, 5120, 17408, 1403U, ActivationCompute::A16},
                kMmaCases);
            std::cout << (failures == 0 ? "OK" : "FAIL") << " LinearSwiGLU Q3_A16_MMA correctness\n";
            return failures == 0 ? 0 : 1;
        }
        constexpr std::array<std::int32_t, 1> kTokenCases{1};
        const int failures = run_profile(
            "LinearSwiGLU Q3_A16",
            {QType::Q3G64_F16S, 34816, 5120, 17408, 1402U, ActivationCompute::A16},
            kTokenCases);
        std::cout << (failures == 0 ? "OK" : "FAIL") << " LinearSwiGLU Q3_A16 correctness\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "LinearSwiGLU Q3_A16 test failed: " << error.what() << '\n';
        return 1;
    }
}
