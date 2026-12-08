#include "ops/linear/linear_test_common.h"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>

namespace {

using namespace starlight::test::linear;

constexpr Invocation a16(std::int32_t t) { return {t}; }

int ksplit_golden_adjudication() {
    constexpr std::array kT4{ a16(4) };
    int failures = 0;
    failures += run_shape("Q3_PAIR_KSPLIT_2048", ActivationCompute::A16, make_q3g64_f16s_weight,
                          {2048, 5120, 271U, Comparison::Sampled, false, kT4});
    failures += run_shape("Q3_PAIR_KSPLIT_3072", ActivationCompute::A16, make_q3g64_f16s_weight,
                          {3072, 5120, 271U, Comparison::Sampled, false, kT4});
    failures += run_shape("Q3_PAIR_KSPLIT_6144", ActivationCompute::A16, make_q3g64_f16s_weight,
                          {6144, 5120, 271U, Comparison::Sampled, false, kT4});
    return failures;
}

}

int main() {
    if (!starlight::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }
    if (std::getenv("STARLIGHT_Q3_MMA_C16_PAIR") == nullptr) {
        setenv("STARLIGHT_Q3_MMA_C16_PAIR", "1", 1);
    }
    if (std::getenv("STARLIGHT_Q3_MMA_PAIR_KSPLIT") == nullptr) {
        setenv("STARLIGHT_Q3_MMA_PAIR_KSPLIT", "1", 1);
    }
    const char* ksplit = std::getenv("STARLIGHT_Q3_MMA_PAIR_KSPLIT");
    const bool ksplit_on = ksplit[0] == '1' || ksplit[0] == 'y' || ksplit[0] == 'Y' ||
                           ksplit[0] == 't' || ksplit[0] == 'T';
    std::cout << "arm_state: STARLIGHT_Q3_MMA_PAIR_KSPLIT="
              << (ksplit_on ? "ON (k-split S=2 golden leg; route=linear.q3.mma_pair_r64c16_w8.ksplit2.store.ksplit)"
                            : "OFF (shipped C16 pair control leg)")
              << '\n';
    try {
        const int failures = ksplit_golden_adjudication();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q3_PAIR_KSPLIT_T4\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& e) {
        std::cerr << "EXCEPTION: " << e.what() << '\n';
        return 2;
    }
}
