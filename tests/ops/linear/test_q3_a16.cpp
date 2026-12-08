#include "ops/linear/linear_test_common.h"

#include <array>
#include <exception>
#include <iostream>

namespace {

using namespace starlight::test::linear;

constexpr Invocation a16(std::int32_t t) { return {t}; }

int q3_a16_conformance() {
    int failures = 0;

    constexpr std::array kN5120K6144{ a16(1), a16(5), a16(8), a16(9), a16(17) };
    failures += run_shape("Q3_A16", ActivationCompute::A16, make_q3g64_f16s_weight,
                          {5120, 6144, 167U, Comparison::Sampled, false, kN5120K6144});

    constexpr std::array kN5120K17408{ a16(1), a16(2), a16(8), a16(9), a16(17) };
    failures += run_shape("Q3_A16", ActivationCompute::A16, make_q3g64_f16s_weight,
                          {5120, 17408, 173U, Comparison::Sampled, false, kN5120K17408});

    return failures;
}

}

int main() {
    if (!starlight::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures = q3_a16_conformance();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q3_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q3_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
