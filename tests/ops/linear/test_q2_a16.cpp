#include "ops/linear/linear_test_common.h"
#include "ops/linear/q2_quad_fixture_splice.h"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>

namespace {

using namespace starlight::test::linear;

constexpr Invocation a16(std::int32_t t) { return {t}; }

int run_both_shapes(std::string_view leg, WeightGenerator generator) {
    int failures = 0;
    constexpr std::array kN5120K6144{ a16(1) };
    failures += run_shape(leg, ActivationCompute::A16, generator,
                          {5120, 6144, 167U, Comparison::Sampled, false, kN5120K6144});
    constexpr std::array kN5120K17408{ a16(1) };
    failures += run_shape(leg, ActivationCompute::A16, generator,
                          {5120, 17408, 173U, Comparison::Sampled, false, kN5120K17408});
    return failures;
}

int q2_a16_conformance() {
    int failures = 0;

    ::setenv("STARLIGHT_Q2_QUAD_CODEBOOK", "0", 1);
    ::setenv("STARLIGHT_Q2_PAIR_CODEBOOK", "0", 1);
    failures += run_both_shapes("Q2_A16 Linear (shipped bytes, lattice decode)",
                                make_q2g64_f16s_weight);

    ::setenv("STARLIGHT_Q2_QUAD_CODEBOOK", "1", 1);
    ::setenv("STARLIGHT_Q2_PAIR_CODEBOOK", "0", 1);
    failures += run_both_shapes("Q2_A16 Linear (quad book, loader-spliced fixture)",
                                starlight::test::q2quad::make_q2g64_f16s_weight_quad);

    return failures;
}

}

int main() {
    if (!starlight::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures = q2_a16_conformance();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q2_A16 Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q2_A16 Linear: " << error.what() << '\n';
        return 1;
    }
}
