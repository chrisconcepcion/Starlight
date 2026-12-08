#include "ops/linear_add/linear_add_test_common.h"
#include "ops/linear/q2_quad_fixture_splice.h"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>

namespace {

using starlight::test::linear_add::ShapeCase;
using starlight::test::linear_add::WeightFormat;

int door_sequence(const char* label) {
    int failures = 0;

    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "0", 1);
    constexpr std::array<std::int32_t, 0> kNoStarts{};
    constexpr std::array<std::int32_t, 1> kSealedT1{1};
    failures += starlight::test::linear_add::run_shape(
        label, WeightFormat::Q2G64F16S,
        ShapeCase{5120, 6144, 511U, kNoStarts, kSealedT1});

    setenv("STARLIGHT_Q2_LINEAR_ADD_PREFILL", "1", 1);
    constexpr std::array<std::int32_t, 1> kPrefillStarts{2};
    constexpr std::array<std::int32_t, 3> kK6144Interiors{8, 9, 17};
    constexpr std::array<std::int32_t, 1> kK17408Interiors{9};
    failures += starlight::test::linear_add::run_shape(
        label, WeightFormat::Q2G64F16S,
        ShapeCase{5120, 6144, 517U, kPrefillStarts, kK6144Interiors});
    failures += starlight::test::linear_add::run_shape(
        label, WeightFormat::Q2G64F16S,
        ShapeCase{5120, 17408, 523U, kPrefillStarts, kK17408Interiors});

    setenv("STARLIGHT_Q2_MMA_PREFILL", "1", 1);
    failures += starlight::test::linear_add::run_shape(
        label, WeightFormat::Q2G64F16S,
        ShapeCase{5120, 6144, 541U, kPrefillStarts, kK6144Interiors});
    return failures;
}

int q2_a16_prefill_conformance() {
    int failures = 0;

    setenv("STARLIGHT_Q2_QUAD_CODEBOOK", "0", 1);
    setenv("STARLIGHT_Q2_PAIR_CODEBOOK", "0", 1);
    failures += door_sequence("Q2_A16 LinearAdd (shipped bytes, lattice decode)");

    setenv("STARLIGHT_Q2_QUAD_CODEBOOK", "1", 1);
    setenv("STARLIGHT_Q2_PAIR_CODEBOOK", "0", 1);
    starlight::test::linear_add::set_fixture_transform(
        starlight::test::q2quad::splice_plain_fixture_quad);
    failures += door_sequence("Q2_A16 LinearAdd PREFILL (quad book, loader-spliced)");
    starlight::test::linear_add::set_fixture_transform({});
    return failures;
}

}

int main() {
    if (!starlight::test::linear_add::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device\n";
        return 77;
    }

    try {
        const int failures = q2_a16_prefill_conformance();
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q2_A16 LinearAdd Prefill\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q2_A16 LinearAdd Prefill: " << error.what() << '\n';
        return 1;
    }
}
