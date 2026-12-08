#include "ops/linear_add/linear_add_test_common.h"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>

namespace {

using starlight::test::linear_add::ShapeCase;
using starlight::test::linear_add::WeightFormat;

int pair_shapes(int failures) {
    constexpr std::array<std::int32_t, 1> kStarts{4};
    constexpr std::array<std::int32_t, 3> kInteriors{5, 6, 8};
    failures += starlight::test::linear_add::run_shape(
        "Q3_A16 LinearAdd PAIR-C16 (2048)", WeightFormat::Q3G64F16S, ShapeCase{2048, 5120, 611U, kStarts, kInteriors});
    failures += starlight::test::linear_add::run_shape(
        "Q3_A16 LinearAdd PAIR-C16 (3072)", WeightFormat::Q3G64F16S, ShapeCase{3072, 5120, 613U, kStarts, kInteriors});
    failures += starlight::test::linear_add::run_shape(
        "Q3_A16 LinearAdd PAIR-C16 (6144)", WeightFormat::Q3G64F16S, ShapeCase{6144, 5120, 617U, kStarts, kInteriors});
    return failures;
}

}

int main() {
    if (!starlight::test::linear_add::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device (composition cell is a boot act)\n";
        return 77;
    }
    int failures = 0;
    try {
        setenv("STARLIGHT_Q3_MMA_C16_PAIR", "0", 1);
        failures += pair_shapes(failures);

        setenv("STARLIGHT_Q3_MMA_C16_PAIR", "1", 1);
        failures += pair_shapes(failures);

        constexpr std::array<std::int32_t, 1> kStarts2{128};
        constexpr std::array<std::int32_t, 1> kEdge{128};
        setenv("STARLIGHT_Q3_MMA_C16_PAIR", "1", 1);
        failures += starlight::test::linear_add::run_shape(
            "Q3_A16 LinearAdd PAIR-C16 edge (T=128 must be interim)", WeightFormat::Q3G64F16S,
            ShapeCase{2048, 5120, 619U, kStarts2, kEdge});
    } catch (const std::exception& error) {
        std::cerr << "Q3 PAIR-C16 AddResidual: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " Q3_LINEAR_ADD_PAIR_C16_ADDRESIDUAL\n";
    return failures == 0 ? 0 : 1;
}
