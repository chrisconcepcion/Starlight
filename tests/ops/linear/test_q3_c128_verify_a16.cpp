#include "ops/linear/linear_test_common.h"

#include <array>
#include <cstdlib>
#include <exception>
#include <iostream>

namespace {

using namespace starlight::test::linear;

constexpr Invocation a16(std::int32_t t) { return {t}; }

int c128_verify_conformance(const char* label) {
    int failures = 0;
    constexpr std::array kTqk{ a16(2), a16(5), a16(8), a16(17), a16(128) };
    constexpr std::array kTvz{ a16(2), a16(5), a16(17), a16(128) };
    constexpr std::array kTtp{ a16(2), a16(17), a16(128) };
    failures += run_shape(label, ActivationCompute::A16, make_q3g64_f16s_weight,
                          {4096, 5120, 211U, Comparison::Sampled, false, kTqk});
    failures += run_shape(label, ActivationCompute::A16, make_q3g64_f16s_weight,
                          {12288, 5120, 223U, Comparison::Sampled, false, kTvz});
    failures += run_shape(label, ActivationCompute::A16, make_q3g64_f16s_weight,
                          {2048, 5120, 227U, Comparison::Sampled, false, kTtp});
    failures += run_shape(label, ActivationCompute::A16, make_q3g64_f16s_weight,
                          {6144, 5120, 229U, Comparison::Sampled, false, kTtp});
    return failures;
}

int isolation_direction(const char* label) {
    constexpr std::array kOne{ a16(2) };
    const int got = run_shape(label, ActivationCompute::A16, make_q3g64_f16s_weight,
                              {3072, 5120, 233U, Comparison::Sampled, false, kOne});
    if (got != 0) {
        std::cerr << "FAIL isolation direction (" << label << "): the row-view 3072@5120 must be "
                     "SERVED by the interim in BOTH arm states, got " << got << " failure(s)\n";
        return 1;
    }
    std::cout << "[isolation] " << label << ": 3072@5120 served clean (route-line check is in the "
                 "per-arm capture, not here)\n";
    return 0;
}

}

int main(int argc, char** argv) {
    if (!starlight::test::linear::cuda_available()) {
        std::cout << "SKIP: no usable CUDA device (ACT-209 golden is a boot act; build-only "
                     "verification is the CPU door cell test_q3_c128_verify_door_cpu.cpp)\n";
        return 77;
    }
    const bool armed_pass = argc > 1 && std::string_view(argv[1]) == "--armed";
    if (armed_pass) {
        setenv("STARLIGHT_Q3_MMA_PREFILL", "1", 1);
        setenv("STARLIGHT_Q3_MMA_C128_VERIFY", "1", 1);
        std::cout << "[arm] STARLIGHT_Q3_MMA_C128_VERIFY=1 (candidate 256-thr BN128)\n";
        try {
            const int failures = c128_verify_conformance("Q3_A16_C128_VERIFY") +
                                 isolation_direction("Q3_A16_C128_VERIFY_ISOLATION");
            std::cout << (failures == 0 ? "OK" : "FAIL") << " Q3_A16_C128_VERIFY Linear\n";
            return failures == 0 ? 0 : 1;
        } catch (const std::exception& error) {
            std::cerr << "Q3_A16_C128_VERIFY Linear: " << error.what() << '\n';
            return 1;
        }
    }
    unsetenv("STARLIGHT_Q3_MMA_PREFILL");
    setenv("STARLIGHT_Q3_MMA_C128_VERIFY", "0", 1);
    unsetenv("STARLIGHT_Q3_MMA_C16_PAIR");
    std::cout << "[arm] STARLIGHT_Q3_MMA_C128_VERIFY=0 (SIMT interim fixture; master unset=served)\n";
    try {
        const int failures = c128_verify_conformance("Q3_A16_SIMT_CONTROL") +
                             isolation_direction("Q3_A16_SIMT_ISOLATION");
        std::cout << (failures == 0 ? "OK" : "FAIL") << " Q3_A16_SIMT_CONTROL Linear\n";
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "Q3_A16_SIMT_CONTROL Linear: " << error.what() << '\n';
        return 1;
    }
}
