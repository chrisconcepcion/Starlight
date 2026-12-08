#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kFeatureRows = 25600;

void assert_pending_features_finite(const uint16_t* data, size_t count, int rank = 0, int lane = 0) {
    size_t nonfinite = 0;
    for (size_t i = 0; i < count; ++i) {
        const uint16_t v = data[i];
        if ((v & 0x7F80) == 0x7F80) {
            ++nonfinite;
        }
    }
    if (nonfinite != 0) {
        throw std::runtime_error(
            "DFlash2 fuse contract violation: rank=" + std::to_string(rank) +
            " lane=" + std::to_string(lane) + " nonfinite=" + std::to_string(nonfinite) +
            "/" + std::to_string(count));
    }
}

}

int main() {
    std::cout << "[CONTRACT] Testing pending_features zero-non-finite fuse contract...\n";

    const int T = 6;
    const int lanes = 2;
    const size_t lane_elems = static_cast<size_t>(kFeatureRows) * static_cast<size_t>(T);
    const size_t total_elems = lane_elems * static_cast<size_t>(lanes);

    std::vector<uint16_t> finite_buf(total_elems);
    for (size_t i = 0; i < total_elems; ++i) {
        finite_buf[i] = (i % 3 == 0) ? 0x3F80 : ((i % 3 == 1) ? 0x3F00 : 0xBF00);
    }

    try {
        for (int b = 0; b < lanes; ++b) {
            assert_pending_features_finite(finite_buf.data() + b * lane_elems, lane_elems, 0, b);
        }
        std::cout << "[CONTRACT] PASS: Finite buffer validated with 0 non-finite elements.\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL [CONTRACT]: Positive control threw: " << e.what() << "\n";
        return 1;
    }

    std::vector<uint16_t> stale_buf = finite_buf;
    stale_buf[lane_elems + 42] = 0x7FFF;

    bool caught_nan = false;
    try {
        assert_pending_features_finite(stale_buf.data() + 1 * lane_elems, lane_elems, 0, 1);
    } catch (const std::runtime_error& e) {
        caught_nan = true;
        std::cout << "[CONTRACT] Confirmed: Stale arena 0x7FFF caught (" << e.what() << ").\n";
    }
    if (!caught_nan) {
        std::cerr << "FAIL [CONTRACT]: Stale arena 0x7FFF was NOT caught!\n";
        return 1;
    }

    std::vector<uint16_t> unwritten_buf = finite_buf;
    for (size_t i = 0; i < 4800; ++i) {
        unwritten_buf[i] = 0x7FFF;
    }

    bool caught_unwritten = false;
    try {
        assert_pending_features_finite(unwritten_buf.data(), lane_elems, 0, 0);
    } catch (const std::runtime_error& e) {
        caught_unwritten = true;
        std::cout << "[CONTRACT] Confirmed: 4800 unwritten rows caught (" << e.what() << ").\n";
    }
    if (!caught_unwritten) {
        std::cerr << "FAIL [CONTRACT]: 4800 unwritten rows were NOT caught!\n";
        return 1;
    }

    std::cout << "[CONTRACT] All unit contract tests PASSED.\n";
    return 0;
}
