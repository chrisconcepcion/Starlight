#include "core/tensor.h"
#include "targets/qwen3_6/impl/runtime/dflash2_lane_view.h"

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

using starlight::Tensor;
using starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule::dflash2_lane_features;

int main() {
    constexpr int rows = 25600, cols = 8, lanes = 2;
    std::vector<std::uint16_t> data(rows * cols * lanes, 0);
    Tensor whole(data.data(), starlight::DType::BF16, {rows, cols, lanes});
    whole.nb[0] = 2;
    whole.nb[1] = rows * 2;
    whole.nb[2] = rows * (cols * 2) * 2;
    whole.nb[3] = whole.nb[2] * lanes;
    if (whole.is_contiguous()) {
        std::cerr << "RED: the two-lane tap buffer must be non-contiguous as a whole\n";
        return 1;
    }
    for (int lane = 0; lane < lanes; ++lane) {
        Tensor one = dflash2_lane_features(whole, lane);
        if (!one.is_contiguous() || one.ne[2] != 1 || one.numel() != rows * cols) {
            std::cerr << "RED: lane " << lane << " was not a contiguous [rows, cols, 1] view\n";
            return 1;
        }
        if (one.data != reinterpret_cast<std::uint8_t*>(data.data()) + lane * whole.nb[2]) {
            std::cerr << "RED: lane " << lane << " points at the other lane's bytes\n";
            return 1;
        }
        Tensor flat = one.view({rows, cols});
        if (flat.data != one.data || flat.numel() != rows * cols) {
            std::cerr << "RED: lane " << lane << " did not flatten to the drafter's shape\n";
            return 1;
        }
    }
    bool refused = false;
    try { (void)dflash2_lane_features(whole, lanes); } catch (const std::out_of_range&) { refused = true; }
    if (!refused) {
        std::cerr << "RED: an out-of-range lane must be refused\n";
        return 1;
    }
    Tensor single(data.data(), starlight::DType::BF16, {rows, cols, 1});
    if (!dflash2_lane_features(single, 0).is_contiguous()) {
        std::cerr << "RED: the one-lane path changed\n";
        return 1;
    }
    std::cout << "DFlash2 lane-view cell: PASS (two lanes select their own contiguous tap plane)\n";
    return 0;
}
