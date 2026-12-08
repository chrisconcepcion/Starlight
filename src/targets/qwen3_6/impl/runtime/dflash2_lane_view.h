#pragma once
#include "core/tensor.h"
#include <stdexcept>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {

inline Tensor dflash2_lane_features(const Tensor& features, int lane) {
    if (features.ne[2] == 1) { return features; }
    if (lane < 0 || lane >= features.ne[2]) {
        throw std::out_of_range("DFlash2 prefill feature lane is out of range");
    }
    return features.slice(2, lane, 1);
}

}
