#pragma once

#include <cstdint>

namespace starlight::kernels::detail {

struct TrellisRotation {
    int block = 0;
    const float* signs_640 = nullptr;
    const float* signs_2560 = nullptr;
};

const TrellisRotation& trellis_rotation() noexcept;
void trellis_drop_card_signs(int card) noexcept;
void trellis_hadamard_rows(float* x, float* y, int64_t rows, int64_t width, const float* signs, void* stream);

}
