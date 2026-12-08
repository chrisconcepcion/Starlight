#pragma once

#include <cstdint>
#include <map>
#include <vector>

namespace starlight::flash_next::trellis {

void trellis_host_set_rotation(int block, const int* widths, const float* const* signs, int n_widths);
const float* trellis_host_signs(int width) noexcept;
int trellis_host_block() noexcept;

void trellis_hadamard_rotate(float* x, int n, int block, const float* signs);

}
