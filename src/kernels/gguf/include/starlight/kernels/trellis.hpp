#pragma once

#include <cstddef>
#include <cstdint>

namespace starlight::kernels {

bool trellis_type(int ggml_type) noexcept;
void trellis_set_rotation(int block, const int* widths, const float* const* signs, int n_widths);
void trellis_rotate_rows(const float* x, float* y, int64_t rows, int64_t width, void* stream);
void trellis_rotate_rows_h16(const float* x, std::uint16_t* y, int64_t rows, int64_t width, void* stream);

}
