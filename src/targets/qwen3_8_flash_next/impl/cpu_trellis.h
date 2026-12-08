#pragma once

#include <cstddef>
#include <cstdint>

namespace starlight::flash_next::trellis {

inline constexpr int kGgmlTq2T = 144;

void trellis_host_set_rotation(int block, const int* widths, const float* const* signs, int n_widths);

bool trellis_expert_supported(int gu_type, int d_type, int D, int FF) noexcept;

void trellis_expert_one(int gu_type, int d_type, int D, int FF, const std::uint8_t* gate, const std::uint8_t* up,
                        const std::uint8_t* down, const float* x_unrotated, float* y_out);


const char* trellis_cpu_isa_name() noexcept;

}
