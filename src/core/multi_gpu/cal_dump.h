#pragma once
#include <cstddef>

namespace starlight::cal {

inline void (*g_cal_dump)(int global_layer, const void* bf16_data, std::size_t n_bf16) = nullptr;

}
