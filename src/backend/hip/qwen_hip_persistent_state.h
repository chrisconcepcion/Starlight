#pragma once

#include <cstdint>

namespace starlight::backend::hip::qwen {

struct QwenHipPersistentLayerState {
    bool full_attention = false;
    int device = -1;

    std::uint16_t* conv = nullptr;
    float* recurrent = nullptr;

    std::uint16_t* k_page = nullptr;
    std::uint16_t* v_page = nullptr;
    std::int32_t* block_table = nullptr;
};

}
