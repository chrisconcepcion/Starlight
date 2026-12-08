#pragma once

#include <cstddef>
#include <cstdint>

namespace starlight::gpu {

enum class Backend {
    Cuda,
    Hip
};

struct DeviceInfo {
    int id = 0;
    Backend backend{};
    const char* arch = nullptr;
    int warp_size = 0;
    std::size_t total_vram = 0;
};

}
