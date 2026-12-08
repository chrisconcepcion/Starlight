#pragma once

#include <cstddef>

namespace starlight::multi_gpu {

struct L2PrefetchSegment {
    const void* ptr;
    std::size_t bytes;
};

inline constexpr int kMaxL2PrefetchSegments = 4;

inline constexpr long kDefaultL2PrefetchKb = 16384;

}
