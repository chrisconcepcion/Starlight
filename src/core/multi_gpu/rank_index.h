#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace starlight {
namespace multi_gpu {

inline std::size_t checked_rank_index(int rank, std::size_t world) {
    if (rank < 0) {
        throw std::out_of_range("rank index is NEGATIVE: rank=" + std::to_string(rank) +
                                " world=" + std::to_string(world) +
                                " (signed/unsigned at the call site, not an off-by-one)");
    }
    if (static_cast<std::size_t>(rank) >= world) {
        throw std::out_of_range(
            "rank " + std::to_string(rank) + " is out of range for a world of " +
            std::to_string(world) + " rank(s). REFUSING rather than wrapping or aliasing: the"
            " pre-A-4 selector returned rank 1's state for any r>=1, which would drive one"
            " device from two ranks — wrong numbers with zero diagnostics.");
    }
    return static_cast<std::size_t>(rank);
}

}
}
