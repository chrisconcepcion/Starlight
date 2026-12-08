#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace starlight::multi_gpu {

inline void require_gather_capacity(int world, std::size_t per_rank_elements,
                                    std::size_t out_capacity) {
    if (world < 1) {
        throw std::invalid_argument("allgather: world=" + std::to_string(world) +
                                    " is not a rank count");
    }
    const std::size_t need = per_rank_elements * static_cast<std::size_t>(world);
    if (need <= out_capacity) {
        return;
    }
    throw std::out_of_range(
        "TpGroup::allgather_local_bf16: destination too small at world=" + std::to_string(world) +
        " — sendcount=" + std::to_string(per_rank_elements) + " x world = " + std::to_string(need) +
        " elements, buffer holds " + std::to_string(out_capacity) + " (short by " +
        std::to_string(need - out_capacity) + " elements = " +
        std::to_string((need - out_capacity) * 2 / 1024) +
        " KiB at bf16). REFUSING rather than writing past the buffer: a successful-looking allgather"
        " that overruns its destination silently corrupts this rank's staging arena. The real repair"
        " derives shard and gather sizes from the world (A-4 Class-2); until then this is a"
        " CAPABILITY refusal, not a capacity verdict.");
}

}
