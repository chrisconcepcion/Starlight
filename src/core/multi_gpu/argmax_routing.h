#pragma once

#include <stdexcept>
#include <string>

namespace starlight::multi_gpu {

enum class ArgmaxRoute { Refuse, Ring, Rccl };

inline ArgmaxRoute argmax_route(int world, bool ring_present, bool r1_ready) {
    if (world < 2) {
        return ArgmaxRoute::Refuse;
    }
    if (ring_present) {
        return ArgmaxRoute::Ring;
    }
    if (r1_ready) {
        return ArgmaxRoute::Rccl;
    }
    return ArgmaxRoute::Refuse;
}


inline void require_argmax_transport(int world, bool has_transport) {
    if (has_transport) {
        return;
    }
    throw std::runtime_error(
        "TpGroup::allreduce_argmax: no argmax transport at world=" + std::to_string(world) +
        " (the one-shot argmax ring is built at world==2 only). Refusing rather than returning"
        " without writing out_token — an unwritten token tensor is served as a real token with"
        " zero faults and zero diagnostics. The world>2 arm lands as R1 (RCCL allgather/reduce +"
        " local argmax) with 's transport decision; until then this is a CAPABILITY"
        " refusal, not a failure, and not a capacity verdict.");
}

}
