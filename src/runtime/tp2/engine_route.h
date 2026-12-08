#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace starlight::runtime::tp2 {

constexpr bool wants_tensor_parallel(std::size_t device_count) noexcept {
    return device_count >= 2;
}

inline std::size_t checked_served_world(std::size_t asked, std::size_t served) {
    if (asked == 0) {
        throw std::invalid_argument("TP4 FACTORY GUARD: device count is 0 — a request must name at"
                                    " least one device; refusing to guess a device on the user's"
                                    " behalf");
    }
    if (asked >= 2 && served < asked) {
        throw std::logic_error("TP4 FACTORY GUARD: request names " + std::to_string(asked) +
                               " devices but the chosen route serves world=" + std::to_string(served) +
                               "; refusing to silently downgrade a multi-device geometry");
    }
    return served;
}

}
