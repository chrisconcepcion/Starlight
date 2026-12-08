#pragma once

#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace starlight::hip_backend::ops {

inline int q4_dot4_mode() {
    const char* v = std::getenv("STARLIGHT_HIP_Q4_DOT4");
    return v != nullptr ? (v[0] == '2' ? 2 : (v[0] == '1' ? 1 : 0)) : 0;
}

inline std::mutex g_rotated_weights_mutex;
inline std::map<std::uintptr_t, std::uintptr_t> g_rotated_weights;

inline void q4_dot4_tag_weight_range(const void* qdata, std::size_t bytes, bool rotated) {
    if (qdata == nullptr || bytes == 0) { return; }
    const auto begin = reinterpret_cast<std::uintptr_t>(qdata);
    if (bytes > std::numeric_limits<std::uintptr_t>::max() - begin) {
        throw std::overflow_error("Q4 transform interval overflow");
    }
    const auto end = begin + bytes;
    std::lock_guard<std::mutex> guard(g_rotated_weights_mutex);
    auto it = g_rotated_weights.upper_bound(begin);
    if (it != g_rotated_weights.begin()) { --it; }
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> remainder;
    while (it != g_rotated_weights.end() && it->first < end) {
        if (it->second <= begin) { ++it; continue; }
        if (it->first < begin) { remainder.emplace_back(it->first, begin); }
        if (it->second > end) { remainder.emplace_back(end, it->second); }
        it = g_rotated_weights.erase(it);
    }
    for (const auto& [lo, hi] : remainder) { g_rotated_weights[lo] = hi; }
    if (rotated) { g_rotated_weights[begin] = end; }
}

inline void q4_dot4_tag_weight(const void* qdata, bool rotated) {
    q4_dot4_tag_weight_range(qdata, 1, rotated);
}

inline bool q4_dot4_weight_rotated(const void* qdata) {
    const auto address = reinterpret_cast<std::uintptr_t>(qdata);
    std::lock_guard<std::mutex> guard(g_rotated_weights_mutex);
    auto it = g_rotated_weights.upper_bound(address);
    if (it == g_rotated_weights.begin()) { return false; }
    --it;
    return it->second > address;
}

inline int q4_dot4_mode(const void* qdata) {
    const int mode = q4_dot4_mode();
    return mode != 0 && q4_dot4_weight_rotated(qdata) ? mode : 0;
}

}
