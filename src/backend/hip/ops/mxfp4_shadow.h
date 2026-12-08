#pragma once

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace starlight::ops::detail {

struct Mxfp4Shadow {
    const std::uint8_t* ws = nullptr;
    const std::uint8_t* wref = nullptr;
    int n = 0;
    int k = 0;
    bool ws_from_plane = false;
    bool ws_per32 = false;
};

inline std::unordered_map<const void*, Mxfp4Shadow>& mxfp4_shadow_map() {
    static std::unordered_map<const void*, Mxfp4Shadow> m;
    return m;
}

inline void mxfp4_shadow_put(const void* key, const Mxfp4Shadow& s) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    mxfp4_shadow_map()[key] = s;
}

inline int mxfp4_shadow_per32(const Mxfp4Shadow* sh) {
    return sh != nullptr && sh->ws_per32 ? 1 : 0;
}

inline const Mxfp4Shadow* mxfp4_shadow_get(const void* key) {
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    auto& m = mxfp4_shadow_map();
    auto it = m.find(key);
    return it == m.end() ? nullptr : &it->second;
}

}
