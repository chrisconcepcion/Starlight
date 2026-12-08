#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace starlight::flash_next {

inline constexpr int kCkptSpacingDefault = 16384;
inline constexpr int kCkptRecentDefault = 6;

inline std::vector<bool> thin_checkpoints(const std::vector<int>& pos, int spacing, int recent) {
    const std::size_t n = pos.size();
    std::vector<bool> keep(n, true);
    if (spacing <= 0 || n < 3) return keep;
    const std::size_t newest = static_cast<std::size_t>(std::max(1, recent));
    if (n <= newest) return keep;
    const std::size_t old_n = n - newest;
#if defined(CKPT_THIN_FALSIFIER_KEEP_ALL)
    (void)old_n;
    return keep;
#elif defined(CKPT_THIN_FALSIFIER_NEWEST_ONLY)
    for (std::size_t i = 0; i < old_n; ++i) keep[i] = false;
    return keep;
#else
    int prev = 0;
    for (std::size_t i = 0; i < old_n; ++i) {
        if (pos[i + 1] - prev <= spacing) {
            keep[i] = false;
        } else {
            prev = pos[i];
        }
    }
    return keep;
#endif
}

}
