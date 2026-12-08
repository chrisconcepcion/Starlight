#pragma once

#include <cstddef>
#include <cstring>

namespace starlight::flash_next {

constexpr std::size_t kZeroCopySpareBytes = std::size_t(6) << 30;

inline bool zerocopy_registration_allowed(std::size_t avail, std::size_t registered, bool forced, std::size_t spare = kZeroCopySpareBytes) {
#if defined(FLASH_ZEROCOPY_FALSIFIER_ALWAYS)
    (void)avail; (void)registered; (void)forced; (void)spare;
    return true;
#else
    if (forced) return true;
    if (avail == 0) return true;
    return avail >= registered + spare;
#endif
}

constexpr std::size_t kZeroCopyCgroupFloorBytes = std::size_t(2) << 30;

inline double cgroup_unreclaimable_from_stat(const char* text) {
    if (!text) return 0.0;
    double anon = 0.0, kernel = 0.0, shmem = 0.0, unevictable = 0.0;
    const char* p = text;
    while (*p) {
        const char* eol = p;
        while (*eol && *eol != '\n') ++eol;
        const char* sp = p;
        while (sp < eol && *sp != ' ') ++sp;
        if (sp < eol) {
            const std::size_t klen = static_cast<std::size_t>(sp - p);
            double v = 0.0;
            bool digits = false;
            for (const char* q = sp + 1; q < eol && *q >= '0' && *q <= '9'; ++q) {
                v = v * 10.0 + static_cast<double>(*q - '0');
                digits = true;
            }
            if (digits) {
                if (klen == 4 && !std::strncmp(p, "anon", 4)) anon = v;
                else if (klen == 6 && !std::strncmp(p, "kernel", 6)) kernel = v;
                else if (klen == 5 && !std::strncmp(p, "shmem", 5)) shmem = v;
                else if (klen == 11 && !std::strncmp(p, "unevictable", 11)) unevictable = v;
            }
        }
        p = *eol ? eol + 1 : eol;
    }
    const double plain = anon + kernel + shmem, locked = unevictable + kernel;
    return plain > locked ? plain : locked;
}

inline bool zerocopy_cgroup_allows(double headroom, std::size_t cold, std::size_t floor = kZeroCopyCgroupFloorBytes) {
#if defined(FLASH_ZEROCOPY_FALSIFIER_ALWAYS)
    (void)headroom; (void)cold; (void)floor;
    return true;
#else
    if (headroom < 0.0) return true;
    return headroom >= static_cast<double>(cold) + static_cast<double>(floor);
#endif
}

}
