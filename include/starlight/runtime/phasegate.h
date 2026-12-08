#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace starlight::runtime {

inline std::uint64_t fnv64(const void* data, std::size_t bytes, std::uint64_t h = 0xcbf29ce484222325ULL) {
    if (data == nullptr || bytes == 0) return h;
    const auto* p = static_cast<const std::uint8_t*>(data);
    for (std::size_t i = 0; i < bytes; ++i) {
        h ^= p[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

}

#define STARLIGHT_PHASEGATE(step, phase, rank, data_ptr, bytes, extra_fmt, ...) \
    do { \
        static const bool s_pg_active = (std::getenv("STARLIGHT_D2_PHASEGATE") != nullptr); \
        if (s_pg_active) { \
            const std::uint64_t _h = ::starlight::runtime::fnv64((data_ptr), (bytes)); \
            char _extra_buf[256]; \
            std::snprintf(_extra_buf, sizeof(_extra_buf), extra_fmt, ##__VA_ARGS__); \
            std::fprintf(stderr, "PG step=%d phase=%s rank=%d h=%016llx extra=%s\n", \
                         static_cast<int>(step), (phase), static_cast<int>(rank), \
                         static_cast<unsigned long long>(_h), _extra_buf); \
            std::fflush(stderr); \
        } \
    } while (0)
