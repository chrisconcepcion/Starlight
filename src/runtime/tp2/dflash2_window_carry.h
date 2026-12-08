#pragma once

#include "core/cyclic_kv_cache.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace starlight::runtime::tp2 {

[[nodiscard]] inline bool dflash2_window_carry_enabled() {
    static const bool value = [] {
        const char* v = std::getenv("STARLIGHT_D2_WINDOW_CARRY");
        return v == nullptr || v[0] != '0';
    }();
    return value;
}

[[nodiscard]] inline int dflash2_window_trace_level() {
    static const int value = [] {
        const char* v = std::getenv("STARLIGHT_D2_WINDOW_TRACE");
        return (v == nullptr || v[0] == '\0') ? 0 : std::atoi(v);
    }();
    return value;
}

[[nodiscard]] inline std::uint64_t dflash2_prefix_hash(const std::int32_t* tokens, std::size_t count) {
    std::uint64_t h = 1469598103934665603ULL;
    for (std::size_t i = 0; i < count; ++i) {
        const auto t = static_cast<std::uint32_t>(tokens[i]);
        for (int byte = 0; byte < 4; ++byte) {
            h ^= static_cast<std::uint64_t>((t >> (8 * byte)) & 0xFFU);
            h *= 1099511628211ULL;
        }
    }
    return h;
}

struct Dflash2WindowCarry {
    std::vector<std::byte> slab;
    std::int32_t frontier   = -1;
    std::int32_t lo         = 0;
    std::uint64_t prefix_hash = 0;

    [[nodiscard]] bool has_image() const noexcept { return frontier > 0 && !slab.empty(); }
    void clear() noexcept {
        slab.clear();
        frontier    = -1;
        lo          = 0;
        prefix_hash = 0;
    }
};

[[nodiscard]] constexpr std::int64_t dflash2_first_valid_column(std::int64_t base,
                                                                std::int64_t carried_lo) noexcept {
    return carried_lo >= 0 ? std::min(carried_lo, base) : base;
}

[[nodiscard]] constexpr std::int64_t dflash2_pool_floor_at(std::int64_t at, std::int64_t window,
                                                           std::int64_t first_valid) noexcept {
    return std::max(first_valid, at > window ? at - window : std::int64_t{0});
}

[[nodiscard]] constexpr std::int64_t dflash2_snapshot_lo(std::int64_t frontier, std::int64_t window,
                                                         std::int64_t first_valid) noexcept {
    return dflash2_pool_floor_at(frontier, window, first_valid);
}

[[nodiscard]] inline bool dflash2_carry_applies(const Dflash2WindowCarry& carry, std::int64_t base,
                                                std::int64_t plen, std::int64_t window,
                                                std::uint64_t prefix_hash) noexcept {
    return carry.has_image() && carry.frontier == base && carry.prefix_hash == prefix_hash &&
           carry.lo >= 0 && carry.lo < base && base < plen && plen - window < base;
}

[[nodiscard]] inline bool dflash2_full_hit_carry_applies(const Dflash2WindowCarry& carry, std::int64_t base, std::int64_t plen,
                                                         std::uint64_t prefix_hash) noexcept {
    return carry.has_image() && base == plen && carry.frontier == base && carry.prefix_hash == prefix_hash && carry.lo >= 0 && carry.lo < base;
}

[[nodiscard]] inline std::int64_t dflash2_full_hit_pool_floor(const Dflash2WindowCarry& carry, bool image_written_back, std::int64_t plen) noexcept {
    return (image_written_back && carry.has_image() && carry.lo >= 0 && carry.lo < plen) ? carry.lo : plen;
}

struct Dflash2RingGeometry {
    std::int32_t layers   = 0;
    std::int32_t capacity = 0;
    std::int32_t padded   = 0;
    std::int32_t kv_heads = 0;
    std::int32_t head_dim = 0;

    [[nodiscard]] static Dflash2RingGeometry of(const CyclicKVCache& cache) noexcept {
        return {static_cast<std::int32_t>(cache.layer_count()),
                static_cast<std::int32_t>(cache.capacity()),
                static_cast<std::int32_t>(cache.padded_capacity()), cache.num_kv_heads(),
                cache.head_dim()};
    }
    [[nodiscard]] std::size_t plane_bytes() const noexcept {
        return static_cast<std::size_t>(head_dim) * static_cast<std::size_t>(padded) *
               static_cast<std::size_t>(kv_heads) * 2U;
    }
    [[nodiscard]] std::size_t image_bytes() const noexcept {
        return plane_bytes() * static_cast<std::size_t>(layers) * 2U;
    }
};

[[nodiscard]] inline std::uint64_t dflash2_window_hash(const std::byte* image,
                                                       const Dflash2RingGeometry& g,
                                                       std::int64_t lo, std::int64_t hi) {
    std::uint64_t h = 1469598103934665603ULL;
    const std::size_t row_bytes = static_cast<std::size_t>(g.head_dim) * 2U;
    for (std::int32_t plane = 0; plane < g.layers * 2; ++plane) {
        const std::byte* base = image + static_cast<std::size_t>(plane) * g.plane_bytes();
        for (std::int64_t p = lo; p < hi; ++p) {
            const auto slot = static_cast<std::size_t>(p % g.capacity);
            for (std::int32_t head = 0; head < g.kv_heads; ++head) {
                const std::byte* src =
                    base + row_bytes * (slot + static_cast<std::size_t>(g.padded) *
                                                   static_cast<std::size_t>(head));
                for (std::size_t i = 0; i < row_bytes; ++i) {
                    h ^= static_cast<std::uint64_t>(static_cast<std::uint8_t>(src[i]));
                    h *= 1099511628211ULL;
                }
            }
        }
    }
    return h;
}

inline void dflash2_window_trace(const char* engine, int lane, std::int64_t plen, bool restored,
                                 bool carried, std::int64_t carry_lo, std::int64_t pool_floor,
                                 std::int64_t lo, std::int64_t hi, std::int64_t window,
                                 const CyclicKVCache* cache, GpuStream stream) {
    const int level = dflash2_window_trace_level();
    if (level <= 0) { return; }
    char hash[24] = "none";
    if (level >= 2 && cache != nullptr && hi > lo) {
        std::vector<std::byte> image(cache->lane_state_bytes());
        cache->copy_lane_to_host(lane, image.data(), image.size(), stream);
        std::snprintf(hash, sizeof(hash), "%016llx",
                      static_cast<unsigned long long>(
                          dflash2_window_hash(image.data(), Dflash2RingGeometry::of(*cache), lo, hi)));
    }
    std::fprintf(stderr,
                 "[D2-WINDOW] engine=%s lane=%d plen=%lld restored=%d carried=%d carry_lo=%lld "
                 "floor=%lld lo=%lld hi=%lld cols=%lld window=%lld hash=%s\n",
                 engine, lane, static_cast<long long>(plen), restored ? 1 : 0, carried ? 1 : 0,
                 static_cast<long long>(carry_lo), static_cast<long long>(pool_floor),
                 static_cast<long long>(lo), static_cast<long long>(hi),
                 static_cast<long long>(std::max<std::int64_t>(hi - lo, 0)),
                 static_cast<long long>(window), hash);
    std::fflush(stderr);
}

}
