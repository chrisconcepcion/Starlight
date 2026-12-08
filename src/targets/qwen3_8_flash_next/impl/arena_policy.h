#pragma once

#include <cstddef>

namespace starlight::flash_next {

enum class ArenaGrow { Grow, Wait };

struct ArenaGrowInputs {
    std::size_t chunk_bytes = 0;
    std::size_t mem_free = 0;
    std::size_t mem_available = 0;
    std::size_t floor_available = 0;
    std::size_t free_reserve = 0;
    std::size_t bytes_grown = 0;
    std::size_t min_pool_bytes = 0;
    std::size_t pool_free_reserve = 0;
    std::size_t pool_floor_available = 0;
};

constexpr std::size_t kPoolFreeReserveDefault = std::size_t(384) << 20;
constexpr std::size_t kPoolFloorAvailableDefault = std::size_t(4) << 30;
constexpr std::size_t kPoolDefaultBytes = std::size_t(256) << 20;

inline bool leaves_at_least(std::size_t have, std::size_t chunk, std::size_t keep) { return have >= chunk && have - chunk >= keep; }

inline bool arena_filling_pool(const ArenaGrowInputs& in) { return in.min_pool_bytes != 0 && in.bytes_grown < in.min_pool_bytes; }

inline std::size_t arena_reserve_for(const ArenaGrowInputs& in) {
#if defined(FLASH_ARENA_FALSIFIER_NO_POOL)
    return in.free_reserve;
#elif defined(FLASH_ARENA_FALSIFIER_POOL_FOREVER)
    return in.pool_free_reserve < in.free_reserve ? in.pool_free_reserve : in.free_reserve;
#else
    return arena_filling_pool(in) ? (in.pool_free_reserve < in.free_reserve ? in.pool_free_reserve : in.free_reserve) : in.free_reserve;
#endif
}

inline std::size_t arena_floor_for(const ArenaGrowInputs& in) {
#if defined(FLASH_ARENA_FALSIFIER_NO_POOL)
    return in.floor_available;
#elif defined(FLASH_ARENA_FALSIFIER_POOL_FOREVER)
    return in.pool_floor_available < in.floor_available ? in.pool_floor_available : in.floor_available;
#else
    return arena_filling_pool(in) ? (in.pool_floor_available < in.floor_available ? in.pool_floor_available : in.floor_available) : in.floor_available;
#endif
}

inline ArenaGrow arena_grow_decision(const ArenaGrowInputs& in) {
    if (arena_floor_for(in) && !leaves_at_least(in.mem_available, in.chunk_bytes, arena_floor_for(in))) return ArenaGrow::Wait;
#ifndef FLASH_ARENA_FALSIFIER_AVAILABLE_ONLY
    if (!leaves_at_least(in.mem_free, in.chunk_bytes, arena_reserve_for(in))) return ArenaGrow::Wait;
#endif
    return ArenaGrow::Grow;
}

}
