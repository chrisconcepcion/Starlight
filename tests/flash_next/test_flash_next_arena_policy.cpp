#include <cstdint>
#include <cstdio>
#include <string>

#include "arena_policy.h"

using starlight::flash_next::ArenaGrow;
using starlight::flash_next::ArenaGrowInputs;
using starlight::flash_next::arena_grow_decision;

namespace {

int failures = 0;
void check(const std::string& name, bool ok) {
    std::printf("  %s  %s\n", ok ? "PASS" : "FAIL", name.c_str());
    if (!ok) ++failures;
}

constexpr std::size_t kMiB = std::size_t(1) << 20, kGiB = std::size_t(1) << 30;
constexpr std::size_t kChunk = 128 * kMiB;
constexpr std::size_t kFloor = 8 * kGiB;
constexpr std::size_t kReserve = 4 * kGiB;

constexpr std::size_t kPool = 2 * kChunk;
constexpr std::size_t kPoolReserve = starlight::flash_next::kPoolFreeReserveDefault;
constexpr std::size_t kPoolFloor = starlight::flash_next::kPoolFloorAvailableDefault;
constexpr std::size_t kAutoFloor = 32 * kGiB;

ArenaGrowInputs at(std::size_t mem_free, std::size_t mem_avail, std::size_t floor = kFloor, std::size_t reserve = kReserve,
                   std::size_t grown = 0, std::size_t pool = 0, std::size_t pool_reserve = 0, std::size_t pool_floor = kPoolFloor) {
    ArenaGrowInputs in;
    in.chunk_bytes = kChunk;
    in.mem_free = mem_free;
    in.mem_available = mem_avail;
    in.floor_available = floor;
    in.free_reserve = reserve;
    in.bytes_grown = grown;
    in.min_pool_bytes = pool;
    in.pool_free_reserve = pool_reserve;
    in.pool_floor_available = pool_floor;
    return in;
}

struct Run {
    std::size_t grown = 0;
    std::size_t min_free = 0;
};
Run grow_until_wait(std::size_t mem_free, std::size_t mem_avail, std::size_t budget) {
    Run r;
    r.min_free = mem_free;
    while (r.grown + kChunk <= budget) {
        if (arena_grow_decision(at(mem_free, mem_avail)) == ArenaGrow::Wait) break;
        r.grown += kChunk;
        mem_free -= kChunk;
        mem_avail -= kChunk;
        if (mem_free < r.min_free) r.min_free = mem_free;
    }
    return r;
}

Run grow_with_pool(std::size_t mem_free, std::size_t mem_avail, std::size_t budget, std::size_t pool, std::size_t pool_reserve = kPoolReserve, std::size_t floor = kFloor) {
    Run r;
    r.min_free = mem_free;
    while (r.grown + kChunk <= budget) {
        if (arena_grow_decision(at(mem_free, mem_avail, floor, kReserve, r.grown, pool, pool_reserve)) == ArenaGrow::Wait) break;
        r.grown += kChunk;
        mem_free -= kChunk;
        mem_avail -= kChunk;
        if (mem_free < r.min_free) r.min_free = mem_free;
    }
    return r;
}

}

int main() {
    {
        const Run a8 = grow_until_wait(std::size_t(12.8 * double(kGiB)), std::size_t(53.9 * double(kGiB)), 8 * kGiB);
        check("arena8 from 12.8 GiB MemFree (measured, zero reclaim): the whole 8 GiB is granted", a8.grown == 8 * kGiB);
        check("arena8 ends with MemFree >= the reserve (measured end: 4.8 GiB)", a8.min_free >= kReserve);
    }
    {
        const Run a12 = grow_until_wait(std::size_t(10.9 * double(kGiB)), std::size_t(53.6 * double(kGiB)), 12 * kGiB);
        check("arena12 from 10.9 GiB MemFree (measured: drove it to 0.6 GiB, 20-32 % PSI stall): growth never takes MemFree below the reserve", a12.min_free >= kReserve);
        check("arena12 from 10.9 GiB MemFree: it still uses what is free above the reserve (>= 6.5 GiB, not a timid refusal)", a12.grown >= std::size_t(6.5 * double(kGiB)));
        check("arena12 from 10.9 GiB MemFree: it does NOT reach its 12 GiB target on this box", a12.grown < 12 * kGiB);
    }
    check("MemAvailable 54 GiB (page cache) but MemFree 3 GiB: wait, do not reclaim", arena_grow_decision(at(3 * kGiB, 54 * kGiB)) == ArenaGrow::Wait);
    check("MemAvailable 54 GiB but MemFree 0.6 GiB (the measured low point): wait", arena_grow_decision(at(std::size_t(0.6 * double(kGiB)), 54 * kGiB)) == ArenaGrow::Wait);
    check("MemFree plentiful but MemAvailable at the floor: wait (the explicit-size floor still holds)", arena_grow_decision(at(30 * kGiB, kFloor + kChunk - 1)) == ArenaGrow::Wait);
    check("MemAvailable exactly floor + chunk and MemFree plentiful: grow", arena_grow_decision(at(30 * kGiB, kFloor + kChunk)) == ArenaGrow::Grow);
    check("MemFree exactly reserve + chunk: grow", arena_grow_decision(at(kReserve + kChunk, 54 * kGiB)) == ArenaGrow::Grow);
    check("MemFree one byte short of reserve + chunk: wait", arena_grow_decision(at(kReserve + kChunk - 1, 54 * kGiB)) == ArenaGrow::Wait);
    check("MemFree smaller than the chunk itself: wait", arena_grow_decision(at(kChunk - 1, 54 * kGiB, 0, 0)) == ArenaGrow::Wait);
    check("floor 0 and reserve 0 disable both rules: grow", arena_grow_decision(at(kChunk, kChunk, 0, 0)) == ArenaGrow::Grow);
    check("after a wait, memory freed by another process (MemFree 3 -> 9 GiB) is taken", arena_grow_decision(at(3 * kGiB, 54 * kGiB)) == ArenaGrow::Wait && arena_grow_decision(at(9 * kGiB, 54 * kGiB)) == ArenaGrow::Grow);
    check("reserve near SIZE_MAX does not wrap around into a grant", arena_grow_decision(at(30 * kGiB, 54 * kGiB, kFloor, SIZE_MAX - 10)) == ArenaGrow::Wait);
    check("floor near SIZE_MAX does not wrap around into a grant", arena_grow_decision(at(30 * kGiB, 54 * kGiB, SIZE_MAX - 10, kReserve)) == ArenaGrow::Wait);

    for (const double gib : {2.0, 3.4, 3.7, 0.9}) {
        const Run p = grow_with_pool(std::size_t(gib * double(kGiB)), std::size_t(54.0 * double(kGiB)), 8 * kGiB, kPool);
        char name[200];
        std::snprintf(name, sizeof name, "pool: from %.1f GiB MemFree (a measured launch that grew nothing before R22) the whole %zu MiB pool is granted, not one chunk more", gib, kPool / kMiB);
        check(name, p.grown == kPool);
        std::snprintf(name, sizeof name, "pool: from %.1f GiB MemFree the pool never takes MemFree below its own reserve (%zu MiB)", gib, kPoolReserve / kMiB);
        check(name, p.min_free >= kPoolReserve);
    }
    {
        const Run tight = grow_with_pool(kPoolReserve + kChunk + kChunk - 1, 54 * kGiB, 8 * kGiB, kPool);
        check("pool: a box with room for exactly one chunk above the pool reserve gets one chunk (a partial pool, never a stall) and the grower waits", tight.grown == kChunk);
    }
    check("pool: MemFree exactly pool reserve + chunk with an empty arena: grow", arena_grow_decision(at(kPoolReserve + kChunk, 54 * kGiB, kFloor, kReserve, 0, kPool, kPoolReserve)) == ArenaGrow::Grow);
    check("pool: MemFree one byte short of pool reserve + chunk with an empty arena: wait", arena_grow_decision(at(kPoolReserve + kChunk - 1, 54 * kGiB, kFloor, kReserve, 0, kPool, kPoolReserve)) == ArenaGrow::Wait);
    check("pool: the pool reserve is above the kernel's own high watermark (195 MiB, /proc/zoneinfo on this box): kswapd is never woken by pool growth", kPoolReserve >= std::size_t(195) * kMiB);
    check("pool full (bytes_grown == pool): the normal 4 GiB reserve applies again, MemFree 3.7 GiB waits", arena_grow_decision(at(std::size_t(3.7 * double(kGiB)), 54 * kGiB, kFloor, kReserve, kPool, kPool, kPoolReserve)) == ArenaGrow::Wait);
    check("pool full: plentiful MemFree still grows past the pool (the arena is not capped at the pool)", arena_grow_decision(at(12 * kGiB, 54 * kGiB, kFloor, kReserve, kPool, kPool, kPoolReserve)) == ArenaGrow::Grow);
    {
        const Run a12 = grow_with_pool(std::size_t(10.9 * double(kGiB)), std::size_t(53.6 * double(kGiB)), 12 * kGiB, kPool);
        check("arena12 from 10.9 GiB MemFree WITH a pool (the measured R18 stall start): growth still stops at the 4 GiB reserve, MemFree never below it", a12.min_free >= kReserve);
        check("arena12 from 10.9 GiB MemFree WITH a pool: it still uses what is free above the reserve (>= 6.5 GiB) and does not reach 12 GiB", a12.grown >= std::size_t(6.5 * double(kGiB)) && a12.grown < 12 * kGiB);
    }
    {
        const Run tightbox = grow_with_pool(2 * kGiB, 20 * kGiB, 12 * kGiB, kPool, kPoolReserve, kAutoFloor);
        check("pool: MemAvailable 20 GiB (under the auto arena's 32 GiB floor) and MemFree 2 GiB: the pool is still granted, nothing beyond it", tightbox.grown == kPool);
    }
    check("pool: MemAvailable one byte short of pool floor + chunk: wait (a live reading, not a refusal)", arena_grow_decision(at(30 * kGiB, kPoolFloor + kChunk - 1, kAutoFloor, kReserve, 0, kPool, kPoolReserve)) == ArenaGrow::Wait);
    check("pool full: the auto 32 GiB floor applies again, MemAvailable 20 GiB waits even with plentiful MemFree", arena_grow_decision(at(30 * kGiB, 20 * kGiB, kAutoFloor, kReserve, kPool, kPool, kPoolReserve)) == ArenaGrow::Wait);
    check("pool: a pool floor larger than the normal floor is clamped, never stricter (explicit floor 0 stays 0)", arena_grow_decision(at(2 * kGiB, kChunk, 0, kReserve, 0, kPool, kPoolReserve)) == ArenaGrow::Grow);

    check("pool: MemFree plentiful but MemAvailable one byte short of pool floor + chunk: wait (the pool's own floor still holds)", arena_grow_decision(at(30 * kGiB, kPoolFloor + kChunk - 1, kFloor, kReserve, 0, kPool, kPoolReserve)) == ArenaGrow::Wait);
    check("pool: MemAvailable exactly pool floor + chunk with MemFree plentiful: grow", arena_grow_decision(at(30 * kGiB, kPoolFloor + kChunk, kFloor, kReserve, 0, kPool, kPoolReserve)) == ArenaGrow::Grow);
    check("pool: a pool reserve larger than the normal reserve is clamped, never stricter (reserve 0 = grow into reclaim stays 0)", arena_grow_decision(at(kChunk, kChunk, 0, 0, 0, kPool, kPoolReserve)) == ArenaGrow::Grow);
    check("no pool configured (min_pool_bytes 0): exactly the R18 rule, MemFree 2.0 GiB waits", arena_grow_decision(at(2 * kGiB, 54 * kGiB, kFloor, kReserve, 0, 0, kPoolReserve)) == ArenaGrow::Wait);
    check("pool reserve near SIZE_MAX does not wrap around into a grant", arena_grow_decision(at(30 * kGiB, 54 * kGiB, kFloor, SIZE_MAX, 0, kPool, SIZE_MAX - 10)) == ArenaGrow::Wait);
    check("bytes_grown near SIZE_MAX counts as a full pool (no wrap into 'still filling')", arena_grow_decision(at(2 * kGiB, 54 * kGiB, kFloor, kReserve, SIZE_MAX - 10, kPool, kPoolReserve)) == ArenaGrow::Wait);

    std::printf("result: %s\n", failures ? (std::to_string(failures) + " failed").c_str() : "all cells passed");
    return failures ? 1 : 0;
}
