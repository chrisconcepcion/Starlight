#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace starlight::runtime::tp2 {

struct HostKvEntitlementEntry {
    std::uint64_t tag = 0;
    bool valid        = true;
    bool pinned       = false;
    std::size_t bytes = 0;
};

struct HostKvRoom {
    std::size_t reclaimable = 0;
    bool fits               = false;
};

[[nodiscard]] inline HostKvRoom host_kv_room_for_image(const std::vector<HostKvEntitlementEntry>& entries, std::uint64_t keep_tag, std::size_t arena_free_bytes, std::size_t image_bytes) noexcept {
    HostKvRoom room;
    for (const auto& e : entries) {
        if (!e.pinned && e.valid && !(keep_tag != 0 && e.tag == keep_tag)) { room.reclaimable += e.bytes; }
    }
    room.fits = !(arena_free_bytes + room.reclaimable < image_bytes);
    return room;
}

struct HostKvArenaExtentView {
    std::uint64_t tag   = 0;
    std::size_t bytes   = 0;
    std::uint64_t stamp = 0;
    bool used           = false;
    bool pinned         = false;
};

[[nodiscard]] inline std::vector<std::uint64_t> host_kv_eviction_order(const std::vector<HostKvArenaExtentView>& extents, std::size_t arena_free_bytes, std::size_t need) {
    std::vector<std::uint64_t> evicted;
    if (arena_free_bytes >= need) { return evicted; }
    std::vector<const HostKvArenaExtentView*> cands;
    for (const auto& e : extents) {
        if (e.used && !e.pinned) { cands.push_back(&e); }
    }
    std::sort(cands.begin(), cands.end(), [](const HostKvArenaExtentView* a, const HostKvArenaExtentView* b) {
        if (a->bytes != b->bytes) { return a->bytes < b->bytes; }
        return a->stamp < b->stamp;
    });
    std::size_t free_now = arena_free_bytes;
    for (const auto* e : cands) {
        if (free_now >= need) { break; }
        evicted.push_back(e->tag);
        free_now += e->bytes;
    }
    return evicted;
}

template <class Arena, class Allocation>
inline void host_kv_free_unfreed_runs(Arena& arena, const Allocation& allocation) {
    for (const auto& run : allocation.runs) {
        if (arena.is_used(run.offset)) { arena.free(run.offset); }
    }
}

}
