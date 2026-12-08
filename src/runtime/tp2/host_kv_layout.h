#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace starlight::runtime::tp2 {

struct HostKvPageRun {
    std::int32_t first = 0;
    std::int32_t phys  = 0;
    std::int32_t count = 0;
};

template <typename F>
inline void host_kv_for_each_page_run(const std::int32_t* bt, std::int32_t committed, F&& f) {
    std::int32_t i = 0;
    while (i < committed) {
        std::int32_t n = 1;
        while (i + n < committed && static_cast<std::int64_t>(bt[i + n]) == static_cast<std::int64_t>(bt[i]) + n) { ++n; }
        f(HostKvPageRun{i, bt[i], n});
        i += n;
    }
}

[[nodiscard]] inline std::vector<HostKvPageRun> host_kv_page_runs(const std::int32_t* bt, std::int32_t committed) {
    std::vector<HostKvPageRun> runs;
    host_kv_for_each_page_run(bt, committed, [&runs](const HostKvPageRun& r) { runs.push_back(r); });
    return runs;
}

[[nodiscard]] constexpr bool host_kv_run_in_pool(const HostKvPageRun& r, std::int64_t pool_pages) noexcept {
    return r.count > 0 && r.phys >= 0 && static_cast<std::int64_t>(r.phys) + r.count <= pool_pages;
}

[[nodiscard]] constexpr std::size_t host_kv_page_rel(std::size_t page_bytes, std::int32_t pg) noexcept {
    return static_cast<std::size_t>(pg) * page_bytes;
}

[[nodiscard]] constexpr std::size_t host_kv_scale_tile_rel(std::size_t tile_bytes, std::int32_t heads,
                                                           std::int32_t pg, std::int32_t h) noexcept {
    return (static_cast<std::size_t>(pg) * static_cast<std::size_t>(heads) + static_cast<std::size_t>(h)) *
           tile_bytes;
}

[[nodiscard]] constexpr std::size_t host_kv_group_k_rel(std::size_t ks_page_bytes, std::int32_t pg) noexcept {
    return static_cast<std::size_t>(pg) * ks_page_bytes;
}
[[nodiscard]] constexpr std::size_t host_kv_group_v_rel(std::size_t ks_page_bytes, std::size_t vs_page_bytes,
                                                        std::int32_t committed, std::int32_t pg) noexcept {
    return ks_page_bytes * static_cast<std::size_t>(committed) + static_cast<std::size_t>(pg) * vs_page_bytes;
}

[[nodiscard]] constexpr bool host_kv_copy_in_component(std::size_t rel, std::size_t bytes,
                                                       std::size_t component_bytes) noexcept {
    return rel <= component_bytes && bytes <= component_bytes - rel;
}

[[nodiscard]] constexpr std::size_t host_kv_lane_scale_tile_rel(std::size_t tile_bytes, std::int32_t committed, std::int32_t pg, std::int32_t h) noexcept {
    return (static_cast<std::size_t>(h) * static_cast<std::size_t>(committed) + static_cast<std::size_t>(pg)) * tile_bytes;
}

[[nodiscard]] constexpr std::size_t host_kv_scale_tile_src(std::size_t elem_bytes, std::size_t stride, std::int64_t n_layers, std::int32_t heads, std::int32_t layer, std::int32_t h, std::int32_t phys) noexcept {
    return elem_bytes * stride * (static_cast<std::size_t>(layer) + static_cast<std::size_t>(n_layers) * (static_cast<std::size_t>(h) + static_cast<std::size_t>(heads) * static_cast<std::size_t>(phys)));
}
[[nodiscard]] constexpr std::size_t host_kv_scale_tile_bytes(bool fp8) noexcept { return fp8 ? 972u : 1152u * 2u; }
[[nodiscard]] constexpr std::size_t host_kv_scale_tile_pitch(std::size_t elem_bytes, std::size_t stride, std::int64_t n_layers, std::int32_t heads) noexcept {
    return elem_bytes * stride * static_cast<std::size_t>(n_layers) * static_cast<std::size_t>(heads);
}

template <typename F>
inline void host_kv_strided_span(std::size_t pos, std::size_t n, std::size_t tile, std::size_t pitch, F&& f) {
    if (tile == 0) { return; }
    std::size_t at = 0;
    const std::size_t in_tile = pos % tile;
    if (in_tile != 0 && n > 0) {
        const std::size_t take = std::min(n, tile - in_tile);
        f(0, (pos / tile) * pitch + in_tile, at, take, std::size_t{1});
        at += take;
    }
    const std::size_t rows = (n - at) / tile;
    if (rows > 0) {
        f(1, ((pos + at) / tile) * pitch, at, tile, rows);
        at += rows * tile;
    }
    if (at < n) { f(2, ((pos + at) / tile) * pitch, at, n - at, std::size_t{1}); }
}

[[nodiscard]] constexpr std::size_t host_kv_scale_tile_rel_legacy_stride(std::size_t tile_bytes,
                                                                         std::int32_t heads, std::int32_t pg,
                                                                         std::int32_t h) noexcept {
    return (static_cast<std::size_t>(pg) * static_cast<std::size_t>(heads) + static_cast<std::size_t>(h)) *
           (tile_bytes * static_cast<std::size_t>(heads));
}

}
