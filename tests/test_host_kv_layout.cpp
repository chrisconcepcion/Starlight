#include "runtime/tp2/host_kv_layout.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

using namespace starlight::runtime::tp2;

namespace {
int g_fail = 0;
#define EXPECT(cond, ...)                                                    \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++g_fail;                                                        \
            std::printf("FAIL %s:%d  %s  ", __FILE__, __LINE__, #cond);      \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)

struct Span {
    std::size_t rel, bytes;
};

bool tiles_exactly(std::vector<Span> v, std::size_t comp_bytes) {
    std::sort(v.begin(), v.end(), [](const Span& a, const Span& b) { return a.rel < b.rel; });
    std::size_t cursor = 0;
    for (const auto& s : v) {
        if (!host_kv_copy_in_component(s.rel, s.bytes, comp_bytes)) { return false; }
        if (s.rel != cursor) { return false; }
        cursor += s.bytes;
    }
    return cursor == comp_bytes;
}

bool all_in_component(const std::vector<Span>& v, std::size_t comp_bytes) {
    for (const auto& s : v) {
        if (!host_kv_copy_in_component(s.rel, s.bytes, comp_bytes)) { return false; }
    }
    return true;
}
}

int main() {
    EXPECT(host_kv_copy_in_component(0, 0, 0), "empty copy in empty component");
    EXPECT(host_kv_copy_in_component(0, 10, 10), "whole component");
    EXPECT(host_kv_copy_in_component(7, 3, 10), "last bytes");
    EXPECT(!host_kv_copy_in_component(8, 3, 10), "one byte past the end");
    EXPECT(!host_kv_copy_in_component(11, 0, 10), "start past the end");
    EXPECT(!host_kv_copy_in_component(10, 1, 10), "start at the end, non-empty");
    EXPECT(!host_kv_copy_in_component(SIZE_MAX, 2, 10), "rel near SIZE_MAX must not wrap into range");
    EXPECT(!host_kv_copy_in_component(3, SIZE_MAX, 10), "bytes near SIZE_MAX must not wrap into range");

    {
        const std::size_t tile = 2304;
        const std::int32_t heads = 2;
        const std::int32_t committed = 163;
        const std::size_t comp = static_cast<std::size_t>(committed) * heads * tile;
        EXPECT(comp == 751104, "component bytes %zu != the measured 751104", comp);
        EXPECT(host_kv_scale_tile_rel(tile, heads, committed - 1, heads - 1) + tile == comp,
               "the last tile must end exactly at the component end");
        EXPECT(host_kv_scale_tile_rel_legacy_stride(tile, heads, 162, 1) == 1497600,
               "legacy stride no longer reproduces the measured rel 1497600");
        EXPECT(!host_kv_copy_in_component(host_kv_scale_tile_rel_legacy_stride(tile, heads, 162, 1), tile, comp),
               "the legacy placement of the last tile must be caught as escaping");
        EXPECT(host_kv_copy_in_component(host_kv_scale_tile_rel(tile, heads, 162, 1), tile, comp),
               "the fixed placement of the last tile must pass");
    }

    const std::int32_t heads_set[] = {1, 2, 4, 8};
    const std::size_t tile_set[] = {972 , 2304 };
    const std::int32_t committed_set[] = {1, 2, 3, 7, 9, 62, 87, 152, 163, 1024};
    int cells = 0;
    for (const std::int32_t heads : heads_set) {
        for (const std::size_t tile : tile_set) {
            for (const std::int32_t committed : committed_set) {
                const std::size_t comp = static_cast<std::size_t>(committed) * heads * tile;
                std::vector<Span> fixed, legacy;
                for (std::int32_t pg = 0; pg < committed; ++pg) {
                    for (std::int32_t h = 0; h < heads; ++h) {
                        fixed.push_back({host_kv_scale_tile_rel(tile, heads, pg, h), tile});
                        legacy.push_back({host_kv_scale_tile_rel_legacy_stride(tile, heads, pg, h), tile});
                    }
                }
                EXPECT(tiles_exactly(fixed, comp), "fixed scale placement heads=%d tile=%zu committed=%d", heads,
                       tile, committed);
                if (heads > 1) {
                    EXPECT(!all_in_component(legacy, comp),
                           "legacy stride must be caught: heads=%d tile=%zu committed=%d", heads, tile, committed);
                } else {
                    EXPECT(all_in_component(legacy, comp), "legacy == fixed at heads=1 (committed=%d)", committed);
                }
                ++cells;
            }
        }
    }

    const std::size_t page_set[] = {16384, 32768, 8192};
    for (const std::size_t page_bytes : page_set) {
        for (const std::int32_t committed : committed_set) {
            std::vector<Span> v;
            for (std::int32_t pg = 0; pg < committed; ++pg) { v.push_back({host_kv_page_rel(page_bytes, pg), page_bytes}); }
            EXPECT(tiles_exactly(v, page_bytes * static_cast<std::size_t>(committed)),
                   "page plane page_bytes=%zu committed=%d", page_bytes, committed);
            ++cells;
        }
    }

    const std::size_t ks_set[] = {1024, 2048};
    const std::size_t vs_set[] = {512, 1024};
    for (const std::size_t ks : ks_set) {
        for (const std::size_t vs : vs_set) {
            for (const std::int32_t committed : committed_set) {
                std::vector<Span> v;
                for (std::int32_t pg = 0; pg < committed; ++pg) {
                    v.push_back({host_kv_group_k_rel(ks, pg), ks});
                    v.push_back({host_kv_group_v_rel(ks, vs, committed, pg), vs});
                }
                EXPECT(tiles_exactly(v, (ks + vs) * static_cast<std::size_t>(committed)),
                       "group scales ks=%zu vs=%zu committed=%d", ks, vs, committed);
                ++cells;
            }
        }
    }

    {
        constexpr std::int32_t layers = 16, committed = 1656, planes = 4;
        EXPECT(static_cast<std::size_t>(layers) * committed * planes == 105984, "the measured number of single-page copies of the 953 MiB lane");
        std::vector<std::int32_t> table(committed);
        for (std::int32_t i = 0; i < committed; ++i) { table[static_cast<std::size_t>(i)] = 300 + i; }
        const std::vector<HostKvPageRun> runs = host_kv_page_runs(table.data(), committed);
        EXPECT(runs.size() == 1, "a lane of pages that follow each other is ONE run, got %zu", runs.size());
        if (!runs.empty()) {
            EXPECT(runs[0].first == 0 && runs[0].phys == 300 && runs[0].count == committed, "the run: first=%d phys=%d count=%d", runs[0].first, runs[0].phys, runs[0].count);
        }
        const std::size_t copies = runs.size() * static_cast<std::size_t>(layers) * planes;
        EXPECT(copies == 64, "copies of the 953 MiB lane by runs: %zu (was 105984 one page at a time)", copies);
        ++cells;
    }
    {
        const std::int32_t table[] = {10, 11, 12, 40, 41, 7, 90, 91, 92, 93, 94};
        const std::vector<HostKvPageRun> runs = host_kv_page_runs(table, 11);
        EXPECT(runs.size() == 4, "runs of a table with three breaks: %zu", runs.size());
        if (runs.size() == 4) {
            EXPECT(runs[0].first == 0 && runs[0].phys == 10 && runs[0].count == 3, "run 0");
            EXPECT(runs[1].first == 3 && runs[1].phys == 40 && runs[1].count == 2, "run 1");
            EXPECT(runs[2].first == 5 && runs[2].phys == 7 && runs[2].count == 1, "run 2");
            EXPECT(runs[3].first == 6 && runs[3].phys == 90 && runs[3].count == 5, "run 3");
        }
        EXPECT(host_kv_page_runs(table, 0).empty(), "nothing committed: no run");
        const std::int32_t descending[] = {9, 8, 7, 6, 5};
        EXPECT(host_kv_page_runs(descending, 5).size() == 5, "pages in descending order are never one block (worst case: one copy per page, as before)");
        ++cells;
    }
    {
        std::uint64_t seed = 0x9E3779B97F4A7C15ull;
        const auto next = [&seed]() { seed = seed * 6364136223846793005ull + 1442695040888963407ull; return static_cast<std::uint32_t>(seed >> 33); };
        for (int round = 0; round < 400; ++round) {
            const std::int32_t want = 1 + static_cast<std::int32_t>(next() % 300);
            std::vector<std::int32_t> table;
            while (static_cast<std::int32_t>(table.size()) < want) {
                std::int32_t start = static_cast<std::int32_t>(next() % 4000);
                if (!table.empty() && next() % 4 == 0) { start = table.back() + 1; }
                const std::int32_t len = 1 + static_cast<std::int32_t>(next() % 40);
                for (std::int32_t k = 0; k < len && static_cast<std::int32_t>(table.size()) < want; ++k) { table.push_back(start + k); }
            }
            const std::vector<HostKvPageRun> runs = host_kv_page_runs(table.data(), want);
            std::int32_t at = 0;
            bool ok = !runs.empty();
            for (std::size_t r = 0; ok && r < runs.size(); ++r) {
                ok = runs[r].first == at && runs[r].count >= 1 && at + runs[r].count <= want;
                for (std::int32_t k = 0; ok && k < runs[r].count; ++k) { ok = table[static_cast<std::size_t>(at + k)] == runs[r].phys + k; }
                if (ok && r + 1 < runs.size()) { ok = runs[r].phys + runs[r].count != runs[r + 1].phys; }
                at += runs[r].count;
            }
            EXPECT(ok && at == want, "run partition of table #%d (%d pages, %zu runs)", round, want, runs.size());
            const std::size_t kb = 8192, vb = 4096, ksb = 1024, vsb = 512;
            std::vector<Span> k, v, g;
            for (const HostKvPageRun& r : runs) {
                const std::size_t n = static_cast<std::size_t>(r.count);
                k.push_back({host_kv_page_rel(kb, r.first), n * kb});
                v.push_back({host_kv_page_rel(vb, r.first), n * vb});
                g.push_back({host_kv_group_k_rel(ksb, r.first), n * ksb});
                g.push_back({host_kv_group_v_rel(ksb, vsb, want, r.first), n * vsb});
            }
            EXPECT(tiles_exactly(k, kb * static_cast<std::size_t>(want)), "K plane by runs, table #%d", round);
            EXPECT(tiles_exactly(v, vb * static_cast<std::size_t>(want)), "V plane by runs, table #%d", round);
            EXPECT(tiles_exactly(g, (ksb + vsb) * static_cast<std::size_t>(want)), "group scales by runs, table #%d", round);
            ++cells;
        }
    }
    {
        constexpr std::int64_t pool = 4096;
        EXPECT(host_kv_run_in_pool({0, 0, 1}, pool), "page 0 of the pool");
        EXPECT(host_kv_run_in_pool({0, 4000, 96}, pool), "a run that ends on the last page of the pool");
        EXPECT(!host_kv_run_in_pool({0, 4000, 97}, pool), "a run that ends one page past the pool");
        EXPECT(!host_kv_run_in_pool({0, -1, 3}, pool), "an unmapped page (-1) followed by 0 and 1 looks like a run and must be refused at its first page");
        EXPECT(!host_kv_run_in_pool({0, 5, 0}, pool), "an empty run is not a run");
        EXPECT(!host_kv_run_in_pool({0, 2147483647, 1}, 2147483647), "no wrap at the top of the id range");
        const std::int32_t unmapped[] = {5, 6, -1, 0};
        const std::vector<HostKvPageRun> runs = host_kv_page_runs(unmapped, 4);
        bool refused = false;
        for (const HostKvPageRun& r : runs) { refused = refused || !host_kv_run_in_pool(r, pool); }
        EXPECT(refused, "a table with an unmapped page is refused by the run check");
        ++cells;
    }

    {
        for (const std::int32_t heads : {1, 2, 4}) {
            for (const std::int32_t committed : {1, 2, 63, 64, 163}) {
                const std::size_t tile = 2304;
                std::vector<Span> v;
                for (std::int32_t h = 0; h < heads; ++h) {
                    for (std::int32_t pg = 0; pg < committed; ++pg) { v.push_back({host_kv_lane_scale_tile_rel(tile, committed, pg, h), tile}); }
                }
                EXPECT(tiles_exactly(v, tile * static_cast<std::size_t>(heads) * static_cast<std::size_t>(committed)), "lane scale tiles tile their component exactly (heads %d committed %d)", heads, committed);
                for (std::int32_t h = 0; h < heads; ++h) {
                    EXPECT(host_kv_lane_scale_tile_rel(tile, committed, committed - 1, h) + tile == host_kv_lane_scale_tile_rel(tile, committed, 0, h) + tile * static_cast<std::size_t>(committed), "the tiles of head %d are contiguous", h);
                }
                ++cells;
            }
        }
        EXPECT(host_kv_scale_tile_src(2, 1152, 16, 2, 0, 0, 0) == 0, "tile (0,0,0) is the start of the side-table");
        EXPECT(host_kv_scale_tile_src(2, 1152, 16, 2, 3, 0, 0) == 2u * 1152u * 3u, "the next layer is one tile on");
        EXPECT(host_kv_scale_tile_src(2, 1152, 16, 2, 0, 1, 0) == 2u * 1152u * 16u, "the next head is every layer on");
        EXPECT(host_kv_scale_tile_src(2, 1152, 16, 2, 0, 0, 1) == 2u * 1152u * 16u * 2u, "the next page is every layer of every head on");
        EXPECT(host_kv_scale_tile_bytes(false) == 2304u && host_kv_scale_tile_bytes(true) == 972u, "a scale tile is 1152 fp16 fields or 972 bytes");
        EXPECT(host_kv_scale_tile_bytes(false) == 2u * 1152u, "the fp16 tile is the stride in elements times two bytes, the figure host_kv_scale_tile_src takes");
        EXPECT(host_kv_scale_tile_src(2, 1152, 1, 2, 0, 1, 3) == host_kv_scale_tile_bytes(false) * (1u + 2u * 3u), "the drafter's tile (head 1, physical page 3): whole tiles on, never the strides' 4 bytes");
        EXPECT(host_kv_scale_tile_pitch(2, 1152, 16, 2) == host_kv_scale_tile_src(2, 1152, 16, 2, 5, 1, 7) - host_kv_scale_tile_src(2, 1152, 16, 2, 5, 1, 6), "the pitch is the distance between two physical pages of one (layer, head)");
        EXPECT(host_kv_scale_tile_pitch(1, 972, 16, 2) == 972u * 16u * 2u, "the fp8 tile: one byte an element, 972 elements");
        {
            const std::size_t tile = 7, pitch = 29, count = 11, total = tile * count;
            bool all_ok = true;
            int spans_tried = 0;
            for (std::size_t first = 0; first <= total; ++first) {
                for (std::size_t last = first; last <= total; ++last) {
                    std::vector<int> seen(last - first, 0);
                    std::vector<std::size_t> src(last - first, SIZE_MAX);
                    host_kv_strided_span(first, last - first, tile, pitch, [&](int kind, std::size_t src_off, std::size_t dst_rel, std::size_t bytes, std::size_t rows) {
                        if (kind == 1) { all_ok = all_ok && bytes == tile && rows >= 1; }
                        else { all_ok = all_ok && rows == 1 && bytes >= 1 && bytes < tile + 1; }
                        for (std::size_t r = 0; r < rows; ++r) {
                            for (std::size_t b = 0; b < bytes; ++b) {
                                const std::size_t at = dst_rel + r * bytes + b;
                                if (at >= seen.size()) { all_ok = false; continue; }
                                ++seen[at];
                                src[at] = src_off + r * pitch + b;
                            }
                        }
                    });
                    for (std::size_t i = 0; i < last - first; ++i) {
                        const std::size_t logical = first + i;
                        const std::size_t want = (logical / tile) * pitch + logical % tile;
                        if (seen[i] != 1 || src[i] != want) { all_ok = false; }
                    }
                    ++spans_tried;
                }
            }
            EXPECT(all_ok, "the strided walk covers every byte of every span once, from the source byte of its tile");
            int calls = 0;
            host_kv_strided_span(0, 2304 * 163, 2304, 150000, [&](int kind, std::size_t, std::size_t, std::size_t, std::size_t rows) { ++calls; EXPECT(kind == 1 && rows == 163, "a span of whole tiles is one strided copy"); });
            EXPECT(calls == 1, "a whole run is ONE copy: %d", calls);
            ++cells;
            (void)spans_tried;
        }
    }

    if (g_fail != 0) {
        std::printf("test_host_kv_layout: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("test_host_kv_layout: PASS (%d geometry cells + predicate + measured anchor + page runs + KVarN lane scale tiles)\n", cells);
    return 0;
}
