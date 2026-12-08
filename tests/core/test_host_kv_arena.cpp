#include "core/host_kv_arena.h"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <set>
#include <vector>

using starlight::HostKVArena;

namespace {

void test_alloc_free_roundtrip() {
    auto a = HostKVArena::make_pageable(1 << 20);
    assert(a.capacity() == (1u << 20));
    assert(a.free_bytes() == a.capacity());
    const std::size_t off = a.alloc(4096, 1);
    assert(off != HostKVArena::npos);
    assert(a.occupied() >= 4096);
    assert(a.extent_count() == 2);
    for (int i = 0; i < 4096; ++i) { a.at(off)[i] = static_cast<std::byte>(i & 0xFF); }
    for (int i = 0; i < 4096; ++i) {
        assert(a.at(off)[i] == static_cast<std::byte>(i & 0xFF));
    }
    a.free(off);
    assert(a.occupied() == 0);
    assert(a.extent_count() == 1);
    std::printf("  alloc/free roundtrip OK\n");
}

void test_exhaust_and_npos() {
    auto a = HostKVArena::make_pageable(64 * 1024);
    const std::size_t off = a.alloc(64 * 1024, 7);
    assert(off != HostKVArena::npos);
    assert(a.alloc(1, 8) == HostKVArena::npos);
    a.free(off);
    std::printf("  exhaust/npos OK\n");
}

void test_lru_smallest_first_eviction() {
    auto a = HostKVArena::make_pageable(64 * 1024);
    const std::size_t big  = a.alloc(48 * 1024, 100);
    const std::size_t s1   = a.alloc(8 * 1024, 101);
    const std::size_t s2   = a.alloc(8 * 1024, 102);
    a.free(big);
    assert(a.free_bytes() == 48 * 1024);
    const auto evicted = a.evict_for(57 * 1024);
    assert(evicted.size() == 2);
    assert(evicted[0] == 101);
    assert(evicted[1] == 102);
    assert(a.free_bytes() >= 57 * 1024);
    std::printf("  smallest-first eviction OK\n");
}

void test_pin_protection() {
    auto a = HostKVArena::make_pageable(64 * 1024);
    const std::size_t keep = a.alloc(8 * 1024, 200);
    const std::size_t rest = a.alloc(56 * 1024, 201);
    (void)rest;
    a.free(rest);
    a.pin(keep);
    assert(a.is_pinned(keep));
    const auto evicted = a.evict_for(60 * 1024);
    for (const std::uint64_t tag : evicted) { assert(tag != 200); }
    a.unpin(keep);
    assert(!a.is_pinned(keep));
    const auto evicted2 = a.evict_for(60 * 1024);
    bool found = false;
    for (const std::uint64_t tag : evicted2) { found |= (tag == 200); }
    assert(found);
    std::printf("  pin protection OK\n");
}

void test_touch_renews_lru() {
    auto b = HostKVArena::make_pageable(64 * 1024);
    const std::size_t e1 = b.alloc(8 * 1024, 400);
    const std::size_t e2 = b.alloc(8 * 1024, 401);
    const std::size_t e3 = b.alloc(8 * 1024, 402);
    const std::size_t e4 = b.alloc(8 * 1024, 403);
    const std::size_t tail = b.alloc(32 * 1024, 404);
    assert(e1 != HostKVArena::npos && e2 != HostKVArena::npos &&
           e3 != HostKVArena::npos && e4 != HostKVArena::npos);
    b.touch(e2);
    b.free(tail);
    const auto ev = b.evict_for(49 * 1024);
    assert(ev.size() == 3);
    assert(ev[0] == 400 && ev[1] == 402 && ev[2] == 403);
    for (const std::uint64_t tag : ev) { assert(tag != 401); }
    std::printf("  touch/LRU OK\n");
}

void test_page_runs_single_and_multi() {
    const std::size_t stride = 4096;
    auto a = HostKVArena::make_pageable(12 * stride);

    auto whole = a.allocate_pages(stride, 12, 7);
    assert(whole.valid());
    assert(whole.runs.size() == 1 && whole.runs[0].pages == 12);
    for (std::uint32_t p = 0; p < 12; ++p) {
        a.page_view(whole, p)[0] = static_cast<std::byte>(p);
    }
    for (std::uint32_t p = 0; p < 12; ++p) {
        assert(a.page_view(whole, p)[0] == static_cast<std::byte>(p));
    }
    a.free_pages(whole);
    assert(a.extent_count() == 1);

    auto ra = a.allocate_pages(stride, 3, 1);
    auto rb = a.allocate_pages(stride, 3, 2);
    auto rc = a.allocate_pages(stride, 3, 3);
    assert(ra.valid() && rb.valid() && rc.valid());
    a.free_pages(ra);

    auto no_single = a.allocate_pages(stride, 4, 9);
    assert(!no_single.valid());

    auto multi = a.allocate_multi_pages(stride, 5, 8);
    assert(multi.valid());
    assert(multi.runs.size() >= 2);
    std::uint32_t total = 0;
    for (const auto& r : multi.runs) { total += r.pages; }
    assert(total == 5);
    for (std::uint32_t p = 0; p < 5; ++p) { a.page_view(multi, p)[1] = static_cast<std::byte>(0x5A); }
    for (std::uint32_t p = 0; p < 5; ++p) {
        assert(a.page_view(multi, p)[1] == static_cast<std::byte>(0x5A));
    }

    const std::size_t occ_before = a.occupied();
    auto doomed = a.allocate_multi_pages(stride, 8, 10);
    assert(!doomed.valid());
    assert(a.occupied() == occ_before);

    a.free_pages(multi);
    a.free_pages(rb);
    a.free_pages(rc);
    assert(a.occupied() == 0);
    assert(a.extent_count() == 1);
    std::printf("  page-run single/multi/rollback OK\n");
}

void test_for_each_span_straddle() {
    const std::size_t stride = 4096;
    auto a = HostKVArena::make_pageable(12 * stride);

    auto e1 = a.allocate_pages(stride, 8, 1);
    auto e2 = a.allocate_pages(stride, 2, 2);
    assert(e1.valid() && e2.valid());
    assert(e1.runs[0].offset + 8 * stride == e2.runs[0].offset);
    for (std::size_t i = 0; i < 2 * stride; ++i) {
        a.at(e2.runs[0].offset)[i] = static_cast<std::byte>(0x5C);
    }
    a.free_pages(e1);

    auto e5 = a.allocate_multi_pages(stride, 9, 5);
    assert(e5.valid() && e5.runs.size() == 2);
    assert(e5.runs[0].offset == 0 && e5.runs[0].pages == 8);
    assert(e5.runs[1].pages == 1);
    assert(e5.runs[0].offset + e5.runs[0].pages * stride == e2.runs[0].offset);

    const std::size_t off = 8 * stride - 2048;
    std::vector<unsigned char> payload(4096);
    for (std::size_t i = 0; i < payload.size(); ++i) {
        payload[i] = static_cast<unsigned char>(i * 7 + 3);
    }
    std::size_t pos = 0;
    std::size_t spans = 0;
    const std::size_t copied = a.for_each_span(e5, off, payload.size(),
                                               [&](void* dst, std::size_t n) {
                                                   std::memcpy(dst, payload.data() + pos, n);
                                                   pos += n;
                                                   ++spans;
                                               });
    assert(copied == payload.size());
    assert(pos == payload.size());
    assert(spans == 2);

    std::vector<unsigned char> readback(payload.size(), 0);
    pos = 0;
    a.for_each_span(e5, off, payload.size(),
                    [&](const void* src, std::size_t n) {
                        std::memcpy(readback.data() + pos, src, n);
                        pos += n;
                    });
    assert(readback == payload);

    for (std::size_t i = 0; i < 2 * stride; ++i) {
        assert(a.at(e2.runs[0].offset)[i] == static_cast<std::byte>(0x5C));
    }

    assert(a.byte_view(e5, 8 * stride) == a.at(e5.runs[1].offset));

    a.free_pages(e5);
    a.free_pages(e2);
    assert(a.occupied() == 0);
    std::printf("  for_each_span straddle-split OK\n");
}

}

int main() {
    std::printf("host_kv_arena tests:\n");
    test_alloc_free_roundtrip();
    test_exhaust_and_npos();
    test_lru_smallest_first_eviction();
    test_pin_protection();
    test_touch_renews_lru();
    test_page_runs_single_and_multi();
    test_for_each_span_straddle();
    std::printf("ALL PASS\n");
    return 0;
}
