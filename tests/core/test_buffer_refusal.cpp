#include "core/arena.h"
#include "core/buffer_refusal.h"
#include "core/paged_kv_cache.h"
#include "ops/linear_attention/gated_delta_net/launch.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <new>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& label) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << label << "\n";
    if (!ok) { ++failures; }
}

[[noreturn]] void skip_no_device(const char* why) {
    std::cout << "SKIP-77(no-device/insufficient-driver): " << why << "\n";
    std::exit(77);
}

bool cuda_unavailable(cudaError_t err) {
    return err == cudaErrorNoDevice || err == cudaErrorInsufficientDriver;
}

void prove_bad_alloc_compatible_and_legible(const starlight::BufferRefusal& refusal,
                                            const std::string& expect_site,
                                            const std::string& label) {
    const std::bad_alloc& as_base = refusal;
    const std::string text        = as_base.what();
    check(refusal.site() == expect_site, label + ": site names the buffer (" + refusal.site() + ")");
    check(text.find("BufferRefusal[") == 0 && text.find(expect_site) != std::string::npos,
          label + ": what() names itself and the site");
    check(text.find("NOT host OOM") != std::string::npos,
          label + ": what() carries the misread-blocker");
    check(text.find("requested=") != std::string::npos &&
              text.find("cap_or_free=") != std::string::npos,
          label + ": what() prints measured live-compare fields");
}

void test_arena_refusal() {
    static void* raw = nullptr;
    if (raw == nullptr && posix_memalign(&raw, 4096, 8192) != 0) {
        std::cerr << "fixture alloc failed\n";
        std::exit(2);
    }
    auto* backing = static_cast<std::uint8_t*>(raw);
    starlight::DeviceArena arena(starlight::DeviceSpan{backing, 8192});
    bool threw_base = false;
    bool threw_typed = false;
    starlight::BufferRefusal saved{"", 0, 0, 0};
    try {
        (void)arena.alloc_bytes(7680, 256);
        (void)arena.alloc_bytes(2048, 256);
    } catch (const starlight::BufferRefusal& refusal) {
        threw_typed = true;
        saved       = refusal;
    } catch (const std::bad_alloc&) {
        threw_base = true;
    }
    check(threw_typed && !threw_base, "arena: oversized alloc throws BufferRefusal not bare bad_alloc");
    if (threw_typed) {
        prove_bad_alloc_compatible_and_legible(saved, "arena.alloc_bytes", "arena");
        check(saved.requested() == 9728 && saved.cap_or_free() == 8192 &&
                  (saved.aux() >> 32U) == 2048,
              "arena: fields carry end/cap/per-alloc-bytes (packing v2 unambiguous)");
    }
}

starlight::PagedKVPoolSpec small_pool_spec(std::uint32_t groups, std::uint32_t logical,
                                        std::int32_t rows) {
    return starlight::PagedKVPoolSpec{
        .page_group_count      = groups,
        .logical_page_capacity = logical,
        .table_rows            = rows,
        .plane_order           = starlight::PagedKVPlaneOrder::PageMajor,
        .planes                = {{.dtype = starlight::DType::BF16,
                                   .leading_extent = 2, .head_extent = 2, .alignment = 256}},
    };
}

void test_pool_refusals() {
    const auto spec = small_pool_spec(4, 4, 4);
    starlight::LayoutBuilder builder;
    const auto layout = starlight::plan_paged_kv_pool(builder, spec);
    const std::size_t bytes = layout.payload_bytes() + layout.metadata_bytes();
    void* raw_backing = nullptr;
    if (posix_memalign(&raw_backing, 4096, bytes + 4096) != 0) {
        std::cerr << "fixture alloc failed\n";
        std::exit(2);
    }
    std::unique_ptr<void, void (*)(void*)> guard(raw_backing, std::free);
    starlight::PagedKVPool pool(starlight::DeviceSpan{raw_backing, bytes}, layout);

    bool threw_typed = false;
    starlight::BufferRefusal saved{"", 0, 0, 0};
    try {
        (void)pool.reserve(9);
    } catch (const starlight::BufferRefusal& refusal) {
        threw_typed = true;
        saved       = refusal;
    } catch (const std::bad_alloc&) {
        check(false, "pool.reserve: bare bad_alloc escaped (type regression)");
    }
    check(threw_typed, "pool.reserve: over-capacity entitlement throws BufferRefusal");
    if (threw_typed) {
        prove_bad_alloc_compatible_and_legible(saved, "kv_pool.reserve", "pool.reserve");
        check(saved.requested() == 9 && saved.cap_or_free() == 4 &&
                  saved.aux() == ((std::uint64_t{4} << 32) | std::uint64_t{4}),
              "pool.reserve: fields = requested/free-groups/(capacity<<32|rows) identity");
    }

    auto held_alloc = pool.reserve(3);
    starlight::PagedKVAllocation held{std::move(held_alloc)};
    threw_typed = false;
    try {
        held.set_page_entitlement(10U);
    } catch (const starlight::BufferRefusal& refusal) {
        threw_typed = true;
        saved       = refusal;
    } catch (const std::bad_alloc&) {
        check(false, "pool.replace: bare bad_alloc escaped (type regression)");
    }
    check(threw_typed, "pool.replace_entitlement: impossible resize throws BufferRefusal");
    if (threw_typed) {
        prove_bad_alloc_compatible_and_legible(saved, "kv_pool.replace_entitlement",
                                               "pool.replace");
        check(saved.requested() == 10, "pool.replace: requested carries the new entitlement");
    }

    starlight::PagedKVAllocation live;
    threw_typed = false;
    try {
        const starlight::PagedKVReservation bundle[]{
            {.pool = &pool, .page_entitlement = 99U}};
        (void)starlight::reserve_paged_kv_bundle(bundle);
    } catch (const starlight::BufferRefusal& refusal) {
        threw_typed = true;
        saved       = refusal;
    } catch (const std::bad_alloc&) {
        check(false, "pool.bundle: bare bad_alloc escaped from pre-check (type regression)");
    }
    (void)live;
    check(threw_typed, "pool bundle pre-check: impossible reservation throws BufferRefusal");
    if (threw_typed) {
        prove_bad_alloc_compatible_and_legible(saved, "kv_pool.reserve", "pool.bundle");
        check(saved.requested() == 99 && saved.cap_or_free() == 1,
              "pool.bundle: pre-check fields carry requested/free-groups (live 4-3=1)");
    }
}

starlight::Tensor meta_tensor(starlight::DType dtype, std::int32_t a, std::int32_t b, std::int32_t c) {
    starlight::Tensor t{};
    t.dtype       = dtype;
    t.ne[0]       = a;
    t.ne[1]       = b;
    t.ne[2]       = c;
    t.ne[3]       = 1;
    return t;
}

void test_gdn_refusal() {
    using starlight::ops::detail::gated_delta_net::launch_chunked;
    starlight::Tensor q    = meta_tensor(starlight::DType::BF16, 128, 8, 256);
    starlight::Tensor k    = q;
    starlight::Tensor v    = meta_tensor(starlight::DType::BF16, 128, 4, 256);
    starlight::Tensor g    = meta_tensor(starlight::DType::FP32, 4, 256, 1);
    starlight::Tensor beta = g;
    starlight::Tensor state = meta_tensor(starlight::DType::FP32, 4, 128, 128);
    starlight::Tensor out   = q;
    bool threw_typed = false;
    bool threw_base_other = false;
    starlight::BufferRefusal saved{"", 0, 0, 0};
    try {
        launch_chunked(q, k, v, g, beta, 1.0F, state, state, out,
                       nullptr, 0, nullptr);
    } catch (const starlight::BufferRefusal& refusal) {
        threw_typed = true;
        saved       = refusal;
    } catch (const std::exception&) {
        threw_base_other = true;
    }
    check(threw_typed && !threw_base_other,
          "gdn: null-workspace launch throws BufferRefusal before any device touch");
    if (threw_typed) {
        prove_bad_alloc_compatible_and_legible(saved, "gdn_chunked.workspace", "gdn");
        check(saved.cap_or_free() == 0 && saved.aux() == ((std::uint64_t{4} << 32) | 256),
              "gdn: fields carry offered=0 and the (heads<<32|tokens) shape identity");
    }
}

}

int main() {
    if (cudaError_t probe = cudaSetDevice(0); cuda_unavailable(probe)) {
        skip_no_device("cudaSetDevice refused at entry");
    }
    std::cout << "== 189 Part A BufferRefusal can-fail battery (four sites) ==\n" << std::flush;
    std::cout << "[stage] arena\n" << std::flush;   test_arena_refusal();
    std::cout << "[stage] pool\n" << std::flush;    test_pool_refusals();
    std::cout << "[stage] gdn\n" << std::flush;     test_gdn_refusal();
    std::cout << "[stage] done\n" << std::flush;
    std::cout << (failures == 0 ? "PART-A-REFUSALS=ALL-FIRE legibility=OK bad_alloc-compat=OK"
                                : "PART-A-REFUSALS=FAILED")
              << "\n";
    return failures == 0 ? 0 : 1;
}
