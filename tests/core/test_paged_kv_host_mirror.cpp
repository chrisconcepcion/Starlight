#include "core/device.h"
#include "core/paged_kv_cache.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstring>
#include <iostream>
#include <numeric>
#include <vector>

namespace {

int fail(const char* message) {
    std::cerr << message << '\n';
    return 1;
}

struct PlannedPagedCache {
    starlight::PagedKVPoolLayout layout;
    std::size_t bytes = 0;
};

PlannedPagedCache plan_pool(std::uint32_t pages) {
    starlight::LayoutBuilder builder;
    auto layout = starlight::plan_paged_kv_pool(builder, {.page_group_count      = pages,
                                                       .logical_page_capacity = pages,
                                                       .table_rows            = 1,
                                                       .plane_order = starlight::PagedKVPlaneOrder::PageMajor,
                                                       .planes      = {{starlight::DType::I8, 64, 2},
                                                                       {starlight::DType::I8, 64, 2}}});
    return PlannedPagedCache{std::move(layout), builder.finish(256)};
}

}

int main() {
    starlight::DeviceContext ctx(0);
    constexpr std::uint32_t kPages = 4;
    const auto plan = plan_pool(kPages);
    starlight::DeviceArena arena(plan.bytes);
    starlight::PagedKVPool pool({arena.base(), arena.capacity()}, plan.layout);

    const auto host_layout = pool.host_page_layout();
    if (host_layout.plane_page_bytes.size() != 2) { return fail("expected 2 planes"); }
    for (const std::size_t pb : host_layout.plane_page_bytes) {
        if (pb != 64 * 64 * 2) { return fail("unexpected plane page bytes"); }
    }
    if (host_layout.page_stride != 2 * 64 * 64 * 2) { return fail("unexpected page stride"); }

    for (std::uint32_t p = 0; p < kPages; ++p) {
        std::vector<std::uint8_t> fill(host_layout.page_stride, static_cast<std::uint8_t>(0xA0 + p));
        const std::int32_t page_id = static_cast<std::int32_t>(p);
        pool.copy_pages_from_host({&page_id, 1},
                                  reinterpret_cast<const std::byte*>(fill.data()),
                                  host_layout, ctx.stream);
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));

    std::vector<std::byte> mirror(host_layout.page_stride * kPages);
    std::vector<std::int32_t> all(kPages);
    std::iota(all.begin(), all.end(), 0);
    pool.copy_pages_to_host(all, mirror.data(), host_layout, ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    for (std::uint32_t p = 0; p < kPages; ++p) {
        const std::byte* page = mirror.data() + static_cast<std::size_t>(p) * host_layout.page_stride;
        for (std::size_t i = 0; i < host_layout.page_stride; ++i) {
            if (page[i] != static_cast<std::byte>(0xA0 + p)) {
                return fail("mirror bytes do not match the fill pattern");
            }
        }
        if (host_layout.plane_page_bytes[0] >= 1 &&
            page[0] != static_cast<std::byte>(0xA0 + p)) {
            return fail("plane 0 slab missing at offset 0");
        }
    }

    std::vector<std::byte> page0_image(host_layout.page_stride);
    std::copy(mirror.begin(), mirror.begin() + static_cast<std::ptrdiff_t>(host_layout.page_stride),
              page0_image.begin());
    const std::int32_t page3_id = 3;
    pool.copy_pages_from_host({&page3_id, 1}, page0_image.data(), host_layout, ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    std::vector<std::byte> page3(host_layout.page_stride);
    pool.copy_pages_to_host({&page3_id, 1}, page3.data(), host_layout, ctx.stream);
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
    if (std::memcmp(page3.data(), page0_image.data(), host_layout.page_stride) != 0) {
        return fail("scatter restore did not land the image at the new physical id");
    }
    {
        std::vector<std::byte> page2(host_layout.page_stride);
        const std::int32_t page2_id = 2;
        pool.copy_pages_to_host({&page2_id, 1}, page2.data(), host_layout, ctx.stream);
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream));
        for (std::size_t i = 0; i < host_layout.page_stride; ++i) {
            if (page2[i] != static_cast<std::byte>(0xA2)) { return fail("collateral page damage"); }
        }
    }

    {
        starlight::LayoutBuilder builder;
        auto hm_layout = starlight::plan_paged_kv_pool(builder, {.page_group_count      = 2,
                                                       .logical_page_capacity = 2,
                                                       .table_rows            = 1,
                                                       .plane_order = starlight::PagedKVPlaneOrder::HeadMajor,
                                                       .planes      = {{starlight::DType::BF16, 128, 8}}});
        const std::size_t hm_bytes = builder.finish(256);
        starlight::DeviceArena hm_arena(hm_bytes);
        starlight::PagedKVPool hm_pool({hm_arena.base(), hm_arena.capacity()}, hm_layout);
        bool threw = false;
        try {
            static_cast<void>(hm_pool.host_page_layout());
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        if (!threw) { return fail("HeadMajor host mirror must be refused"); }
    }

    std::cout << "paged_kv host mirror tests: ALL PASS\n";
    return 0;
}
