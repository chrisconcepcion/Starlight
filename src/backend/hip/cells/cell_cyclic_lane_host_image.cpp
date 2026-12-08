#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/layout.h"
#include "cell_common.h"

#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <vector>

using namespace cell;
using namespace starlight;

namespace {

constexpr std::uint32_t kLayers   = 3;
constexpr std::uint32_t kCapacity = 300;
constexpr std::int32_t kHeads     = 2;
constexpr std::int32_t kHeadDim   = 64;
constexpr std::int32_t kLanes     = 3;

unsigned char pattern(int generation, int lane, std::uint32_t layer, int kv, std::size_t i) {
    return static_cast<unsigned char>((i * 131u + static_cast<std::size_t>(lane) * 17u + layer * 7u + static_cast<std::size_t>(kv) * 3u +
                                       static_cast<std::size_t>(generation) * 61u + 5u) & 0xFFu);
}

std::vector<unsigned char> host_lane(const CyclicKVCache& c, int generation, int lane) {
    std::vector<unsigned char> out;
    for (std::uint32_t layer = 0; layer < c.layer_count(); ++layer) {
        const auto v = c.layer_view(layer);
        for (int kv = 0; kv < 2; ++kv) {
            const Tensor s = (kv == 0 ? v.k : v.v).slice(3, lane, 1);
            for (std::size_t i = 0; i < s.bytes(); ++i) { out.push_back(pattern(generation, lane, layer, kv, i)); }
        }
    }
    return out;
}

void upload_lane(CyclicKVCache& c, int generation, int lane) {
    for (std::uint32_t layer = 0; layer < c.layer_count(); ++layer) {
        const auto v = c.layer_view(layer);
        for (int kv = 0; kv < 2; ++kv) {
            const Tensor s = (kv == 0 ? v.k : v.v).slice(3, lane, 1);
            std::vector<unsigned char> h(s.bytes());
            for (std::size_t i = 0; i < h.size(); ++i) { h[i] = pattern(generation, lane, layer, kv, i); }
            CELL_HIP(hipMemcpy(s.data, h.data(), h.size(), hipMemcpyHostToDevice));
        }
    }
}

void wipe_lane(CyclicKVCache& c, int lane) {
    for (std::uint32_t layer = 0; layer < c.layer_count(); ++layer) {
        const auto v = c.layer_view(layer);
        for (int kv = 0; kv < 2; ++kv) {
            const Tensor s = (kv == 0 ? v.k : v.v).slice(3, lane, 1);
            CELL_HIP(hipMemset(s.data, 0, s.bytes()));
        }
    }
}

std::vector<unsigned char> download_lane(const CyclicKVCache& c, int lane) {
    std::vector<unsigned char> out;
    for (std::uint32_t layer = 0; layer < c.layer_count(); ++layer) {
        const auto v = c.layer_view(layer);
        for (int kv = 0; kv < 2; ++kv) {
            const Tensor s = (kv == 0 ? v.k : v.v).slice(3, lane, 1);
            std::vector<unsigned char> h(s.bytes());
            CELL_HIP(hipMemcpy(h.data(), s.data, h.size(), hipMemcpyDeviceToHost));
            out.insert(out.end(), h.begin(), h.end());
        }
    }
    return out;
}

template <typename F>
bool throws(F&& f) {
    try {
        f();
    } catch (const std::exception&) {
        return true;
    }
    return false;
}

}

int main() {
    LayoutBuilder builder;
    const CyclicKVCacheLayout layout = plan_cyclic_kv_cache(builder, kLayers, kCapacity, kHeads, kHeadDim, kLanes);
    DeviceBuffer backing(builder.finish(256));
    backing.fill(0);
    CyclicKVCache cache(DeviceSpan{backing.p, backing.bytes}, layout);
    GpuStream stream = nullptr;

    const std::size_t expect_bytes = static_cast<std::size_t>(kLayers) * 2u * cache.padded_capacity() * kHeads * kHeadDim * 2u;
    check(cache.lane_image_bytes() == expect_bytes, "A1 lane_image_bytes == layers*2*padded*heads*head_dim*2");
    check(cache.padded_capacity() == 384u, "A1 the geometry pads 300 -> 384 (the image is padded-capacity wide)");

    for (int lane = 0; lane < kLanes; ++lane) { upload_lane(cache, 1, lane); }
    std::vector<std::vector<unsigned char>> before(kLanes);
    for (int lane = 0; lane < kLanes; ++lane) { before[lane] = download_lane(cache, lane); }

    std::vector<unsigned char> image(cache.lane_image_bytes(), 0xEE);
    cache.copy_lane_to_host(1, image.data(), image.size(), stream);
    CELL_HIP(hipDeviceSynchronize());
    check(image == host_lane(cache, 1, 1), "A2 the image is [K,V] per layer in layer order, byte-identical to the host-built expectation");
    check(image == before[1], "A2 the image equals the lane's device content");
    check(image != before[0] && image != before[2], "A2 the three lanes carry distinct content (the cell can tell lanes apart)");

    bool untouched = true;
    for (int lane = 0; lane < kLanes; ++lane) { untouched &= download_lane(cache, lane) == before[lane]; }
    check(untouched, "A4 the capture changed no lane");

    wipe_lane(cache, 1);
    check(download_lane(cache, 1) != before[1], "A3 precondition: the wipe really destroyed lane 1");
    cache.copy_lane_from_host(1, image.data(), image.size(), stream);
    CELL_HIP(hipDeviceSynchronize());
    check(download_lane(cache, 1) == before[1], "A3 wipe + restore returns lane 1 byte-for-byte");
    check(download_lane(cache, 0) == before[0] && download_lane(cache, 2) == before[2], "A4 the restore left lanes 0 and 2 untouched");

    upload_lane(cache, 2, 1);
    check(download_lane(cache, 1) == host_lane(cache, 2, 1), "A5 precondition: lane 1 now holds the 'later' content");
    cache.copy_lane_from_host(1, image.data(), image.size(), stream);
    CELL_HIP(hipDeviceSynchronize());
    const auto restored = download_lane(cache, 1);
    check(restored == before[1], "A5 the restore brings back the checkpoint-time ring");
    const auto later = host_lane(cache, 2, 1);
    std::size_t stale = 0;
    for (std::size_t i = 0; i < restored.size(); ++i) { stale += restored[i] == later[i] && before[1][i] != later[i]; }
    check(stale == 0, "A5 no byte of the later (stale) ring survives the restore");

    check(throws([&] { cache.copy_lane_to_host(1, image.data(), image.size() - 1, stream); }), "A6 a short image is refused (to host)");
    check(throws([&] { cache.copy_lane_from_host(1, image.data(), image.size() + 1, stream); }), "A6 an oversized image is refused (from host)");
    check(throws([&] { cache.copy_lane_from_host(1, nullptr, image.size(), stream); }), "A6 a null image is refused");
    check(throws([&] { cache.copy_lane_to_host(kLanes, image.data(), image.size(), stream); }), "A6 lane == lane_capacity is refused");
    check(throws([&] { cache.copy_lane_from_host(-1, image.data(), image.size(), stream); }), "A6 a negative lane is refused");
    check(download_lane(cache, 1) == before[1], "A6 the refusals copied nothing");

    std::vector<unsigned char> corrupt = image;
    corrupt[corrupt.size() / 2] ^= 0x01;
    wipe_lane(cache, 1);
    cache.copy_lane_from_host(1, corrupt.data(), corrupt.size(), stream);
    CELL_HIP(hipDeviceSynchronize());
    check(download_lane(cache, 1) != before[1], "F one flipped byte in the image is seen by the comparator");
    std::vector<unsigned char> wrong(cache.lane_image_bytes());
    cache.copy_lane_to_host(0, wrong.data(), wrong.size(), stream);
    CELL_HIP(hipDeviceSynchronize());
    cache.copy_lane_from_host(1, wrong.data(), wrong.size(), stream);
    CELL_HIP(hipDeviceSynchronize());
    check(download_lane(cache, 1) != before[1], "F restoring the WRONG lane's image is seen by the comparator");

    return finish();
}
