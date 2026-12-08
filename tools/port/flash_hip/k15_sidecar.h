#pragma once
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "artifact/gguf_reader.h"

namespace starlight::flash_next::k15 {

constexpr char kMagic[8] = {'N', 'K', '1', '5', 'E', 'X', 'P', '1'};
constexpr std::uint32_t kVersion = 1;
constexpr std::size_t kHeaderBytes = 16384;
constexpr std::size_t kAlign = 4096;
constexpr int kMaxLayers = 256;

struct Entry {
    std::uint32_t layer = 0, pad = 0;
    std::uint64_t offset = 0;
    std::uint64_t rec_bytes = 0;
    std::uint64_t gate_b = 0, up_b = 0, down_b = 0;
};

struct Header {
    char magic[8];
    std::uint32_t version, n_layers, n_expert, pad;
    std::uint64_t fingerprint, file_bytes, reserved[2];
    Entry entries[kMaxLayers];
};
static_assert(sizeof(Entry) == 48, "Entry layout");
static_assert(sizeof(Header) <= kHeaderBytes, "Header must fit its 16 KiB page");

inline std::uint64_t fnv(std::uint64_t h, const void* p, std::size_t n) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 0x100000001b3ULL;
    return h;
}

inline std::uint64_t mix_model(std::uint64_t h, const artifact::GgufModel& m) {
    for (std::size_t s = 0; s < m.shard_count(); ++s) {
        const std::uint64_t b = m.file_bytes(s);
        h = fnv(h, &b, sizeof b);
    }
    return h;
}

inline std::uint64_t mix_layer(std::uint64_t h, const artifact::GgufTensorInfo* const slabs[3]) {
    for (int s = 0; s < 3; ++s) {
        const artifact::GgufTensorInfo* t = slabs[s];
        const std::uint64_t nb = t->nbytes;
        const std::uint32_t ty = t->type_id;
        h = fnv(h, &ty, sizeof ty);
        h = fnv(h, &nb, sizeof nb);
        if (!t->data || nb < 3 * kAlign) continue;
        const std::uint64_t offs[3] = {0, (nb / 2) & ~std::uint64_t(kAlign - 1), nb - kAlign};
        for (std::uint64_t o : offs) h = fnv(h, t->data + o, kAlign);
    }
    return h;
}

}
