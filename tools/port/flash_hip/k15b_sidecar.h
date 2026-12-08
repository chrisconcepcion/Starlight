#pragma once
#include <cstddef>
#include <cstdint>

#include "k15_sidecar.h"

namespace starlight::flash_next::k15b {

constexpr char kMagic[8] = {'N', 'K', '1', '5', 'S', 'U', 'B', '1'};
constexpr std::uint32_t kVersion = 1;
constexpr int kMaxChunks = 64;

struct Entry {
    std::uint32_t layer = 0, pad = 0;
    std::uint64_t offset = 0;
    std::uint64_t mask = 0;
    std::uint64_t rec_bytes = 0;
};

struct Header {
    char magic[8];
    std::uint32_t version, n_layers, n_expert, chunk_experts;
    std::uint64_t a_fingerprint, file_bytes, reserved[2];
    Entry entries[k15::kMaxLayers];
};
static_assert(sizeof(Entry) == 32, "Entry layout");
static_assert(sizeof(Header) <= k15::kHeaderBytes, "Header must fit its 16 KiB page");

}
