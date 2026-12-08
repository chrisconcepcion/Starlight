#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/multi_gpu/weight_shard.h"

namespace starlight::targets::qwen3_6_27b::detail {

struct GgmlColRange {
    std::uint64_t col0    = 0;
    std::uint64_t columns = 0;
};

struct GgmlShardSpec {
    std::vector<multi_gpu::RowRange> rows;
    std::vector<GgmlColRange> cols;
};

inline constexpr std::uint64_t kGgmlBlockWeights = 256;
inline constexpr std::uint64_t kGdnKHeadsFull = 16;
inline constexpr std::uint64_t kGdnVPerK      = 3;
inline constexpr std::uint64_t kGdnHeadCols   = 128;

[[nodiscard]] inline std::vector<GgmlColRange> ggml_rowk_cols_raw(bool tiled_v, int rank, int world, std::uint64_t full_cols) {
    if (world < 1 || rank < 0 || rank >= world) { throw std::invalid_argument("ggml shard: bad rank/world"); }
    const auto w = static_cast<std::uint64_t>(world);
    const auto r = static_cast<std::uint64_t>(rank);
    if (!tiled_v) {
        if (full_cols % w != 0 || (full_cols / w) % kGgmlBlockWeights != 0) {
            throw std::invalid_argument("ggml shard: " + std::to_string(full_cols) +
                                        " columns do not split into whole 256-weight blocks at world=" + std::to_string(world));
        }
        const std::uint64_t local = full_cols / w;
        return {{r * local, local}};
    }
    if (full_cols != kGdnKHeadsFull * kGdnVPerK * kGdnHeadCols) {
        throw std::invalid_argument("ggml shard: tiled-V tensor of " + std::to_string(full_cols) + " columns is not the 16 x 3 x 128 GDN output");
    }
    if (kGdnKHeadsFull % w != 0 || ((kGdnKHeadsFull / w) * kGdnHeadCols) % kGgmlBlockWeights != 0) {
        throw std::invalid_argument("ggml shard: 16 K heads do not split into whole 256-weight blocks at world=" + std::to_string(world));
    }
    const std::uint64_t kl = kGdnKHeadsFull / w;
    std::vector<GgmlColRange> out;
    for (std::uint64_t v = 0; v < kGdnVPerK; ++v) { out.push_back({(v * kGdnKHeadsFull + r * kl) * kGdnHeadCols, kl * kGdnHeadCols}); }
    return out;
}

[[nodiscard]] inline std::uint64_t ggml_shard_bytes_raw(std::uint64_t rows, std::uint64_t columns, std::uint64_t block_bytes) {
    if (columns % kGgmlBlockWeights != 0) { throw std::invalid_argument("ggml shard: columns are not whole 256-weight blocks"); }
    return rows * (columns / kGgmlBlockWeights) * block_bytes;
}

[[nodiscard]] inline std::vector<std::uint8_t>
ggml_shard_image_raw(const std::uint8_t* full_payload, std::uint64_t full_rows, std::uint64_t full_cols, std::uint64_t block_bytes,
                     const GgmlShardSpec& spec) {
    if (full_cols % kGgmlBlockWeights != 0) { throw std::invalid_argument("ggml shard: columns are not whole 256-weight blocks"); }
    const std::uint64_t full_row_bytes = (full_cols / kGgmlBlockWeights) * block_bytes;
    std::uint64_t dst_rows = 0;
    for (const multi_gpu::RowRange& rg : spec.rows) {
        if (rg.count == 0 || rg.src_row0 + rg.count > full_rows) { throw std::invalid_argument("ggml shard: row range outside the tensor"); }
        dst_rows += rg.count;
    }
    std::vector<GgmlColRange> cols = spec.cols;
    if (cols.empty()) { cols.push_back({0, full_cols}); }
    std::uint64_t dst_cols = 0;
    for (const GgmlColRange& c : cols) {
        if (c.columns == 0 || c.col0 % kGgmlBlockWeights != 0 || c.columns % kGgmlBlockWeights != 0 || c.col0 + c.columns > full_cols) {
            throw std::invalid_argument("ggml shard: column range is not whole 256-weight blocks inside the tensor");
        }
        dst_cols += c.columns;
    }
    if (dst_rows == 0) { throw std::invalid_argument("ggml shard: empty row selection"); }
    const std::uint64_t dst_row_bytes = (dst_cols / kGgmlBlockWeights) * block_bytes;
    std::vector<std::uint8_t> image(static_cast<std::size_t>(dst_rows * dst_row_bytes));
    std::uint64_t dr = 0;
    for (const multi_gpu::RowRange& rg : spec.rows) {
        for (std::uint64_t i = 0; i < rg.count; ++i, ++dr) {
            const std::uint8_t* src_row = full_payload + (rg.src_row0 + i) * full_row_bytes;
            std::uint8_t* dst_row       = image.data() + dr * dst_row_bytes;
            std::uint64_t off           = 0;
            for (const GgmlColRange& c : cols) {
                const std::uint64_t nbytes = (c.columns / kGgmlBlockWeights) * block_bytes;
                std::memcpy(dst_row + off, src_row + (c.col0 / kGgmlBlockWeights) * block_bytes, static_cast<std::size_t>(nbytes));
                off += nbytes;
            }
        }
    }
    return image;
}

}
