#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "artifact/materializer.h"
#include "artifact/reader.h"
#include "core/device.h"
#include "core/multi_gpu/weight_shard.h"

namespace starlight::targets::qwen3_6_27b::detail {

enum class TpRole { MultiRangeGateUp, MultiRangeQKV, MultiRangeQK, MultiRangeGV, MultiRangeGQK,
                    MultiRangeGZ, MultiRangeGQKV, GdnConv, RowK, ColumnN, Replicate };

[[nodiscard]] TpRole classify_tp(const std::string& name);

struct TpLocalShape {
    std::int32_t rows     = 0;
    std::int32_t columns  = 0;
    [[nodiscard]] bool sharded() const noexcept { return rows > 0; }
};
[[nodiscard]] TpLocalShape tp_local_shape(TpRole role, int rank, int world, std::int32_t full_rows,
                                          std::int32_t full_columns);

void requant_bf16_row_to_w8g32(const std::uint16_t* src, std::uint32_t columns,
                               std::uint8_t* codes_dst, std::uint16_t* scales_dst);

struct Nvfp4ShardSpec {
    std::uint64_t columns = 0;
    std::uint64_t col0    = 0;
    std::vector<multi_gpu::RowRange> rows;
};
[[nodiscard]] std::vector<std::uint8_t>
nvfp4_shard_image(const std::uint8_t* full_payload, std::uint64_t full_rows,
                  std::uint64_t full_cols, const Nvfp4ShardSpec& spec);

[[nodiscard]] artifact::MaterializedArtifact
materialize_tp(const artifact::Reader& reader, int rank, int world,
               const DeviceContext& device, artifact::LoadProgress* progress = nullptr,
               bool include_mtp = true);

[[nodiscard]] std::uint64_t tp_place_capacity(const artifact::Reader& reader, int world,
                                              bool include_mtp);

}
