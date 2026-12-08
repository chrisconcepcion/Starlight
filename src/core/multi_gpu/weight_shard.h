#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace starlight::multi_gpu {

enum class SplitSpec {
    ColumnN,
    RowK,
    Replicate,
};

struct ShardGeometry {
    std::uint64_t rows           = 0;
    std::uint64_t columns        = 0;
    std::uint64_t group_size     = 0;
    std::uint64_t groups_per_row = 0;
    std::uint64_t low_bpg        = 0;
    std::uint64_t high_bpg       = 0;

    std::uint64_t low_plane_bytes    = 0;
    std::uint64_t high_plane_offset  = 0;
    std::uint64_t high_plane_bytes   = 0;
    std::uint64_t scale_plane_offset = 0;
    std::uint64_t scale_plane_bytes  = 0;
    std::uint64_t encoded_bytes      = 0;
};

ShardGeometry row_split_geometry(std::uint64_t rows, std::uint64_t columns, std::uint64_t group_size,
                                 std::uint64_t low_bpg, std::uint64_t high_bpg);

struct ShardOutput {
    void* payload = nullptr;
    ShardGeometry geom;
};

ShardOutput shard_row_split(const void* src_payload, const ShardGeometry& src_geom, SplitSpec spec,
                            int rank, int num_ranks, void* dest_base, std::size_t dest_capacity,
                            cudaStream_t stream);

struct RowRange {
    std::uint64_t src_row0 = 0;
    std::uint64_t count    = 0;
};
ShardOutput shard_row_ranges(const void* src_payload, const ShardGeometry& src_geom,
                             const std::vector<RowRange>& ranges, void* dest_base,
                             std::size_t dest_capacity, cudaStream_t stream);

ShardOutput shard_contiguous(const void* src_payload, std::uint64_t rows, std::uint64_t columns,
                             std::uint64_t word_bytes, SplitSpec spec, int rank, int num_ranks,
                             void* dest_base, std::size_t dest_capacity, cudaStream_t stream);

}
