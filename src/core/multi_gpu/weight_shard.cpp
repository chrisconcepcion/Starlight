#include "core/multi_gpu/weight_shard.h"

#include "core/device.h"

#include <cstring>
#include <stdexcept>

namespace starlight::multi_gpu {
namespace {

constexpr std::uint64_t kTensorAlignment = 256;

std::uint64_t align_up(std::uint64_t v, std::uint64_t a) { return (v + a - 1) / a * a; }

void check_div(std::uint64_t a, std::uint64_t b, const char* what) {
    if (b == 0 || (a % b) != 0) {
        throw std::runtime_error(std::string("shard: ") + what + " not evenly divisible");
    }
}

void copy_plane(const unsigned char* src, unsigned char* dst, std::uint64_t src_off,
                std::uint64_t dst_off, std::uint64_t bytes, cudaStream_t stream) {
    if (bytes == 0) {
        return;
    }
    const cudaError_t e =
        cudaMemcpyAsync(dst + dst_off, src + src_off, bytes, cudaMemcpyDefault, stream);
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("cudaMemcpyAsync failed: ") +
                                 cudaGetErrorString(e));
    }
}

}

ShardGeometry row_split_geometry(std::uint64_t rows, std::uint64_t columns, std::uint64_t group_size,
                                 std::uint64_t low_bpg, std::uint64_t high_bpg) {
    ShardGeometry g;
    g.rows         = rows;
    g.columns      = columns;
    g.group_size   = group_size;
    g.groups_per_row = columns / group_size;
    g.low_bpg      = low_bpg;
    g.high_bpg     = high_bpg;
    const std::uint64_t groups = rows * g.groups_per_row;
    g.low_plane_bytes    = groups * low_bpg;
    g.high_plane_bytes   = groups * high_bpg;
    g.scale_plane_bytes  = groups * 2;
    g.high_plane_offset  = align_up(g.low_plane_bytes, kTensorAlignment);
    g.scale_plane_offset = g.high_plane_offset + align_up(g.high_plane_bytes, kTensorAlignment);
    g.encoded_bytes      = g.scale_plane_offset + g.scale_plane_bytes;
    return g;
}

ShardOutput shard_row_split(const void* src_payload, const ShardGeometry& src, SplitSpec spec,
                            int rank, int num_ranks, void* dest_base, std::size_t dest_capacity,
                            cudaStream_t stream) {
    const unsigned char* s = static_cast<const unsigned char*>(src_payload);
    unsigned char* d       = static_cast<unsigned char*>(dest_base);
    ShardOutput out;

    std::uint64_t rows_r, gpr_r;
    if (spec == SplitSpec::ColumnN) {
        check_div(src.rows, static_cast<std::uint64_t>(num_ranks), "rows for ColumnN");
        rows_r = src.rows / static_cast<std::uint64_t>(num_ranks);
        gpr_r  = src.groups_per_row;
        out.geom = row_split_geometry(rows_r, src.columns, src.group_size, src.low_bpg, src.high_bpg);
    } else if (spec == SplitSpec::RowK) {
        check_div(src.groups_per_row, static_cast<std::uint64_t>(num_ranks), "groups/row for RowK");
        rows_r = src.rows;
        gpr_r  = src.groups_per_row / static_cast<std::uint64_t>(num_ranks);
        out.geom = row_split_geometry(src.rows, src.columns / static_cast<std::uint64_t>(num_ranks),
                                      src.group_size, src.low_bpg, src.high_bpg);
    } else {
        rows_r = src.rows;
        gpr_r  = src.groups_per_row;
        out.geom = src;
    }
    if (out.geom.encoded_bytes > dest_capacity) {
        throw std::runtime_error("shard: dest_capacity too small");
    }
    out.payload = dest_base;

    const std::uint64_t r = static_cast<std::uint64_t>(rank);
    if (spec == SplitSpec::ColumnN || spec == SplitSpec::Replicate) {
        const std::uint64_t row0 = (spec == SplitSpec::ColumnN) ? r * rows_r : 0;
        const std::uint64_t nrows = (spec == SplitSpec::ColumnN) ? rows_r : src.rows;
        const std::uint64_t gpr = src.groups_per_row;
        copy_plane(s, d, row0 * gpr * src.low_bpg, 0, nrows * gpr * src.low_bpg, stream);
        if (src.high_bpg > 0) {
            copy_plane(s, d, src.high_plane_offset + row0 * gpr * src.high_bpg,
                       out.geom.high_plane_offset, nrows * gpr * src.high_bpg, stream);
        }
        copy_plane(s, d, src.scale_plane_offset + row0 * gpr * 2, out.geom.scale_plane_offset,
                   nrows * gpr * 2, stream);
    } else {
        const std::uint64_t g0 = r * gpr_r;
        for (std::uint64_t i = 0; i < src.rows; ++i) {
            const std::uint64_t src_gid = i * src.groups_per_row + g0;
            const std::uint64_t dst_gid = i * gpr_r;
            copy_plane(s, d, src_gid * src.low_bpg, dst_gid * out.geom.low_bpg,
                       gpr_r * src.low_bpg, stream);
            if (src.high_bpg > 0) {
                copy_plane(s, d, src.high_plane_offset + src_gid * src.high_bpg,
                           out.geom.high_plane_offset + dst_gid * out.geom.high_bpg,
                           gpr_r * src.high_bpg, stream);
            }
            copy_plane(s, d, src.scale_plane_offset + src_gid * 2,
                       out.geom.scale_plane_offset + dst_gid * 2, gpr_r * 2, stream);
        }
    }
    return out;
}

ShardOutput shard_row_ranges(const void* src_payload, const ShardGeometry& src,
                             const std::vector<RowRange>& ranges, void* dest_base,
                             std::size_t dest_capacity, cudaStream_t stream) {
    const unsigned char* s = static_cast<const unsigned char*>(src_payload);
    unsigned char* d       = static_cast<unsigned char*>(dest_base);
    ShardOutput out;

    std::uint64_t total_rows = 0;
    for (const RowRange& r : ranges) {
        if (r.src_row0 + r.count > src.rows) {
            throw std::runtime_error("shard: row range exceeds source rows");
        }
        total_rows += r.count;
    }
    out.geom = row_split_geometry(total_rows, src.columns, src.group_size, src.low_bpg,
                                  src.high_bpg);
    if (out.geom.encoded_bytes > dest_capacity) {
        throw std::runtime_error("shard: dest_capacity too small");
    }
    out.payload = dest_base;

    std::uint64_t dst_row0 = 0;
    for (const RowRange& r : ranges) {
        if (r.count == 0) { continue; }
        const std::uint64_t groups = r.count * src.groups_per_row;
        copy_plane(s, d, r.src_row0 * src.groups_per_row * src.low_bpg,
                   dst_row0 * src.groups_per_row * out.geom.low_bpg, groups * src.low_bpg, stream);
        if (src.high_bpg > 0) {
            copy_plane(s, d, src.high_plane_offset + r.src_row0 * src.groups_per_row * src.high_bpg,
                       out.geom.high_plane_offset + dst_row0 * src.groups_per_row * out.geom.high_bpg,
                       groups * src.high_bpg, stream);
        }
        copy_plane(s, d, src.scale_plane_offset + r.src_row0 * src.groups_per_row * 2,
                   out.geom.scale_plane_offset + dst_row0 * src.groups_per_row * 2, groups * 2,
                   stream);
        dst_row0 += r.count;
    }
    return out;
}

ShardOutput shard_contiguous(const void* src_payload, std::uint64_t rows, std::uint64_t columns,
                             std::uint64_t word_bytes, SplitSpec spec, int rank, int num_ranks,
                             void* dest_base, std::size_t dest_capacity, cudaStream_t stream) {
    const unsigned char* s = static_cast<const unsigned char*>(src_payload);
    unsigned char* d       = static_cast<unsigned char*>(dest_base);
    ShardOutput out;
    out.payload = dest_base;

    const std::uint64_t r = static_cast<std::uint64_t>(rank);
    if (spec == SplitSpec::ColumnN) {
        check_div(rows, static_cast<std::uint64_t>(num_ranks), "rows for ColumnN contiguous");
        const std::uint64_t rows_r = rows / static_cast<std::uint64_t>(num_ranks);
        out.geom.rows = rows_r;
        out.geom.columns = columns;
        out.geom.encoded_bytes = rows_r * columns * word_bytes;
        if (out.geom.encoded_bytes > dest_capacity) {
            throw std::runtime_error("shard: dest_capacity too small (contiguous ColumnN)");
        }
        copy_plane(s, d, r * rows_r * columns * word_bytes, 0, rows_r * columns * word_bytes, stream);
    } else if (spec == SplitSpec::RowK) {
        check_div(columns, static_cast<std::uint64_t>(num_ranks), "cols for RowK contiguous");
        const std::uint64_t cols_r = columns / static_cast<std::uint64_t>(num_ranks);
        out.geom.rows = rows;
        out.geom.columns = cols_r;
        out.geom.encoded_bytes = rows * cols_r * word_bytes;
        if (out.geom.encoded_bytes > dest_capacity) {
            throw std::runtime_error("shard: dest_capacity too small (contiguous RowK)");
        }
        for (std::uint64_t i = 0; i < rows; ++i) {
            copy_plane(s, d, (i * columns + r * cols_r) * word_bytes, i * cols_r * word_bytes,
                       cols_r * word_bytes, stream);
        }
    } else {
        out.geom.rows = rows;
        out.geom.columns = columns;
        out.geom.encoded_bytes = rows * columns * word_bytes;
        if (out.geom.encoded_bytes > dest_capacity) {
            throw std::runtime_error("shard: dest_capacity too small (contiguous Replicate)");
        }
        copy_plane(s, d, 0, 0, rows * columns * word_bytes, stream);
    }
    return out;
}

}
