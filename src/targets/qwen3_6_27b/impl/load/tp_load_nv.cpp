#include "load/tp_load.h"

#include "artifact/materializer.h"
#include "core/arena.h"
#include "core/device.h"
#include "core/multi_gpu/tp_env.h"
#include "core/multi_gpu/weight_shard.h"
#include "core/route_print.h"
#include "ops/linear/q2/q2_pair_codebook_splice.h"
#include "ops/linear/q2/q2_quad_codebook_splice.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace starlight::targets::qwen3_6_27b::detail {

using namespace starlight::artifact;
using multi_gpu::RowRange;
using multi_gpu::ShardGeometry;
using multi_gpu::ShardOutput;
using multi_gpu::SplitSpec;

namespace {

constexpr std::uint64_t kAlign = 256;

std::uint64_t align_up(std::uint64_t v) { return (v + kAlign - 1) & ~(kAlign - 1); }

ShardGeometry to_shard(const RowSplitGeometry& g) {
    ShardGeometry s;
    s.rows               = g.rows;
    s.columns            = g.columns;
    s.group_size         = g.group_size;
    s.groups_per_row     = g.groups_per_row;
    s.low_bpg            = g.low_bytes_per_group;
    s.high_bpg           = g.high_bytes_per_group;
    s.low_plane_bytes    = g.low_plane_bytes;
    s.high_plane_offset  = g.high_plane_offset;
    s.high_plane_bytes   = g.high_plane_bytes;
    s.scale_plane_offset = g.scale_plane_offset;
    s.scale_plane_bytes  = g.scale_plane_bytes;
    s.encoded_bytes      = g.encoded_bytes;
    return s;
}

}

[[nodiscard]] inline float bfloat16_to_f32(std::uint16_t bits) {
    const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16U;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

void requant_bf16_row_to_w8g32(const std::uint16_t* src, std::uint32_t columns,
                               std::uint8_t* codes_dst, std::uint16_t* scales_dst) {
    constexpr std::uint32_t kGroup   = 32;
    constexpr double      kQmax      = 127.0;
    constexpr std::uint16_t kF16MinSubnormal = 0x0001;
    for (std::uint32_t g = 0; g < columns / kGroup; ++g) {
        float max_abs = 0.0F;
        for (std::uint32_t j = 0; j < kGroup; ++j) {
            const float v = bfloat16_to_f32(src[g * kGroup + j]);
            if (!std::isfinite(v)) {
                throw std::runtime_error("tp bf16 requant: non-finite source value");
            }
            const float a = std::fabs(v);
            if (a > max_abs) max_abs = a;
        }
        const float raw_scale = static_cast<float>(static_cast<double>(max_abs) / kQmax);
        std::uint16_t scale_bits = __half_as_ushort(__float2half(raw_scale));
        if (max_abs > 0.0F && scale_bits == 0) {
            scale_bits = kF16MinSubnormal;
        }
        if (max_abs > 0.0F && (raw_scale > 65504.0F || (scale_bits & 0x7C00U) == 0x7C00U)) {
            throw std::runtime_error("tp bf16 requant: f16 scale overflow (group amax too large)");
        }
        float recip = 0.0F;
        if (scale_bits != 0) {
            recip = static_cast<float>(1.0 / static_cast<double>(
                __half2float(__ushort_as_half(scale_bits))));
        }
        for (std::uint32_t j = 0; j < kGroup; ++j) {
            const float scaled = bfloat16_to_f32(src[g * kGroup + j]) * recip;
            float q = std::nearbyint(scaled);
            if (q > kQmax) q = static_cast<float>(kQmax);
            if (q < -kQmax) q = static_cast<float>(-kQmax);
            codes_dst[g * kGroup + j] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
        }
        scales_dst[g] = scale_bits;
    }
}

namespace {

void nvfp4_scales_transform(const std::uint8_t* from, std::uint8_t* to, std::uint64_t rows,
                            std::uint64_t cols, bool stored_to_natural) {
    const std::uint64_t gpr = cols / 16;
    const std::uint64_t k_tiles = cols / 64;
    for (std::uint64_t n = 0; n < rows; ++n) {
        const std::uint64_t m = n / 128;
        const std::uint64_t a = (n % 128) / 32;
        const std::uint64_t b = n % 32;
        for (std::uint64_t j = 0; j < gpr; ++j) {
            const std::uint64_t kt = j / 4;
            const std::uint64_t c  = j % 4;
            const std::uint64_t stored  = ((m * k_tiles + kt) * 32 + b) * 16 + a * 4 + c;
            const std::uint64_t natural = n * gpr + j;
            if (stored_to_natural) to[natural] = from[stored];
            else                   to[stored]  = from[natural];
        }
    }
}

}

std::vector<std::uint8_t>
nvfp4_shard_image(const std::uint8_t* full_payload, std::uint64_t full_rows,
                  std::uint64_t full_cols, const Nvfp4ShardSpec& spec) {
    const std::array<std::uint64_t, 2> full_shape = {full_rows, full_cols};
    const BlockScaleGeometry sg = block_scale_geometry(NumericFormat::NVFP4, full_shape);
    std::uint64_t dst_rows = 0;
    for (const RowRange& r : spec.rows) dst_rows += r.count;
    if (dst_rows == 0 || dst_rows % 128 != 0 || spec.columns % 64 != 0 ||
        spec.col0 % 64 != 0 || spec.col0 + spec.columns > full_cols) {
        throw std::runtime_error("nvfp4 shard: local shape/offset violates blockscale contract");
    }
    const std::array<std::uint64_t, 2> dst_shape = {dst_rows, spec.columns};
    const BlockScaleGeometry dg = block_scale_geometry(NumericFormat::NVFP4, dst_shape);

    std::vector<std::uint8_t> image(dg.encoded_bytes, 0);
    const std::uint64_t src_stride  = full_cols / 2;
    const std::uint64_t dst_stride  = spec.columns / 2;
    const std::uint64_t src_col_off = spec.col0 / 2;
    std::uint64_t dr = 0;
    for (const RowRange& rg : spec.rows) {
        for (std::uint64_t i = 0; i < rg.count; ++i, ++dr) {
            std::memcpy(image.data() + dr * dst_stride,
                        full_payload + (rg.src_row0 + i) * src_stride + src_col_off, dst_stride);
        }
    }
    std::vector<std::uint8_t> nat_full(static_cast<std::size_t>(full_rows) * (full_cols / 16));
    nvfp4_scales_transform(full_payload + sg.scale_plane_offset, nat_full.data(), full_rows,
                           full_cols, true);
    std::vector<std::uint8_t> nat_dst(static_cast<std::size_t>(dst_rows) * dg.groups_per_row);
    const std::uint64_t src_gpr = full_cols / 16;
    const std::uint64_t dst_gpr = spec.columns / 16;
    const std::uint64_t src_g0  = spec.col0 / 16;
    dr = 0;
    for (const RowRange& rg : spec.rows) {
        for (std::uint64_t i = 0; i < rg.count; ++i, ++dr) {
            std::memcpy(nat_dst.data() + dr * dst_gpr,
                        nat_full.data() + (rg.src_row0 + i) * src_gpr + src_g0, dst_gpr);
        }
    }
    nvfp4_scales_transform(nat_dst.data(), image.data() + dg.scale_plane_offset, dst_rows,
                           spec.columns, false);
    std::memcpy(image.data() + dg.weight_divisor_offset,
                full_payload + sg.weight_divisor_offset, 4);
    return image;
}

bool is_ggml_block_format(NumericFormat format) noexcept {
    return format == NumericFormat::IQ4_XS || format == NumericFormat::IQ3_S || format == NumericFormat::IQ3_XXS;
}

std::uint64_t ggml_shard_bytes(NumericFormat format, std::uint64_t rows, std::uint64_t columns) {
    const std::array<std::uint64_t, 2> shape = {rows, columns};
    return ggml_block_geometry(format, shape).encoded_bytes;
}

std::vector<GgmlColRange> ggml_rowk_cols(StorageLayout layout, int rank, int world, std::uint64_t full_cols) {
    if (layout != StorageLayout::GgmlBlocksV1 && layout != StorageLayout::GgmlBlocksV1TiledV) {
        throw std::invalid_argument("ggml_rowk_cols: not a ggml-blocks layout");
    }
    return ggml_rowk_cols_raw(layout == StorageLayout::GgmlBlocksV1TiledV, rank, world, full_cols);
}

std::vector<std::uint8_t>
ggml_shard_image(const std::uint8_t* full_payload, NumericFormat format, std::uint64_t full_rows,
                 std::uint64_t full_cols, const GgmlShardSpec& spec) {
    const std::array<std::uint64_t, 2> full_shape = {full_rows, full_cols};
    const auto fg = ggml_block_geometry(format, full_shape);
    return ggml_shard_image_raw(full_payload, full_rows, full_cols, fg.block_bytes, spec);
}

namespace {

constexpr std::uint64_t kHeadRows = 128;

struct TpPartTable {
    std::vector<std::uint64_t> parts;
};

const std::vector<std::uint64_t>* tp_part_sizes(TpRole role) {
    static const std::vector<std::uint64_t> gate_up{17408, 17408};
    static const std::vector<std::uint64_t> qkv{6144, 1024, 6144, 1024};
    static const std::vector<std::uint64_t> qk{6144, 1024};
    static const std::vector<std::uint64_t> gv{6144, 1024};
    static const std::vector<std::uint64_t> gqk{2048, 2048};
    static const std::vector<std::uint64_t> gz{6144, 6144};
    static const std::vector<std::uint64_t> gqkv{2048, 2048, 6144, 6144};
    switch (role) {
        case TpRole::MultiRangeGateUp: return &gate_up;
        case TpRole::MultiRangeQKV:    return &qkv;
        case TpRole::MultiRangeQK:     return &qk;
        case TpRole::MultiRangeGV:     return &gv;
        case TpRole::MultiRangeGQK:    return &gqk;
        case TpRole::MultiRangeGZ:     return &gz;
        case TpRole::MultiRangeGQKV:   return &gqkv;
        default:                       return nullptr;
    }
}

const char* tp_role_name(TpRole role) {
    switch (role) {
        case TpRole::MultiRangeGateUp: return "MultiRangeGateUp";
        case TpRole::MultiRangeQKV:    return "MultiRangeQKV";
        case TpRole::MultiRangeQK:     return "MultiRangeQK";
        case TpRole::MultiRangeGV:     return "MultiRangeGV";
        case TpRole::MultiRangeGQK:    return "MultiRangeGQK";
        case TpRole::MultiRangeGZ:     return "MultiRangeGZ";
        case TpRole::MultiRangeGQKV:   return "MultiRangeGQKV";
        case TpRole::RowK:             return "RowK";
        case TpRole::ColumnN:          return "ColumnN";
        case TpRole::GdnConv:          return "GdnConv";
        case TpRole::Replicate:        return "Replicate";
    }
    return "TpRole?";
}

void require_world(int world) {
    if (world < 1) {
        throw std::invalid_argument("tp_load: world must be >= 1 (got " + std::to_string(world) + ")");
    }
}

void require_parts_divisible(TpRole role, const std::vector<std::uint64_t>& parts, int world) {
    for (const std::uint64_t p : parts) {
        if (p % static_cast<std::uint64_t>(world) != 0) {
            throw std::invalid_argument(std::string("tp_load: ") + tp_role_name(role) +
                                        " fused part of " + std::to_string(p) +
                                        " rows is not divisible by world=" + std::to_string(world));
        }
        if ((p / static_cast<std::uint64_t>(world)) % kHeadRows != 0) {
            throw std::invalid_argument(std::string("tp_load: ") + tp_role_name(role) +
                                        " per-rank slice of " + std::to_string(p / static_cast<std::uint64_t>(world)) +
                                        " rows (part " + std::to_string(p) + " / world " + std::to_string(world) +
                                        ") is not head-aligned (" + std::to_string(kHeadRows) + "-row heads)");
        }
    }
}

std::vector<RowRange> multi_ranges(TpRole role, int rank, int world) {
    const std::vector<std::uint64_t>* parts = tp_part_sizes(role);
    if (parts == nullptr) { return {}; }
    require_world(world);
    require_parts_divisible(role, *parts, world);
    const auto r = static_cast<std::uint64_t>(rank);
    std::vector<RowRange> out;
    out.reserve(parts->size());
    std::uint64_t base = 0;
    for (const std::uint64_t part : *parts) {
        const std::uint64_t h = part / static_cast<std::uint64_t>(world);
        out.push_back({base + r * h, h});
        base += part;
    }
    return out;
}

bool is_multi(TpRole role) {
    return role == TpRole::MultiRangeGateUp || role == TpRole::MultiRangeQKV ||
           role == TpRole::MultiRangeQK || role == TpRole::MultiRangeGV ||
           role == TpRole::MultiRangeGQK || role == TpRole::MultiRangeGZ ||
           role == TpRole::MultiRangeGQKV;
}

struct ObjPlan {
    std::size_t index   = 0;
    TpRole role         = TpRole::Replicate;
    bool sharded        = false;
    std::uint64_t bytes = 0;
};

}

inline bool is_gdn_control_projection(const std::string& name) {
    const auto ends = [&name](const char* s) {
        const std::size_t n = std::char_traits<char>::length(s);
        return name.size() >= n && name.compare(name.size() - n, n, s) == 0;
    };
    return ends("gdn/a_projection") || ends("gdn/b_projection");
}

TpRole classify_tp(const std::string& name) {
    std::string rel = name;
    const auto a = name.find("text/layers/");
    if (a != std::string::npos) {
        const auto b = name.find('/', a + 12);
        rel = (b == std::string::npos) ? std::string{} : name.substr(b + 1);
    }
    if (rel == "mlp/gate_up") return TpRole::MultiRangeGateUp;
    if (rel == "mlp/down")    return TpRole::RowK;
    if (rel == "attention/query_key_gate_value") return TpRole::MultiRangeQKV;
    if (rel == "attention/query_key")  return TpRole::MultiRangeQK;
    if (rel == "attention/gate_value") return TpRole::MultiRangeGV;
    if (rel == "gdn/query_key_value_z") return TpRole::MultiRangeGQKV;
    if (rel == "attention/output") return TpRole::RowK;
    if (rel == "gdn/query_key")    return TpRole::MultiRangeGQK;
    if (rel == "gdn/value_z")      return TpRole::MultiRangeGZ;
    if (rel == "gdn/convolution")  return TpRole::GdnConv;
    if (rel == "gdn/output")       return TpRole::RowK;

    if (name.rfind("mtp/layer/", 0) == 0) {
        std::string mtp_rel = name.substr(10);
        if (mtp_rel == "mlp/gate_up") return TpRole::MultiRangeGateUp;
        if (mtp_rel == "mlp/down") return TpRole::RowK;
        if (mtp_rel == "attention/query_key_gate_value") return TpRole::MultiRangeQKV;
        if (mtp_rel == "attention/output") return TpRole::RowK;
    }
    if (name == "text/output_head" || rel == "output/weight" || rel == "output_head") {
        return TpRole::ColumnN;
    }
    (void)name;
    return TpRole::Replicate;
}

TpLocalShape tp_local_shape(TpRole role, int rank, int world, std::int32_t full_rows,
                            std::int32_t full_columns) {
    const auto w = static_cast<std::int32_t>(world);
    (void)rank;
    require_world(world);
    switch (role) {
        case TpRole::MultiRangeGateUp:
        case TpRole::MultiRangeQKV:
        case TpRole::MultiRangeQK:
        case TpRole::MultiRangeGV:
        case TpRole::MultiRangeGQK:
        case TpRole::MultiRangeGZ:
        case TpRole::MultiRangeGQKV: {
            const std::vector<std::uint64_t>* parts = tp_part_sizes(role);
            std::uint64_t sum = 0;
            if (parts != nullptr) {
                require_parts_divisible(role, *parts, world);
                for (const std::uint64_t p : *parts) { sum += p; }
            }
            if (sum != static_cast<std::uint64_t>(full_rows)) {
                throw std::invalid_argument(std::string("tp_local_shape: ") + tp_role_name(role) +
                                            " artifact declares full_rows=" + std::to_string(full_rows) +
                                            " but the fused part table sums to " + std::to_string(sum) +
                                            " (world=" + std::to_string(world) + ")");
            }
            return {static_cast<std::int32_t>(sum / static_cast<std::uint64_t>(w)), full_columns};
        }
        case TpRole::RowK:               return {full_rows, full_columns / w};
        case TpRole::ColumnN:            return {full_rows / w, full_columns};
        case TpRole::GdnConv:            return {full_rows, full_columns / w};
        case TpRole::Replicate:          return {full_rows, full_columns};
    }
    return {0, 0};
}

namespace {

struct PlacementPlans {
    std::vector<ObjPlan> plans;
    std::uint64_t        capacity = 0;
    int                  placed_object_count = 0;
};

PlacementPlans build_placement_plans(const Reader& reader, int world, const bool include_mtp) {
    const auto& objs           = reader.objects();
    const std::size_t object_count = objs.size();
    PlacementPlans out;
    out.plans.resize(object_count);
    constexpr int kRank = 0;
    for (std::size_t i = 0; i < object_count; ++i) {
        const auto* t = std::get_if<TensorDescriptor>(&objs[i]);
        if (t == nullptr) continue;
        if (t->name.rfind("text/", 0) != 0 && t->name.rfind("mtp/", 0) != 0) { continue; }
        if (!include_mtp && t->name.rfind("mtp/", 0) == 0) { continue; }
        if (t->name.rfind("text/draft_head", 0) == 0) { continue; }
        const TpRole role = classify_tp(t->name);
        const bool sharded = role != TpRole::Replicate;
        std::uint64_t bytes;
        const bool mtp_q4_requant = t->name.rfind("mtp/", 0) == 0 &&
                                    t->format == NumericFormat::Q4G64_F16S;
        if (mtp_q4_requant) {
            const TpLocalShape loc =
                sharded ? tp_local_shape(role, kRank, world,
                                         static_cast<std::int32_t>(t->shape[0]),
                                         static_cast<std::int32_t>(t->shape[1]))
                        : TpLocalShape{static_cast<std::int32_t>(t->shape[0]),
                                       static_cast<std::int32_t>(t->shape[1])};
            bytes = multi_gpu::row_split_geometry(static_cast<std::uint64_t>(loc.rows),
                                                  static_cast<std::uint64_t>(loc.columns),
                                                  32, 32, 0)
                        .encoded_bytes;
        } else if (!sharded && t->format == NumericFormat::Q4G64_F16S &&
                   is_gdn_control_projection(t->name)) {
            bytes = t->shape[0] * t->shape[1] * 2u;
        } else if (sharded && role == TpRole::GdnConv) {
            bytes = (t->shape[1] / static_cast<std::uint64_t>(world)) * t->shape[0] * 2u;
        } else if (sharded && t->format == NumericFormat::BF16) {
            const TpLocalShape loc = tp_local_shape(role, kRank, world,
                                                    static_cast<std::int32_t>(t->shape[0]),
                                                    static_cast<std::int32_t>(t->shape[1]));
            bytes = multi_gpu::row_split_geometry(static_cast<std::uint64_t>(loc.rows),
                                                  static_cast<std::uint64_t>(loc.columns),
                                                  32, 32, 0)
                        .encoded_bytes;
        } else if (sharded && t->format == NumericFormat::NVFP4) {
            const TpLocalShape loc = tp_local_shape(role, kRank, world,
                                                    static_cast<std::int32_t>(t->shape[0]),
                                                    static_cast<std::int32_t>(t->shape[1]));
            const std::array<std::uint64_t, 2> local_shape = {static_cast<std::uint64_t>(loc.rows),
                                                              static_cast<std::uint64_t>(loc.columns)};
            bytes = block_scale_geometry(NumericFormat::NVFP4, local_shape).encoded_bytes;
        } else if (sharded && is_ggml_block_format(t->format)) {
            const TpLocalShape loc = tp_local_shape(role, kRank, world,
                                                    static_cast<std::int32_t>(t->shape[0]),
                                                    static_cast<std::int32_t>(t->shape[1]));
            bytes = ggml_shard_bytes(t->format, static_cast<std::uint64_t>(loc.rows),
                                     static_cast<std::uint64_t>(loc.columns));
        } else if (sharded) {
            const RowSplitGeometry full = row_split_geometry(t->format, t->shape);
            const TpLocalShape loc = tp_local_shape(role, kRank, world,
                                                    static_cast<std::int32_t>(t->shape[0]),
                                                    static_cast<std::int32_t>(t->shape[1]));
            bytes = multi_gpu::row_split_geometry(
                        static_cast<std::uint64_t>(loc.rows),
                        static_cast<std::uint64_t>(loc.columns), full.group_size,
                        full.low_bytes_per_group, full.high_bytes_per_group)
                        .encoded_bytes;
        } else {
            bytes = t->bytes;
        }
        out.plans[i].index   = i;
        out.plans[i].role    = role;
        out.plans[i].sharded = sharded;
        out.plans[i].bytes   = bytes;
        out.capacity        += align_up(bytes);
        ++out.placed_object_count;
    }
    return out;
}

}

std::uint64_t tp_place_capacity(const Reader& reader, int world, const bool include_mtp) {
    if (world < 1) { throw std::invalid_argument("tp_place_capacity: bad world"); }
    return build_placement_plans(reader, world, include_mtp).capacity;
}

MaterializedArtifact materialize_tp(const Reader& reader, int rank, int world,
                                    const DeviceContext& device, LoadProgress* progress,
                                    const bool include_mtp,
                                    std::span<const HostMappedMaterialization> host_mapped) {
    if (world < 1 || rank < 0 || rank >= world) {
        throw std::invalid_argument("materialize_tp: bad rank/world");
    }
    const auto& objs = reader.objects();
    const std::size_t object_count = objs.size();

    PlacementPlans placement   = build_placement_plans(reader, world, include_mtp);
    std::vector<ObjPlan>& plans = placement.plans;
    const std::uint64_t capacity = placement.capacity;
    int n_text                   = placement.placed_object_count;
    if (progress != nullptr && progress->callback) progress->callback("tp-weights", 0, capacity);

    auto arena = std::make_unique<DeviceArena>(static_cast<std::size_t>(capacity));
    const cudaStream_t stream = (device.load_stream != nullptr) ? device.load_stream
                                                                : device.stream;

    std::vector<void*> device_ptrs(object_count, nullptr);
    std::uint64_t done = 0;
    for (const ObjPlan& p : plans) {
        if (p.index >= object_count || device_ptrs[p.index] != nullptr) continue;
        const auto* t = std::get_if<TensorDescriptor>(&objs[p.index]);
        if (t == nullptr) continue;
        if (!include_mtp && t->name.rfind("mtp/", 0) == 0) { continue; }
        const PayloadSpan payload = reader.payload(t->name);
        const DeviceSpan slot = arena->alloc_bytes(static_cast<std::size_t>(p.bytes), kAlign);
        if (p.sharded && p.role == TpRole::GdnConv) {
            const std::uint64_t C_full = t->shape[1];
            const std::uint64_t C_loc  = C_full / static_cast<std::uint64_t>(world);
            const std::uint64_t taps   = t->shape[0];
            const std::uint64_t r      = static_cast<std::uint64_t>(rank);
            struct Block {
                std::uint64_t src;
                std::uint64_t dst;
                std::uint64_t count;
            };
            const std::uint64_t Q_full = 2048, K_full = 2048, V_full = 6144;
            const std::uint64_t q_loc = Q_full / static_cast<std::uint64_t>(world);
            const std::uint64_t k_loc = K_full / static_cast<std::uint64_t>(world);
            const std::uint64_t v_loc = V_full / static_cast<std::uint64_t>(world);
            for (std::uint64_t loc : {q_loc, k_loc, v_loc}) {
                if (loc == 0 || loc % kHeadRows != 0) {
                    throw std::invalid_argument("tp conv gather: local region " +
                                                std::to_string(loc) + " is not whole " +
                                                std::to_string(kHeadRows) + "-row heads at world=" +
                                                std::to_string(world));
                }
            }
            if (q_loc + k_loc + v_loc != C_loc) {
                throw std::invalid_argument("tp conv gather: regions sum " +
                                            std::to_string(q_loc + k_loc + v_loc) +
                                            " != local channels " + std::to_string(C_loc) +
                                            " at world=" + std::to_string(world) +
                                            " — C_full is not [q;k;v] fused geometry");
            }
            const Block blocks[3] = {{r * q_loc,          0,     q_loc},
                                     {Q_full + r * k_loc, q_loc, k_loc},
                                     {Q_full + K_full + r * v_loc, q_loc + k_loc, v_loc}};
            const char* payload_base = reinterpret_cast<const char*>(payload.data.data());
            char* slot_base          = static_cast<char*>(slot.data);
            for (std::uint64_t j = 0; j < taps; ++j) {
                for (const Block& b : blocks) {
                    const char* s = payload_base + (j * C_full + b.src) * 2u;
                    char* d       = slot_base + (j * C_loc + b.dst) * 2u;
                    const cudaError_t e =
                        cudaMemcpyAsync(d, s, b.count * 2u, cudaMemcpyHostToDevice, stream);
                    if (e != cudaSuccess) {
                        throw std::runtime_error(std::string("tp conv H2D copy failed: ") +
                                                 cudaGetErrorString(e));
                    }
                }
            }
        } else if (p.sharded && t->format == NumericFormat::BF16) {
            const TpLocalShape loc = tp_local_shape(p.role, rank, world,
                                                    static_cast<std::int32_t>(t->shape[0]),
                                                    static_cast<std::int32_t>(t->shape[1]));
            const auto geom = multi_gpu::row_split_geometry(static_cast<std::uint64_t>(loc.rows),
                                                            static_cast<std::uint64_t>(loc.columns),
                                                            32, 32, 0);
            if (loc.columns % 128 != 0) {
                throw std::runtime_error("tp bf16 requant: local K not 128-aligned");
            }
            if (geom.encoded_bytes != p.bytes) {
                throw std::runtime_error("tp bf16 requant: pass-1/pass-2 geometry mismatch");
            }
            std::vector<std::uint8_t> image(geom.encoded_bytes, 0);
            auto* codes  = image.data();
            auto* scales = reinterpret_cast<std::uint16_t*>(image.data() + geom.scale_plane_offset);
            const auto* src = reinterpret_cast<const std::uint16_t*>(payload.data.data());
            const std::uint32_t full_cols = static_cast<std::uint32_t>(t->shape[1]);
            const std::uint32_t gpr       = static_cast<std::uint32_t>(geom.groups_per_row);
            std::uint32_t dst_row = 0;
            const auto quantize_src_row = [&](std::uint64_t src_r, std::uint32_t col0) {
                requant_bf16_row_to_w8g32(
                    src + src_r * full_cols + col0, static_cast<std::uint32_t>(loc.columns),
                    codes + static_cast<std::uint64_t>(dst_row) * gpr * 32,
                    scales + static_cast<std::uint64_t>(dst_row) * gpr);
                ++dst_row;
            };
            if (p.role == TpRole::RowK) {
                const std::uint32_t col0 = static_cast<std::uint32_t>(rank) * loc.columns;
                for (std::uint32_t r = 0; r < static_cast<std::uint32_t>(loc.rows); ++r) {
                    quantize_src_row(r, col0);
                }
            } else if (is_multi(p.role)) {
                for (const RowRange& rg : multi_ranges(p.role, rank, world)) {
                    for (std::uint64_t i = 0; i < rg.count; ++i) quantize_src_row(rg.src_row0 + i, 0);
                }
            } else {
                const std::uint64_t r0 = static_cast<std::uint64_t>(rank) * loc.rows;
                for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(loc.rows); ++i) {
                    quantize_src_row(r0 + i, 0);
                }
            }
            if (dst_row != static_cast<std::uint32_t>(loc.rows)) {
                throw std::runtime_error("tp bf16 requant: row-count mismatch after slicing");
            }
            const cudaError_t e = cudaMemcpyAsync(slot.data, image.data(), geom.encoded_bytes,
                                                  cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string("tp bf16 requant H2D failed: ") +
                                         cudaGetErrorString(e));
            }
        } else if (p.sharded && is_ggml_block_format(t->format)) {
            const TpLocalShape loc = tp_local_shape(p.role, rank, world,
                                                    static_cast<std::int32_t>(t->shape[0]),
                                                    static_cast<std::int32_t>(t->shape[1]));
            GgmlShardSpec spec;
            if (p.role == TpRole::RowK) {
                spec.rows = {{0, t->shape[0]}};
                spec.cols = ggml_rowk_cols(t->layout, rank, world, t->shape[1]);
            } else if (is_multi(p.role)) {
                spec.rows = multi_ranges(p.role, rank, world);
            } else {
                spec.rows = {{static_cast<std::uint64_t>(rank) * loc.rows, static_cast<std::uint64_t>(loc.rows)}};
            }
            const std::vector<std::uint8_t> image =
                ggml_shard_image(reinterpret_cast<const std::uint8_t*>(payload.data.data()), t->format,
                                 t->shape[0], t->shape[1], spec);
            if (image.size() != p.bytes) {
                throw std::runtime_error("ggml shard: pass-1/pass-2 size mismatch for " + t->name);
            }
            const cudaError_t e = cudaMemcpyAsync(slot.data, image.data(), image.size(),
                                                  cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string("ggml shard H2D failed: ") + cudaGetErrorString(e));
            }
        } else if (p.sharded && t->format == NumericFormat::NVFP4) {
            const TpLocalShape loc = tp_local_shape(p.role, rank, world,
                                                    static_cast<std::int32_t>(t->shape[0]),
                                                    static_cast<std::int32_t>(t->shape[1]));
            Nvfp4ShardSpec spec;
            spec.columns = static_cast<std::uint64_t>(loc.columns);
            if (p.role == TpRole::RowK) {
                spec.col0 = static_cast<std::uint64_t>(rank) * spec.columns;
                spec.rows = {{0, t->shape[0]}};
            } else if (is_multi(p.role)) {
                spec.rows = multi_ranges(p.role, rank, world);
            } else {
                spec.rows = {{static_cast<std::uint64_t>(rank) * loc.rows,
                              static_cast<std::uint64_t>(loc.rows)}};
            }
            const std::vector<std::uint8_t> image =
                nvfp4_shard_image(reinterpret_cast<const std::uint8_t*>(payload.data.data()),
                                  t->shape[0], t->shape[1], spec);
            if (image.size() != p.bytes) {
                throw std::runtime_error("nvfp4 shard: pass-1/pass-2 size mismatch");
            }
            const cudaError_t e = cudaMemcpyAsync(slot.data, image.data(), image.size(),
                                                  cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string("nvfp4 shard H2D failed: ") +
                                         cudaGetErrorString(e));
            }
        } else if (t->format == NumericFormat::Q4G64_F16S &&
                   t->name.rfind("mtp/", 0) == 0) {
            const TpLocalShape loc =
                p.sharded ? tp_local_shape(p.role, rank, world,
                                          static_cast<std::int32_t>(t->shape[0]),
                                          static_cast<std::int32_t>(t->shape[1]))
                          : TpLocalShape{static_cast<std::int32_t>(t->shape[0]),
                                         static_cast<std::int32_t>(t->shape[1])};
            const auto geom = multi_gpu::row_split_geometry(static_cast<std::uint64_t>(loc.rows),
                                                            static_cast<std::uint64_t>(loc.columns),
                                                            32, 32, 0);
            if (geom.encoded_bytes != p.bytes) {
                throw std::runtime_error("tp q4 mtp requant: pass-1/pass-2 geometry mismatch");
            }
            const auto src_full = row_split_geometry(t->format, t->shape);
            if (payload.data.size() != static_cast<std::size_t>(src_full.encoded_bytes)) {
                throw std::runtime_error("tp q4 mtp requant: payload bytes " +
                                         std::to_string(payload.data.size()) +
                                         " != row_split_geometry encoded_bytes " +
                                         std::to_string(src_full.encoded_bytes) + " for " +
                                         t->name);
            }
            const std::uint8_t* base = reinterpret_cast<const std::uint8_t*>(payload.data.data());
            const std::uint16_t* src_scales = reinterpret_cast<const std::uint16_t*>(
                payload.data.data() + static_cast<std::size_t>(src_full.scale_plane_offset));
            const std::uint64_t gpr_full = src_full.groups_per_row;
            const std::uint32_t gpr_loc  = static_cast<std::uint32_t>(geom.groups_per_row);
            std::vector<std::uint8_t> image(geom.encoded_bytes, 0);
            auto* codes  = image.data();
            auto* scales = reinterpret_cast<std::uint16_t*>(image.data() + geom.scale_plane_offset);
            std::vector<std::uint16_t> row_buf(loc.columns);
            std::uint32_t dst_row = 0;
            const auto requant_src_row = [&](std::uint64_t src_r) {
                const std::uint8_t* row_base = base + src_r * gpr_full * 32;
                const std::uint16_t* row_sc =
                    src_scales + src_r * gpr_full;
                for (std::uint32_t j = 0; j < loc.columns; ++j) {
                    const std::uint64_t g    = j / 64;
                    const std::uint32_t i    = static_cast<std::uint32_t>(j % 64);
                    const std::uint8_t nib   = (i % 2 == 0) ? (row_base[g * 32 + i / 2] & 0xF)
                                                            : (row_base[g * 32 + i / 2] >> 4);
                    const int s              = (nib & 0x8) ? static_cast<int>(nib) - 16
                                                           : static_cast<int>(nib);
                    const float scalef = [] (std::uint16_t h) {
                        const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
                        float f;
                        std::memcpy(&f, &u, sizeof(f));
                        return f;
                    }(row_sc[g]);
                    const float v = scalef * static_cast<float>(s);
                    std::uint32_t vu = 0;
                    std::memcpy(&vu, &v, sizeof(vu));
                    row_buf[j] = static_cast<std::uint16_t>(
                        (vu + 0x7FFFu + ((vu >> 16) & 1u)) >> 16);
                }
                requant_bf16_row_to_w8g32(
                    reinterpret_cast<const std::uint16_t*>(row_buf.data()), loc.columns,
                    codes + static_cast<std::uint64_t>(dst_row) * gpr_loc * 32,
                    scales + static_cast<std::uint64_t>(dst_row) * gpr_loc);
                ++dst_row;
            };
            if (!p.sharded) {
                for (std::uint32_t r = 0; r < static_cast<std::uint32_t>(loc.rows); ++r) {
                    requant_src_row(r);
                }
            } else if (p.role == TpRole::RowK) {
                for (std::uint32_t r = 0; r < static_cast<std::uint32_t>(loc.rows); ++r) {
                    requant_src_row(r);
                }
            } else if (is_multi(p.role)) {
                for (const RowRange& rg : multi_ranges(p.role, rank, world)) {
                    for (std::uint64_t i = 0; i < rg.count; ++i) requant_src_row(rg.src_row0 + i);
                }
            } else {
                const std::uint64_t r0 = static_cast<std::uint64_t>(rank) * loc.rows;
                for (std::uint32_t i = 0; i < static_cast<std::uint32_t>(loc.rows); ++i) {
                    requant_src_row(r0 + i);
                }
            }
            if (dst_row != static_cast<std::uint32_t>(loc.rows)) {
                throw std::runtime_error("tp q4 mtp requant: row-count mismatch");
            }
            const cudaError_t eq = cudaMemcpyAsync(slot.data, image.data(), geom.encoded_bytes,
                                                   cudaMemcpyHostToDevice, stream);
            if (eq != cudaSuccess) {
                throw std::runtime_error(std::string("tp q4 mtp requant H2D failed: ") +
                                         cudaGetErrorString(eq));
            }
        } else if (p.sharded && t->format == NumericFormat::Q2G64_F16S &&
                   (starlight::env_flag("STARLIGHT_Q2_QUAD_CODEBOOK", true) ||
                    starlight::env_flag("STARLIGHT_Q2_PAIR_CODEBOOK", false))) {
            const bool quad = starlight::env_flag("STARLIGHT_Q2_QUAD_CODEBOOK", true);
            const RowSplitGeometry full = row_split_geometry(t->format, t->shape);
            std::vector<std::uint8_t> spliced(payload.data.size());
            std::memcpy(spliced.data(), payload.data.data(), spliced.size());
            if (spliced.size() != full.encoded_bytes) {
                throw std::runtime_error("tp q2 splice: payload bytes " +
                                         std::to_string(spliced.size()) +
                                         " != row_split_geometry encoded_bytes " +
                                         std::to_string(full.encoded_bytes) + " for " + t->name);
            }
            const std::size_t groups =
                quad ? starlight::ops::detail::q2_quad_codebook_splice(
                           spliced.data(),
                           reinterpret_cast<const std::uint16_t*>(spliced.data() +
                                                                  full.scale_plane_offset),
                           static_cast<std::int64_t>(full.rows),
                           static_cast<std::int64_t>(full.groups_per_row))
                     : starlight::ops::detail::q2_pair_codebook_splice(
                           spliced.data(),
                           reinterpret_cast<const std::uint16_t*>(spliced.data() +
                                                                  full.scale_plane_offset),
                           static_cast<std::int64_t>(full.rows),
                           static_cast<std::int64_t>(full.groups_per_row));
            starlight::route_print_once(
                "tp_load: ACCEPT route=%s format=Q2G64_F16S tensor=%s "
                "rows=%d padded_groups=%d groups_reencoded=%zu world=%d rank=%d",
                quad ? "q2_quad_codebook_splice" : "q2_pair_codebook_splice",
                t->name.c_str(), static_cast<int>(full.rows),
                static_cast<int>(full.groups_per_row), groups, world, rank);
            const ShardGeometry src = to_shard(full);
            const void* src_ptr = spliced.data();
            if (p.role == TpRole::RowK) {
                shard_row_split(src_ptr, src, SplitSpec::RowK, rank, world, slot.data, p.bytes, stream);
            } else if (p.role == TpRole::ColumnN) {
                shard_row_split(src_ptr, src, SplitSpec::ColumnN, rank, world, slot.data, p.bytes, stream);
            } else {
                const auto ranges = multi_ranges(p.role, rank, world);
                shard_row_ranges(src_ptr, src, ranges, slot.data, p.bytes, stream);
            }
        } else if (p.sharded) {
            const RowSplitGeometry full = row_split_geometry(t->format, t->shape);
            const ShardGeometry src = to_shard(full);
            const void* src_ptr = payload.data.data();
            if (p.role == TpRole::RowK) {
                shard_row_split(src_ptr, src, SplitSpec::RowK, rank, world, slot.data, p.bytes, stream);
            } else if (p.role == TpRole::ColumnN) {
                shard_row_split(src_ptr, src, SplitSpec::ColumnN, rank, world, slot.data, p.bytes, stream);
            } else {
                const auto ranges = multi_ranges(p.role, rank, world);
                shard_row_ranges(src_ptr, src, ranges, slot.data, p.bytes, stream);
            }
        } else if (!p.sharded && t->format == NumericFormat::Q2G64_F16S &&
                   (starlight::env_flag("STARLIGHT_Q2_QUAD_CODEBOOK", true) ||
                    starlight::env_flag("STARLIGHT_Q2_PAIR_CODEBOOK", false))) {
            const RowSplitGeometry full = row_split_geometry(t->format, t->shape);
            std::vector<std::uint8_t> spliced(payload.data.size());
            std::memcpy(spliced.data(), payload.data.data(), spliced.size());
            if (spliced.size() != full.encoded_bytes) {
                throw std::runtime_error("tp q2 splice(repl): payload bytes " +
                                         std::to_string(spliced.size()) +
                                         " != row_split_geometry encoded_bytes " +
                                         std::to_string(full.encoded_bytes) + " for " + t->name);
            }
            const bool quad = starlight::env_flag("STARLIGHT_Q2_QUAD_CODEBOOK", true);
            const std::size_t groups =
                quad ? starlight::ops::detail::q2_quad_codebook_splice(
                           spliced.data(),
                           reinterpret_cast<const std::uint16_t*>(spliced.data() +
                                                                  full.scale_plane_offset),
                           static_cast<std::int64_t>(full.rows),
                           static_cast<std::int64_t>(full.groups_per_row))
                     : starlight::ops::detail::q2_pair_codebook_splice(
                           spliced.data(),
                           reinterpret_cast<const std::uint16_t*>(spliced.data() +
                                                                  full.scale_plane_offset),
                           static_cast<std::int64_t>(full.rows),
                           static_cast<std::int64_t>(full.groups_per_row));
            starlight::route_print_once(
                "tp_load: ACCEPT route=%s(format=Q2G64_F16S,repl) tensor=%s "
                "rows=%d padded_groups=%d groups_reencoded=%zu world=%d rank=%d",
                quad ? "q2_quad_codebook_splice" : "q2_pair_codebook_splice",
                t->name.c_str(), static_cast<int>(full.rows),
                static_cast<int>(full.groups_per_row), groups, world, rank);
            const cudaError_t e = cudaMemcpyAsync(slot.data, spliced.data(), t->bytes,
                                                  cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string("tp q2 splice H2D copy failed: ") +
                                         cudaGetErrorString(e));
            }
        } else if (!p.sharded && t->format == NumericFormat::Q4G64_F16S &&
                   is_gdn_control_projection(t->name)) {
            const std::uint64_t rows = t->shape[0];
            const std::uint64_t cols = t->shape[1];
            const std::uint64_t gpr  = (cols + 127) / 128 * 2;
            const std::uint8_t* base = reinterpret_cast<const std::uint8_t*>(
                payload.data.data());
            const std::uint16_t* scales = reinterpret_cast<const std::uint16_t*>(
                payload.data.data() +
                row_split_geometry(t->format, t->shape).scale_plane_offset);
            std::vector<std::uint8_t> image(rows * cols * 2, 0);
            auto* img = reinterpret_cast<std::uint16_t*>(image.data());
            for (std::uint64_t r = 0; r < rows; ++r) {
                for (std::uint64_t g = 0; g < gpr; ++g) {
                    const std::uint32_t gi = static_cast<std::uint32_t>(r * gpr + g);
                    const float scale = [] (std::uint16_t h) {
                        const std::uint32_t u = static_cast<std::uint32_t>(h) << 16;
                        float f;
                        std::memcpy(&f, &u, sizeof(f));
                        return f;
                    }(scales[gi]);
                    const std::uint8_t* cg = base + gi * 32;
                    for (std::uint64_t i = 0; i < 64; ++i) {
                        const std::uint64_t col = g * 64 + i;
                        if (col >= cols) { break; }
                        const std::uint8_t nib =
                            (i % 2 == 0) ? (cg[i / 2] & 0xF) : (cg[i / 2] >> 4);
                        const int s = (nib & 0x8) ? static_cast<int>(nib) - 16
                                                  : static_cast<int>(nib);
                        const float v = scale * static_cast<float>(s);
                        std::uint32_t u = 0;
                        std::memcpy(&u, &v, sizeof(u));
                        img[r * cols + col] = static_cast<std::uint16_t>(
                            (u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
                    }
                }
            }
            starlight::route_print_once(
                "tp_load: RESTORE route=q4g64_gating_control tensor=%s rows=%d "
                "cols=%d restored_to=BF16_CTRL world=%d rank=%d",
                t->name.c_str(), static_cast<int>(rows), static_cast<int>(cols),
                world, rank);
            const cudaError_t e = cudaMemcpyAsync(slot.data, image.data(), image.size(),
                                                  cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string("tp q4 restore H2D failed: ") +
                                         cudaGetErrorString(e));
            }
        } else {
            const cudaError_t e = cudaMemcpyAsync(slot.data, payload.data.data(), t->bytes,
                                                  cudaMemcpyHostToDevice, stream);
            if (e != cudaSuccess) {
                throw std::runtime_error(std::string("tp H2D copy failed: ") +
                                         cudaGetErrorString(e));
            }
        }
        device_ptrs[p.index] = slot.data;
        done += p.bytes;
        if (progress != nullptr && progress->callback) {
            progress->callback("tp-weights", done, capacity);
        }
    }
    if (const cudaError_t e = cudaStreamSynchronize(stream); e != cudaSuccess) {
        throw std::runtime_error(std::string("tp materialize sync failed: ") +
                                 cudaGetErrorString(e));
    }
    (void)n_text;
    auto mat = MaterializedArtifact::adopt(std::move(arena), object_count, std::move(device_ptrs),
                                           capacity);
    for (const HostMappedMaterialization& placement : host_mapped) {
        if (placement.object.index >= object_count) {
            throw std::runtime_error("tp host-mapped placement: object index out of range");
        }
        const PayloadSpan payload = reader.payload(reader.objects().at(placement.object.index));
        if (payload.data.size() != placement.bytes || placement.bytes == 0) {
            throw std::runtime_error("tp host-mapped placement: payload size does not match the plan");
        }
        auto mapped = std::make_unique<MappedHostBuffer>(static_cast<std::size_t>(placement.bytes));
        std::memcpy(mapped->data(), payload.data.data(), static_cast<std::size_t>(placement.bytes));
        mat.adopt_mapped(placement.object, std::move(mapped), placement.bytes);
    }
    for (std::size_t i = 0; i < object_count; ++i) {
        if (std::get_if<TensorDescriptor>(&reader.objects()[i]) != nullptr) { continue; }
        const PayloadSpan p = reader.payload(reader.objects()[i]);
        mat.load_resource(ObjectHandle{i}, std::vector<std::byte>(p.data.begin(), p.data.end()));
    }
    return mat;
}

}
