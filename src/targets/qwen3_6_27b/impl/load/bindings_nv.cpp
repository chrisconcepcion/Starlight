#include <cstdlib>
#include "targets/qwen3_6_27b/impl/load/bindings.h"

#include <starlight/targets/qwen3_6/frontend.h>
#include <starlight/targets/qwen3_6/hybrid_topology.h>

#include "artifact/typed_binding.h"
#include "ops/linear/iq/iq_format.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace starlight::targets::qwen3_6_27b::detail {
namespace {

using artifact::NumericFormat;

bool is_full_layer(std::size_t layer) { return layer >= 3 && (layer - 3) % 4 == 0; }

bool is_early_attention_input(std::size_t layer) {
    return layer == 3 || layer == 7 || layer == 11 || layer == 15 || layer == 19 || layer == 23;
}

bool is_bf16_attention_output(std::size_t layer) { return layer == 3 || layer == 7; }

bool is_bf16_gdn_output(std::size_t layer) { return layer == 4; }

NumericFormat endpoint_format(WeightsProfile weights_profile) {
    switch (weights_profile) {
    case WeightsProfile::Qwen36GroupwiseInt:
        return NumericFormat::Q6G64_F16S;
    case WeightsProfile::Qwen38GroupwiseInt:
    case WeightsProfile::Qwen36Nvfp4:
        return NumericFormat::W8G32_F16S;
    case WeightsProfile::Qwen38Nvfp4:
        return NumericFormat::FP8_E4M3FN_ROW_BF16S;
    }
    throw std::invalid_argument("qwen3_6_27b: invalid weights profile");
}

std::uint32_t read_u32_le(std::span<const std::byte> bytes, std::uint64_t offset,
                          std::string_view label) {
    if (offset > bytes.size() || bytes.size() - static_cast<std::size_t>(offset) < 4) {
        throw artifact::ArtifactError(std::string(label) + ": FP32 word is outside payload");
    }
    const std::byte* value = bytes.data() + static_cast<std::size_t>(offset);
    return std::to_integer<std::uint32_t>(value[0]) |
           (std::to_integer<std::uint32_t>(value[1]) << 8U) |
           (std::to_integer<std::uint32_t>(value[2]) << 16U) |
           (std::to_integer<std::uint32_t>(value[3]) << 24U);
}

void require_positive_finite(std::uint32_t bits, std::string_view label) {
    const float value = std::bit_cast<float>(bits);
    if (!std::isfinite(value) || value <= 0.0F) {
        throw artifact::ArtifactError(std::string(label) + ": divisor must be finite and positive");
    }
}

WeightPlan bind_weight(artifact::Binder& binder, std::string_view name, NumericFormat format,
                       std::initializer_list<std::uint64_t> shape,
                       artifact::TensorPlacement placement = artifact::TensorPlacement::Device) {
    if (format == NumericFormat::NVFP4) {
        throw std::logic_error("NVFP4 weight requires a paired input divisor");
    }
    NumericFormat actual_format = format;
    const auto handle = binder.require_weight_tensor(
        name, std::span<const std::uint64_t>(shape.begin(), shape.size()), actual_format);
    if (placement == artifact::TensorPlacement::HostMapped) {
        binder.materialize_mapped_host(handle);
    } else if (placement == artifact::TensorPlacement::Device) {
        binder.materialize_on_device(handle);
    } else {
        throw std::logic_error("bind_weight: ValidateOnly is bound through the explicit validate_only arms");
    }
    return WeightPlan{.object = handle, .format = actual_format};
}

WeightPlan bind_nvfp4_weight(artifact::Binder& binder, std::string_view name, std::int32_t rows,
                             std::int32_t columns, std::string_view input_divisor_name,
                             artifact::TensorPlacement placement = artifact::TensorPlacement::Device) {
    if (placement != artifact::TensorPlacement::Device &&
        placement != artifact::TensorPlacement::ValidateOnly) {
        throw std::logic_error("bind_nvfp4_weight: only Device and ValidateOnly placements exist for block-scale weights");
    }
    const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                static_cast<std::uint64_t>(columns)};
    const artifact::ObjectHandle parent      = binder.require_tensor(
        name, NumericFormat::NVFP4, artifact::StorageLayout::BlockScaleK16M128x4V1, shape);
    if (placement == artifact::TensorPlacement::Device) {
        binder.materialize_on_device(parent);
    } else {
        binder.validate_only(parent);
    }

    const artifact::ObjectHandle input_divisor =
        artifact::bind_tensor(binder, input_divisor_name, NumericFormat::FP32, {},
                              artifact::TensorPlacement::ValidateOnly);
    const artifact::BlockScaleGeometry geometry =
        artifact::block_scale_geometry(NumericFormat::NVFP4, shape);
    const std::uint32_t weight_bits =
        read_u32_le(binder.payload(parent).data, geometry.weight_divisor_offset, name);
    const std::uint32_t input_bits =
        read_u32_le(binder.payload(input_divisor).data, 0, input_divisor_name);
    require_positive_finite(weight_bits, name);
    require_positive_finite(input_bits, input_divisor_name);
    return WeightPlan{.object                    = parent,
                      .format                    = NumericFormat::NVFP4,
                      .weight_scale_divisor_bits = weight_bits,
                      .input_scale_divisor_bits  = input_bits};
}

Weight nvfp4_row_view(const Weight& block, std::int32_t row_begin, std::int32_t row_count) {
    Weight out              = block;
    const std::uint64_t code_row = block.k / 2;
    const std::uint64_t scale_row = block.k / 16;
    out.qdata  = static_cast<const std::byte*>(block.qdata) +
                 static_cast<std::uint64_t>(row_begin) * code_row;
    out.scales = static_cast<const std::byte*>(block.scales) +
                 static_cast<std::uint64_t>(row_begin) * scale_row;
    out.n        = row_count;
    out.shape[0] = row_count;
    out.padded_shape[0] = row_count;
    return out;
}

Weight materialized_weight(const artifact::MaterializedArtifact& materialized,
                           const WeightPlan& plan, std::int32_t rows, std::int32_t columns) {
    if (plan.requant_target == NumericFormat::W8G32_F16S) {
        return artifact::materialized_weight(materialized, plan.object,
                                             NumericFormat::W8G32_F16S, rows, columns);
    }
    if (plan.format == NumericFormat::IQ4_XS || plan.format == NumericFormat::IQ3_S ||
        plan.format == NumericFormat::IQ3_XXS) {
        Weight block =
            artifact::materialized_weight(materialized, plan.object, plan.format, rows, columns);
        if (plan.tiled_v) { block.layout = QuantLayout::GgmlBlocksTiledV; }
        starlight::ops::detail::iq_prewarm();
        return block;
    }

    if (plan.format != NumericFormat::NVFP4) {
        return artifact::materialized_weight(materialized, plan.object, plan.format, rows, columns);
    }

    const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                static_cast<std::uint64_t>(columns)};
    const artifact::BlockScaleGeometry geometry =
        artifact::block_scale_geometry(NumericFormat::NVFP4, shape);
    const auto* bytes = static_cast<const std::byte*>(materialized.device_data(plan.object));

    Weight out{};
    out.payload              = bytes;
    out.payload_bytes        = geometry.encoded_bytes;
    out.qtype                = QType::NVFP4;
    out.group_size           = 16;
    out.ndim                 = 2;
    out.qdata                = bytes;
    out.scales               = bytes + geometry.scale_plane_offset;
    out.n                    = rows;
    out.k                    = columns;
    out.group                = 16;
    out.layout               = QuantLayout::BlockScaleK16M128x4;
    out.scale_dtype          = DType::FP8_E4M3FN;
    out.shape[0]             = rows;
    out.shape[1]             = columns;
    out.padded_shape[0]      = rows;
    out.padded_shape[1]      = columns;
    out.weight_scale_divisor = std::bit_cast<float>(plan.weight_scale_divisor_bits);
    out.input_scale_divisor  = std::bit_cast<float>(plan.input_scale_divisor_bits);
    return out;
}

Weight row_view(const Weight& block, std::int32_t row_begin, std::int32_t row_count) {
    if (row_begin < 0 || row_count <= 0 || row_begin + row_count > block.n ||
        block.layout != QuantLayout::RowSplit) {
        throw std::logic_error("invalid target row view");
    }
    const std::uint64_t groups = static_cast<std::uint64_t>(block.padded_shape[1] / block.group);
    const starlight::RowSplitPlaneGeometry planes = qtype_rowsplit_plane_geometry(block.qtype);
    const std::uint64_t low_group  = planes.code_bytes_per_group;
    const std::uint64_t high_group = planes.high_bytes_per_group;
    const std::uint64_t low_row    = groups * low_group;
    const std::uint64_t high_row   = groups * high_group;
    const std::uint64_t scale_row  = groups * 2;
    Weight out                     = block;
    out.qdata                      = static_cast<const std::byte*>(block.qdata) +
                static_cast<std::uint64_t>(row_begin) * low_row;
    out.qhigh  = high_group == 0 ? nullptr
                                 : static_cast<const std::byte*>(block.qhigh) +
                                      static_cast<std::uint64_t>(row_begin) * high_row;
    out.scales = static_cast<const std::byte*>(block.scales) +
                 static_cast<std::uint64_t>(row_begin) * scale_row;
    out.n               = row_count;
    out.shape[0]        = row_count;
    out.padded_shape[0] = row_count;
    return out;
}

Weight iq_row_view(const Weight& block, std::int32_t row_begin, std::int32_t row_count) {
    const bool is_iq = block.qtype == QType::IQ4_XS || block.qtype == QType::IQ3_S ||
                       block.qtype == QType::IQ3_XXS;
    if (!is_iq || block.layout != QuantLayout::GgmlBlocks || block.n <= 0 || row_begin < 0 ||
        row_count <= 0 || row_begin + row_count > block.n ||
        block.payload_bytes % static_cast<std::uint64_t>(block.n) != 0) {
        throw std::logic_error("invalid IQ target row view");
    }
    const std::uint64_t row_bytes = block.payload_bytes / static_cast<std::uint64_t>(block.n);
    Weight out                    = block;
    out.qdata                     = static_cast<const std::byte*>(block.qdata) +
                static_cast<std::uint64_t>(row_begin) * row_bytes;
    out.payload         = out.qdata;
    out.payload_bytes   = static_cast<std::uint64_t>(row_count) * row_bytes;
    out.n               = row_count;
    out.shape[0]        = row_count;
    out.padded_shape[0] = row_count;
    return out;
}

DensePostMixerPayload load_mlp(const MlpPlan& plan, const artifact::MaterializedArtifact& materialized,
                               int tp_world = 1) {
    const int gu_rows  = 34816 / tp_world;
    const int down_cols = 17408 / tp_world;
    DensePostMixerPayload out;
    out.gate_up = materialized_weight(materialized, plan.gate_up, gu_rows, 5120);
    out.down    = materialized_weight(materialized, plan.down, 5120, down_cols);
    return out;
}

FullAttentionProjectionPayload
load_attention_projection(const FullAttentionPlan& plan,
                          const artifact::MaterializedArtifact& materialized, int tp_world = 1) {
    if (const auto* split = std::get_if<SplitAttentionProjectionPlan>(&plan.projection)) {
        return SplitAttentionProjectionPayload{
            .query_key  = materialized_weight(materialized, split->query_key, 7168 / tp_world,
                                              5120),
            .gate_value = materialized_weight(materialized, split->gate_value, 7168 / tp_world,
                                              5120),
        };
    }
    const auto& fused = std::get<FusedAttentionProjectionPlan>(plan.projection);
    return FusedAttentionProjectionPayload{
        .query_key_gate_value =
            materialized_weight(materialized, fused.query_key_gate_value, 14336 / tp_world, 5120),
    };
}

GdnInputProjectionPayload
load_gdn_input_projection(const GdnPlan& plan, const artifact::MaterializedArtifact& materialized,
                          int tp_world) {
    if (const auto* split = std::get_if<SplitGdnInputProjectionPlan>(&plan.input_projection)) {
        SplitGdnInputProjectionPayload payload;
        payload.query_key =
            materialized_weight(materialized, split->query_key, 4096 / tp_world, 5120);
        payload.value_z = materialized_weight(materialized, split->value_z, 12288 / tp_world,
                                              5120);
        if (tp_world > 1) {
            const int v_rows = 6144 / tp_world;
            payload.value = row_view(payload.value_z, 0, v_rows);
            payload.z     = row_view(payload.value_z, v_rows, v_rows);
        }
        return payload;
    }
    const auto& fused = std::get<FusedGdnInputProjectionPlan>(plan.input_projection);
    return FusedGdnInputProjectionPayload{
        .query_key_value_z =
            materialized_weight(materialized, fused.query_key_value_z, 16384 / tp_world, 5120),
    };
}

GdnControlProjectionPayload
load_gdn_control_projection(const GdnPlan& plan,
                            const artifact::MaterializedArtifact& materialized) {
    if (const auto* split = std::get_if<SplitGdnControlProjectionPlan>(&plan.control_projection)) {
        return SplitGdnControlProjectionPayload{
            .a_projection = materialized_weight(materialized, split->a_projection, 48, 5120),
            .b_projection = materialized_weight(materialized, split->b_projection, 48, 5120),
        };
    }
    const auto& fused = std::get<FusedGdnControlProjectionPlan>(plan.control_projection);
    return FusedGdnControlProjectionPayload{
        .a_b_projection = materialized_weight(materialized, fused.a_b_projection, 96, 5120),
    };
}

void bind_groupwise_text_layers(artifact::Binder& binder, BindingPlan& out) {
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        TextLayerPlan& target    = out.text_layers[layer];
        const std::string prefix = "text/layers/" + std::to_string(layer) + "/";
        target.input_norm        = artifact::bind_device_tensor(binder, prefix + "input_norm",
                                                                NumericFormat::BF16, {5120});
        target.is_full_attention = is_full_layer(layer);
        if (target.is_full_attention) {
            target.attention.projection = SplitAttentionProjectionPlan{
                .query_key  = bind_weight(binder, prefix + "attention/query_key",
                                          NumericFormat::Q4G64_F16S, {7168, 5120}),
                .gate_value = bind_weight(binder, prefix + "attention/gate_value",
                                          NumericFormat::Q5G64_F16S, {7168, 5120}),
            };
            target.attention.query_norm = artifact::bind_device_tensor(
                binder, prefix + "attention/query_norm", NumericFormat::BF16, {256});
            target.attention.key_norm = artifact::bind_device_tensor(
                binder, prefix + "attention/key_norm", NumericFormat::BF16, {256});
            target.attention.output = bind_weight(binder, prefix + "attention/output",
                                                  NumericFormat::Q5G64_F16S, {5120, 6144});
        } else {
            target.gdn.a_log       = artifact::bind_device_tensor(binder, prefix + "gdn/a_log",
                                                                  NumericFormat::FP32, {48});
            target.gdn.dt_bias     = artifact::bind_device_tensor(binder, prefix + "gdn/dt_bias",
                                                                  NumericFormat::FP32, {48});
            target.gdn.convolution = artifact::bind_device_tensor(
                binder, prefix + "gdn/convolution", NumericFormat::BF16, {4, 10240});
            WeightPlan a_proj = bind_weight(binder, prefix + "gdn/a_projection",
                                            NumericFormat::BF16, {48, 5120});
            WeightPlan b_proj = bind_weight(binder, prefix + "gdn/b_projection",
                                            NumericFormat::BF16, {48, 5120});
            if (a_proj.format == NumericFormat::Q4G64_F16S) { a_proj.format = NumericFormat::BF16; }
            if (b_proj.format == NumericFormat::Q4G64_F16S) { b_proj.format = NumericFormat::BF16; }
            target.gdn.control_projection = SplitGdnControlProjectionPlan{
                .a_projection = std::move(a_proj),
                .b_projection = std::move(b_proj),
            };
            target.gdn.input_projection = SplitGdnInputProjectionPlan{
                .query_key = bind_weight(binder, prefix + "gdn/query_key",
                                         NumericFormat::Q4G64_F16S, {4096, 5120}),
                .value_z   = bind_weight(binder, prefix + "gdn/value_z", NumericFormat::Q5G64_F16S,
                                         {12288, 5120}),
            };
            target.gdn.norm = artifact::bind_device_tensor(binder, prefix + "gdn/norm",
                                                           NumericFormat::BF16, {128});
            target.gdn.output =
                bind_weight(binder, prefix + "gdn/output", NumericFormat::Q5G64_F16S, {5120, 6144});
        }
        target.post_attention_norm = artifact::bind_device_tensor(
            binder, prefix + "post_attention_norm", NumericFormat::BF16, {5120});
        target.mlp.gate_up =
            bind_weight(binder, prefix + "mlp/gate_up", NumericFormat::Q4G64_F16S, {34816, 5120});
        target.mlp.down =
            bind_weight(binder, prefix + "mlp/down", NumericFormat::Q5G64_F16S, {5120, 17408});
    }
}

void bind_nvfp4_text_layers(artifact::Binder& binder, BindingPlan& out) {
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        TextLayerPlan& target    = out.text_layers[layer];
        const std::string prefix = "text/layers/" + std::to_string(layer) + "/";
        target.input_norm        = artifact::bind_device_tensor(binder, prefix + "input_norm",
                                                                NumericFormat::BF16, {5120});
        target.is_full_attention = is_full_layer(layer);
        if (target.is_full_attention) {
            WeightPlan input;
            if (binder.has_tensor(prefix + "attention/input_projection/input_scale_divisor")) {
                input = bind_nvfp4_weight(
                    binder, prefix + "attention/query_key_gate_value", 14336, 5120,
                    prefix + "attention/input_projection/input_scale_divisor");
            } else {
                input = bind_weight(binder, prefix + "attention/query_key_gate_value",
                                    NumericFormat::BF16, {14336, 5120});
                input.requant_target = NumericFormat::W8G32_F16S;
            }
            target.attention.projection =
                FusedAttentionProjectionPlan{.query_key_gate_value = input};
            target.attention.query_norm = artifact::bind_device_tensor(
                binder, prefix + "attention/query_norm", NumericFormat::BF16, {256});
            target.attention.key_norm = artifact::bind_device_tensor(
                binder, prefix + "attention/key_norm", NumericFormat::BF16, {256});
            if (binder.has_tensor(prefix + "attention/output_projection/input_scale_divisor")) {
                target.attention.output =
                    bind_nvfp4_weight(binder, prefix + "attention/output", 5120, 6144,
                                      prefix + "attention/output_projection/input_scale_divisor");
            } else {
                target.attention.output = bind_weight(binder, prefix + "attention/output",
                                                      NumericFormat::BF16, {5120, 6144});
                target.attention.output.requant_target = NumericFormat::W8G32_F16S;
            }
        } else {
            target.gdn.a_log       = artifact::bind_device_tensor(binder, prefix + "gdn/a_log",
                                                                  NumericFormat::FP32, {48});
            target.gdn.dt_bias     = artifact::bind_device_tensor(binder, prefix + "gdn/dt_bias",
                                                                  NumericFormat::FP32, {48});
            target.gdn.convolution = artifact::bind_device_tensor(
                binder, prefix + "gdn/convolution", NumericFormat::BF16, {4, 10240});
            WeightPlan a_proj = bind_weight(binder, prefix + "gdn/a_projection",
                                            NumericFormat::BF16, {48, 5120});
            WeightPlan b_proj = bind_weight(binder, prefix + "gdn/b_projection",
                                            NumericFormat::BF16, {48, 5120});
            if (a_proj.format == NumericFormat::Q4G64_F16S) { a_proj.format = NumericFormat::BF16; }
            if (b_proj.format == NumericFormat::Q4G64_F16S) { b_proj.format = NumericFormat::BF16; }
            target.gdn.control_projection = SplitGdnControlProjectionPlan{
                .a_projection = std::move(a_proj),
                .b_projection = std::move(b_proj),
            };
            target.gdn.input_projection = FusedGdnInputProjectionPlan{
                .query_key_value_z =
                    bind_nvfp4_weight(binder, prefix + "gdn/query_key_value_z", 16384, 5120,
                                      prefix + "gdn/input_projection/input_scale_divisor"),
            };
            target.gdn.norm = artifact::bind_device_tensor(binder, prefix + "gdn/norm",
                                                           NumericFormat::BF16, {128});
            if (is_bf16_gdn_output(layer)) {
                target.gdn.output =
                    bind_weight(binder, prefix + "gdn/output", NumericFormat::BF16, {5120, 6144});
                target.gdn.output.requant_target = NumericFormat::W8G32_F16S;
            } else {
                target.gdn.output =
                    bind_nvfp4_weight(binder, prefix + "gdn/output", 5120, 6144,
                                      prefix + "gdn/output_projection/input_scale_divisor");
            }
        }
        target.post_attention_norm = artifact::bind_device_tensor(
            binder, prefix + "post_attention_norm", NumericFormat::BF16, {5120});
        target.mlp.gate_up =
            bind_nvfp4_weight(binder, prefix + "mlp/gate_up", 34816, 5120,
                              prefix + "mlp/gate_up_projection/input_scale_divisor");
        target.mlp.down = bind_nvfp4_weight(binder, prefix + "mlp/down", 5120, 17408,
                                            prefix + "mlp/down_projection/input_scale_divisor");
    }
}

bool iq_at_rest(const artifact::Binder& binder, const std::string& name, std::uint64_t rows,
                std::uint64_t columns, bool* tiled_v = nullptr) {
    const std::array<std::uint64_t, 2> shape = {rows, columns};
    for (const NumericFormat f : {NumericFormat::IQ4_XS, NumericFormat::IQ3_S, NumericFormat::IQ3_XXS}) {
        if (binder.tensor_has_format(name, f, artifact::StorageLayout::GgmlBlocksV1, shape)) {
            if (tiled_v != nullptr) { *tiled_v = false; }
            return true;
        }
        if (tiled_v != nullptr &&
            binder.tensor_has_format(name, f, artifact::StorageLayout::GgmlBlocksV1TiledV, shape)) {
            *tiled_v = true;
            return true;
        }
    }
    return false;
}

void bind_qwen38_nvfp4_text_layers(artifact::Binder& binder, BindingPlan& out) {
    constexpr NumericFormat kFp8 = NumericFormat::FP8_E4M3FN_ROW_BF16S;
    for (std::size_t layer = 0; layer < kTextLayers; ++layer) {
        TextLayerPlan& target    = out.text_layers[layer];
        const std::string prefix = "text/layers/" + std::to_string(layer) + "/";
        target.input_norm        = artifact::bind_device_tensor(binder, prefix + "input_norm",
                                                                NumericFormat::BF16, {5120});
        target.is_full_attention = is_full_layer(layer);
        if (target.is_full_attention) {
            WeightPlan input;
            if (iq_at_rest(binder, prefix + "attention/query_key_gate_value", 14336, 5120)) {
                input = bind_weight(binder, prefix + "attention/query_key_gate_value",
                                    NumericFormat::IQ4_XS, {14336, 5120});
            } else if (binder.has_tensor(prefix + "attention/input_projection/input_scale_divisor")) {
                input = bind_nvfp4_weight(
                    binder, prefix + "attention/query_key_gate_value", 14336, 5120,
                    prefix + "attention/input_projection/input_scale_divisor");
            } else {
                input = bind_weight(binder, prefix + "attention/query_key_gate_value",
                                    NumericFormat::BF16, {14336, 5120});
                input.requant_target = NumericFormat::W8G32_F16S;
            }
            target.attention.projection =
                FusedAttentionProjectionPlan{.query_key_gate_value = input};
            target.attention.query_norm = artifact::bind_device_tensor(
                binder, prefix + "attention/query_norm", NumericFormat::BF16, {256});
            target.attention.key_norm = artifact::bind_device_tensor(
                binder, prefix + "attention/key_norm", NumericFormat::BF16, {256});
            if (iq_at_rest(binder, prefix + "attention/output", 5120, 6144)) {
                target.attention.output = bind_weight(binder, prefix + "attention/output",
                                                      NumericFormat::IQ4_XS, {5120, 6144});
            } else if (binder.has_tensor(prefix + "attention/output_projection/input_scale_divisor")) {
                target.attention.output =
                    bind_nvfp4_weight(binder, prefix + "attention/output", 5120, 6144,
                                      prefix + "attention/output_projection/input_scale_divisor");
            } else {
                target.attention.output = bind_weight(binder, prefix + "attention/output",
                                                      NumericFormat::BF16, {5120, 6144});
                target.attention.output.requant_target = NumericFormat::W8G32_F16S;
            }
        } else {
            target.gdn.a_log       = artifact::bind_device_tensor(binder, prefix + "gdn/a_log",
                                                                  NumericFormat::FP32, {48});
            target.gdn.dt_bias     = artifact::bind_device_tensor(binder, prefix + "gdn/dt_bias",
                                                                  NumericFormat::FP32, {48});
            target.gdn.convolution = artifact::bind_device_tensor(
                binder, prefix + "gdn/convolution", NumericFormat::BF16, {4, 10240});
            if (binder.has_tensor(prefix + "gdn/a_b_projection")) {
                target.gdn.control_projection = FusedGdnControlProjectionPlan{
                    .a_b_projection = bind_weight(binder, prefix + "gdn/a_b_projection",
                                                  NumericFormat::BF16, {96, 5120}),
                };
            } else {
                target.gdn.control_projection = SplitGdnControlProjectionPlan{
                    .a_projection = bind_weight(binder, prefix + "gdn/a_projection",
                                                NumericFormat::BF16, {48, 5120}),
                    .b_projection = bind_weight(binder, prefix + "gdn/b_projection",
                                                NumericFormat::BF16, {48, 5120}),
                };
            }
            target.gdn.input_projection = FusedGdnInputProjectionPlan{
                .query_key_value_z =
                    iq_at_rest(binder, prefix + "gdn/query_key_value_z", 16384, 5120)
                        ? bind_weight(binder, prefix + "gdn/query_key_value_z",
                                      NumericFormat::IQ4_XS, {16384, 5120})
                        : bind_nvfp4_weight(binder, prefix + "gdn/query_key_value_z", 16384, 5120,
                                            prefix + "gdn/input_projection/input_scale_divisor"),
            };
            target.gdn.norm   = artifact::bind_device_tensor(binder, prefix + "gdn/norm",
                                                             NumericFormat::BF16, {128});
            bool gdn_output_tiled_v = false;
            if (iq_at_rest(binder, prefix + "gdn/output", 5120, 6144, &gdn_output_tiled_v)) {
                target.gdn.output = bind_weight(binder, prefix + "gdn/output",
                                                NumericFormat::IQ4_XS, {5120, 6144});
                target.gdn.output.tiled_v = gdn_output_tiled_v;
            } else if (binder.has_tensor(prefix + "gdn/output_projection/input_scale_divisor")) {
                target.gdn.output =
                    bind_nvfp4_weight(binder, prefix + "gdn/output", 5120, 6144,
                                      prefix + "gdn/output_projection/input_scale_divisor");
            } else {
                target.gdn.output = bind_weight(binder, prefix + "gdn/output",
                                                NumericFormat::BF16, {5120, 6144});
                target.gdn.output.requant_target = NumericFormat::W8G32_F16S;
            }
        }
        target.post_attention_norm = artifact::bind_device_tensor(
            binder, prefix + "post_attention_norm", NumericFormat::BF16, {5120});
        if (iq_at_rest(binder, prefix + "mlp/gate_up", 34816, 5120)) {
            target.mlp.gate_up = bind_weight(binder, prefix + "mlp/gate_up", NumericFormat::IQ4_XS,
                                             {34816, 5120});
        } else if (binder.has_tensor(prefix + "mlp/gate_up_projection/input_scale_divisor")) {
            target.mlp.gate_up =
                bind_nvfp4_weight(binder, prefix + "mlp/gate_up", 34816, 5120,
                                  prefix + "mlp/gate_up_projection/input_scale_divisor");
        } else if (binder.tensor_has_format(prefix + "mlp/gate_up", NumericFormat::Q3G64_F16S,
                                                   artifact::StorageLayout::RowSplitK128V1,
                                                   std::array<std::uint64_t, 2>{34816, 5120})) {
            target.mlp.gate_up =
                bind_weight(binder, prefix + "mlp/gate_up", NumericFormat::Q3G64_F16S,
                            {34816, 5120});
        } else if (binder.tensor_has_format(prefix + "mlp/gate_up", NumericFormat::Q4G64_F16S,
                                                   artifact::StorageLayout::RowSplitK128V1,
                                                   std::array<std::uint64_t, 2>{34816, 5120})) {
            target.mlp.gate_up =
                bind_weight(binder, prefix + "mlp/gate_up", NumericFormat::Q4G64_F16S,
                            {34816, 5120});
        } else {
            target.mlp.gate_up = bind_weight(binder, prefix + "mlp/gate_up", kFp8, {34816, 5120});
        }
        if (iq_at_rest(binder, prefix + "mlp/down", 5120, 17408)) {
            target.mlp.down = bind_weight(binder, prefix + "mlp/down", NumericFormat::IQ4_XS,
                                          {5120, 17408});
        } else if (binder.has_tensor(prefix + "mlp/down_projection/input_scale_divisor")) {
            target.mlp.down = bind_nvfp4_weight(binder, prefix + "mlp/down", 5120, 17408,
                                                prefix + "mlp/down_projection/input_scale_divisor");
        } else {
            target.mlp.down    = bind_weight(binder, prefix + "mlp/down", kFp8, {5120, 17408});
        }
    }
}

void validate_draft_ids(const artifact::Binder& binder, artifact::ObjectHandle handle) {
    constexpr std::size_t kDraftVocab     = 131072;
    constexpr std::size_t kTokenizerVocab = 248077;
    const auto bytes                      = binder.payload(handle).data;
    std::vector<bool> seen(kTokenizerVocab, false);
    std::size_t n_dups = 0;
    for (std::size_t i = 0; i < kDraftVocab; ++i) {
        const std::byte* value = bytes.data() + i * sizeof(std::uint32_t);
        const std::uint32_t id = std::to_integer<std::uint32_t>(value[0]) |
                                 (std::to_integer<std::uint32_t>(value[1]) << 8U) |
                                 (std::to_integer<std::uint32_t>(value[2]) << 16U) |
                                 (std::to_integer<std::uint32_t>(value[3]) << 24U);
        if (id >= kTokenizerVocab) {
            throw artifact::ArtifactError("draft-head token id is outside tokenizer domain");
        }
        if (seen[id]) { ++n_dups; }
        seen[id] = true;
    }
    if (n_dups != 0) {
        std::fprintf(stderr,
                    "[draft-head] NOTE: %zu duplicate draft id(s) (pruned-vocab remap aliases "
                    "dropped rows to the first pad); continuing\n", n_dups);
    }
}

}

ArtifactLoadPlan bind_artifact(artifact::Binder& binder, WeightsProfile weights_profile,
                               qwen3_6::StartupFeatures features) {
    ArtifactLoadPlan load_plan;
    BindingPlan& out = load_plan.bindings;
    out.frontend     = qwen3_6::bind_frontend_resources(binder);
    out.features     = features;

    const NumericFormat vocabulary_format = endpoint_format(weights_profile);
    const std::uint64_t vocab_rows = [&]() {
        const std::vector<std::uint64_t> s = binder.tensor_shape("text/token_embedding");
        return s.empty() ? std::uint64_t{248320} : s[0];
    }();
    out.vocab_domain.rows = static_cast<std::int32_t>(vocab_rows);
    out.vocab_domain.valid =
        std::min<std::int32_t>(static_cast<std::int32_t>(qwen3_6::kTokenDomain), out.vocab_domain.rows);
    out.token_embedding =
        bind_weight(binder, "text/token_embedding", vocabulary_format, {vocab_rows, 5120},
                    features.embedding_host ? artifact::TensorPlacement::HostMapped
                                            : artifact::TensorPlacement::Device);
    switch (weights_profile) {
    case WeightsProfile::Qwen36GroupwiseInt:
    case WeightsProfile::Qwen38GroupwiseInt:
        bind_groupwise_text_layers(binder, out);
        break;
    case WeightsProfile::Qwen36Nvfp4:
        bind_nvfp4_text_layers(binder, out);
        break;
    case WeightsProfile::Qwen38Nvfp4:
        bind_qwen38_nvfp4_text_layers(binder, out);
        break;
    default:
        throw std::invalid_argument("qwen3_6_27b: invalid weights profile");
    }
    out.final_norm =
        artifact::bind_device_tensor(binder, "text/final_norm", NumericFormat::BF16, {5120});
    const std::int32_t head_rows = [&]() {
        const std::vector<std::uint64_t> s = binder.tensor_shape("text/output_head");
        return static_cast<std::int32_t>(s.empty() ? vocab_rows : s[0]);
    }();
    if (binder.has_tensor("text/output_head/input_scale_divisor")) {
        out.output_head = bind_nvfp4_weight(binder, "text/output_head", head_rows, 5120,
                                            "text/output_head/input_scale_divisor");
    } else {
        out.output_head = bind_weight(binder, "text/output_head", vocabulary_format,
                                      {static_cast<std::uint64_t>(head_rows), 5120});
    }
    const artifact::TensorPlacement proposal_placement =
        features.optimized_proposal() ? artifact::TensorPlacement::Device
                                      : artifact::TensorPlacement::ValidateOnly;
    const bool has_draft_pair = binder.has_tensor("text/draft_head") && binder.has_tensor("text/draft_head_token_ids");
    if (!features.optimized_proposal() && !has_draft_pair) {
    } else if (!features.optimized_proposal()) {
        NumericFormat draft_format = NumericFormat::Q4G64_F16S;
        const std::array<std::uint64_t, 2> draft_shape = {131072, 5120};
        const auto draft_handle =
            binder.require_weight_tensor("text/draft_head", draft_shape, draft_format);
        binder.validate_only(draft_handle);
        out.draft_head = WeightPlan{.object = draft_handle, .format = draft_format};
        if (binder.has_tensor("text/draft_head/input_scale_divisor")) {
            artifact::bind_tensor(binder, "text/draft_head/input_scale_divisor",
                                  NumericFormat::FP32, {},
                                  artifact::TensorPlacement::ValidateOnly);
        }
    } else if (binder.has_tensor("text/draft_head/input_scale_divisor")) {
        out.draft_head = bind_nvfp4_weight(binder, "text/draft_head", 131072, 5120,
                                           "text/draft_head/input_scale_divisor");
    } else {
        out.draft_head = bind_weight(binder, "text/draft_head", NumericFormat::Q4G64_F16S,
                                     {131072, 5120});
    }
    if (features.optimized_proposal() || has_draft_pair) {
        out.draft_head_token_ids = artifact::bind_tensor(
            binder, "text/draft_head_token_ids", NumericFormat::I32, {131072}, proposal_placement);
        validate_draft_ids(binder, out.draft_head_token_ids);
    }

    const artifact::TensorPlacement mtp_placement = features.mtp()
                                                        ? artifact::TensorPlacement::Device
                                                        : artifact::TensorPlacement::ValidateOnly;
    const auto bind_mtp                           = [&](std::string_view name, NumericFormat format,
                              std::initializer_list<std::uint64_t> shape) {
        return artifact::bind_tensor(binder, name, format, shape, mtp_placement);
    };
    const auto bind_mtp_linear = [&](std::string_view name, std::int32_t rows,
                                     std::int32_t cols) -> WeightPlan {
        const std::array<std::uint64_t, 2> shape = {static_cast<std::uint64_t>(rows),
                                                    static_cast<std::uint64_t>(cols)};
        if (binder.tensor_has_format(name, NumericFormat::NVFP4,
                                     artifact::StorageLayout::BlockScaleK16M128x4V1, shape)) {
            return bind_nvfp4_weight(binder, name, rows, cols,
                                     std::string(name) + "/input_scale_divisor", mtp_placement);
        }
        if (iq_at_rest(binder, std::string(name), static_cast<std::uint64_t>(rows),
                       static_cast<std::uint64_t>(cols))) {
            NumericFormat iq_format = NumericFormat::IQ4_XS;
            const artifact::ObjectHandle iq_handle = binder.require_weight_tensor(
                name, std::span<const std::uint64_t>(shape.begin(), shape.size()), iq_format);
            if (mtp_placement == artifact::TensorPlacement::Device) {
                binder.materialize_on_device(iq_handle);
            } else {
                binder.validate_only(iq_handle);
            }
            return WeightPlan{.object = iq_handle, .format = iq_format};
        }
        NumericFormat resolved = NumericFormat::W8G32_F16S;
        const artifact::ObjectHandle handle = binder.require_weight_tensor(
            name, std::span<const std::uint64_t>(shape.begin(), shape.size()), resolved);
        if (resolved != NumericFormat::W8G32_F16S && resolved != NumericFormat::Q4G64_F16S &&
            resolved != NumericFormat::Q5G64_F16S) {
            throw std::invalid_argument("mtp linear bind: unsupported on-disk format for " +
                                        std::string(name));
        }
        if (mtp_placement == artifact::TensorPlacement::Device) {
            binder.materialize_on_device(handle);
        } else {
            binder.validate_only(handle);
        }
        return WeightPlan{.object = handle, .format = resolved};
    };
    out.mtp.input_projection = bind_mtp_linear("mtp/input_projection", 5120, 10240);
    out.mtp.embedding_norm       = bind_mtp("mtp/embedding_norm", NumericFormat::BF16, {5120});
    out.mtp.hidden_norm          = bind_mtp("mtp/hidden_norm", NumericFormat::BF16, {5120});
    out.mtp.input_norm           = bind_mtp("mtp/layer/input_norm", NumericFormat::BF16, {5120});
    out.mtp.query_key_gate_value =
        bind_mtp_linear("mtp/layer/attention/query_key_gate_value", 14336, 5120);
    out.mtp.query_norm = bind_mtp("mtp/layer/attention/query_norm", NumericFormat::BF16, {256});
    out.mtp.key_norm   = bind_mtp("mtp/layer/attention/key_norm", NumericFormat::BF16, {256});
    out.mtp.output = bind_mtp_linear("mtp/layer/attention/output", 5120, 6144);
    out.mtp.post_attention_norm =
        bind_mtp("mtp/layer/post_attention_norm", NumericFormat::BF16, {5120});
    out.mtp.mlp.gate_up = bind_mtp_linear("mtp/layer/mlp/gate_up", 34816, 5120);
    out.mtp.mlp.down = bind_mtp_linear("mtp/layer/mlp/down", 5120, 17408);
    out.mtp.final_norm = bind_mtp("mtp/final_norm", NumericFormat::BF16, {5120});

    const artifact::TensorPlacement vision_placement =
        features.vision ? artifact::TensorPlacement::HostMapped
                        : artifact::TensorPlacement::ValidateOnly;
    if (binder.has_tensor("vision/patch_embedding")) {
        out.vision_backbone     = qwen3_6::bind_vision_backbone(binder, vision_placement);
        out.vision_merger_input = qwen3_6::bind_vision_merger_input(binder, vision_placement);
        out.vision_merger_fc2   = artifact::bind_tensor(
            binder, "vision/merger/fc2", NumericFormat::W8G32_F16S, {5120, 4608}, vision_placement);
        out.vision_merger_fc2_bias = artifact::bind_tensor(
            binder, "vision/merger/fc2_bias", NumericFormat::BF16, {5120}, vision_placement);
        out.vision_merger_norm = qwen3_6::bind_vision_merger_norm(binder, vision_placement);
    }

    if (binder.has_tensor("dflash2/feature_projection")) {
        using artifact::TensorPlacement;
        const auto bind_vo = [&](std::string_view name, NumericFormat format,
                                 std::initializer_list<std::uint64_t> shape) {
            artifact::bind_tensor(binder, name, format, shape,
                                  TensorPlacement::ValidateOnly);
        };
        bind_vo("dflash2/feature_projection", NumericFormat::W8G32_F16S, {5120, 25600});
        bind_vo("dflash2/context_norm", NumericFormat::BF16, {5120});
        bind_vo("dflash2/final_norm", NumericFormat::BF16, {5120});
        bind_vo("dflash2/candidate_selector/hidden_projection", NumericFormat::BF16,
                {256, 5120});
        bind_vo("dflash2/candidate_selector/predecessor_codebook", NumericFormat::BF16,
                {248320, 256});
        bind_vo("dflash2/candidate_selector/successor_codebook", NumericFormat::BF16,
                {248320, 256});
        for (int layer = 0; layer < 5; ++layer) {
            const std::string p = "dflash2/layers/" + std::to_string(layer);
            bind_vo(p + "/input_norm", NumericFormat::BF16, {5120});
            bind_vo(p + "/attention/query_key_value", NumericFormat::W8G32_F16S,
                    {6144, 5120});
            bind_vo(p + "/attention/query_norm", NumericFormat::BF16, {128});
            bind_vo(p + "/attention/key_norm", NumericFormat::BF16, {128});
            bind_vo(p + "/attention/output", NumericFormat::W8G32_F16S, {5120, 4096});
            bind_vo(p + "/post_attention_norm", NumericFormat::BF16, {5120});
            bind_vo(p + "/attention_conv/base_kernel", NumericFormat::BF16, {2, 2, 5120});
            bind_vo(p + "/attention_conv/kernel_projection", NumericFormat::BF16,
                    {1280, 5120});
            bind_vo(p + "/mlp/gate_up", NumericFormat::W8G32_F16S, {34816, 5120});
            bind_vo(p + "/mlp/down", NumericFormat::W8G32_F16S, {5120, 17408});
            bind_vo(p + "/mlp_conv/base_kernel", NumericFormat::BF16, {2, 2, 5120});
            bind_vo(p + "/mlp_conv/kernel_projection", NumericFormat::BF16, {1280, 5120});
        }
    }

    load_plan.materialization = binder.finish();
    for (const auto& consumed : binder.consumed_provenance()) {
        load_plan.consumed_provenance.emplace_back(std::string(consumed.name) + " " +
                                                   consumed.verdict);
    }
    return load_plan;
}

void LoadedModelData::initialize(BindingPlan plan, artifact::MaterializedArtifact materialized,
                                 StageSpec stage, int tp_world) {
    if (stage.first_layer > stage.last_layer || stage.last_layer > kTextLayers) {
        throw std::invalid_argument("stage layer range is invalid");
    }
    backing = std::move(materialized);
    frontend = qwen3_6::take_frontend_resources(backing, plan.frontend);
    if (const char* reg_manifest = ::getenv("STARLIGHT_TEMPLATE_REGISTRY_MANIFEST");
        reg_manifest != nullptr && reg_manifest[0] != '\0') {
        qwen3_6::apply_chat_template_override_from_manifest(frontend, reg_manifest);
    }

    runtime.weights_arena = &backing.device_arena();
    runtime.features      = plan.features;
    runtime.vocab_domain  = plan.vocab_domain;
    auto& full_layers = runtime.full_layers;
    auto& gdn_layers  = runtime.gdn_layers;

    if (stage.include_embedding) {
        runtime.token_embedding =
            materialized_weight(backing, plan.token_embedding, plan.vocab_domain.rows, 5120);
    }

    std::size_t full_base = 0;
    std::size_t gdn_base  = 0;
    bool have_full        = false;
    bool have_gdn         = false;
    for (std::uint32_t layer = stage.first_layer; layer < stage.last_layer; ++layer) {
        if (qwen3_6::is_full_attention_layer(static_cast<std::int32_t>(layer))) {
            if (!have_full) { full_base = static_cast<std::size_t>(qwen3_6::full_attention_index(layer)); have_full = true; }
        } else if (!have_gdn) {
            gdn_base = static_cast<std::size_t>(qwen3_6::gdn_index(layer));
            have_gdn = true;
        }
    }

    std::size_t full_index = 0;
    std::size_t gdn_index  = 0;
    for (std::uint32_t layer = stage.first_layer; layer < stage.last_layer; ++layer) {
        const TextLayerPlan& source = plan.text_layers[layer];
        if (source.is_full_attention) {
            FullAttentionWeights& target = full_layers.at(full_index++);
            target.input_norm            = artifact::materialized_tensor(backing, source.input_norm,
                                                                         NumericFormat::BF16, {5120});
            target.projection            = load_attention_projection(source.attention, backing,
                                                                     tp_world);
            target.query_norm = artifact::materialized_tensor(backing, source.attention.query_norm,
                                                              NumericFormat::BF16, {256});
            target.key_norm   = artifact::materialized_tensor(backing, source.attention.key_norm,
                                                              NumericFormat::BF16, {256});
            target.output     = materialized_weight(backing, source.attention.output, 5120,
                                                    6144 / tp_world);
            target.post_attention_norm = artifact::materialized_tensor(
                backing, source.post_attention_norm, NumericFormat::BF16, {5120});
            target.post_mixer = load_mlp(source.mlp, backing, tp_world);
        } else {
            GdnWeights& target = gdn_layers.at(gdn_index++);
            target.input_norm  = artifact::materialized_tensor(backing, source.input_norm,
                                                               NumericFormat::BF16, {5120});
            target.projection.a_log =
                artifact::materialized_tensor(backing, source.gdn.a_log, NumericFormat::FP32, {48});
            target.projection.dt_bias = artifact::materialized_tensor(backing, source.gdn.dt_bias,
                                                                      NumericFormat::FP32, {48});
            target.convolution = artifact::materialized_tensor(backing, source.gdn.convolution,
                                                               NumericFormat::BF16,
                                                               {10240 / tp_world, 4});
            target.projection.control_projection =
                load_gdn_control_projection(source.gdn, backing);
            target.projection.input_projection   =
                load_gdn_input_projection(source.gdn, backing, tp_world);
            target.norm =
                artifact::materialized_tensor(backing, source.gdn.norm, NumericFormat::BF16, {128});
            target.output = materialized_weight(backing, source.gdn.output, 5120,
                                                6144 / tp_world);
            target.post_attention_norm = artifact::materialized_tensor(
                backing, source.post_attention_norm, NumericFormat::BF16, {5120});
            target.post_mixer = load_mlp(source.mlp, backing, tp_world);
        }
    }
    (void)full_base;
    (void)gdn_base;
    (void)have_full;
    (void)have_gdn;
    if (full_index > full_layers.size() || gdn_index > gdn_layers.size()) {
        throw std::logic_error("stage topology exceeds the model view capacity");
    }
    if (stage.is_full_model() &&
        (full_index != full_layers.size() || gdn_index != gdn_layers.size())) {
        throw std::logic_error("text topology binding is incomplete");
    }
    if (stage.include_lm_head) {
        runtime.final_norm = artifact::materialized_tensor(backing, plan.final_norm,
                                                           NumericFormat::BF16, {5120});
        runtime.output_head =
            materialized_weight(backing, plan.output_head, plan.vocab_domain.rows / tp_world, 5120);
    }
    if (!stage.is_full_model()) { return; }
    if (plan.features.optimized_proposal()) {
        auto& proposal     = runtime.optimized_proposal.emplace();
        proposal.head      = materialized_weight(backing, plan.draft_head, 131072, 5120);
        proposal.token_ids = artifact::materialized_tensor(backing, plan.draft_head_token_ids,
                                                           NumericFormat::I32, {131072});
    }

    if (plan.features.mtp()) {
        auto& mtp            = runtime.mtp.emplace();
        mtp.input_projection = materialized_weight(backing, plan.mtp.input_projection, 5120,
                                                   10240);
        mtp.embedding_norm   = artifact::materialized_tensor(backing, plan.mtp.embedding_norm,
                                                             NumericFormat::BF16, {5120});
        mtp.hidden_norm      = artifact::materialized_tensor(backing, plan.mtp.hidden_norm,
                                                             NumericFormat::BF16, {5120});
        mtp.input_norm       = artifact::materialized_tensor(backing, plan.mtp.input_norm,
                                                             NumericFormat::BF16, {5120});
        mtp.attention.packed = materialized_weight(backing, plan.mtp.query_key_gate_value,
                                                     14336 / tp_world, 5120);
        const int q_rows = 6144 / tp_world;
        const int kv_rows = 1024 / tp_world;
        if (mtp.attention.packed.qtype == QType::NVFP4) {
            mtp.attention.query = nvfp4_row_view(mtp.attention.packed, 0, q_rows);
            mtp.attention.key = nvfp4_row_view(mtp.attention.packed, q_rows, kv_rows);
            mtp.attention.output_gate =
                nvfp4_row_view(mtp.attention.packed, q_rows + kv_rows, q_rows);
            mtp.attention.value =
                nvfp4_row_view(mtp.attention.packed, 2 * q_rows + kv_rows, kv_rows);
        } else if (mtp.attention.packed.qtype == QType::IQ4_XS ||
                   mtp.attention.packed.qtype == QType::IQ3_S ||
                   mtp.attention.packed.qtype == QType::IQ3_XXS) {
            mtp.attention.query       = iq_row_view(mtp.attention.packed, 0, q_rows);
            mtp.attention.key         = iq_row_view(mtp.attention.packed, q_rows, kv_rows);
            mtp.attention.output_gate = iq_row_view(mtp.attention.packed, q_rows + kv_rows, q_rows);
            mtp.attention.value = iq_row_view(mtp.attention.packed, 2 * q_rows + kv_rows, kv_rows);
        } else {
            mtp.attention.query       = row_view(mtp.attention.packed, 0, q_rows);
            mtp.attention.key         = row_view(mtp.attention.packed, q_rows, kv_rows);
            mtp.attention.output_gate = row_view(mtp.attention.packed, q_rows + kv_rows, q_rows);
            mtp.attention.value       = row_view(mtp.attention.packed, 2 * q_rows + kv_rows, kv_rows);
        }
        mtp.query_norm =
            artifact::materialized_tensor(backing, plan.mtp.query_norm, NumericFormat::BF16, {256});
        mtp.key_norm =
            artifact::materialized_tensor(backing, plan.mtp.key_norm, NumericFormat::BF16, {256});
        mtp.output              = materialized_weight(backing, plan.mtp.output, 5120,
                                                          6144 / tp_world);
        mtp.post_attention_norm = artifact::materialized_tensor(
            backing, plan.mtp.post_attention_norm, NumericFormat::BF16, {5120});
        mtp.post_mixer = load_mlp(plan.mtp.mlp, backing, tp_world);
        mtp.final_norm = artifact::materialized_tensor(backing, plan.mtp.final_norm,
                                                       NumericFormat::BF16, {5120});
    }

    if (plan.features.vision) {
        auto& vision  = runtime.vision.emplace();
        vision.common = qwen3_6::materialize_vision_common(
            backing, plan.vision_backbone, plan.vision_merger_input, plan.vision_merger_norm);
        vision.merger_fc2      = artifact::materialized_weight(backing, plan.vision_merger_fc2,
                                                               NumericFormat::W8G32_F16S, 5120, 4608);
        vision.merger_fc2_bias = artifact::materialized_tensor(backing, plan.vision_merger_fc2_bias,
                                                               NumericFormat::BF16, {5120});
    }
}

}
