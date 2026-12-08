#pragma once

#include "core/arena.h"
#include "core/paged_kv_cache.h"
#include "core/tensor.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"

#include "ops/attn_input_proj/q4_q5/q4_q5_attn_input_plan.h"
#include "ops/launcher/gqa_attention.h"
#include "ops/launcher/sigmoid_gate_mul.h"
#include "ops/linear_add/q5/q5_linear_add_plan.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"

#include "starlight/ops/rmsnorm.h"
#include "starlight/ops/rope.h"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::backend::hip::qwen {

struct QwenHipAttentionLayerView {
    Tensor* x = nullptr;

    Tensor* input_norm = nullptr;
    Tensor* query_norm = nullptr;
    Tensor* key_norm = nullptr;
    Tensor* post_norm = nullptr;

    Weight* query_key = nullptr;
    Weight* gate_value = nullptr;
    Weight* output = nullptr;
    Weight* gate_up = nullptr;
    Weight* down = nullptr;

    Tensor* h = nullptr;

    Tensor* q_flat = nullptr;
    Tensor* gate_flat = nullptr;
    Tensor* k_flat = nullptr;
    Tensor* v_flat = nullptr;

    Tensor* q = nullptr;
    Tensor* gate = nullptr;
    Tensor* k = nullptr;
    Tensor* v = nullptr;

    Tensor* q_normed = nullptr;
    Tensor* k_normed = nullptr;

    Tensor* q4d = nullptr;
    Tensor* k4d = nullptr;
    Tensor* v4d = nullptr;

    Tensor* positions = nullptr;
    Tensor* table_rows = nullptr;

    Tensor* empty = nullptr;
    Tensor* partial_acc = nullptr;
    Tensor* partial_m = nullptr;
    Tensor* partial_l = nullptr;

    PagedKVBatchLayerView* cache = nullptr;
    starlight::ops::GqaExecutionEnvelope* gqa_env = nullptr;

    Tensor* attention = nullptr;

    Tensor* h_post = nullptr;
    Tensor* mlp = nullptr;

    WorkspaceArena* workspace = nullptr;

    std::int32_t attention_rows = 0;
    std::int32_t rotary_dim = 0;

    float rope_theta = 0.0f;
    float attention_scale = 0.0f;
    float rms_epsilon = 0.0f;

    hipStream_t stream = nullptr;
};


struct QwenHipAttentionGeometry {
    std::int32_t hidden = 0;

    std::int32_t head_dim = 0;
    std::int32_t query_heads = 0;
    std::int32_t kv_heads = 0;

    std::int32_t page_size = 0;
    std::int32_t kv_pages = 0;

    std::int32_t projection_rows = 0;
    std::int32_t attention_rows = 0;
    std::int32_t gate_up_rows = 0;
    std::int32_t mlp_rows = 0;

    std::int32_t rotary_dim = 0;

    float rope_theta = 0.0f;
    float attention_scale = 0.0f;
};

struct QwenHipAttentionScratchView {
    Tensor* x = nullptr;

    Tensor* h = nullptr;

    Tensor* q_flat = nullptr;
    Tensor* gate_flat = nullptr;
    Tensor* k_flat = nullptr;
    Tensor* v_flat = nullptr;

    Tensor* q = nullptr;
    Tensor* gate = nullptr;
    Tensor* k = nullptr;
    Tensor* v = nullptr;

    Tensor* q_normed = nullptr;
    Tensor* k_normed = nullptr;

    Tensor* q4d = nullptr;
    Tensor* k4d = nullptr;
    Tensor* v4d = nullptr;

    Tensor* positions = nullptr;
    Tensor* table_rows = nullptr;

    Tensor* empty = nullptr;
    Tensor* partial_acc = nullptr;
    Tensor* partial_m = nullptr;
    Tensor* partial_l = nullptr;

    starlight::ops::GqaExecutionEnvelope*
        gqa_env = nullptr;

    Tensor* attention = nullptr;

    Tensor* h_post = nullptr;
    Tensor* mlp = nullptr;

    WorkspaceArena* workspace = nullptr;

    float rms_epsilon = 0.0f;

    hipStream_t stream = nullptr;
};

struct QwenHipMaterializedAttentionLayer {
    Tensor input_norm{};
    Tensor query_norm{};
    Tensor key_norm{};
    Tensor post_norm{};

    Weight query_key{};
    Weight gate_value{};
    Weight output{};
    Weight gate_up{};
    Weight down{};

    PagedKVBatchLayerView cache{};

    QwenHipAttentionLayerView view(
        const QwenHipAttentionScratchView& scratch,
        const QwenHipAttentionGeometry& geometry)
    {
        return QwenHipAttentionLayerView{
            .x = scratch.x,

            .input_norm = &input_norm,
            .query_norm = &query_norm,
            .key_norm = &key_norm,
            .post_norm = &post_norm,

            .query_key = &query_key,
            .gate_value = &gate_value,
            .output = &output,
            .gate_up = &gate_up,
            .down = &down,

            .h = scratch.h,

            .q_flat = scratch.q_flat,
            .gate_flat = scratch.gate_flat,
            .k_flat = scratch.k_flat,
            .v_flat = scratch.v_flat,

            .q = scratch.q,
            .gate = scratch.gate,
            .k = scratch.k,
            .v = scratch.v,

            .q_normed = scratch.q_normed,
            .k_normed = scratch.k_normed,

            .q4d = scratch.q4d,
            .k4d = scratch.k4d,
            .v4d = scratch.v4d,

            .positions = scratch.positions,
            .table_rows = scratch.table_rows,

            .empty = scratch.empty,
            .partial_acc = scratch.partial_acc,
            .partial_m = scratch.partial_m,
            .partial_l = scratch.partial_l,

            .cache = &cache,
            .gqa_env = scratch.gqa_env,

            .attention = scratch.attention,

            .h_post = scratch.h_post,
            .mlp = scratch.mlp,

            .workspace = scratch.workspace,

            .attention_rows =
                geometry.attention_rows,
            .rotary_dim =
                geometry.rotary_dim,

            .rope_theta =
                geometry.rope_theta,
            .attention_scale =
                geometry.attention_scale,
            .rms_epsilon =
                scratch.rms_epsilon,

            .stream = scratch.stream
        };
    }
};

template <
    class ResolveFn,
    class RowSplitWeightFn>
QwenHipMaterializedAttentionLayer
materialize_attention_layer(
    const starlight::targets::qwen3_6_27b::detail::
        TextLayerPlan& binding,
    std::uint16_t* k_pages,
    std::uint16_t* v_pages,
    std::int32_t* block_table,
    const QwenHipAttentionGeometry& geometry,
    ResolveFn&& resolve,
    RowSplitWeightFn&& rowsplit_weight_fn)
{
    using namespace
        starlight::targets::qwen3_6_27b::detail;

    if (!binding.is_full_attention)
        throw std::runtime_error(
            "materialize_attention_layer received GDN layer");

    if (!k_pages || !v_pages || !block_table)
        throw std::runtime_error(
            "materialize_attention_layer received null KV state");

    const auto* split =
        std::get_if<
            SplitAttentionProjectionPlan>(
                &binding.attention.projection);

    if (!split)
        throw std::runtime_error(
            "Attention layer is not split Q4/Q5 format");

    QwenHipMaterializedAttentionLayer layer{};

    layer.input_norm =
        Tensor(
            resolve(binding.input_norm),
            DType::BF16,
            {geometry.hidden});

    layer.query_norm =
        Tensor(
            resolve(
                binding.attention.query_norm),
            DType::BF16,
            {geometry.head_dim});

    layer.key_norm =
        Tensor(
            resolve(
                binding.attention.key_norm),
            DType::BF16,
            {geometry.head_dim});

    layer.post_norm =
        Tensor(
            resolve(
                binding.post_attention_norm),
            DType::BF16,
            {geometry.hidden});

    layer.query_key =
        rowsplit_weight_fn(
            resolve(
                split->query_key.object),
            artifact::NumericFormat::
                Q4G64_F16S,
            geometry.projection_rows,
            geometry.hidden);

    layer.gate_value =
        rowsplit_weight_fn(
            resolve(
                split->gate_value.object),
            artifact::NumericFormat::
                Q5G64_F16S,
            geometry.projection_rows,
            geometry.hidden);

    layer.output =
        rowsplit_weight_fn(
            resolve(
                binding.attention.output.object),
            artifact::NumericFormat::
                Q5G64_F16S,
            geometry.hidden,
            geometry.attention_rows);

    layer.gate_up =
        rowsplit_weight_fn(
            resolve(
                binding.mlp.gate_up.object),
            artifact::NumericFormat::
                Q4G64_F16S,
            geometry.gate_up_rows,
            geometry.hidden);

    layer.down =
        rowsplit_weight_fn(
            resolve(
                binding.mlp.down.object),
            artifact::NumericFormat::
                Q5G64_F16S,
            geometry.hidden,
            geometry.mlp_rows);

    layer.cache.k_pages =
        Tensor(
            k_pages,
            DType::BF16,
            {
                geometry.head_dim,
                geometry.page_size,
                geometry.kv_heads,
                geometry.kv_pages
            });

    layer.cache.v_pages =
        Tensor(
            v_pages,
            DType::BF16,
            {
                geometry.head_dim,
                geometry.page_size,
                geometry.kv_heads,
                geometry.kv_pages
            });

    layer.cache.block_tables =
        Tensor(
            block_table,
            DType::I32,
            {1, geometry.kv_pages});

    layer.cache.head_dim =
        geometry.head_dim;

    layer.cache.num_kv_heads =
        geometry.kv_heads;

    layer.cache.dtype =
        DType::BF16;

    layer.cache.quant_group = 0;

    return layer;
}

inline void execute_attention_layer(
    const QwenHipAttentionLayerView& layer)
{
    starlight::ops::rmsnorm(
        *layer.x,
        *layer.input_norm,
        layer.rms_epsilon,
        true,
        *layer.h,
        layer.stream);

    starlight::ops::detail::
        q4_q5_attn_input_dispatch(
            *layer.h,
            *layer.query_key,
            *layer.gate_value,
            *layer.q_flat,
            *layer.gate_flat,
            *layer.k_flat,
            *layer.v_flat,
            layer.stream);

    starlight::ops::rmsnorm(
        *layer.q,
        *layer.query_norm,
        layer.rms_epsilon,
        true,
        *layer.q_normed,
        layer.stream);

    starlight::ops::rmsnorm(
        *layer.k,
        *layer.key_norm,
        layer.rms_epsilon,
        true,
        *layer.k_normed,
        layer.stream);

    starlight::ops::rope(
        *layer.positions,
        layer.rotary_dim,
        layer.rope_theta,
        *layer.q_normed,
        *layer.k_normed,
        layer.stream);

    starlight::ops::detail::
        gqa_attention_small_t_launch(
            *layer.q4d,
            *layer.k4d,
            *layer.v4d,
            *layer.positions,
            *layer.empty,
            *layer.table_rows,
            layer.attention_scale,
            *layer.cache,
            *layer.gqa_env,
            0,
            1,
            *layer.partial_acc,
            *layer.partial_m,
            *layer.partial_l,
            *layer.attention,
            layer.stream);

    starlight::ops::detail::
        sigmoid_gate_mul_launch(
            *layer.gate,
            *layer.attention,
            layer.stream);

    Tensor attention_flat =
        layer.attention->view(
            {layer.attention_rows, 1});

    starlight::ops::detail::
        q5_linear_add_dispatch(
            attention_flat,
            *layer.output,
            *layer.x,
            *layer.workspace,
            layer.stream);

    starlight::ops::rmsnorm(
        *layer.x,
        *layer.post_norm,
        layer.rms_epsilon,
        true,
        *layer.h_post,
        layer.stream);

    starlight::ops::detail::
        q4_linear_swiglu_dispatch(
            *layer.h_post,
            *layer.gate_up,
            *layer.mlp,
            *layer.workspace,
            layer.stream);

    starlight::ops::detail::
        q5_linear_add_dispatch(
            *layer.mlp,
            *layer.down,
            *layer.x,
            *layer.workspace,
            layer.stream);
}

}
