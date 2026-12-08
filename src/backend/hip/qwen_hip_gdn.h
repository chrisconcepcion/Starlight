#pragma once

#include "core/arena.h"
#include "core/tensor.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"

#include "ops/gdn_gating_proj/bf16/bf16_gdn_gating_proj_plan.h"
#include "ops/gdn_input_proj/q4_q5/q4_q5_gdn_input_kernels.h"
#include "ops/linear_add/q5/q5_linear_add_plan.h"
#include "ops/linear_swiglu/q4/q4_linear_swiglu_plan.h"

#include "starlight/ops/gated_delta_net.h"
#include "starlight/ops/gated_rmsnorm.h"
#include "starlight/ops/rmsnorm.h"

#include <hip/hip_runtime.h>

namespace starlight::backend::hip::qwen {

struct QwenHipGdnLayerView {
    Tensor* x = nullptr;

    Tensor* input_norm = nullptr;
    Tensor* post_norm = nullptr;

    Tensor* a_log = nullptr;
    Tensor* dt_bias = nullptr;
    Tensor* conv_weight = nullptr;
    Tensor* norm = nullptr;

    Weight* a_projection = nullptr;
    Weight* b_projection = nullptr;
    Weight* query_key = nullptr;
    Weight* value_z = nullptr;
    Weight* output = nullptr;
    Weight* gate_up = nullptr;
    Weight* down = nullptr;

    Tensor* h = nullptr;
    Tensor* g = nullptr;
    Tensor* beta = nullptr;

    Tensor* conv_states = nullptr;
    Tensor* recurrent_states = nullptr;

    Tensor* valid = nullptr;
    Tensor* initial = nullptr;
    Tensor* snapshot = nullptr;

    Tensor* q_flat = nullptr;
    Tensor* k_flat = nullptr;
    Tensor* v_flat = nullptr;
    Tensor* z_flat = nullptr;

    Tensor* q = nullptr;
    Tensor* k = nullptr;
    Tensor* v = nullptr;
    Tensor* z = nullptr;

    Tensor* recurrent_output = nullptr;
    Tensor* normalized_output = nullptr;

    Tensor* h_post = nullptr;
    Tensor* mlp = nullptr;

    WorkspaceArena* workspace = nullptr;

    float rms_epsilon = 0.0f;
    float recurrent_scale = 0.0f;

    hipStream_t stream = nullptr;
};


struct QwenHipGdnGeometry {
    std::int32_t hidden = 0;
    std::int32_t heads = 0;
    std::int32_t conv_channels = 0;
    std::int32_t state_dim = 0;
    std::int32_t value_heads = 0;
    std::int32_t slots = 0;

    std::int32_t query_key_rows = 0;
    std::int32_t value_z_rows = 0;
    std::int32_t value_rows = 0;
    std::int32_t gate_up_rows = 0;
    std::int32_t mlp_rows = 0;
};

struct QwenHipGdnScratchView {
    Tensor* x = nullptr;

    Tensor* h = nullptr;
    Tensor* g = nullptr;
    Tensor* beta = nullptr;

    Tensor* valid = nullptr;
    Tensor* initial = nullptr;
    Tensor* snapshot = nullptr;

    Tensor* q_flat = nullptr;
    Tensor* k_flat = nullptr;
    Tensor* v_flat = nullptr;
    Tensor* z_flat = nullptr;

    Tensor* q = nullptr;
    Tensor* k = nullptr;
    Tensor* v = nullptr;
    Tensor* z = nullptr;

    Tensor* recurrent_output = nullptr;
    Tensor* normalized_output = nullptr;

    Tensor* h_post = nullptr;
    Tensor* mlp = nullptr;

    WorkspaceArena* workspace = nullptr;

    float rms_epsilon = 0.0f;
    float recurrent_scale = 0.0f;

    hipStream_t stream = nullptr;
};

struct QwenHipMaterializedGdnLayer {
    Tensor input_norm{};
    Tensor post_norm{};

    Tensor a_log{};
    Tensor dt_bias{};
    Tensor conv_weight{};
    Tensor norm{};

    Weight a_projection{};
    Weight b_projection{};
    Weight query_key{};
    Weight value_z{};
    Weight output{};
    Weight gate_up{};
    Weight down{};

    Tensor conv_states{};
    Tensor recurrent_states{};

    QwenHipGdnLayerView view(
        const QwenHipGdnScratchView& scratch)
    {
        return QwenHipGdnLayerView{
            .x = scratch.x,

            .input_norm = &input_norm,
            .post_norm = &post_norm,

            .a_log = &a_log,
            .dt_bias = &dt_bias,
            .conv_weight = &conv_weight,
            .norm = &norm,

            .a_projection = &a_projection,
            .b_projection = &b_projection,
            .query_key = &query_key,
            .value_z = &value_z,
            .output = &output,
            .gate_up = &gate_up,
            .down = &down,

            .h = scratch.h,
            .g = scratch.g,
            .beta = scratch.beta,

            .conv_states = &conv_states,
            .recurrent_states = &recurrent_states,

            .valid = scratch.valid,
            .initial = scratch.initial,
            .snapshot = scratch.snapshot,

            .q_flat = scratch.q_flat,
            .k_flat = scratch.k_flat,
            .v_flat = scratch.v_flat,
            .z_flat = scratch.z_flat,

            .q = scratch.q,
            .k = scratch.k,
            .v = scratch.v,
            .z = scratch.z,

            .recurrent_output =
                scratch.recurrent_output,
            .normalized_output =
                scratch.normalized_output,

            .h_post = scratch.h_post,
            .mlp = scratch.mlp,

            .workspace = scratch.workspace,

            .rms_epsilon =
                scratch.rms_epsilon,
            .recurrent_scale =
                scratch.recurrent_scale,

            .stream = scratch.stream
        };
    }
};

template <
    class ResolveFn,
    class DenseWeightFn,
    class RowSplitWeightFn>
QwenHipMaterializedGdnLayer
materialize_gdn_layer(
    const starlight::targets::qwen3_6_27b::detail::
        TextLayerPlan& binding,
    std::uint16_t* conv_state,
    float* recurrent_state,
    const QwenHipGdnGeometry& geometry,
    ResolveFn&& resolve,
    DenseWeightFn&& dense_weight,
    RowSplitWeightFn&& rowsplit_weight_fn)
{
    using namespace
        starlight::targets::qwen3_6_27b::detail;

    if (binding.is_full_attention)
        throw std::runtime_error(
            "materialize_gdn_layer received Full Attention layer");

    if (!conv_state || !recurrent_state)
        throw std::runtime_error(
            "materialize_gdn_layer received null persistent state");

    const auto* ctrl =
        std::get_if<
            SplitGdnControlProjectionPlan>(
                &binding.gdn.control_projection);

    const auto* inp =
        std::get_if<
            SplitGdnInputProjectionPlan>(
                &binding.gdn.input_projection);

    if (!ctrl || !inp)
        throw std::runtime_error(
            "GDN layer is not split format");

    QwenHipMaterializedGdnLayer layer{};

    layer.input_norm =
        Tensor(
            resolve(binding.input_norm),
            DType::BF16,
            {geometry.hidden});

    layer.post_norm =
        Tensor(
            resolve(
                binding.post_attention_norm),
            DType::BF16,
            {geometry.hidden});

    layer.a_log =
        Tensor(
            resolve(binding.gdn.a_log),
            DType::FP32,
            {geometry.heads});

    layer.dt_bias =
        Tensor(
            resolve(binding.gdn.dt_bias),
            DType::FP32,
            {geometry.heads});

    layer.conv_weight =
        Tensor(
            resolve(binding.gdn.convolution),
            DType::BF16,
            {geometry.conv_channels, 4});

    layer.norm =
        Tensor(
            resolve(binding.gdn.norm),
            DType::BF16,
            {geometry.state_dim});

    layer.a_projection =
        dense_weight(
            resolve(
                ctrl->a_projection.object),
            geometry.heads,
            geometry.hidden);

    layer.b_projection =
        dense_weight(
            resolve(
                ctrl->b_projection.object),
            geometry.heads,
            geometry.hidden);

    layer.query_key =
        rowsplit_weight_fn(
            resolve(
                inp->query_key.object),
            artifact::NumericFormat::
                Q4G64_F16S,
            geometry.query_key_rows,
            geometry.hidden);

    layer.value_z =
        rowsplit_weight_fn(
            resolve(
                inp->value_z.object),
            artifact::NumericFormat::
                Q5G64_F16S,
            geometry.value_z_rows,
            geometry.hidden);

    layer.output =
        rowsplit_weight_fn(
            resolve(
                binding.gdn.output.object),
            artifact::NumericFormat::
                Q5G64_F16S,
            geometry.hidden,
            geometry.value_rows);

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

    layer.conv_states =
        Tensor(
            conv_state,
            DType::BF16,
            {
                geometry.conv_channels,
                3,
                geometry.slots
            });

    layer.recurrent_states =
        Tensor(
            recurrent_state,
            DType::FP32,
            {
                geometry.state_dim,
                geometry.state_dim,
                geometry.value_heads,
                geometry.slots
            });

    return layer;
}

inline void execute_gdn_layer(
    const QwenHipGdnLayerView& layer)
{
    starlight::ops::detail::
        bf16_gdn_norm_gating_dispatch(
            *layer.x,
            *layer.input_norm,
            layer.rms_epsilon,
            *layer.h,
            *layer.a_projection,
            *layer.b_projection,
            *layer.a_log,
            *layer.dt_bias,
            *layer.workspace,
            *layer.g,
            *layer.beta,
            layer.stream);

    starlight::ops::detail::
        q4_q5_gdn_input_conv_snapshot_launch(
            *layer.h,
            *layer.query_key,
            *layer.value_z,
            *layer.conv_weight,
            *layer.conv_states,
            *layer.valid,
            *layer.initial,
            *layer.snapshot,
            *layer.q_flat,
            *layer.k_flat,
            *layer.v_flat,
            *layer.z_flat,
            layer.stream);

    starlight::ops::
        gated_delta_net_snapshot(
            *layer.q,
            *layer.k,
            *layer.v,
            *layer.g,
            *layer.beta,
            layer.recurrent_scale,
            true,
            *layer.recurrent_states,
            *layer.valid,
            *layer.initial,
            *layer.snapshot,
            *layer.recurrent_output,
            layer.stream);

    starlight::ops::gated_rmsnorm(
        *layer.recurrent_output,
        *layer.norm,
        *layer.z,
        layer.rms_epsilon,
        *layer.normalized_output,
        layer.stream);

    Tensor on_flat =
        layer.normalized_output->view(
            {layer.output->k, 1});

    starlight::ops::detail::
        q5_linear_add_dispatch(
            on_flat,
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
