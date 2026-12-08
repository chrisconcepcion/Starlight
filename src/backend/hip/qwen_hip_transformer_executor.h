#pragma once

#include "backend/hip/qwen_hip_attention.h"
#include "backend/hip/qwen_hip_gdn.h"
#include "backend/hip/qwen_hip_layer_executor.h"
#include "backend/hip/qwen_hip_persistent_state.h"

#include <cstdint>
#include <stdexcept>

namespace starlight::backend::hip::qwen {

struct QwenHipPersistentLayerView {
    bool full_attention = false;
    int device = -1;

    std::uint16_t* conv = nullptr;
    float* recurrent = nullptr;

    std::uint16_t* k_page = nullptr;
    std::uint16_t* v_page = nullptr;
    std::int32_t* block_table = nullptr;
};

inline QwenHipPersistentLayerView
make_persistent_layer_view(
    const QwenHipPersistentLayerState& state)
{
    return QwenHipPersistentLayerView{
        .full_attention =
            state.full_attention,
        .device =
            state.device,

        .conv =
            state.conv,
        .recurrent =
            state.recurrent,

        .k_page =
            state.k_page,
        .v_page =
            state.v_page,
        .block_table =
            state.block_table
    };
}

struct QwenHipTransformerDeviceView {
    int device = -1;

    QwenHipGdnGeometry
        gdn_geometry{};



    QwenHipGdnScratchView
        gdn_scratch{};

    QwenHipAttentionGeometry
        attention_geometry{};

    QwenHipAttentionScratchView
        attention_scratch{};
};

struct QwenHipTransformerGeometry {
    QwenHipGdnGeometry gdn{};
    QwenHipAttentionGeometry attention{};
};

struct QwenHipTransformerScratchView {
    QwenHipGdnScratchView gdn{};
    QwenHipAttentionScratchView attention{};
};

inline QwenHipTransformerDeviceView
make_transformer_device_view(
    int device,
    const QwenHipTransformerGeometry& geometry,
    const QwenHipTransformerScratchView& scratch)
{
    return QwenHipTransformerDeviceView{
        .device = device,
        .gdn_geometry = geometry.gdn,
        .gdn_scratch = scratch.gdn,
        .attention_geometry = geometry.attention,
        .attention_scratch = scratch.attention
    };
}

struct QwenHipTransformerRuntimeView {
    QwenHipTransformerGeometry geometry{};

    QwenHipTransformerScratchView gpu0_scratch{};
    QwenHipTransformerScratchView gpu1_scratch{};

    QwenHipTransformerDeviceView gpu0{};
    QwenHipTransformerDeviceView gpu1{};

    void bind_gpu0(
        const QwenHipTransformerScratchView& scratch)
    {
        gpu0_scratch = scratch;

        gpu0 =
            make_transformer_device_view(
                0,
                geometry,
                gpu0_scratch);
    }

    void bind_gpu1(
        const QwenHipTransformerScratchView& scratch)
    {
        gpu1_scratch = scratch;

        gpu1 =
            make_transformer_device_view(
                1,
                geometry,
                gpu1_scratch);
    }
};



template <
    class ResolveFn,
    class DenseWeightFn,
    class RowSplitWeightFn>
void execute_transformer_layer(
    const starlight::targets::qwen3_6_27b::detail::
        TextLayerPlan& binding,
    const QwenHipPersistentLayerView& state,
    QwenHipTransformerDeviceView& device,
    ResolveFn&& resolve,
    DenseWeightFn&& dense_weight,
    RowSplitWeightFn&& rowsplit_weight)
{
    if (state.device != device.device)
        throw std::runtime_error(
            "Qwen HIP transformer layer device mismatch");

    if (
        state.full_attention !=
        binding.is_full_attention)
        throw std::runtime_error(
            "Qwen HIP transformer layer topology mismatch");

    if (binding.is_full_attention) {
        if (
            !state.k_page ||
            !state.v_page ||
            !state.block_table)
            throw std::runtime_error(
                "Qwen HIP attention persistent state mismatch");

        auto materialized =
            materialize_attention_layer(
                binding,
                state.k_page,
                state.v_page,
                state.block_table,
                device.attention_geometry,
                resolve,
                rowsplit_weight);

        execute_attention_layer(
            materialized.view(
                device.attention_scratch,
                device.attention_geometry));

        return;
    }

    if (!state.conv || !state.recurrent)
        throw std::runtime_error(
            "Qwen HIP GDN persistent state mismatch");

    auto materialized =
        materialize_gdn_layer(
            binding,
            state.conv,
            state.recurrent,
            device.gdn_geometry,
            resolve,
            dense_weight,
            rowsplit_weight);

    execute_gdn_layer(
        materialized.view(
            device.gdn_scratch));
}


template <
    class BindingContainer,
    class PersistentContainer,
    class ResolveFn,
    class DenseWeightFn,
    class RowSplitWeightFn>
struct QwenHipTransformerExecutorContext {
    BindingContainer* bindings = nullptr;
    PersistentContainer* persistent = nullptr;

    QwenHipTransformerDeviceView* gpu0 = nullptr;
    QwenHipTransformerDeviceView* gpu1 = nullptr;

    ResolveFn* resolve = nullptr;
    DenseWeightFn dense_weight{};
    RowSplitWeightFn rowsplit_weight{};

    void execute(
        QwenHipTransformerDeviceView& device,
        std::int32_t layer_index)
    {
        const auto index =
            static_cast<std::size_t>(
                layer_index);

        const auto& binding =
            bindings->at(index);

        const auto state =
            make_persistent_layer_view(
                persistent->at(index));

        execute_transformer_layer(
            binding,
            state,
            device,
            *resolve,
            dense_weight,
            rowsplit_weight);
    }

    void execute_gpu0(
        std::int32_t layer_index)
    {
        execute(
            *gpu0,
            layer_index);
    }

    void execute_gpu1(
        std::int32_t layer_index)
    {
        execute(
            *gpu1,
            layer_index);
    }
};

template <
    class BindingContainer,
    class PersistentContainer,
    class ResolveFn,
    class DenseWeightFn,
    class RowSplitWeightFn>
auto make_transformer_executor_context(
    BindingContainer& bindings,
    PersistentContainer& persistent,
    QwenHipTransformerDeviceView& gpu0,
    QwenHipTransformerDeviceView& gpu1,
    ResolveFn& resolve,
    DenseWeightFn dense_weight,
    RowSplitWeightFn rowsplit_weight)
{
    return QwenHipTransformerExecutorContext<
        BindingContainer,
        PersistentContainer,
        ResolveFn,
        DenseWeightFn,
        RowSplitWeightFn>{
            .bindings = &bindings,
            .persistent = &persistent,
            .gpu0 = &gpu0,
            .gpu1 = &gpu1,
            .resolve = &resolve,
            .dense_weight = dense_weight,
            .rowsplit_weight = rowsplit_weight
        };
}

template <class Context>
QwenHipLayerExecutor
make_transformer_layer_executor(
    Context& context)
{
    QwenHipLayerExecutor executor{};

    executor.context =
        &context;

    executor.gpu0_gdn =
        [](void* opaque,
           std::int32_t layer_index) {

            static_cast<Context*>(
                opaque)->execute_gpu0(
                    layer_index);
        };

    executor.gpu0_attention =
        executor.gpu0_gdn;

    executor.gpu1_gdn =
        [](void* opaque,
           std::int32_t layer_index) {

            static_cast<Context*>(
                opaque)->execute_gpu1(
                    layer_index);
        };

    executor.gpu1_attention =
        executor.gpu1_gdn;

    return executor;
}

}
