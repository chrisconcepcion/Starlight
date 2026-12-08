#pragma once

#include "backend/hip/qwen38_decoder.h"
#include "backend/hip/qwen_hip_decode_ops.h"
#include "backend/hip/qwen_hip_decode_runtime.h"
#include "backend/hip/qwen_hip_layer_executor.h"

#include <cstddef>
#include <cstdint>

namespace starlight::backend::hip::qwen {

struct QwenHipDecodeAdapter {
    QwenHipDecodeRuntime* runtime = nullptr;
    QwenHipLayerExecutor* layers = nullptr;
};

inline void decode_adapter_configure_metadata(
    void* opaque,
    std::int32_t position,
    std::int32_t initial_slot,
    std::int32_t snapshot_slot,
    std::int32_t visible_keys)
{
    auto& adapter =
        *static_cast<QwenHipDecodeAdapter*>(
            opaque);

    decode_configure_metadata(
        *adapter.runtime,
        position,
        initial_slot,
        snapshot_slot,
        visible_keys);
}

inline void decode_adapter_embed(
    void* opaque,
    std::int32_t input_token)
{
    auto& adapter =
        *static_cast<QwenHipDecodeAdapter*>(
            opaque);

    decode_embed(
        *adapter.runtime,
        input_token);
}

inline void decode_adapter_gpu0_layer(
    void* opaque,
    std::int32_t layer_index)
{
    auto& adapter =
        *static_cast<QwenHipDecodeAdapter*>(
            opaque);

    const bool full_attention =
        adapter.runtime->
            full_attention_layers.at(
                static_cast<std::size_t>(
                    layer_index));

    execute_gpu0_layer(
        *adapter.layers,
        full_attention,
        layer_index);
}

inline void decode_adapter_transfer_boundary(
    void* opaque)
{
    auto& adapter =
        *static_cast<QwenHipDecodeAdapter*>(
            opaque);

    decode_transfer_boundary(
        *adapter.runtime);
}

inline void decode_adapter_gpu1_layer(
    void* opaque,
    std::int32_t layer_index)
{
    auto& adapter =
        *static_cast<QwenHipDecodeAdapter*>(
            opaque);

    const bool full_attention =
        adapter.runtime->
            full_attention_layers.at(
                static_cast<std::size_t>(
                    layer_index));

    execute_gpu1_layer(
        *adapter.layers,
        full_attention,
        layer_index);
}

inline starlight::backend::hip::qwen38::DecodeResult
decode_adapter_finalize(
    void* opaque)
{
    auto& adapter =
        *static_cast<QwenHipDecodeAdapter*>(
            opaque);

    return decode_finalize(
        *adapter.runtime);
}

inline starlight::backend::hip::qwen38::DecodeStepHooks
make_qwen_decode_hooks(
    QwenHipDecodeAdapter& adapter)
{
    starlight::backend::hip::qwen38::DecodeStepHooks
        hooks{};

    hooks.context =
        &adapter;

    hooks.configure_metadata =
        &decode_adapter_configure_metadata;

    hooks.embed =
        &decode_adapter_embed;

    hooks.run_gpu0_layer =
        &decode_adapter_gpu0_layer;

    hooks.transfer_boundary =
        &decode_adapter_transfer_boundary;

    hooks.run_gpu1_layer =
        &decode_adapter_gpu1_layer;

    hooks.finalize =
        &decode_adapter_finalize;

    return hooks;
}

}
