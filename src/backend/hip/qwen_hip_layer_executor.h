#pragma once

#include <cstdint>

namespace starlight::backend::hip::qwen {

struct QwenHipLayerExecutor {
    void* context = nullptr;

    void (*gpu0_gdn)(
        void* context,
        std::int32_t layer_index) = nullptr;

    void (*gpu0_attention)(
        void* context,
        std::int32_t layer_index) = nullptr;

    void (*gpu1_gdn)(
        void* context,
        std::int32_t layer_index) = nullptr;

    void (*gpu1_attention)(
        void* context,
        std::int32_t layer_index) = nullptr;
};

inline void execute_gpu0_layer(
    const QwenHipLayerExecutor& executor,
    bool full_attention,
    std::int32_t layer_index)
{
    if (full_attention)
        return executor.gpu0_attention(
            executor.context,
            layer_index);

    executor.gpu0_gdn(
        executor.context,
        layer_index);
}

inline void execute_gpu1_layer(
    const QwenHipLayerExecutor& executor,
    bool full_attention,
    std::int32_t layer_index)
{
    if (full_attention)
        return executor.gpu1_attention(
            executor.context,
            layer_index);

    executor.gpu1_gdn(
        executor.context,
        layer_index);
}

}
