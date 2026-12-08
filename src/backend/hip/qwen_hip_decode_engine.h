#pragma once

#include "backend/hip/qwen38_decoder.h"
#include "backend/hip/qwen_hip_decode_adapter.h"
#include "backend/hip/qwen_hip_decode_runtime.h"
#include "backend/hip/qwen_hip_layer_executor.h"
#include "backend/hip/qwen_hip_transformer_executor.h"

#include <cstdint>

namespace starlight::backend::hip::qwen {

class QwenHipDecodeEngine {
public:
    QwenHipDecodeEngine(
        QwenHipDecodeRuntime& runtime,
        QwenHipLayerExecutor& layers,
        std::int32_t page_size = 64)
        : adapter_{
              &runtime,
              &layers
          },
          hooks_(
              make_qwen_decode_hooks(
                  adapter_)),
          decoder_(
              hooks_,
              page_size)
    {
    }

    QwenHipDecodeEngine(
        const QwenHipDecodeEngine&) = delete;

    QwenHipDecodeEngine&
    operator=(
        const QwenHipDecodeEngine&) = delete;

    QwenHipDecodeEngine(
        QwenHipDecodeEngine&&) = delete;

    QwenHipDecodeEngine&
    operator=(
        QwenHipDecodeEngine&&) = delete;

    starlight::backend::hip::qwen38::
        DecodeStepExecution
    decode(
        std::int32_t input_token)
    {
        return decoder_.decode(
            input_token);
    }

    const starlight::backend::hip::qwen38::
        DecodeSessionState&
    session() const
    {
        return decoder_.session();
    }

    void reset()
    {
        decoder_.reset();
    }

private:
    QwenHipDecodeAdapter adapter_;

    starlight::backend::hip::qwen38::
        DecodeStepHooks hooks_;

    starlight::backend::hip::qwen38::
        Decoder decoder_;
};


template <
    class BindingContainer,
    class PersistentContainer,
    class ResolveFn,
    class DenseWeightFn,
    class RowSplitWeightFn>
class QwenHipDecodeRuntimeBundle {
public:
    using ExecutorContext =
        QwenHipTransformerExecutorContext<
            BindingContainer,
            PersistentContainer,
            ResolveFn,
            DenseWeightFn,
            RowSplitWeightFn>;

    QwenHipDecodeRuntimeBundle(
        QwenHipDecodeRuntime& runtime,
        BindingContainer& bindings,
        PersistentContainer& persistent,
        QwenHipTransformerDeviceView& gpu0,
        QwenHipTransformerDeviceView& gpu1,
        ResolveFn& resolve,
        DenseWeightFn dense_weight,
        RowSplitWeightFn rowsplit_weight,
        std::int32_t page_size = 64)
        : runtime_(&runtime),
          executor_context_{
              .bindings = &bindings,
              .persistent = &persistent,
              .gpu0 = &gpu0,
              .gpu1 = &gpu1,
              .resolve = &resolve,
              .dense_weight = dense_weight,
              .rowsplit_weight = rowsplit_weight
          },
          layer_executor_(
              make_transformer_layer_executor(
                  executor_context_)),
          engine_(
              runtime,
              layer_executor_,
              page_size)
    {
        if (bindings.size() !=
            runtime.full_attention_layers.size()) {
            throw std::runtime_error(
                "qwen decode runtime topology size mismatch");
        }

        for (std::size_t layer = 0;
             layer <
                 runtime.full_attention_layers.size();
             ++layer) {

            runtime.full_attention_layers[layer] =
                bindings.at(layer).
                    is_full_attention;
        }
    }

    QwenHipDecodeRuntimeBundle(
        const QwenHipDecodeRuntimeBundle&) = delete;

    QwenHipDecodeRuntimeBundle&
    operator=(
        const QwenHipDecodeRuntimeBundle&) = delete;

    QwenHipDecodeRuntimeBundle(
        QwenHipDecodeRuntimeBundle&&) = delete;

    QwenHipDecodeRuntimeBundle&
    operator=(
        QwenHipDecodeRuntimeBundle&&) = delete;

    starlight::backend::hip::qwen38::
        DecodeStepExecution
    decode(
        std::int32_t input_token)
    {
        return engine_.decode(
            input_token);
    }

    const starlight::backend::hip::qwen38::
        DecodeSessionState&
    session() const
    {
        return engine_.session();
    }

    void reset()
    {
        engine_.reset();
    }

    QwenHipDecodeRuntime&
    runtime()
    {
        return *runtime_;
    }

private:
    QwenHipDecodeRuntime* runtime_ = nullptr;

    ExecutorContext executor_context_{};
    QwenHipLayerExecutor layer_executor_{};
    QwenHipDecodeEngine engine_;
};

template <
    class BindingContainer,
    class PersistentContainer,
    class ResolveFn,
    class DenseWeightFn,
    class RowSplitWeightFn>
QwenHipDecodeRuntimeBundle(
    QwenHipDecodeRuntime&,
    BindingContainer&,
    PersistentContainer&,
    QwenHipTransformerDeviceView&,
    QwenHipTransformerDeviceView&,
    ResolveFn&,
    DenseWeightFn,
    RowSplitWeightFn,
    std::int32_t)
    -> QwenHipDecodeRuntimeBundle<
        BindingContainer,
        PersistentContainer,
        ResolveFn,
        DenseWeightFn,
        RowSplitWeightFn>;

}
