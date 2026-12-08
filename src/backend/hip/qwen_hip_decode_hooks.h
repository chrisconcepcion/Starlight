#pragma once

#include "backend/hip/qwen38_decoder.h"

namespace starlight::backend::hip::qwen {

struct QwenHipDecodeCallbackTable {
    void* context = nullptr;

    void (*configure_metadata)(
        void*,
        std::int32_t,
        std::int32_t,
        std::int32_t,
        std::int32_t) = nullptr;

    void (*embed)(
        void*,
        std::int32_t) = nullptr;

    std::uint64_t (*run_gpu0_layer)(
        void*,
        std::int32_t) = nullptr;

    void (*transfer_boundary)(
        void*) = nullptr;

    std::uint64_t (*run_gpu1_layer)(
        void*,
        std::int32_t) = nullptr;

    starlight::backend::hip::qwen38::DecodeResult (*finalize)(
        void*) = nullptr;
};

inline starlight::backend::hip::qwen38::DecodeStepHooks
make_decode_hooks(
    const QwenHipDecodeCallbackTable& table)
{
    starlight::backend::hip::qwen38::DecodeStepHooks hooks{};

    hooks.context = table.context;
    hooks.configure_metadata = table.configure_metadata;
    hooks.embed = table.embed;
    hooks.run_gpu0_layer = table.run_gpu0_layer;
    hooks.transfer_boundary = table.transfer_boundary;
    hooks.run_gpu1_layer = table.run_gpu1_layer;
    hooks.finalize = table.finalize;

    return hooks;
}

}
