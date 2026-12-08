#pragma once

#include "backend/hip/qwen_hip_decode_runtime.h"

#include <cstdint>

namespace starlight::backend::hip::qwen {

void decode_embed(
    QwenHipDecodeRuntime& runtime,
    std::int32_t input_token);

void decode_transfer_boundary(
    QwenHipDecodeRuntime& runtime);

}

namespace starlight::backend::hip::qwen {

starlight::backend::hip::qwen38::DecodeResult
decode_finalize(
    QwenHipDecodeRuntime& runtime);

void decode_configure_metadata(
    QwenHipDecodeRuntime& runtime,
    std::int32_t position,
    std::int32_t initial_slot,
    std::int32_t snapshot_slot,
    std::int32_t visible_keys);

}
