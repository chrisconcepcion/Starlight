#pragma once

#include "backend/hip/qwen38_decoder.h"

#include "core/tensor.h"
#include "starlight/ops/gqa_attention.h"

#include <hip/hip_runtime.h>

#include <array>
#include <vector>

namespace starlight::backend::hip::qwen {

struct QwenHipDecodeRuntime {
    starlight::backend::hip::qwen38::DecodeRuntime*
        decode_runtime = nullptr;

    Tensor*
        ids = nullptr;

    Weight*
        embedding = nullptr;

    Tensor*
        hidden_out = nullptr;

    hipStream_t*
        gpu0_stream = nullptr;

    Tensor*
        final_input = nullptr;

    Tensor*
        final_norm_weight = nullptr;

    const float*
        rms_epsilon = nullptr;

    Tensor*
        final_hidden = nullptr;

    hipStream_t*
        gpu1_stream = nullptr;

    Weight*
        lm_head = nullptr;

    Tensor*
        logits = nullptr;

    std::vector<std::uint16_t>*
        host_logits = nullptr;

    std::int32_t* gpu0_valid = nullptr;
    std::int32_t* gpu0_initial_slot = nullptr;
    std::int32_t* gpu0_snapshot_slot = nullptr;
    std::int32_t* gpu0_position = nullptr;

    starlight::ops::GqaExecutionEnvelope*
        gpu0_gqa_env = nullptr;

    std::int32_t* gpu1_valid = nullptr;
    std::int32_t* gpu1_initial_slot = nullptr;
    std::int32_t* gpu1_snapshot_slot = nullptr;
    std::int32_t* gpu1_position = nullptr;

    starlight::ops::GqaExecutionEnvelope*
        gpu1_gqa_env = nullptr;


    std::array<bool, 64>
        full_attention_layers{};
};

}
