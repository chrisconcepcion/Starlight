#include "backend/hip/qwen_hip_decode_ops.h"

#include "ops/launcher/embed_gather.h"
#include "ops/linear/w8/w8_dispatch.h"
#include "starlight/ops/rmsnorm.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace starlight::backend::hip::qwen {

namespace {

void hip_check_local(
    hipError_t status,
    const char* what)
{
    if (status == hipSuccess)
        return;

    throw std::runtime_error(
        std::string(what) +
        ": " +
        hipGetErrorString(status));
}

}

void decode_embed(
    QwenHipDecodeRuntime& runtime,
    std::int32_t input_token)
{
    auto& decode =
        *runtime.decode_runtime;

    hip_check_local(
        hipSetDevice(0),
        "select GPU0 decode embedding");

    hip_check_local(
        hipMemcpy(
            decode.token_id,
            &input_token,
            sizeof(input_token),
            hipMemcpyHostToDevice),
        "copy decode token id");

    starlight::ops::detail::
        embed_gather_w8_launch(
            *runtime.ids,
            *runtime.embedding,
            *runtime.hidden_out,
            *runtime.gpu0_stream);

    hip_check_local(
        hipStreamSynchronize(
            *runtime.gpu0_stream),
        "decode embedding synchronize");
}

void decode_transfer_boundary(
    QwenHipDecodeRuntime& runtime)
{
    auto& decode =
        *runtime.decode_runtime;

    hip_check_local(
        hipSetDevice(0),
        "select GPU0 decode boundary");

    hip_check_local(
        hipMemcpy(
            decode.boundary_host,
            decode.gpu0_hidden,
            decode.boundary_bytes,
            hipMemcpyDeviceToHost),
        "decode GPU0 -> host boundary");

    hip_check_local(
        hipSetDevice(1),
        "select GPU1 decode boundary");

    hip_check_local(
        hipMemcpy(
            decode.gpu1_hidden,
            decode.boundary_host,
            decode.boundary_bytes,
            hipMemcpyHostToDevice),
        "decode host -> GPU1 boundary");
}


starlight::backend::hip::qwen38::DecodeResult
decode_finalize(
    QwenHipDecodeRuntime& runtime)
{
    starlight::ops::rmsnorm(
        *runtime.final_input,
        *runtime.final_norm_weight,
        *runtime.rms_epsilon,
        true,
        *runtime.final_hidden,
        *runtime.gpu1_stream);

    starlight::ops::detail::w8_dispatch(
        *runtime.final_hidden,
        *runtime.lm_head,
        *runtime.logits,
        starlight::ops::LinearPolicy::A16Only,
        *runtime.gpu1_stream);

    auto& decode =
        *runtime.decode_runtime;

    auto& host_logits =
        *runtime.host_logits;

    hip_check_local(
        hipSetDevice(1),
        "select GPU1 for decode logits");

    hip_check_local(
        hipStreamSynchronize(
            *runtime.gpu1_stream),
        "decode lm_head synchronize");

    const std::size_t vocab =
        static_cast<std::size_t>(
            decode.vocab);

    if (host_logits.size() < vocab)
        throw std::runtime_error(
            "qwen decode host logits buffer too small");

    hip_check_local(
        hipMemcpy(
            host_logits.data(),
            decode.logits,
            vocab * sizeof(std::uint16_t),
            hipMemcpyDeviceToHost),
        "copy decode logits");

    starlight::backend::hip::qwen38::DecodeResult result{};

    result.logits_checksum =
        1469598103934665603ULL;

    std::size_t nonfinite = 0;

    for (std::size_t tok = 0;
         tok < vocab;
         ++tok) {

        const std::uint16_t bits =
            host_logits[tok];

        result.logits_checksum ^= bits;
        result.logits_checksum *=
            1099511628211ULL;

        const std::uint32_t u =
            static_cast<std::uint32_t>(bits)
            << 16;

        float value = 0.0f;

        std::memcpy(
            &value,
            &u,
            sizeof(value));

        if (!std::isfinite(value)) {
            ++nonfinite;
            continue;
        }

        if (value > result.logit) {
            result.runner_up_logit =
                result.logit;

            result.runner_up =
                result.token;

            result.logit =
                value;

            result.token =
                static_cast<int>(tok);
        }
        else if (
            value >
            result.runner_up_logit) {

            result.runner_up_logit =
                value;

            result.runner_up =
                static_cast<int>(tok);
        }
    }

    if (nonfinite != 0 ||
        result.token < 0) {
        throw std::runtime_error(
            "autoregressive decode produced invalid logits");
    }

    return result;
}


void decode_configure_metadata(
    QwenHipDecodeRuntime& runtime,
    std::int32_t position,
    std::int32_t initial_slot,
    std::int32_t snapshot_slot,
    std::int32_t visible_keys)
{
    const std::int32_t valid_value = 1;

    hip_check_local(
        hipSetDevice(0),
        "select GPU0 decode metadata");

    hip_check_local(
        hipMemcpy(
            runtime.gpu0_valid,
            &valid_value,
            sizeof(valid_value),
            hipMemcpyHostToDevice),
        "GPU0 decode valid");

    hip_check_local(
        hipMemcpy(
            runtime.gpu0_initial_slot,
            &initial_slot,
            sizeof(initial_slot),
            hipMemcpyHostToDevice),
        "GPU0 decode initial slot");

    hip_check_local(
        hipMemcpy(
            runtime.gpu0_snapshot_slot,
            &snapshot_slot,
            sizeof(snapshot_slot),
            hipMemcpyHostToDevice),
        "GPU0 decode snapshot slot");

    hip_check_local(
        hipMemcpy(
            runtime.gpu0_position,
            &position,
            sizeof(position),
            hipMemcpyHostToDevice),
        "GPU0 decode position");

    runtime.gpu0_gqa_env->min_visible_keys =
        visible_keys;
    runtime.gpu0_gqa_env->max_visible_keys =
        visible_keys;

    hip_check_local(
        hipSetDevice(1),
        "select GPU1 decode metadata");

    hip_check_local(
        hipMemcpy(
            runtime.gpu1_valid,
            &valid_value,
            sizeof(valid_value),
            hipMemcpyHostToDevice),
        "GPU1 decode valid");

    hip_check_local(
        hipMemcpy(
            runtime.gpu1_initial_slot,
            &initial_slot,
            sizeof(initial_slot),
            hipMemcpyHostToDevice),
        "GPU1 decode initial slot");

    hip_check_local(
        hipMemcpy(
            runtime.gpu1_snapshot_slot,
            &snapshot_slot,
            sizeof(snapshot_slot),
            hipMemcpyHostToDevice),
        "GPU1 decode snapshot slot");

    hip_check_local(
        hipMemcpy(
            runtime.gpu1_position,
            &position,
            sizeof(position),
            hipMemcpyHostToDevice),
        "GPU1 decode position");

    runtime.gpu1_gqa_env->min_visible_keys =
        visible_keys;
    runtime.gpu1_gqa_env->max_visible_keys =
        visible_keys;
}

}
