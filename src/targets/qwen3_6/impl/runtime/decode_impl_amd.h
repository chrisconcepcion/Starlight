#include "core/gpu_runtime.h"

#include "targets/qwen3_6/impl/runtime/instance.h"
#include "targets/qwen3_6/impl/runtime/schedule.h"

#include "starlight/ops/sampling.h"
#include "starlight/ops/scatter.h"

#include <stdexcept>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS::schedule {
namespace {

auto ordinary_batch_body(OrdinaryBatchContext& state, std::int32_t batch_size,
                         ops::GqaExecutionEnvelope envelope,
                         OrdinaryDecodeSpan span = OrdinaryDecodeSpan::Complete) {
    return [&state, batch_size, envelope, span] {
        if (batch_size <= 0 || batch_size > static_cast<std::int32_t>(kMaximumConcurrency)) {
            throw std::logic_error("ordinary decode batch state is incomplete");
        }

        qwen3_6::OrdinaryDecodeState& ordinary = state.frame;
        if (span != OrdinaryDecodeSpan::Gpu1Suffix) {
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(ordinary.ingress.data, &state.host_ingress,
                                       sizeof(qwen3_6::OrdinaryDecodeIngress), GpuMemcpyHostToDevice,
                                       state.execution.device.stream));
        }

        TextContext card(state.execution.device, state.execution.model, state.execution.work,
                         state.single_seq_kv,
                         state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache, nullptr, state.execution.dual_gpu);

        Tensor tokens          = ordinary.tokens.slice(0, 0, batch_size);
        Tensor cache_positions = ordinary.cache_positions.slice(0, 0, batch_size);
        Tensor rope_positions  = ordinary.rope_positions.slice(0, 0, batch_size);
        Tensor kv_rows         = ordinary.text_kv_table_rows.slice(0, 0, batch_size);
        Tensor lanes           = ordinary.lanes.slice(0, 0, batch_size);
        Tensor hidden          = ordinary.hidden.slice(1, 0, batch_size);
        Tensor logits          = ordinary.logits.slice(1, 0, batch_size);
        Tensor sampled         = ordinary.sampled_tokens.slice(0, 0, batch_size);

        card.ordinary_decode_batch(tokens, cache_positions, rope_positions, kv_rows, lanes,
                                   envelope, hidden, logits, span);
        if (span == OrdinaryDecodeSpan::Complete) {
            ops::scatter(hidden, lanes, state.continuation_hidden_store, state.execution.device.stream);
            const int token_domain = state.execution.model.vocab_domain.valid > 0
                                         ? state.execution.model.vocab_domain.valid
                                         : TextConfig::token_domain;
            ops::sample(logits, sampled, token_domain, ordinary.sampling, cache_positions,
                        ops::kSamplePurposeDecode, state.execution.work, state.execution.device.stream);
            STARLIGHT_GPU_CHECK(gpu_memcpy_async(&state.host_egress, ordinary.egress.data,
                                       sizeof(qwen3_6::OrdinaryDecodeEgress), GpuMemcpyDeviceToHost,
                                       state.execution.device.stream));
        }
    };
}

}

void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::GqaExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition) {
    auto body = ordinary_batch_body(state, batch_size, envelope);
    capture_graph(state, definition, body);
}

void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::GqaExecutionEnvelope envelope, DecodeGraphExecutable* executable) {
    DualGpuTextExecution* dual = state.execution.dual_gpu;
    if (executable == nullptr && dual != nullptr && dual->ordinary_prefix_exec.ready() &&
        dual->ordinary_suffix_exec.ready()) {
        qwen3_6::OrdinaryDecodeState& ordinary = state.frame;
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(ordinary.ingress.data, &state.host_ingress,
                                   sizeof(qwen3_6::OrdinaryDecodeIngress), GpuMemcpyHostToDevice,
                                   state.execution.device.stream));
        dual->ordinary_prefix_exec.launch(state.execution.device.stream);
        STARLIGHT_GPU_CHECK(gpu_stream_synchronize(state.execution.device.stream));
        TextContext card(state.execution.device, state.execution.model, state.execution.work, {},
                         state.execution.linear_attention, state.execution.io,
                         state.execution.prefill_hidden, state.execution.prefill_chunk, 0, {},
                         &state.text_cache, nullptr, dual);
        card.replay_ordinary_prefix_boundary();
        dual->ordinary_suffix_exec.launch(dual->suffix_device->stream);
        STARLIGHT_GPU_CHECK(gpu_stream_synchronize(dual->suffix_device->stream));
        Tensor cache_positions = ordinary.cache_positions.slice(0, 0, batch_size);
        Tensor lanes           = ordinary.lanes.slice(0, 0, batch_size);
        Tensor hidden          = ordinary.hidden.slice(1, 0, batch_size);
        Tensor logits          = ordinary.logits.slice(1, 0, batch_size);
        Tensor sampled         = ordinary.sampled_tokens.slice(0, 0, batch_size);
        auto* host = static_cast<std::byte*>(dual->boundary_host->data());
        STARLIGHT_GPU_CHECK(gpu_set_device(dual->suffix_device->device));
        STARLIGHT_GPU_CHECK(gpu_memcpy(host, dual->gpu1_hidden.data, hidden.bytes(),
                                    GpuMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(gpu_set_device(state.execution.device.device));
        STARLIGHT_GPU_CHECK(gpu_memcpy(hidden.data, host, hidden.bytes(), GpuMemcpyHostToDevice));
        STARLIGHT_GPU_CHECK(gpu_set_device(dual->suffix_device->device));
        STARLIGHT_GPU_CHECK(gpu_memcpy(host, dual->gpu1_logits.data, logits.bytes(),
                                    GpuMemcpyDeviceToHost));
        STARLIGHT_GPU_CHECK(gpu_set_device(state.execution.device.device));
        STARLIGHT_GPU_CHECK(gpu_memcpy(logits.data, host, logits.bytes(), GpuMemcpyHostToDevice));
        ops::scatter(hidden, lanes, state.continuation_hidden_store, state.execution.device.stream);
        const int token_domain = state.execution.model.vocab_domain.valid > 0
                                     ? state.execution.model.vocab_domain.valid
                                     : TextConfig::token_domain;
        ops::sample(logits, sampled, token_domain, ordinary.sampling, cache_positions,
                    ops::kSamplePurposeDecode, state.execution.work, state.execution.device.stream);
        STARLIGHT_GPU_CHECK(gpu_memcpy_async(&state.host_egress, ordinary.egress.data,
                                   sizeof(qwen3_6::OrdinaryDecodeEgress), GpuMemcpyDeviceToHost,
                                   state.execution.device.stream));
        return;
    }
    auto body = ordinary_batch_body(state, batch_size, envelope);
    run_prepared(state, executable, body);
}

}
