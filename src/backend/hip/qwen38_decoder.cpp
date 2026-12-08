#include "backend/hip/qwen38_decoder.h"
#include <utility>

namespace starlight::backend::hip::qwen38 {

DecodeStepMetadata
make_decode_step_metadata(
    const DecodeSessionState& session,
    std::int32_t page_size)
{
    DecodeStepMetadata m{};

    m.position = session.position;
    m.initial_slot = session.initial_slot();
    m.snapshot_slot = session.snapshot_slot();
    m.visible_keys = session.visible_keys();
    m.page_index = session.page_index(page_size);
    m.page_offset = session.page_offset(page_size);

    return m;
}

void advance_decode_session(
    DecodeSessionState& session)
{
    session.advance();
}

}

namespace starlight::backend::hip::qwen38 {

DecodeStepExecution
execute_decode_step(
    const DecodeStepMetadata& metadata,
    std::int32_t input_token,
    const DecodeStepHooks& hooks)
{
    hooks.configure_metadata(
        hooks.context,
        metadata.position,
        metadata.initial_slot,
        metadata.snapshot_slot,
        metadata.visible_keys);

    hooks.embed(
        hooks.context,
        input_token);

    DecodeStepExecution execution{};

    for (std::int32_t layer = 0;
         layer < 32;
         ++layer) {
        hooks.run_gpu0_layer(
            hooks.context,
            layer);
    }

    hooks.transfer_boundary(
        hooks.context);

    for (std::int32_t layer = 32;
         layer < 64;
         ++layer) {
        hooks.run_gpu1_layer(
            hooks.context,
            layer);
    }

    execution.result =
        hooks.finalize(
            hooks.context);

    return execution;
}

}

namespace starlight::backend::hip::qwen38 {

DecodeStepExecution
execute_session_step(
    DecodeSessionState& session,
    std::int32_t input_token,
    const DecodeStepHooks& hooks,
    std::int32_t page_size)
{
    const DecodeStepMetadata metadata =
        make_decode_step_metadata(
            session,
            page_size);

    DecodeStepExecution execution =
        execute_decode_step(
            metadata,
            input_token,
            hooks);

    advance_decode_session(session);

    return execution;
}

}

namespace starlight::backend::hip::qwen38 {

Decoder::Decoder(
    DecodeStepHooks hooks,
    std::int32_t page_size)
    : hooks_(std::move(hooks)),
      page_size_(page_size)
{
}

DecodeStepExecution
Decoder::decode(
    std::int32_t input_token)
{
    return execute_session_step(
        session_,
        input_token,
        hooks_,
        page_size_);
}

void Decoder::reset()
{
    session_ = DecodeSessionState{};
}

}
