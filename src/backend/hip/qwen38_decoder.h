#pragma once

#include "backend/hip/qwen38_decoder_state.h"

#include <cstddef>
#include <cstdint>

namespace starlight::backend::hip::qwen38 {

struct DecodeRuntime {
    void* gpu0_stream = nullptr;
    void* gpu1_stream = nullptr;

    std::int32_t* token_id = nullptr;

    std::uint16_t* gpu0_hidden = nullptr;
    std::uint16_t* gpu1_hidden = nullptr;

    void* boundary_host = nullptr;
    std::size_t boundary_bytes = 0;

    std::uint16_t* final_hidden = nullptr;
    std::uint16_t* logits = nullptr;

    std::int32_t vocab = 0;
    std::int32_t hidden = 0;
};

struct DecodeStepMetadata;

struct DecodeStepHooks {
    void* context = nullptr;

    void (*configure_metadata)(
        void* context,
        std::int32_t position,
        std::int32_t initial_slot,
        std::int32_t snapshot_slot,
        std::int32_t visible_keys) = nullptr;

    void (*embed)(
        void* context,
        std::int32_t input_token) = nullptr;

    void (*run_gpu0_layer)(
        void* context,
        std::int32_t layer_index) = nullptr;

    void (*transfer_boundary)(
        void* context) = nullptr;

    void (*run_gpu1_layer)(
        void* context,
        std::int32_t layer_index) = nullptr;

    DecodeResult (*finalize)(
        void* context) = nullptr;
};

struct DecodeStepExecution {
    DecodeResult result{};
};

DecodeStepExecution
execute_decode_step(
    const DecodeStepMetadata& metadata,
    std::int32_t input_token,
    const DecodeStepHooks& hooks);


DecodeStepExecution
execute_session_step(
    DecodeSessionState& session,
    std::int32_t input_token,
    const DecodeStepHooks& hooks,
    std::int32_t page_size = 64);


class Decoder {
public:
    explicit Decoder(
        DecodeStepHooks hooks,
        std::int32_t page_size = 64);

    DecodeStepExecution decode(
        std::int32_t input_token);

    void reset();

    const DecodeSessionState& session() const {
        return session_;
    }

private:
    DecodeStepHooks hooks_;
    DecodeSessionState session_{};
    std::int32_t page_size_ = 64;
};

struct DecodeStepMetadata {
    std::int32_t position = 0;
    std::int32_t initial_slot = 0;
    std::int32_t snapshot_slot = 1;
    std::int32_t visible_keys = 1;
    std::int32_t page_index = 0;
    std::int32_t page_offset = 0;
};

DecodeStepMetadata
make_decode_step_metadata(
    const DecodeSessionState& session,
    std::int32_t page_size = 64);

void advance_decode_session(
    DecodeSessionState& session);

}
