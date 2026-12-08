#pragma once

#include <cstdint>
#include <limits>

namespace starlight::backend::hip::qwen38 {

struct DecodeSessionState {
    std::int32_t position = 0;

    std::int32_t initial_slot() const {
        return position & 1;
    }

    std::int32_t snapshot_slot() const {
        return initial_slot() ^ 1;
    }

    std::int32_t visible_keys() const {
        return position + 1;
    }

    std::int32_t page_index(
        std::int32_t page_size = 64) const {
        return position / page_size;
    }

    std::int32_t page_offset(
        std::int32_t page_size = 64) const {
        return position % page_size;
    }

    void advance() {
        ++position;
    }
};

struct DecodeResult {
    int token = -1;

    float logit =
        -std::numeric_limits<float>::infinity();

    int runner_up = -1;

    float runner_up_logit =
        -std::numeric_limits<float>::infinity();

    std::uint64_t logits_checksum = 0;
};

}
