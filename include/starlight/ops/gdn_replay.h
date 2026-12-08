#pragma once

#include "core/gpu_runtime.h"

#include "core/gdn_replay_records.h"
#include "core/linear_attention_state.h"

#include <cstdint>
#include <span>

namespace starlight::ops {

struct GdnReplayFoldRow {
    std::int32_t linear_state_slot;
    std::int32_t commit_columns;
};

void gdn_replay_fold(const GdnReplayRecords& records, LinearAttentionStateAllLayersView states,
                     std::span<const GdnReplayFoldRow> rows, GpuStream stream);

void gdn_replay_fold(const GdnReplayRecords& records, const LinearAttentionStatePool& pool,
                     std::span<const GdnReplayFoldRow> rows, GpuStream stream);

}
