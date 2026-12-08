#pragma once

#include "core/gpu_runtime.h"
#include "targets/qwen3_6/impl/runtime/instance.h"

#include "core/cyclic_kv_cache.h"
#include "targets/qwen3_6/impl/runtime/layouts.h"

#include <cstdint>

namespace starlight::targets::qwen3_6::detail::STARLIGHT_QWEN36_RUNTIME_NS {

struct DFlashPersistentState {
    CyclicKVCache local;
    CyclicKVCache rewrite_checkpoint_local;
    qwen3_6::PagedKVCache full;
    Tensor prefill_features;
    Tensor prefill_positions;
    Tensor pending_features;

    DFlashPersistentState(DeviceSpan backing, const DFlashPersistentLayout& layout);

    [[nodiscard]] CyclicKVCacheLayerView local_layer(std::uint32_t layer) const;
    [[nodiscard]] PagedKVBatchLayerView full_batch_layer(std::uint32_t layer) const;
    void save_rewrite_checkpoint(std::int32_t lane, GpuStream stream);
    void restore_rewrite_checkpoint(std::int32_t lane, GpuStream stream);
};

struct DFlash2PersistentState {
    CyclicKVCache local;
    Tensor prefill_features;
    Tensor prefill_positions;
    Tensor pending_features;

    bool sink_written_once = false;

    bool mask_row_finite = false;

    DFlash2PersistentState(DeviceSpan backing, const DFlash2PersistentLayout& layout)
        : local(backing, layout.local),
          prefill_features(layout.prefill_features.bind(backing)),
          prefill_positions(layout.prefill_positions.bind(backing)),
          pending_features(layout.pending_features.bind(backing)) {}

    DFlash2PersistentState(const DFlash2PersistentState&)            = delete;
    DFlash2PersistentState& operator=(const DFlash2PersistentState&) = delete;

    [[nodiscard]] CyclicKVCacheLayerView local_layer(std::uint32_t layer) const {
        return local.layer_view(layer);
    }
};

}
