#pragma once

#include "backend/hip/qwen_hip_finalize_storage.h"
#include "backend/hip/qwen_hip_persistent_state_storage.h"
#include "backend/hip/qwen_hip_transformer_scratch_storage.h"

namespace starlight::backend::hip::qwen {

struct QwenHipRuntimeStorage {
    QwenHipPersistentStateStorage persistent;

    QwenHipGdnScratchStorage gpu0_gdn;
    QwenHipAttentionScratchStorage gpu0_attention;

    QwenHipGdnScratchStorage gpu1_gdn;
    QwenHipAttentionScratchStorage gpu1_attention;

    QwenHipFinalizeStorage finalize;
};

}
