#pragma once

#include "runtime/tp2/dflash2_round.h"
#include "ops/dflash2/dflash2_block.cuh"
#include "core/tensor.h"
#include "core/arena.h"
#include "targets/qwen3_6/export/starlight/targets/qwen3_6/model_view.h"
#include "targets/qwen3_6_27b/impl/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <vector>

namespace starlight::runtime::tp2 {

struct DFlash2ContextAppendInputs {
    const targets::qwen3_6::DFlash2Weights& weights;
    Tensor fused;
    const std::int32_t* positions;
    const std::int32_t* counts_device;
    const DFlash2PoolView* pools;
    int committed_cols = 0;
    int lanes = 1;
    int rank = 0;
    WorkspaceArena& staging;
    cudaStream_t stream = nullptr;
};

void dflash2_context_append(const DFlash2ContextAppendInputs& in);

struct HostCtxKV {
    std::vector<float> k;
    std::vector<float> v;
};
HostCtxKV dflash2_context_append_host_ref(const std::vector<float>& c_t,
                                          const std::vector<float>& wk,
                                          const std::vector<float>& wv,
                                          const std::vector<float>& k_norm,
                                          int position);

}
