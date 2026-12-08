#pragma once
#include "core/gpu_runtime.h"

#include "core/arena.h"
#include "core/tensor.h"

#include <cstddef>
#include <cstdint>


namespace starlight::ops {

enum SamplePurpose : std::int32_t {
    kSamplePurposePrefill               = 0,
    kSamplePurposeDecode                = 1,
    kSamplePurposeSpeculativeAccept     = 2,
    kSamplePurposeSpeculativeCorrection = 3,
    kSamplePurposeSpeculativeBonus      = 4,
};

struct SamplingConfig {
    float temperature          = 0.0f;
    std::int32_t top_k         = 0;
    float top_p                = 1.0f;
    float min_p                = 0.0f;
    float presence_penalty     = 0.0f;
    float frequency_penalty    = 0.0f;
    unsigned long long seed    = 0;
    std::int32_t* token_counts = nullptr;
};

[[nodiscard]] std::size_t sampling_workspace_capacity_bytes(std::int32_t token_domain,
                                                            std::int32_t min_lanes,
                                                            std::int32_t max_lanes);

void sample(const Tensor& logits, Tensor& out, std::int32_t token_domain,
            const SamplingConfig* configs, const Tensor& logical_positions, std::int32_t purpose,
            WorkspaceArena& workspace, GpuStream stream);

}
