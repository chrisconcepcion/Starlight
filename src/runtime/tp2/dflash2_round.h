#pragma once

#ifndef CUDA_CHECK
#define CUDA_CHECK STARLIGHT_GPU_CHECK
#endif
#include "ops/dflash2/dflash2_attention.cuh"
#include "ops/dflash2/dflash2_block.cuh"
#include "ops/dflash2/dflash2_topk.cuh"
#include "runtime/tp2/dflash2_walk.cuh"
#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"
#include "targets/qwen3_6/export/starlight/targets/qwen3_6/model_view.h"
#include "targets/qwen3_6_27b/impl/config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <vector>

namespace starlight::runtime::tp2 {

struct DFlash2PoolView {
    Tensor k;
    Tensor v;
    std::int32_t capacity = 0;
    std::int32_t num_kv_heads = 0;
    std::int32_t head_dim = 0;
    std::int32_t lane_capacity = 0;
};

struct DFlash2BlockStackInputs {
    const DFlash2PoolView* pools = nullptr;
    const targets::qwen3_6::DFlash2Weights& weights;
    Tensor fused;
    Tensor mask_embedding;
    Tensor anchor_embedding;
    WorkspaceArena& staging;
    const std::int32_t* frontier;
    const std::int32_t* positions;
    const std::int32_t* hist_lo;
    const std::int32_t* hist_hi;
    int lanes = 0;
    int rank = 0;
    cudaStream_t stream = nullptr;
};

void dflash2_block_stack(const DFlash2BlockStackInputs& in, Tensor& out_final);

struct DFlash2LaneSample {
    float tau                = 0.0f;
    float top_p              = 1.0f;
    std::uint64_t seed       = 0;
    int pos_base             = 0;
    unsigned int round_key   = 0;
};

struct DFlash2SelectInputs {
    const targets::qwen3_6::DFlash2Weights& weights;
    Tensor logits;
    Tensor final_norm;
    WorkspaceArena& staging;
    const std::int32_t* anchors;
    int lanes          = 0;
    int max_drafts     = 0;
    cudaStream_t stream = nullptr;
    int rank           = 0;
    Tensor direct_cand_ids{};
    Tensor direct_unary{};
    float gamma = 0.0f;
    float tau   = 1.0f;
    float sample_tau         = 0.0f;
    float sample_top_p       = 1.0f;
    std::uint64_t sample_seed = 0;
    int sample_pos_base      = 0;
    unsigned int sample_round_key = 0;
    const DFlash2LaneSample* lane_samples = nullptr;
};

struct DFlash2SelectResult {
    std::vector<int> drafts;
    std::vector<int> per_lane;
    std::vector<int> candidate_ids;
    std::vector<std::int32_t> q_ids;
    std::vector<float> q_probs;
};

bool dflash2_select_candidates(const DFlash2SelectInputs& in, DFlash2SelectResult& out);

struct DFlash2DeviceSelect {
    Tensor cand_ids;
    Tensor scores;
    Tensor gate;
    Tensor drafts;
    Tensor per_lane;
};

bool dflash2_select_device_round(const DFlash2SelectInputs& in, DFlash2DeviceSelect& out,
                                 std::int32_t* drafts_override = nullptr);

struct DFlash2RoundParamsDev {
    walk::LookupParams lookup;
    std::uint32_t length;
    std::uint32_t last_accepted;
    std::int32_t licensed;
    std::int32_t fallback_extent = 0;
};

struct DFlash2LookupLaunch {
    const std::int32_t* history;
    const DFlash2RoundParamsDev* params;
    walk::LookupTracker* tracker;
    std::int32_t* drafts;
    std::int32_t* per_lane;
};

void launch_dflash2_lookup(const DFlash2LookupLaunch& in, cudaStream_t stream);

void launch_dflash2_extents(const DFlash2RoundParamsDev* params,
                            const std::int32_t* per_lane, std::int32_t* extents,
                            std::int32_t* valid_columns, int lanes, cudaStream_t stream);

struct DFlash2LookupRing;
DFlash2LookupRing* dflash2_lookup_ring_acquire();
void dflash2_lookup_ring_reset(DFlash2LookupRing* ring, cudaStream_t stream);
void dflash2_lookup_ring_mirror(DFlash2LookupRing* ring, const std::int32_t* host_tokens,
                                std::size_t length, cudaStream_t stream);
walk::LookupTracker* dflash2_lookup_ring_tracker(DFlash2LookupRing* ring);
const std::int32_t* dflash2_lookup_ring_device(DFlash2LookupRing* ring);
void dflash2_lookup_ring_set_params(DFlash2LookupRing* ring,
                                    const DFlash2RoundParamsDev& params,
                                    cudaStream_t stream);
void dflash2_lookup_ring_write_params(DFlash2LookupRing* ring,
                                      const DFlash2RoundParamsDev& params);
void dflash2_lookup_ring_upload_params(DFlash2LookupRing* ring,
                                       cudaStream_t stream);
const DFlash2RoundParamsDev* dflash2_lookup_ring_params(DFlash2LookupRing* ring);

struct DFlash2ChainStaging {
    std::int32_t mask_id;
    std::int32_t positions[8];
    std::int32_t hist_lo;
    std::int32_t hist_hi;
    std::int32_t chain_front;
};

void dflash2_lookup_ring_write_chain_staging(DFlash2LookupRing* ring,
                                             const DFlash2ChainStaging& values);
DFlash2ChainStaging* dflash2_lookup_ring_chain_staging(DFlash2LookupRing* ring);
void dflash2_lookup_ring_upload_chain_staging(DFlash2LookupRing* ring,
                                              cudaStream_t stream);
const DFlash2ChainStaging* dflash2_lookup_ring_chain_device(DFlash2LookupRing* ring);

}
