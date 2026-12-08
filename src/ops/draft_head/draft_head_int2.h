#pragma once

#include "core/tensor.h"
#include <cstdint>
#include <hip/hip_runtime.h>

namespace starlight::ops::detail {

struct DraftHeadInt2WeightsDev {
    const uint8_t*  wq;
    const uint16_t* scale;
    const uint16_t* zs;
    int32_t         n;
    int32_t         k;
    int32_t         stride_wq;
    int32_t         stride_s;
};

const DraftHeadInt2WeightsDev& get_or_init_draft_head_int2(
    const Weight& output_head,
    hipStream_t stream);

void launch_draft_head_int2_coarse(
    const Tensor& x_hidden,
    const DraftHeadInt2WeightsDev& w,
    Tensor& block_maxes,
    Tensor& block_indices,
    Tensor* y_logits,
    hipStream_t stream);

void launch_draft_head_select_top_r(
    const Tensor& block_maxes,
    const Tensor& block_indices,
    Tensor& selected_indices,
    int32_t r_candidates,
    hipStream_t stream);

void launch_draft_head_rerank_exact(
    const Tensor& x_hidden,
    const Weight& output_head,
    const Tensor& selected_indices,
    Tensor& reranked_logits,
    int32_t r_candidates,
    hipStream_t stream);

void launch_draft_head_scatter_rerank(
    Tensor& logits,
    const Tensor& selected_indices,
    const Tensor& reranked_logits,
    int32_t r_candidates,
    bool topk_only,
    hipStream_t stream);

void launch_draft_head_direct_lattice_candidates(
    const Tensor& selected_indices,
    const Tensor& reranked_logits,
    Tensor& cand_ids,
    Tensor& unary,
    int32_t r_candidates,
    int32_t top_k,
    hipStream_t stream);

}
