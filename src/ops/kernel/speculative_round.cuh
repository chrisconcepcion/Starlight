#pragma once

#include "ops/kernel/sampling_device.cuh"
#include "starlight/ops/speculative_keep.h"
#include "starlight/ops/speculative_round.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace starlight::ops {

__device__ __forceinline__ float speculative_proposal_prob_of(const std::int32_t* ids,
                                                              const float* probs, int token) {
    for (int w = 0; w < kSpeculativeProposalWidth; ++w) {
        if (ids[w] == token) { return probs[w]; }
    }
    return 0.0f;
}

__device__ __forceinline__ int sampling_pick_residual(const int* cand_idx, const float* prob, int n,
                                                      const std::int32_t* q_ids,
                                                      const float* q_probs, int exclude, float u) {
    float mass = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float r = prob[j] - speculative_proposal_prob_of(q_ids, q_probs, cand_idx[j]);
        if (r > 0.0f) { mass += r; }
    }
    if (!(mass > 0.0f)) { return sampling_pick_from_support(cand_idx, prob, n, exclude, u); }
    const float goal = u * mass;
    float acc        = 0.0f;
    int picked       = -1;
    for (int j = 0; j < n; ++j) {
        const float r = prob[j] - speculative_proposal_prob_of(q_ids, q_probs, cand_idx[j]);
        if (!(r > 0.0f)) { continue; }
        acc += r;
        picked = cand_idx[j];
        if (goal < acc) { return picked; }
    }
    return picked;
}

struct SpeculativeBlockState {
    float p   = 1.0f;
    int tau   = 0;
    int tstar = 0;
};

__device__ __forceinline__ float speculative_slot_q(const std::int32_t* q_ids, const float* q_probs,
                                                    bool one_hot, int draft, int token) {
    if (one_hot) { return token == draft ? 1.0f : 0.0f; }
    return speculative_proposal_prob_of(q_ids, q_probs, token);
}

__device__ __forceinline__ void
speculative_block_step(SpeculativeBlockState& st, int i, int extent, int length,
                       unsigned long long seed, const int* cand_idx, const float* prob, int n,
                       int draft, const std::int32_t* q_ids, const float* q_probs) {
    const bool has_q =
        i < extent && q_ids != nullptr && q_probs != nullptr;
    const float qd_listed = has_q ? speculative_proposal_prob_of(q_ids, q_probs, draft) : 0.0f;
    const bool one_hot    = !(qd_listed > 0.0f);

    float mass = 0.0f;
    float h    = st.p;
    if (i < extent) {
        for (int j = 0; j < n; ++j) {
            const float r =
                st.p * prob[j] - speculative_slot_q(q_ids, q_probs, one_hot, draft, cand_idx[j]);
            if (r > 0.0f) { mass += r; }
        }
        const float denom = mass + 1.0f - st.p;
        h                 = denom > 0.0f ? mass / denom : 1.0f;
    }
    const float eta = sampling_uniform(seed, length + i, kSamplePurposeSpeculativeAccept,
                                       static_cast<unsigned int>(length + 1));
    if (i == 0 || eta < h) {
        st.tau = i;
        if (i == extent) {
            const float u = sampling_uniform(seed, length + extent + 1,
                                             kSamplePurposeSpeculativeBonus, 0u);
            st.tstar      = sampling_pick_from_support(cand_idx, prob, n, -1, u);
        } else {
            const float u = sampling_uniform(seed, length + i + 1,
                                             kSamplePurposeSpeculativeCorrection, 0u);
            if (!(mass > 0.0f)) {
                st.tstar = sampling_pick_from_support(cand_idx, prob, n, -1, u);
            } else {
                const float goal = u * mass;
                float acc        = 0.0f;
                int picked       = cand_idx[0];
                for (int j = 0; j < n; ++j) {
                    const float r = st.p * prob[j] - speculative_slot_q(q_ids, q_probs, one_hot,
                                                                        draft, cand_idx[j]);
                    if (!(r > 0.0f)) { continue; }
                    acc += r;
                    picked = cand_idx[j];
                    if (goal < acc) { break; }
                }
                st.tstar = picked;
            }
        }
    }
    if (i < extent) {
        float pd = 0.0f;
        for (int j = 0; j < n; ++j) {
            if (cand_idx[j] == draft) {
                pd = prob[j];
                break;
            }
        }
        const float qd = one_hot ? 1.0f : qd_listed;
        const float p1 = st.p > 0.0f ? st.p * fminf(pd / qd, 1.0e30f) : 0.0f;
        st.p           = p1 < 1.0f ? p1 : 1.0f;
    }
}

__global__ void speculative_prepare_verify_inputs_kernel(const std::int32_t* anchors,
                                                         const std::int32_t* drafts,
                                                         const std::int32_t* base_positions,
                                                         const std::int32_t* current_extents,
                                                         std::int32_t* verify_ids,
                                                         std::int32_t* positions, std::int32_t k) {
    const int row = static_cast<int>(blockIdx.y);
    const int T   = k + 1;
    int extent    = current_extents[row];
    extent        = extent < 0 ? 0 : (extent > k ? k : extent);
    for (int j = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x; j < T;
         j += blockDim.x * gridDim.x) {
        const int off = row * T + j;
        verify_ids[off] =
            j == 0 ? anchors[row] : (j <= extent ? drafts[row * k + j - 1] : anchors[row]);
        if (positions != nullptr) {
            positions[off] = base_positions[row] + j;
        }
    }
}

template <typename T>
__device__ inline T* speculative_workspace_offset(T* ptr, std::size_t byte_offset) {
    return ptr == nullptr
               ? nullptr
               : reinterpret_cast<T*>(reinterpret_cast<unsigned char*>(ptr) + byte_offset);
}

__device__ inline SamplingWorkspace
speculative_workspace_row(SamplingWorkspace workspace, std::size_t row_stride, std::int32_t row) {
    const std::size_t offset = static_cast<std::size_t>(row) * row_stride;
    workspace.partial_keys   = speculative_workspace_offset(workspace.partial_keys, offset);
    workspace.dist_idx       = speculative_workspace_offset(workspace.dist_idx, offset);
    workspace.dist_prob      = speculative_workspace_offset(workspace.dist_prob, offset);
    workspace.dist_support   = speculative_workspace_offset(workspace.dist_support, offset);
    workspace.group_done     = speculative_workspace_offset(workspace.group_done, offset);
    workspace.speculative_finalize_count =
        speculative_workspace_offset(workspace.speculative_finalize_count, offset);
    return workspace;
}

__launch_bounds__(kSamplerBlock) __global__ void speculative_accept_greedy_drafts_kernel(
    const std::int32_t* target_tokens, const __nv_bfloat16* logits, const std::int32_t* drafts,
    const std::int32_t* current_extents, std::int32_t* lengths, std::int32_t* anchors,
    std::int32_t* licensed_tokens, std::int32_t* licensed_counts, std::int32_t* accepted,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t k, const std::int32_t* prop_ids, const float* prop_probs,
    std::int32_t block_verify, float keep_p = 0.0f) {
    const int tid                   = threadIdx.x;
    const int row                   = static_cast<int>(blockIdx.x);
    const int cols                  = k + 1;
    int extent                      = current_extents[row];
    extent                          = extent < 0 ? 0 : (extent > k ? k : extent);
    const SamplingConfig cfg        = configs[row];
    const std::int32_t* row_targets = target_tokens + row * cols;
    const std::int32_t* row_drafts  = drafts + row * k;
    std::int32_t* row_tokens        = licensed_tokens + row * cols;
    const __nv_bfloat16* row_logits =
        logits + static_cast<std::int64_t>(row) * cols * physical_rows;

    if (!(cfg.temperature > 0.0f) || cfg.top_k == 1) {
        if (tid == 0) {
            int a = 0;
            while (a < extent && row_targets[a] == row_drafts[a]) { ++a; }
            const int t_star = row_targets[a];

            for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
            for (int i = 0; i < a; ++i) { row_tokens[i] = row_drafts[i]; }
            row_tokens[a] = t_star;

            const int produced   = a + 1;
            licensed_counts[row] = produced;
            accepted[row]        = a;
            anchors[row]         = t_star;
            lengths[row] += produced;
        }
        return;
    }

    __shared__ float red_val[kSamplerBlock];
    __shared__ int red_idx[kSamplerBlock];
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ float merge_val[kSamplerBlock * kSamplerFastCandidates];
    __shared__ int merge_idx[kSamplerBlock * kSamplerFastCandidates];
    __shared__ int n_support;
    __shared__ int a_sh;
    __shared__ int done_sh;
    __shared__ int tstar_sh;
    __shared__ int L_sh;

    const int partial_blocks = div_up(token_domain, kSamplerPartialTileItems);
    const int group_count    = sampler_group_count(partial_blocks);
    if (sampler_multiblock_ok(token_domain, cols, partial_blocks, group_count)) { return; }

    if (tid == 0) {
        a_sh     = 0;
        done_sh  = 0;
        tstar_sh = 0;
        L_sh     = lengths[row];
    }
    __syncthreads();
    SpeculativeBlockState block_state;

    for (int i = 0; i <= extent; ++i) {
        const std::int64_t base = static_cast<std::int64_t>(i) * physical_rows;
        if (token_domain <= kSamplerTileItems) {
            sampling_build_truncated_small(row_logits, base, token_domain, cfg, red_val, red_idx,
                                           cand_val, cand_idx, prob, &n_support, row_drafts, i);
        } else {
            sampling_build_truncated_block_fast(row_logits, base, token_domain, cfg, merge_val,
                                                merge_idx, cand_val, cand_idx, prob, &n_support,
                                                row_drafts, i);
        }
        if (tid == 0 && done_sh == 0 && block_verify != 0) {
            const std::int64_t slot = static_cast<std::int64_t>(row) * k + (i < extent ? i : 0);
            speculative_block_step(
                block_state, i, extent, L_sh, cfg.seed, cand_idx, prob, n_support,
                i < extent ? row_drafts[i] : -1,
                prop_ids == nullptr ? nullptr : prop_ids + slot * kSpeculativeProposalWidth,
                prop_probs == nullptr ? nullptr : prop_probs + slot * kSpeculativeProposalWidth);
            if (i == extent) { done_sh = 1; }
        } else if (tid == 0 && done_sh == 0) {
            const int L = L_sh;
            if (i < extent) {
                const int d = row_drafts[i];
                float pd    = 0.0f;
                for (int j = 0; j < n_support; ++j) {
                    if (cand_idx[j] == d) {
                        pd = prob[j];
                        break;
                    }
                }
                const std::int64_t slot = static_cast<std::int64_t>(row) * k + i;
                const std::int32_t* qi =
                    prop_ids == nullptr ? nullptr : prop_ids + slot * kSpeculativeProposalWidth;
                const float* qp = prop_probs == nullptr
                                      ? nullptr
                                      : prop_probs + slot * kSpeculativeProposalWidth;
                const float qd  = (qi == nullptr || qp == nullptr)
                                      ? 0.0f
                                      : speculative_proposal_prob_of(qi, qp, d);
                const bool stochastic = qd > 0.0f;
                const float u =
                    sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);
                if (speculative_keep_draft(stochastic, u, qd, pd, keep_p)) {
                    a_sh = i + 1;
                } else {
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar_sh       = stochastic
                                         ? sampling_pick_residual(cand_idx, prob, n_support, qi, qp,
                                                                  d, ur)
                                         : sampling_pick_from_support(cand_idx, prob, n_support, d,
                                                                      ur);
                    done_sh        = 1;
                }
            } else {
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar_sh = sampling_pick_from_support(cand_idx, prob, n_support, -1, u);
                done_sh  = 1;
            }
        }
        __syncthreads();
        if (done_sh) { break; }
    }

    if (tid == 0) {
        const int a     = block_verify != 0 ? block_state.tau : a_sh;
        const int tstar = block_verify != 0 ? block_state.tstar : tstar_sh;
        const int L     = L_sh;

        for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
        for (int i = 0; i < a; ++i) { row_tokens[i] = row_drafts[i]; }
        row_tokens[a] = tstar;

        const int produced   = a + 1;
        licensed_counts[row] = produced;
        accepted[row]        = a;
        anchors[row]         = tstar;
        lengths[row]         = L + produced;
        if (cfg.token_counts != nullptr) {
            for (int i = 0; i < produced; ++i) { atomicAdd(&cfg.token_counts[row_tokens[i]], 1); }
        }
    }
}

__launch_bounds__(kSamplerBlock) __global__ void speculative_sampling_partial_topk_kernel(
    const __nv_bfloat16* logits, const std::int32_t* drafts, const std::int32_t* current_extents,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t physical_rows,
    std::int32_t cols, std::int32_t k, SamplingWorkspace workspace,
    std::size_t workspace_row_stride) {
    const int row     = static_cast<int>(blockIdx.z);
    const int col     = static_cast<int>(blockIdx.y);
    const int partial = static_cast<int>(blockIdx.x);
    int extent        = current_extents[row];
    extent            = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg = configs[row];
    if (!(cfg.temperature > 0.0f) || token_domain <= kSamplerTileItems) { return; }
    workspace = speculative_workspace_row(workspace, workspace_row_stride, row);
    if (partial == 0 && threadIdx.x == 0) {
        workspace.group_done[col] = 0;
        if (col == 0) { *workspace.speculative_finalize_count = 0; }
    }

    __shared__ typename SamplingPartialSort::TempStorage sort_storage;
    unsigned long long keys[kSamplerItemsPerThread];

    const int cap                  = sampling_candidate_cap(cfg, token_domain);
    const std::int64_t base        = (static_cast<std::int64_t>(row) * cols + col) * physical_rows;
    const std::int32_t* row_drafts = drafts + row * k;
    const int tile_start           = partial * kSamplerPartialTileItems;
#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int v = tile_start + item * blockDim.x + threadIdx.x;
        if (v < token_domain) {
            const float x = sampling_adjusted_logit(__bfloat162float(logits[base + v]), v, cfg,
                                                    row_drafts, col);
            keys[item]    = sampling_sort_key(x, v);
        } else {
            keys[item] = 0ull;
        }
    }
    SamplingPartialSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerItemsPerThread; ++item) {
        const int rank = threadIdx.x * kSamplerItemsPerThread + item;
        if (rank < cap) {
            const int off               = sampling_partial_offset(workspace, col, partial, rank);
            workspace.partial_keys[off] = keys[item];
        }
    }
}

__launch_bounds__(kSamplerGroupBlock) __global__ void speculative_sampling_group_finalize_kernel(
    const std::int32_t* target_tokens, const std::int32_t* drafts,
    const std::int32_t* current_extents, std::int32_t* lengths, std::int32_t* anchors,
    std::int32_t* licensed_tokens, std::int32_t* licensed_counts, std::int32_t* accepted,
    const SamplingConfig* configs, std::int32_t token_domain, std::int32_t cols,
    std::int32_t partial_blocks, std::int32_t group_count, SamplingWorkspace workspace,
    std::size_t workspace_row_stride, const std::int32_t* prop_ids, const float* prop_probs,
    std::int32_t block_verify, float keep_p = 0.0f) {
    const int row   = static_cast<int>(blockIdx.z);
    const int group = static_cast<int>(blockIdx.x);
    const int col   = static_cast<int>(blockIdx.y);
    const int tid   = threadIdx.x;
    const int k     = cols - 1;
    int extent      = current_extents[row];
    extent          = extent < 0 ? 0 : (extent > k ? k : extent);
    if (col > extent) { return; }
    const SamplingConfig cfg        = configs[row];
    const std::int32_t* row_targets = target_tokens + row * cols;
    const std::int32_t* row_drafts  = drafts + row * k;
    std::int32_t* row_tokens        = licensed_tokens + row * cols;
    if (token_domain <= kSamplerTileItems) { return; }

    if (!(cfg.temperature > 0.0f) || cfg.top_k == 1) {
        if (tid == 0 && col == 0 && group == 0) {
            int a = 0;
            while (a < extent && row_targets[a] == row_drafts[a]) { ++a; }
            const int t_star = row_targets[a];
            for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
            for (int i = 0; i < a; ++i) { row_tokens[i] = row_drafts[i]; }
            row_tokens[a]        = t_star;
            const int produced   = a + 1;
            licensed_counts[row] = produced;
            accepted[row]        = a;
            anchors[row]         = t_star;
            lengths[row] += produced;
        }
        return;
    }

    workspace = speculative_workspace_row(workspace, workspace_row_stride, row);

    __shared__ typename SamplingGroupSort::TempStorage sort_storage;
    __shared__ float cand_val[kSamplerCandidateCap];
    __shared__ int cand_idx[kSamplerCandidateCap];
    __shared__ float prob[kSamplerCandidateCap];
    __shared__ int n_support;
    __shared__ int is_last_group;
    unsigned long long keys[kSamplerGroupItemsPerThread];

    const int cap = sampling_candidate_cap(cfg, token_domain);

    const int group_begin = group * kSamplerPartialsPerGroup;
    int group_partials    = partial_blocks - group_begin;
    if (group_partials < 0) { group_partials = 0; }
    if (group_partials > kSamplerPartialsPerGroup) { group_partials = kSamplerPartialsPerGroup; }
    const int group_n = group_partials * cap;
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int p = item * blockDim.x + tid;
        if (p < group_n) {
            const int partial = group_begin + p / cap;
            const int j       = p - (p / cap) * cap;
            const int off     = sampling_partial_offset(workspace, col, partial, j);
            keys[item]        = workspace.partial_keys[off];
        } else {
            keys[item] = 0ull;
        }
    }
    SamplingGroupSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = tid * kSamplerGroupItemsPerThread + item;
        if (rank < cap) {
            const int out_off =
                sampling_partial_offset(workspace, col, partial_blocks + group, rank);
            workspace.partial_keys[out_off] = keys[item];
        }
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const int done = atomicAdd(&workspace.group_done[col], 1) + 1;
        is_last_group  = (done == group_count) ? 1 : 0;
    }
    __syncthreads();
    if (!is_last_group) { return; }

    const int final_n = group_count * cap;
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int p = item * blockDim.x + tid;
        if (p < final_n) {
            const int partial = partial_blocks + p / cap;
            const int j       = p - (p / cap) * cap;
            const int off     = sampling_partial_offset(workspace, col, partial, j);
            keys[item]        = workspace.partial_keys[off];
        } else {
            keys[item] = 0ull;
        }
    }
    SamplingGroupSort(sort_storage).Sort(keys, SamplingKeyGreater{});

#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = tid * kSamplerGroupItemsPerThread + item;
        if (rank < cap) {
            cand_val[rank] = sampling_key_float(keys[item]);
            cand_idx[rank] = sampling_key_index(keys[item]);
        }
    }
    __syncthreads();

    sampling_normalize_support(cfg, cand_val, cand_idx, prob, &n_support, cap);

    if (tid == 0) {
        workspace.dist_support[col] = n_support;
        for (int j = 0; j < n_support; ++j) {
            const int off            = sampling_dist_offset(col, j);
            workspace.dist_idx[off]  = cand_idx[j];
            workspace.dist_prob[off] = prob[j];
        }
        workspace.group_done[col] = 0;
        __threadfence();
        const int done_cols = atomicAdd(workspace.speculative_finalize_count, 1) + 1;
        if (done_cols == extent + 1) {
            const int L = lengths[row];
            int a       = 0;
            int tstar   = 0;
            SpeculativeBlockState block_state;

            for (int i = 0; i <= extent; ++i) {
                const int n            = workspace.dist_support[i];
                const int* dist_idx    = workspace.dist_idx + sampling_dist_offset(i, 0);
                const float* dist_prob = workspace.dist_prob + sampling_dist_offset(i, 0);
                if (block_verify != 0) {
                    const std::int64_t slot = static_cast<std::int64_t>(row) * k + (i < extent ? i : 0);
                    speculative_block_step(
                        block_state, i, extent, L, cfg.seed, dist_idx, dist_prob, n,
                        i < extent ? row_drafts[i] : -1,
                        prop_ids == nullptr ? nullptr : prop_ids + slot * kSpeculativeProposalWidth,
                        prop_probs == nullptr ? nullptr
                                              : prop_probs + slot * kSpeculativeProposalWidth);
                    continue;
                }
                if (i < extent) {
                    const int d = row_drafts[i];
                    float pd    = 0.0f;
                    for (int j = 0; j < n; ++j) {
                        if (dist_idx[j] == d) {
                            pd = dist_prob[j];
                            break;
                        }
                    }
                    const std::int64_t slot = static_cast<std::int64_t>(row) * k + i;
                    const std::int32_t* qi =
                        prop_ids == nullptr ? nullptr : prop_ids + slot * kSpeculativeProposalWidth;
                    const float* qp = prop_probs == nullptr
                                          ? nullptr
                                          : prop_probs + slot * kSpeculativeProposalWidth;
                    const float qd  = (qi == nullptr || qp == nullptr)
                                          ? 0.0f
                                          : speculative_proposal_prob_of(qi, qp, d);
                    const bool stochastic = qd > 0.0f;
                    const float u =
                        sampling_uniform(cfg.seed, L + i + 1, kSamplePurposeSpeculativeAccept, 0u);

                    if (speculative_keep_draft(stochastic, u, qd, pd, keep_p)) {
                        a = i + 1;
                        continue;
                    }
                    const float ur = sampling_uniform(cfg.seed, L + i + 1,
                                                      kSamplePurposeSpeculativeCorrection, 0u);
                    tstar          = stochastic
                                         ? sampling_pick_residual(dist_idx, dist_prob, n, qi, qp, d,
                                                                  ur)
                                         : sampling_pick_from_support(dist_idx, dist_prob, n, d, ur);
                    break;
                }
                const float u =
                    sampling_uniform(cfg.seed, L + extent + 1, kSamplePurposeSpeculativeBonus, 0u);
                tstar = sampling_pick_from_support(dist_idx, dist_prob, n, -1, u);
            }
            if (block_verify != 0) {
                a     = block_state.tau;
                tstar = block_state.tstar;
            }
            for (int i = 0; i <= k; ++i) { row_tokens[i] = 0; }
            for (int i = 0; i < a; ++i) { row_tokens[i] = row_drafts[i]; }
            row_tokens[a]        = tstar;
            const int produced   = a + 1;
            licensed_counts[row] = produced;
            accepted[row]        = a;
            anchors[row]         = tstar;
            lengths[row]         = L + produced;
            if (cfg.token_counts != nullptr) {
                for (int i = 0; i < produced; ++i) {
                    atomicAdd(&cfg.token_counts[row_tokens[i]], 1);
                }
            }
            *workspace.speculative_finalize_count = 0;
        }
    }
}

__global__ void speculative_select_accepted_hidden_kernel(const __nv_bfloat16* hidden,
                                                          const std::int32_t* selectors,
                                                          __nv_bfloat16* out, std::int32_t rows,
                                                          std::int32_t cols) {
    const int batch = static_cast<int>(blockIdx.y);
    const int row   = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) { return; }
    const int col = selectors[batch];
    if (col < 0 || col >= cols) { return; }
    out[static_cast<std::int64_t>(batch) * rows + row] =
        hidden[(static_cast<std::int64_t>(batch) * cols + col) * rows + row];
}

__global__ void proposal_remap_token_ids_kernel(std::int32_t* proposal_tokens,
                                                std::int32_t proposal_count,
                                                const std::int32_t* id_map, std::int32_t n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= proposal_count) { return; }
    const int idx = proposal_tokens[i];
    if (idx >= 0 && idx < n) { proposal_tokens[i] = id_map[idx]; }
}

}
