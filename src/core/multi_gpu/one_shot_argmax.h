#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include "core/tensor.h"
#include "core/multi_gpu/one_shot_census_merge.h"

namespace starlight::multi_gpu {

struct MergedCensusRow {
    std::int32_t chosen_tok;
    float chosen_val;
    std::int32_t rival_tok;
    float rival_val;
};

class OneShotArgmax {
public:
    static constexpr std::size_t kNumSlots  = 32;
    static constexpr std::size_t kMaxTokens = 32;

    OneShotArgmax();
    ~OneShotArgmax();

    OneShotArgmax(const OneShotArgmax&) = delete;
    OneShotArgmax& operator=(const OneShotArgmax&) = delete;
    OneShotArgmax(OneShotArgmax&&) = delete;
    OneShotArgmax& operator=(OneShotArgmax&&) = delete;

    void allreduce_argmax(int rank, const Tensor& logits, Tensor& out_token,
                          const int* draft_vocab_ids, cudaStream_t stream,
                          bool emit_conf = false,
                          bool census = false);

    [[nodiscard]] float last_conf(int rank) const;

    [[nodiscard]] bool last_call_timed_out(int rank) const;

    [[nodiscard]] float conf_from_payloads(int rank) const;

    [[nodiscard]] float conf_from_payloads_at(int rank, std::uint64_t step) const;
    [[nodiscard]] std::uint64_t rank_step_now(int rank) const;
    [[nodiscard]] const MergedCensusRow* merged_census_at(int rank, std::uint64_t step) const;

    void advance_epoch(int rank, int epoch, cudaStream_t stream);
    void reset_step(int rank);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
