#pragma once

#include "core/arena.h"
#include "core/device.h"
#include "core/multi_gpu/l2_prefetch_hint.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace starlight::multi_gpu {

struct MergedCensusRow;

struct TpGroupOptions {
    std::vector<int> devices;
};

class TpGroup {
public:
    explicit TpGroup(TpGroupOptions options);
    ~TpGroup();

    TpGroup(const TpGroup&)            = delete;
    TpGroup& operator=(const TpGroup&) = delete;
    TpGroup(TpGroup&&)                 = delete;
    TpGroup& operator=(TpGroup&&)      = delete;

    [[nodiscard]] int size() const noexcept;

    DeviceContext& ctx(int rank) noexcept;
    const DeviceContext& ctx(int rank) const noexcept;
    cudaStream_t stream(int rank) const noexcept;
    int device_of(int rank) const noexcept;

    DeviceArena& make_arena(int rank, std::size_t capacity_bytes);
    DeviceArena& arena(int rank) noexcept;
    bool has_arena(int rank) const noexcept;

    void allreduce_bf16(const std::vector<void*>& per_rank_ptr, std::size_t n_elems);
    void allreduce_f32(const std::vector<void*>& per_rank_ptr, std::size_t n_elems);

    void allreduce_local_bf16(int rank, void* local_ptr, std::size_t n_elems, void* residual_ptr = nullptr);
    static constexpr int kAsyncEventRing = 16;
    [[nodiscard]] cudaEvent_t allreduce_local_bf16_async(int rank, void* local_ptr, std::size_t n_elems,
                                                         void* residual_ptr = nullptr);
    void wait_event(int rank, cudaEvent_t ev);
    void set_ar_l2_prefetch_hint(int rank, const L2PrefetchSegment* segments, int count);
    void set_ar_l2_prefetch_hint(int rank, const void* ptr, std::size_t bytes);
    void advance_one_shot_epoch(int rank, int epoch, cudaStream_t stream);
    void reset_one_shot_step(int rank);

    void allgather_local_bf16(int rank, void* local_ptr, std::size_t n_elems, void* out_ptr,
                              std::size_t out_capacity_elems = 0);

    void allreduce_argmax(int rank, const Tensor& logits, Tensor& out_token,
                          const int* draft_vocab_ids, cudaStream_t stream,
                          bool emit_conf = false, bool census = false);
    const MergedCensusRow* one_shot_argmax_merged_census_at(int rank, std::uint64_t step);
    float one_shot_argmax_last_conf(int rank);
    float one_shot_argmax_conf(int rank);
    float one_shot_argmax_conf_at(int rank, std::uint64_t step);
    std::uint64_t one_shot_argmax_rank_step_now(int rank);
    void advance_one_shot_argmax_epoch(int rank, int epoch, cudaStream_t stream);
    void reset_one_shot_argmax_step(int rank);

    void send(void* ptr, std::size_t bytes, int rank, int dst_rank);
    void recv(void* ptr, std::size_t bytes, int rank, int src_rank);

    void synchronize_all();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}
