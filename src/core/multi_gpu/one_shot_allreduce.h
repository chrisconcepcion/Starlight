#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/multi_gpu/l2_prefetch_hint.h"

namespace starlight::multi_gpu {

class OneShotAllReduce {
public:
    static constexpr std::size_t kNumSlots = 128;
    static constexpr std::size_t kMaxElements       = 122880;
    static constexpr std::size_t kWp12MaxElements   = 81920;
    static constexpr std::size_t kLegacyMaxElements = 65536;
    static std::size_t dispatch_cap();

    OneShotAllReduce();
    ~OneShotAllReduce();

    OneShotAllReduce(const OneShotAllReduce&) = delete;
    OneShotAllReduce& operator=(const OneShotAllReduce&) = delete;
    OneShotAllReduce(OneShotAllReduce&&) = delete;
    OneShotAllReduce& operator=(OneShotAllReduce&&) = delete;

    void allreduce_bf16(int rank, void* local_ptr, std::size_t n_elems, cudaStream_t stream,
                        void* residual_ptr = nullptr);

    void set_l2_prefetch_hint(int rank, const L2PrefetchSegment* segments, int count);
    void set_l2_prefetch_hint(int rank, const void* ptr, std::size_t bytes);

    [[nodiscard]] std::size_t last_l2_prefetch_bytes(int rank) const;

    bool last_call_timed_out(int rank) const;

    void advance_epoch(int rank, int epoch, cudaStream_t stream);
    void reset_step(int rank);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void one_shot_axpy_bf16(void* dst, const void* src, std::size_t n_elems, cudaStream_t stream);

}
