#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "core/multi_gpu/ar_liveness.h"

namespace starlight::multi_gpu {

class OneShotAllReduce {
public:
    static constexpr std::size_t kNumSlots = 128;
    static constexpr std::size_t kMaxElements = 65536;
    static constexpr int kMaxWorld = 8;
    static_assert(kArLivenessMaxWorld == kMaxWorld,
                  "ar_liveness wire width must mirror OneShotAllReduce::kMaxWorld");

    OneShotAllReduce();
    explicit OneShotAllReduce(int world);
    ~OneShotAllReduce();

    OneShotAllReduce(const OneShotAllReduce&) = delete;
    OneShotAllReduce& operator=(const OneShotAllReduce&) = delete;
    OneShotAllReduce(OneShotAllReduce&&) = delete;
    OneShotAllReduce& operator=(const OneShotAllReduce&&) = delete;

    void allreduce_bf16(int rank, void* local_ptr, std::size_t n_elems, cudaStream_t stream,
                        void* residual_ptr = nullptr);

    bool last_call_timed_out(int rank) const;

    void advance_epoch(int rank, int epoch, cudaStream_t stream);
    void reset_step(int rank);

    int world() const;
    const ArProgress* progress(int rank) const;
    const ArDiagMatrix* diag(int rank) const;

    void dump_wedge_matrix_and_exit(int code, const char* tag, int rank,
                                    std::uint64_t gen, std::size_t slot_idx);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

void one_shot_axpy_bf16(void* dst, const void* src, std::size_t n_elems, cudaStream_t stream);

}
