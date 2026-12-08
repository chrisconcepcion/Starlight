#include "runtime/tp2/tp2_request.h"
#include "core/device.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

namespace starlight::runtime::tp2 {

TpRequestState::TpRequestState(int mtp_k, int ranks)
    : k(mtp_k), world_ranks(ranks) {
    if (ranks <= 0) {
        throw std::invalid_argument("TpRequestState: ranks must be >= 1 (got " +
                                    std::to_string(ranks) + ")");
    }
    accept_res_pinned.assign(static_cast<std::size_t>(ranks), nullptr);
    plain_tok_pinned.assign(static_cast<std::size_t>(ranks), nullptr);
    const std::size_t accept_bytes = static_cast<std::size_t>(k + 2) * sizeof(int);
    for (int r = 0; r < ranks; ++r) {
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&accept_res_pinned[static_cast<std::size_t>(r)]),
                                 accept_bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&plain_tok_pinned[static_cast<std::size_t>(r)]),
                                 sizeof(int), cudaHostAllocDefault));
    }
}

TpRequestState::~TpRequestState() {
    for (int* p : accept_res_pinned) {
        if (p) cudaFreeHost(p);
    }
    for (int* p : plain_tok_pinned) {
        if (p) cudaFreeHost(p);
    }
}

}
