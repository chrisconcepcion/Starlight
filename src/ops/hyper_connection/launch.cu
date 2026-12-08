#include "ops/hyper_connection/launch.h"

#include "core/device.h"
#include "ops/hyper_connection/kernel.cuh"
#include <algorithm>

#include <stdexcept>

namespace starlight::ops::detail {
namespace {

const __nv_bfloat16* bf16(const void* pointer) {
    return static_cast<const __nv_bfloat16*>(pointer);
}

__nv_bfloat16* bf16(void* pointer) { return static_cast<__nv_bfloat16*>(pointer); }

void launch_decode(const void* hidden, const void* norm, const void* down, const void* up,
                   const void* inject, void* block_input, float* injection,
                   const HyperScratch& scratch, std::int32_t tokens, cudaStream_t stream) {
    hyper_group_norm_decode_kernel<<<dim3(kHyperStreams, tokens), kHyperNormThreads, 0, stream>>>(
        bf16(hidden), bf16(norm), bf16(scratch.normalized));
    CUDA_CHECK(cudaGetLastError());
    const int rows = inject != nullptr ? kHyperLowRank + kHyperStreams : kHyperLowRank;
    hyper_low_rank_decode_kernel<<<dim3(rows, tokens), 256, 0, stream>>>(
        bf16(scratch.normalized), bf16(down), bf16(inject), bf16(scratch.low_rank), injection);
    CUDA_CHECK(cudaGetLastError());
    const auto mix = [&]<int Tokens>() {
        const dim3 grid(kHyperHidden, (tokens + Tokens - 1) / Tokens);
        hyper_mix_up_decode_kernel<Tokens><<<grid, 128, 0, stream>>>(
            bf16(scratch.normalized), bf16(scratch.low_rank), bf16(up), bf16(block_input), tokens);
    };
    switch (tokens) {
    case 1: mix.template operator()<1>(); break;
    case 2: mix.template operator()<2>(); break;
    case 3: mix.template operator()<3>(); break;
    case 4: mix.template operator()<4>(); break;
    case 5: mix.template operator()<5>(); break;
    case 6: mix.template operator()<6>(); break;
    case 7: mix.template operator()<7>(); break;
    case 8: mix.template operator()<8>(); break;
    default: mix.template operator()<8>(); break;
    }
    CUDA_CHECK(cudaGetLastError());
}

}

void hyper_mix_launch(const void* hidden, const void* norm, const void* down, const void* up,
                      const void* inject, void* block_input, float* injection,
                      const HyperScratch& scratch, std::int32_t tokens, cudaStream_t stream) {
    for (std::int32_t t0 = 0; t0 < tokens; t0 += kHyperDecodeTokens) {
        const std::int32_t n = std::min(kHyperDecodeTokens, tokens - t0);
        const auto h  = static_cast<const __nv_bfloat16*>(hidden) +
                        static_cast<std::int64_t>(t0) * kHyperConcat;
        const auto bi = static_cast<__nv_bfloat16*>(block_input) +
                        static_cast<std::int64_t>(t0) * kHyperHidden;
        float* inj = injection != nullptr ? injection + static_cast<std::int64_t>(t0) * kHyperStreams
                                          : nullptr;
        launch_decode(h, norm, down, up, inject, bi, inj, scratch, n, stream);
    }
}

void hyper_inject_launch(const void* block_output, const float* injection, void* hidden,
                         std::int32_t tokens, cudaStream_t stream) {
    hyper_inject_kernel<<<static_cast<unsigned>(tokens) * kHyperInjectBlocksPerToken, 256, 0,
                          stream>>>(
        bf16(block_output), injection, bf16(hidden));
    CUDA_CHECK(cudaGetLastError());
}

void hyper_expand_launch(const void* x, void* hidden, std::int32_t tokens, cudaStream_t stream) {
    const std::int64_t chunks = static_cast<std::int64_t>(tokens) * kHyperHiddenChunks;
    const auto blocks =
        static_cast<unsigned>((chunks + kHyperExpandThreads - 1) / kHyperExpandThreads);
    hyper_expand_kernel<<<blocks, kHyperExpandThreads, 0, stream>>>(
        static_cast<const ulonglong2*>(x), static_cast<ulonglong2*>(hidden), chunks);
    CUDA_CHECK(cudaGetLastError());
}

}
