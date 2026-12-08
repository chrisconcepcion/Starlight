#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

using starlight::ops::bf16x2_bits_to_float2;
using starlight::ops::detail::nvfp4_bf16x2_bits_to_float2_shift;

enum class Flavor { Production, SabotageShift15, SabotageHiMask };

template <Flavor F>
__device__ __forceinline__ float2 flavor_unpack(std::uint32_t bits) {
    if constexpr (F == Flavor::Production) {
        return nvfp4_bf16x2_bits_to_float2_shift(bits);
    } else if constexpr (F == Flavor::SabotageShift15) {
        return make_float2(__uint_as_float(bits << 15), __uint_as_float(bits & 0xffff0000U));
    } else {
        return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff8000U));
    }
}

template <Flavor F>
__global__ void compare_kernel(std::uint64_t first, std::uint64_t count, unsigned long long* mismatches,
                               std::uint32_t* first_bad) {
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += stride) {
        const std::uint32_t bits = static_cast<std::uint32_t>(first + i);
        const float2 a           = flavor_unpack<F>(bits);
        const float2 b           = bf16x2_bits_to_float2(bits);
        if (__float_as_uint(a.x) != __float_as_uint(b.x) || __float_as_uint(a.y) != __float_as_uint(b.y)) {
            atomicAdd(mismatches, 1ULL);
            atomicMin(first_bad, bits);
        }
    }
}

#define CK(call)                                                                                                       \
    do {                                                                                                               \
        const cudaError_t e_ = (call);                                                                                 \
        if (e_ != cudaSuccess) {                                                                                       \
            std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_));                           \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

struct Result {
    unsigned long long mismatches;
    std::uint32_t first_bad;
};

template <Flavor F>
Result enumerate(std::uint64_t first, std::uint64_t count, int sm_count) {
    unsigned long long* mismatches = nullptr;
    std::uint32_t* first_bad       = nullptr;
    CK(cudaMalloc(&mismatches, sizeof(unsigned long long)));
    CK(cudaMalloc(&first_bad, sizeof(std::uint32_t)));
    CK(cudaMemset(mismatches, 0, sizeof(unsigned long long)));
    const std::uint32_t none = 0xffffffffU;
    CK(cudaMemcpy(first_bad, &none, sizeof(none), cudaMemcpyHostToDevice));
    const int blocks = sm_count * 16;
    constexpr std::uint64_t kChunk = 1ULL << 28;
    for (std::uint64_t offset = 0; offset < count; offset += kChunk) {
        const std::uint64_t n = count - offset < kChunk ? count - offset : kChunk;
        compare_kernel<F><<<blocks, 256>>>(first + offset, n, mismatches, first_bad);
        CK(cudaGetLastError());
    }
    CK(cudaDeviceSynchronize());
    Result result{};
    CK(cudaMemcpy(&result.mismatches, mismatches, sizeof(result.mismatches), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&result.first_bad, first_bad, sizeof(result.first_bad), cudaMemcpyDeviceToHost));
    CK(cudaFree(mismatches));
    CK(cudaFree(first_bad));
    return result;
}

}

int main() {
    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count < 1) {
        std::printf("SKIP: no usable CUDA device\n");
        return 77;
    }
    cudaDeviceProp props{};
    CK(cudaGetDeviceProperties(&props, 0));
    int failures = 0;

    const Result all = enumerate<Flavor::Production>(0, 1ULL << 32, props.multiProcessorCount);
    std::printf("shift vs __bfloat1622float2 over all 2^32 packed bf16x2 words: %llu differing%s\n", all.mismatches,
                all.mismatches == 0 ? "  (bit-identical for every input)" : "  <-- MISMATCH");
    if (all.mismatches != 0) {
        std::printf("  first differing word: 0x%08x\n", all.first_bad);
        ++failures;
    }

    const Result bad_shift = enumerate<Flavor::SabotageShift15>(0, 1ULL << 24, props.multiProcessorCount);
    const Result bad_mask  = enumerate<Flavor::SabotageHiMask>(0, 1ULL << 24, props.multiProcessorCount);
    std::printf("falsifier (shift by 15): %llu differing over the first 2^24 words (must be > 0)\n", bad_shift.mismatches);
    std::printf("falsifier (hi mask 0xffff8000): %llu differing over the first 2^24 words (must be > 0)\n",
                bad_mask.mismatches);
    if (bad_shift.mismatches == 0 || bad_mask.mismatches == 0) {
        std::printf("  the comparator did not flag a deliberately wrong unpack: the exhaustive check is vacuous\n");
        ++failures;
    }

    std::printf("%s NVFP4 Shift activation unpack == __bfloat1622float2 (exhaustive)\n", failures == 0 ? "OK" : "FAIL");
    return failures == 0 ? 0 : 1;
}
