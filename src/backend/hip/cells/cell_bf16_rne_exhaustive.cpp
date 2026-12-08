#include "backend/hip/gqa_small_t.cpp"
#include "cell_common.h"

#include <cstdlib>

using namespace cell;
using namespace starlight::ops::detail;

namespace starlight::ops::detail {
int gqa_attention_split_capacity(int, int, starlight::DType, starlight::ops::GqaExecutionEnvelope) { std::abort(); }
}

namespace {

__device__ __forceinline__ std::uint16_t ref_early_return(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

__device__ __forceinline__ std::uint16_t mutant_no_quiet(float x) {
    std::uint32_t bits = __float_as_uint(x);
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}
__device__ __forceinline__ std::uint16_t mutant_half_up(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x8000U;
    return static_cast<std::uint16_t>(bits >> 16);
}
__device__ __forceinline__ std::uint16_t mutant_wrong_tie_bit(float x) {
    std::uint32_t bits = __float_as_uint(x);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        return static_cast<std::uint16_t>((bits >> 16) | 0x0040U);
    }
    bits += 0x7fffU + ((bits >> 15) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}

enum Which : int { kShipped = 0, kMutantNoQuiet = 1, kMutantHalfUp = 2, kMutantWrongTie = 3 };

template <int kWhich>
__global__ void compare_all(unsigned long long* __restrict__ mismatches, unsigned* __restrict__ first_bad) {
    unsigned long long bad = 0;
    const std::uint64_t stride = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    for (std::uint64_t i = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < (1ull << 32); i += stride) {
        const float x = __uint_as_float(static_cast<std::uint32_t>(i));
        std::uint16_t got;
        if constexpr (kWhich == kShipped) {
            got = float_to_bf16_rne(x);
        } else if constexpr (kWhich == kMutantNoQuiet) {
            got = mutant_no_quiet(x);
        } else if constexpr (kWhich == kMutantHalfUp) {
            got = mutant_half_up(x);
        } else {
            got = mutant_wrong_tie_bit(x);
        }
        if (got != ref_early_return(x)) {
            ++bad;
            atomicMin(first_bad, static_cast<unsigned>(i));
        }
    }
    for (int off = 16; off > 0; off >>= 1) { bad += __shfl_down(bad, off); }
    if ((threadIdx.x & 31) == 0 && bad != 0) { atomicAdd(mismatches, bad); }
}

template <int kWhich>
unsigned long long run(unsigned* first_bad_out) {
    unsigned long long* d_bad = nullptr;
    unsigned* d_first = nullptr;
    CELL_HIP(hipMalloc(&d_bad, sizeof(unsigned long long)));
    CELL_HIP(hipMalloc(&d_first, sizeof(unsigned)));
    CELL_HIP(hipMemset(d_bad, 0, sizeof(unsigned long long)));
    const unsigned ff = 0xffffffffu;
    CELL_HIP(hipMemcpy(d_first, &ff, sizeof(ff), hipMemcpyHostToDevice));
    hipLaunchKernelGGL(compare_all<kWhich>, dim3(4096), dim3(256), 0, 0, d_bad, d_first);
    CELL_HIP(hipGetLastError());
    CELL_HIP(hipDeviceSynchronize());
    unsigned long long bad = 0;
    CELL_HIP(hipMemcpy(&bad, d_bad, sizeof(bad), hipMemcpyDeviceToHost));
    CELL_HIP(hipMemcpy(first_bad_out, d_first, sizeof(unsigned), hipMemcpyDeviceToHost));
    dfree(d_bad);
    dfree(d_first);
    return bad;
}

}

int main() {
    std::printf("K10 bf16 RNE helper: exhaustive 2^32 comparison against the frozen pre-K10 body\n");
    unsigned first = 0;
    const unsigned long long bad = run<kShipped>(&first);
    std::printf("  shipped helper: %llu disagreements over 4294967296 patterns", bad);
    if (bad != 0) { std::printf(" (first bad bits 0x%08x)", first); }
    std::printf("\n");
    check(bad == 0, "shipped float_to_bf16_rne == frozen pre-K10 body for every float bit pattern");

    std::printf("witnesses (the same loop must catch each wrong helper):\n");
    const unsigned long long m1 = run<kMutantNoQuiet>(&first);
    std::printf("  M1 NaN not quieted      : %llu disagreements\n", m1);
    check(m1 > 0, "M1 caught: a helper that does not quiet NaN is rejected");
    const unsigned long long m2 = run<kMutantHalfUp>(&first);
    std::printf("  M2 round-half-up        : %llu disagreements\n", m2);
    check(m2 > 0, "M2 caught: round-half-up (wrong on exact ties) is rejected");
    const unsigned long long m3 = run<kMutantWrongTie>(&first);
    std::printf("  M3 wrong tie-bit shift  : %llu disagreements\n", m3);
    check(m3 > 0, "M3 caught: tie bit from the wrong position is rejected");
    return finish();
}
