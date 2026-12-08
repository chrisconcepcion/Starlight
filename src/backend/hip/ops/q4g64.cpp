#include "backend/hip/ops/q4g64.h"
#include "backend/hip/device.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>

namespace starlight::hip_backend::ops {
namespace {

constexpr int kGroup = 64;
constexpr int kBytesPerGroup = 32;
constexpr int kBlock = 256;

__device__ __forceinline__
int decode_signed_q4(
    std::uint8_t packed,
    int index_in_byte) {

    const std::uint32_t nibble =
        index_in_byte == 0
            ? (packed & 0x0fu)
            : (packed >> 4);

    return (nibble & 0x8u)
        ? static_cast<int>(nibble) - 16
        : static_cast<int>(nibble);
}

__global__
void q4g64_dequant_fp32_kernel(
    const std::uint8_t* __restrict__ qdata,
    const std::uint16_t* __restrict__ scales,
    float* __restrict__ output,
    int n,
    int k) {

    const std::int64_t total =
        static_cast<std::int64_t>(n) *
        k;

    const int groups_per_row =
        k / kGroup;

    const int code_bytes_per_row =
        groups_per_row *
        kBytesPerGroup;

    std::int64_t linear =
        static_cast<std::int64_t>(
            blockIdx.x) *
            blockDim.x +
        threadIdx.x;

    const std::int64_t stride =
        static_cast<std::int64_t>(
            gridDim.x) *
        blockDim.x;

    for (; linear < total; linear += stride) {

        const int row =
            static_cast<int>(
                linear / k);

        const int col =
            static_cast<int>(
                linear -
                static_cast<std::int64_t>(row) *
                k);

        const int group =
            col / kGroup;

        const int within =
            col & (kGroup - 1);

        const std::int64_t byte_offset =
            static_cast<std::int64_t>(row) *
                code_bytes_per_row +
            static_cast<std::int64_t>(group) *
                kBytesPerGroup +
            (within >> 1);

        const std::uint8_t packed =
            qdata[byte_offset];

        const int q =
            decode_signed_q4(
                packed,
                within & 1);

        const std::int64_t scale_index =
            static_cast<std::int64_t>(row) *
                groups_per_row +
            group;

        const __half scale_h =
            *reinterpret_cast<const __half*>(
                scales + scale_index);

        const float scale =
            __half2float(scale_h);

        output[linear] =
            static_cast<float>(q) *
            scale;
    }
}

}

void q4g64_dequant_fp32(
    const std::uint8_t* qdata,
    const std::uint16_t* scales,
    float* output,
    int n,
    int k,
    hipStream_t stream) {

    if (qdata == nullptr ||
        scales == nullptr ||
        output == nullptr) {
        throw std::invalid_argument(
            "q4g64: null pointer");
    }

    if (n <= 0 || k <= 0)
        throw std::invalid_argument(
            "q4g64: invalid matrix shape");

    if ((k % kGroup) != 0)
        throw std::invalid_argument(
            "q4g64: K must be divisible by 64");

    const std::int64_t total =
        static_cast<std::int64_t>(n) *
        k;

    const int grid =
        static_cast<int>(
            (total + kBlock - 1) /
            kBlock);

    hipLaunchKernelGGL(
        q4g64_dequant_fp32_kernel,
        dim3(grid),
        dim3(kBlock),
        0,
        stream,
        qdata,
        scales,
        output,
        n,
        k);

    STARLIGHT_HIP_CHECK(
        hipGetLastError());
}

}
