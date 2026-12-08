#include "backend/hip/ops/residual_add.h"
#include "backend/hip/device.h"

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace {

constexpr int kBlock = 256;
constexpr int kMaxGrid = 4096;

__global__
void residual_add_scalar_kernel(
    const hip_bfloat16* __restrict__ y,
    hip_bfloat16* __restrict__ x,
    std::int64_t n) {

    std::int64_t i =
        static_cast<std::int64_t>(blockIdx.x) *
            blockDim.x +
        threadIdx.x;

    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) *
        blockDim.x;

    for (; i < n; i += stride) {
        const float xv =
            static_cast<float>(x[i]);

        const float yv =
            static_cast<float>(y[i]);

        x[i] =
            hip_bfloat16(xv + yv);
    }
}

struct alignas(16) Bf16x8 {
    hip_bfloat16 v[8];
};

__global__
void residual_add_bf16x8_kernel(
    const Bf16x8* __restrict__ y,
    Bf16x8* __restrict__ x,
    std::int64_t packs) {

    std::int64_t i =
        static_cast<std::int64_t>(blockIdx.x) *
            blockDim.x +
        threadIdx.x;

    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) *
        blockDim.x;

    for (; i < packs; i += stride) {
        Bf16x8 xv = x[i];
        const Bf16x8 yv = y[i];

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            xv.v[k] =
                hip_bfloat16(
                    static_cast<float>(xv.v[k]) +
                    static_cast<float>(yv.v[k]));
        }

        x[i] = xv;
    }
}

void validate(
    const starlight::Tensor& y,
    const starlight::Tensor& x) {

    if (x.dtype != starlight::DType::BF16 ||
        y.dtype != starlight::DType::BF16) {
        throw std::invalid_argument(
            "residual_add: x and y must be BF16");
    }

    if (!x.is_contiguous() ||
        !y.is_contiguous()) {
        throw std::invalid_argument(
            "residual_add: tensors must be contiguous");
    }

    for (int i = 0; i < 4; ++i) {
        if (x.ne[i] != y.ne[i]) {
            throw std::invalid_argument(
                "residual_add: shape mismatch");
        }
    }

    if (x.data == nullptr ||
        y.data == nullptr) {
        throw std::invalid_argument(
            "residual_add: null tensor");
    }

    if (x.data == y.data) {
        throw std::invalid_argument(
            "residual_add: x and y must not overlap");
    }
}

}

namespace starlight::ops {

void residual_add(
    const Tensor& y,
    Tensor& x,
    hipStream_t stream) {

    validate(y, x);

    const std::int64_t n =
        x.numel();

    if (n <= 0)
        throw std::invalid_argument(
            "residual_add: empty tensor");

    const auto x_addr =
        reinterpret_cast<std::uintptr_t>(x.data);

    const auto y_addr =
        reinterpret_cast<std::uintptr_t>(y.data);

    if (((x_addr | y_addr) & 15ULL) == 0 &&
        (n % 8) == 0) {

        const std::int64_t packs =
            n / 8;

        const int grid =
            static_cast<int>(
                std::min<std::int64_t>(
                    kMaxGrid,
                    std::max<std::int64_t>(
                        1,
                        (packs + kBlock - 1) /
                            kBlock)));

        hipLaunchKernelGGL(
            residual_add_bf16x8_kernel,
            dim3(grid),
            dim3(kBlock),
            0,
            stream,
            static_cast<const Bf16x8*>(y.data),
            static_cast<Bf16x8*>(x.data),
            packs);

        STARLIGHT_HIP_CHECK(
            hipGetLastError());

        return;
    }

    const int grid =
        static_cast<int>(
            std::min<std::int64_t>(
                kMaxGrid,
                std::max<std::int64_t>(
                    1,
                    (n + kBlock - 1) /
                        kBlock)));

    hipLaunchKernelGGL(
        residual_add_scalar_kernel,
        dim3(grid),
        dim3(kBlock),
        0,
        stream,
        static_cast<const hip_bfloat16*>(y.data),
        static_cast<hip_bfloat16*>(x.data),
        n);

    STARLIGHT_HIP_CHECK(
        hipGetLastError());
}

}
