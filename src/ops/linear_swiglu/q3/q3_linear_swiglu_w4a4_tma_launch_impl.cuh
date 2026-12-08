#pragma once

#include "core/device.h"
#include "ops/linear_swiglu/q3/q3_linear_swiglu_w4a4_tma.cuh"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <unordered_set>

namespace starlight::ops::detail {
namespace q3tma_launch {


constexpr int kRows         = 34816;
constexpr int kKLocal       = 5120;
constexpr int kCodeRowBytes = kKLocal / 64 * 24;
constexpr int kScaleRowBytes = kKLocal / 64 * 2;

template <class Sched>
Nvfp4W4a4TmaDescriptors make_descriptors(const std::uint8_t* activation_codes,
                                         const std::uint8_t* activation_scales,
                                         const std::uint8_t* weight_codes,
                                         const std::uint8_t* weight_scales, std::int32_t tokens,
                                         std::int32_t rows_local) {
    Nvfp4W4a4TmaDescriptors d{};
    d.a_codes = nvfp4_make_tma_2d(
        const_cast<std::uint8_t*>(activation_codes), CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2560, tokens, 2560, 64, Sched::kBlockM, Q3_W4A4_TMA_ACODES_SWIZZLE,
        "encode q3w-a4 activation codes TMA");
    d.a_scales = nvfp4_make_tma_2d(
        const_cast<std::uint8_t*>(activation_scales), CU_TENSOR_MAP_DATA_TYPE_UINT8,
        320, tokens, 320, 16, Sched::kBlockM, CU_TENSOR_MAP_SWIZZLE_NONE,
        "encode q3w-a4 activation scales TMA");
    d.b_codes = nvfp4_make_tma_2d(
        const_cast<std::uint8_t*>(weight_codes), CU_TENSOR_MAP_DATA_TYPE_UINT8,
        kCodeRowBytes, rows_local, kCodeRowBytes, Sched::kQ3RowBytes,
        Sched::kPairN, CU_TENSOR_MAP_SWIZZLE_NONE, "encode q3w-a4 weight codes TMA");
    d.b_scales = nvfp4_make_tma_2d(
        const_cast<std::uint8_t*>(weight_scales), CU_TENSOR_MAP_DATA_TYPE_UINT8,
        kScaleRowBytes, rows_local, kScaleRowBytes, 16, Sched::kPairN,
        CU_TENSOR_MAP_SWIZZLE_NONE, "encode q3w-a4 weight scales TMA");
    return d;
}

template <class Sched>
void launch_impl(const std::uint8_t* activation_codes, const std::uint8_t* activation_scales,
                 const std::uint8_t* weight_codes, const std::uint8_t* weight_scales,
                 const std::uint8_t* weight_scales4, __nv_bfloat16* output, std::int32_t tokens,
                 std::int32_t rows_local, std::int32_t i_local, cudaStream_t stream) {
    if (tokens < Sched::kBlockM || (tokens % Sched::kBlockM) != 0) {
        throw std::invalid_argument(
            "q3 linear_swiglu w4a4 TMA requires a positive M256 full-tile token count");
    }
    if (rows_local != 2 * i_local || (rows_local != kRows && rows_local != kRows / 2)) {
        throw std::invalid_argument(
            "q3 linear_swiglu w4a4 TMA requires fused gate_up rows==2*out rows, "
            "[34816,17408] (world=1) or [17408,8704] (world=2), k=5120 group-64");
    }
    constexpr std::size_t kSharedBytes = sizeof(Q3W4a4TmaSharedStorage<Sched>);
    {
        static std::mutex kCfgMutex;
        static std::unordered_set<int> kConfiguredDevs;
        int dev = 0;
        CUDA_CHECK(cudaGetDevice(&dev));
        std::lock_guard<std::mutex> lock(kCfgMutex);
        if (kConfiguredDevs.insert(dev).second) {
            CUDA_CHECK(cudaFuncSetAttribute(
                q3_linear_swiglu_w4a4_tma_kernel<Sched>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(kSharedBytes)));
        }
    }
    const Nvfp4W4a4TmaDescriptors descriptors = make_descriptors<Sched>(
        activation_codes, activation_scales, weight_codes, weight_scales, tokens, rows_local);
    dim3 grid;
    if constexpr (Sched::kCtaGroup > 1) {
        const int tiles = tokens / Sched::kBlockM;
        grid = dim3((i_local / Sched::kPairN) * Sched::kCtaGroup,
                    (tiles + Sched::kCtaGroup - 1) / Sched::kCtaGroup);
    } else {
        grid = dim3(i_local / Sched::kPairN, tokens / Sched::kBlockM);
    }
    q3_linear_swiglu_w4a4_tma_kernel<Sched>
        <<<grid, Sched::kThreads, kSharedBytes, stream>>>(
            descriptors, tokens, output, weight_scales, weight_scales4, i_local, nullptr);
    CUDA_CHECK(cudaGetLastError());
}

}
}
