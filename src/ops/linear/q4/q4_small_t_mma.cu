#include "ops/linear/q4/q4_launch.h"

#include "core/device.h"
#include "ops/common/small_t_mma_band.h"
#include "ops/linear/q4/q4_gateup_rows32.cuh"
#include "ops/linear/q4/q4_small_t_mma.cuh"

#include <array>
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace starlight::ops::detail {
namespace {

constexpr int kFirstSmallT    = 2;
constexpr int kLastFullT      = 8;
constexpr int kLastOptimizedT = 20;
using FullGeometry            = Q4DraftHeadGeometry<5120>;
using OptimizedGeometry       = Q4DraftHeadGeometry<2048>;

template <class Geometry, int TileTokens, int ActiveTokens>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = Q4DraftSmallTSchedule;
    static_assert((Geometry::kOutputRows % Schedule::kRowsPerCta) == 0);

    constexpr int kBlocks = Geometry::kOutputRows / Schedule::kRowsPerCta;
    q4_small_t_mma_kernel<Geometry, TileTokens, ActiveTokens>
        <<<kBlocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), static_cast<__nv_bfloat16*>(out.data));
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry, int First, std::size_t... Offsets>
constexpr auto make_launchers(std::index_sequence<Offsets...>) {
    return std::array<Q4Launch, sizeof...(Offsets)>{
        &launch_exact<Geometry, ((First + static_cast<int>(Offsets) + 7) / 8) * 8,
                      First + static_cast<int>(Offsets)>...};
}

constexpr auto kFullLaunchers = make_launchers<FullGeometry, kFirstSmallT>(
    std::make_index_sequence<kLastFullT - kFirstSmallT + 1>{});
constexpr auto kOptimizedLaunchers = make_launchers<OptimizedGeometry, kFirstSmallT>(
    std::make_index_sequence<kLastOptimizedT - kFirstSmallT + 1>{});

template <class Geometry>
bool matches(const Tensor& x, const Weight& weight) {
    return weight.n == Geometry::kOutputRows && weight.k == Geometry::kInputRows &&
           weight.padded_shape[1] == Geometry::kInputRows && x.ne[1] >= kFirstSmallT;
}

}

void launch_q4_draft_head_small_t(const Tensor& x, const Weight& weight, Tensor& out,
                                  cudaStream_t stream) {
    if (matches<FullGeometry>(x, weight) && x.ne[1] <= kLastFullT) {
        kFullLaunchers[static_cast<std::size_t>(x.ne[1] - kFirstSmallT)](x, weight, out, stream);
        return;
    }
    if (matches<OptimizedGeometry>(x, weight) && x.ne[1] <= kLastOptimizedT) {
        kOptimizedLaunchers[static_cast<std::size_t>(x.ne[1] - kFirstSmallT)](x, weight, out,
                                                                              stream);
        return;
    }
    throw std::invalid_argument("Q4 Linear draft-head small-T: unsupported exact problem");
}

namespace {

constexpr int kServeKCatalog[] = {4096, 5120, 17408, 25600};

template <int K, int ActiveCols>
void launch_serve_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule      = Q4DraftSmallTSchedule;
    using Geometry      = Q4SmallTMmaServeGeometry<K>;
    static_assert((K % Schedule::kGroupK) == 0, "serve-arm k must be whole kGroupK groups");
    constexpr int kTile = ((ActiveCols + 7) / 8) * 8;
    const int blocks    = out.ne[0] / Schedule::kRowsPerCta;
    const Q4SmallTMmaRuntimeRowsEpilogue epilogue{
        static_cast<__nv_bfloat16*>(out.data), static_cast<std::int64_t>(out.ne[0])};
    q4_small_t_mma_kernel<Geometry, kTile, ActiveCols>
        <<<blocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales),
            static_cast<__nv_bfloat16*>(out.data), epilogue);
    CUDA_CHECK(cudaGetLastError());
}

template <int K>
void launch_serve_for_k(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    switch (x.ne[1]) {
    case 2:  launch_serve_exact<K, 2>(x, weight, out, stream); break;
    case 3:  launch_serve_exact<K, 3>(x, weight, out, stream); break;
    case 4:  launch_serve_exact<K, 4>(x, weight, out, stream); break;
    case 5:  launch_serve_exact<K, 5>(x, weight, out, stream); break;
    case 6:  launch_serve_exact<K, 6>(x, weight, out, stream); break;
    case 7:  launch_serve_exact<K, 7>(x, weight, out, stream); break;
    case 8:  launch_serve_exact<K, 8>(x, weight, out, stream); break;
    case 9:  launch_serve_exact<K, 9>(x, weight, out, stream); break;
    case 10: launch_serve_exact<K, 10>(x, weight, out, stream); break;
    case 11: launch_serve_exact<K, 11>(x, weight, out, stream); break;
    case 12: launch_serve_exact<K, 12>(x, weight, out, stream); break;
    case 13: launch_serve_exact<K, 13>(x, weight, out, stream); break;
    case 14: launch_serve_exact<K, 14>(x, weight, out, stream); break;
    case 15: launch_serve_exact<K, 15>(x, weight, out, stream); break;
    case 16: launch_serve_exact<K, 16>(x, weight, out, stream); break;
    default: throw std::invalid_argument("q4 small-t serve: T outside the [2,16] band");
    }
}

}

bool q4_small_t_serve_supports_k(std::int32_t k) noexcept {
    for (const int entry : kServeKCatalog) {
        if (entry == k) { return true; }
    }
    return false;
}

void launch_q4_small_t_serve(const Tensor& x, const Weight& weight, Tensor& out,
                             cudaStream_t stream) {
    switch (x.ne[0]) {
    case 4096:  launch_serve_for_k<4096>(x, weight, out, stream); break;
    case 5120:  launch_serve_for_k<5120>(x, weight, out, stream); break;
    case 17408: launch_serve_for_k<17408>(x, weight, out, stream); break;
    case 25600: launch_serve_for_k<25600>(x, weight, out, stream); break;
    default: throw std::invalid_argument("q4 small-t serve: k outside the catalog");
    }
}

namespace {

template <int K, int ActiveCols>
void launch_rows32_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule      = Q4DraftSmallTSchedule;
    using Geometry      = Q4SmallTMmaServeGeometry<K>;
    constexpr int kTile = ((ActiveCols + 7) / 8) * 8;
    const int blocks    = out.ne[0] / Q4GateUpRows32Schedule::kRowsPerCta;
    const Q4SmallTMmaRuntimeRowsEpilogue epilogue{
        static_cast<__nv_bfloat16*>(out.data), static_cast<std::int64_t>(out.ne[0])};
    q4_gateup_rows32_kernel<Geometry, kTile, ActiveCols>
        <<<blocks, Schedule::kThreads, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(x.data),
            static_cast<const std::uint8_t*>(weight.qdata),
            static_cast<const std::uint8_t*>(weight.scales), epilogue);
    CUDA_CHECK(cudaGetLastError());
}

template <int K>
void launch_rows32_for_k(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    switch (x.ne[1]) {
    case 2:  launch_rows32_exact<K, 2>(x, weight, out, stream); break;
    case 3:  launch_rows32_exact<K, 3>(x, weight, out, stream); break;
    case 4:  launch_rows32_exact<K, 4>(x, weight, out, stream); break;
    case 5:  launch_rows32_exact<K, 5>(x, weight, out, stream); break;
    case 6:  launch_rows32_exact<K, 6>(x, weight, out, stream); break;
    case 7:  launch_rows32_exact<K, 7>(x, weight, out, stream); break;
    case 8:  launch_rows32_exact<K, 8>(x, weight, out, stream); break;
    case 9:  launch_rows32_exact<K, 9>(x, weight, out, stream); break;
    case 10: launch_rows32_exact<K, 10>(x, weight, out, stream); break;
    case 11: launch_rows32_exact<K, 11>(x, weight, out, stream); break;
    case 12: launch_rows32_exact<K, 12>(x, weight, out, stream); break;
    case 13: launch_rows32_exact<K, 13>(x, weight, out, stream); break;
    case 14: launch_rows32_exact<K, 14>(x, weight, out, stream); break;
    case 15: launch_rows32_exact<K, 15>(x, weight, out, stream); break;
    case 16: launch_rows32_exact<K, 16>(x, weight, out, stream); break;
    default: throw std::invalid_argument("q4 rows32 serve: T outside the [2,16] band");
    }
}

}

void launch_q4_gateup_rows32_serve(const Tensor& x, const Weight& weight, Tensor& out,
                                   cudaStream_t stream) {
    switch (x.ne[0]) {
    case 4096:  launch_rows32_for_k<4096>(x, weight, out, stream); break;
    case 5120:  launch_rows32_for_k<5120>(x, weight, out, stream); break;
    case 17408: launch_rows32_for_k<17408>(x, weight, out, stream); break;
    case 25600: launch_rows32_for_k<25600>(x, weight, out, stream); break;
    default: throw std::invalid_argument("q4 rows32 serve: k outside the catalog");
    }
}

bool q4_rows32_fills_machine(std::int32_t n) {
    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    static thread_local int cached_device         = -1;
    static thread_local std::int64_t cached_slots = 0;
    if (cached_device != device) {
        int blocks = 0;
        CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks,
            q4_gateup_rows32_kernel<Q4SmallTMmaServeGeometry<5120>, 8, 8,
                                    Q4SmallTMmaRuntimeRowsEpilogue>,
            Q4GateUpRows32Schedule::kThreads, 0));
        cached_slots  = static_cast<std::int64_t>(blocks > 0 ? blocks : 1) *
                        static_cast<std::int64_t>(effective_sm_count(device));
        cached_device = device;
    }
    return (n / Q4GateUpRows32Schedule::kRowsPerCta) >= cached_slots;
}

}
