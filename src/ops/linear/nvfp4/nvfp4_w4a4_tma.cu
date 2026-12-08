#include "ops/linear/nvfp4/nvfp4_w4a4_tma_launch.h"

#include "core/device.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_output.cuh"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_w4a4_mma.cuh"
#include "ops/linear/nvfp4/nvfp4_w4a4_tma.cuh"
#include "ops/linear_add/nvfp4/nvfp4_linear_add_epilogue.cuh"

#include <cstddef>
#include <stdexcept>
#include <cstdint>

namespace starlight::ops::detail {
namespace {

using TmaM256N128   = Nvfp4W4a4TmaSchedule<256, 3, 1>;
using TmaM256N128S2 = Nvfp4W4a4TmaSchedule<256, 2, 1>;

constexpr std::int32_t kQueryRows  = 6144;
constexpr std::int32_t kKeyRows    = 1024;
constexpr std::int32_t kGateRows   = 6144;
constexpr std::int32_t kKeyBegin   = kQueryRows;
constexpr std::int32_t kGateBegin  = kKeyBegin + kKeyRows;
constexpr std::int32_t kValueBegin = kGateBegin + kGateRows;

struct AttentionOutput {
    __nv_bfloat16* query;
    __nv_bfloat16* key;
    __nv_bfloat16* gate;
    __nv_bfloat16* value;

    __device__ __forceinline__ __nv_bfloat16* destination(std::int32_t parent_row,
                                                          std::int32_t token) const {
        if (parent_row < kKeyBegin) {
            return query + static_cast<std::int64_t>(token) * kQueryRows + parent_row;
        }
        if (parent_row < kGateBegin) {
            return key + static_cast<std::int64_t>(token) * kKeyRows + parent_row - kKeyBegin;
        }
        if (parent_row < kValueBegin) {
            return gate + static_cast<std::int64_t>(token) * kGateRows + parent_row - kGateBegin;
        }
        return value + static_cast<std::int64_t>(token) * kKeyRows + parent_row - kValueBegin;
    }

    __device__ __forceinline__ void store_vector(std::int32_t parent_row, std::int32_t token,
                                                 uint4 values) const {
        store_vec(destination(parent_row, token), values);
    }
};

static_assert((kQueryRows % TmaM256N128::kBlockN) == 0);
static_assert((kKeyRows % TmaM256N128::kBlockN) == 0);
static_assert((kGateRows % TmaM256N128::kBlockN) == 0);

template <class Geometry, class Schedule, class Epilogue, class Output>
void launch_tma(const std::uint8_t* activation_codes, const std::uint8_t* activation_scales,
                const std::uint8_t* weight_codes, const std::uint8_t* weight_scales,
                std::int32_t tokens, float alpha, Epilogue epilogue, Output output,
                cudaStream_t stream) {
    const Nvfp4W4a4TmaDescriptors descriptors =
        make_nvfp4_w4a4_tma_descriptors<Geometry, Schedule::kBlockM>(
            activation_codes, activation_scales, weight_codes, weight_scales, tokens);
    constexpr std::size_t kSharedBytes = sizeof(Nvfp4W4a4TmaSharedStorage<Schedule>);
    static thread_local bool smem_configured = false;
    if (!smem_configured) {
        CUDA_CHECK(cudaFuncSetAttribute(nvfp4_w4a4_tma_kernel<Geometry, Schedule, Epilogue, Output>,
                                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        static_cast<int>(kSharedBytes)));
        smem_configured = true;
    }
    (void)smem_configured;

    const dim3 grid(Geometry::kOutputRows / Schedule::kBlockN, tokens / Schedule::kBlockM);
    nvfp4_w4a4_tma_kernel<Geometry, Schedule>
        <<<grid, Schedule::kThreads, kSharedBytes, stream>>>(descriptors, alpha, epilogue, output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry>
void launch_linear(const std::uint8_t* activation_codes, const std::uint8_t* activation_scales,
                   const std::uint8_t* weight_codes, const std::uint8_t* weight_scales,
                   __nv_bfloat16* output, std::int32_t tokens, float alpha, cudaStream_t stream) {
    launch_tma<Geometry, TmaM256N128>(activation_codes, activation_scales, weight_codes,
                                      weight_scales, tokens, alpha, Nvfp4IdentityEpilogue{},
                                      Nvfp4ContiguousOutput{output, Geometry::kOutputRows}, stream);
}

}

void launch_nvfp4_w4a4_tma_linear(Nvfp4Problem problem, const std::uint8_t* activation_codes,
                                  const std::uint8_t* activation_scales,
                                  const std::uint8_t* weight_codes,
                                  const std::uint8_t* weight_scales, __nv_bfloat16* output,
                                  std::int32_t tokens, float alpha, cudaStream_t stream) {
    switch (problem) {
    case Nvfp4Problem::AttnInput:
        launch_linear<Nvfp4AttnInputGeometry>(activation_codes, activation_scales, weight_codes,
                                              weight_scales, output, tokens, alpha, stream);
        return;
    case Nvfp4Problem::GdnInput:
        launch_linear<Nvfp4GdnInputGeometry>(activation_codes, activation_scales, weight_codes,
                                             weight_scales, output, tokens, alpha, stream);
        return;
    case Nvfp4Problem::GdnK:
        throw std::invalid_argument("nvfp4 w4a4 tma: GdnK has no W4A4 arm (A16 only)");
    case Nvfp4Problem::ValueZ:
        throw std::invalid_argument("nvfp4 w4a4 tma: ValueZ has no W4A4 arm (A16 only)");
    case Nvfp4Problem::GdnKLocal:
        throw std::invalid_argument("nvfp4 w4a4 tma: GdnKLocal has no W4A4 arm (A16 only)");
    case Nvfp4Problem::ValueZLocal:
        throw std::invalid_argument("nvfp4 w4a4 tma: ValueZLocal has no W4A4 arm (A16 only)");
    case Nvfp4Problem::MlpGateUp:
        launch_tma<Nvfp4MlpGateUpGeometry, TmaM256N128S2>(
            activation_codes, activation_scales, weight_codes, weight_scales, tokens, alpha,
            Nvfp4IdentityEpilogue{},
            Nvfp4ContiguousOutput{output, Nvfp4MlpGateUpGeometry::kOutputRows}, stream);
        return;
    case Nvfp4Problem::Residual6144:
        launch_linear<Nvfp4Residual6144Geometry>(activation_codes, activation_scales, weight_codes,
                                                 weight_scales, output, tokens, alpha, stream);
        return;
    case Nvfp4Problem::Residual17408:
        launch_linear<Nvfp4Residual17408Geometry>(activation_codes, activation_scales, weight_codes,
                                                  weight_scales, output, tokens, alpha, stream);
        return;
    case Nvfp4Problem::AttnInputLocal:
        launch_linear<Nvfp4AttnInputLocalGeometry>(activation_codes, activation_scales, weight_codes,
                                                   weight_scales, output, tokens, alpha, stream);
        return;
    case Nvfp4Problem::GdnInputLocal:
        launch_linear<Nvfp4GdnInputLocalGeometry>(activation_codes, activation_scales, weight_codes,
                                                  weight_scales, output, tokens, alpha, stream);
        return;
    case Nvfp4Problem::MlpGateUpLocal:
        launch_linear<Nvfp4MlpGateUpLocalGeometry>(activation_codes, activation_scales, weight_codes,
                                                   weight_scales, output, tokens, alpha, stream);
        return;
    case Nvfp4Problem::Residual6144Local:
        launch_linear<Nvfp4Residual6144LocalGeometry>(activation_codes, activation_scales,
                                                      weight_codes, weight_scales, output, tokens,
                                                      alpha, stream);
        return;
    case Nvfp4Problem::Residual17408Local:
        launch_linear<Nvfp4Residual17408LocalGeometry>(activation_codes, activation_scales,
                                                       weight_codes, weight_scales, output, tokens,
                                                       alpha, stream);
        return;
    case Nvfp4Problem::MtpInputProjection:
        throw std::invalid_argument("nvfp4 w4a4 tma: MtpInputProjection has no W4A4 arm");
    case Nvfp4Problem::MtpQPart:
    case Nvfp4Problem::MtpKvPart:
        throw std::invalid_argument("nvfp4 w4a4 tma: MTP part problems have no W4A4 arm");
    case Nvfp4Problem::OutputHead:
        launch_linear<Nvfp4OutputHeadGeometry>(activation_codes, activation_scales, weight_codes,
                                               weight_scales, output, tokens, alpha, stream);
        return;
    case Nvfp4Problem::OutputHeadLocal:
        launch_linear<Nvfp4OutputHeadLocalGeometry>(activation_codes, activation_scales,
                                                    weight_codes, weight_scales, output, tokens,
                                                    alpha, stream);
        return;
    case Nvfp4Problem::OutputHeadFull:
        launch_linear<Nvfp4OutputHeadFullGeometry>(activation_codes, activation_scales,
                                                   weight_codes, weight_scales, output, tokens,
                                                   alpha, stream);
        return;
    case Nvfp4Problem::OutputHeadFullLocal:
        launch_linear<Nvfp4OutputHeadFullLocalGeometry>(activation_codes, activation_scales,
                                                        weight_codes, weight_scales, output, tokens,
                                                        alpha, stream);
        return;
    case Nvfp4Problem::DraftHead:
        launch_linear<Nvfp4DraftHeadGeometry>(activation_codes, activation_scales, weight_codes,
                                              weight_scales, output, tokens, alpha, stream);
        return;
    default:
        throw std::invalid_argument(
            "nvfp4 w4a4 tma linear: unhandled Nvfp4Problem value (window-#7 silent-no-op class)");
    }
}

void launch_nvfp4_w4a4_tma_attention(const std::uint8_t* activation_codes,
                                     const std::uint8_t* activation_scales,
                                     const std::uint8_t* weight_codes,
                                     const std::uint8_t* weight_scales, __nv_bfloat16* query,
                                     __nv_bfloat16* gate, __nv_bfloat16* key, __nv_bfloat16* value,
                                     std::int32_t tokens, float alpha, cudaStream_t stream) {
    launch_tma<Nvfp4AttnInputGeometry, TmaM256N128>(
        activation_codes, activation_scales, weight_codes, weight_scales, tokens, alpha,
        Nvfp4IdentityEpilogue{}, AttentionOutput{query, key, gate, value}, stream);
}

void launch_nvfp4_w4a4_tma_gdn(const std::uint8_t* activation_codes,
                               const std::uint8_t* activation_scales,
                               const std::uint8_t* weight_codes, const std::uint8_t* weight_scales,
                               __nv_bfloat16* qkv, __nv_bfloat16* z, std::int32_t tokens,
                               float alpha, cudaStream_t stream) {
    launch_tma<Nvfp4GdnInputGeometry, TmaM256N128>(
        activation_codes, activation_scales, weight_codes, weight_scales, tokens, alpha,
        Nvfp4IdentityEpilogue{}, Nvfp4GdnInputOutput{qkv, z}, stream);
}

template <class Geometry>
void launch_linear_add(const std::uint8_t* activation_codes, const std::uint8_t* activation_scales,
                       const std::uint8_t* weight_codes, const std::uint8_t* weight_scales,
                       __nv_bfloat16* residual, std::int32_t tokens, float alpha,
                       cudaStream_t stream) {
    launch_tma<Geometry, TmaM256N128>(
        activation_codes, activation_scales, weight_codes, weight_scales, tokens, alpha,
        Nvfp4AddResidualEpilogue{residual, Geometry::kOutputRows},
        Nvfp4ContiguousOutput{residual, Geometry::kOutputRows}, stream);
}

void launch_nvfp4_w4a4_tma_linear_add(Nvfp4Problem problem, const std::uint8_t* activation_codes,
                                      const std::uint8_t* activation_scales,
                                      const std::uint8_t* weight_codes,
                                      const std::uint8_t* weight_scales, __nv_bfloat16* residual,
                                      std::int32_t tokens, float alpha, cudaStream_t stream) {
    switch (problem) {
    case Nvfp4Problem::Residual6144:
        launch_linear_add<Nvfp4Residual6144Geometry>(activation_codes, activation_scales,
                                                     weight_codes, weight_scales, residual, tokens,
                                                     alpha, stream);
        return;
    case Nvfp4Problem::Residual17408:
        launch_linear_add<Nvfp4Residual17408Geometry>(activation_codes, activation_scales,
                                                      weight_codes, weight_scales, residual, tokens,
                                                      alpha, stream);
        return;
    case Nvfp4Problem::AttnInput:
    case Nvfp4Problem::GdnInput:
    case Nvfp4Problem::GdnK:
    case Nvfp4Problem::ValueZ:
    case Nvfp4Problem::GdnKLocal:
    case Nvfp4Problem::ValueZLocal:
    case Nvfp4Problem::MlpGateUp:
    case Nvfp4Problem::OutputHead:
    case Nvfp4Problem::OutputHeadLocal:
    case Nvfp4Problem::OutputHeadFull:
    case Nvfp4Problem::OutputHeadFullLocal:
    case Nvfp4Problem::DraftHead:
        return;
    }
}

}
