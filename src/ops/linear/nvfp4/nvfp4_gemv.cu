#include "ops/linear/nvfp4/nvfp4_launch.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_config.h"
#include "ops/linear/nvfp4/nvfp4_gemv.cuh"

#include <cuda_bf16.h>

#include <stdexcept>

namespace starlight::ops::detail {
namespace {

template <class Geometry>
void launch_exact_split(const Tensor& x, const Weight& weight, Tensor& out_hi, Tensor& out_lo,
                        cudaStream_t stream) {
    using Schedule = typename Nvfp4LinearDecodeProductionSchedule<Geometry>::Type;
    if (x.ne[0] != Geometry::kInputRows || x.ne[1] != 1 ||
        out_hi.ne[0] != Geometry::kOutputRows || weight.n != Geometry::kOutputRows ||
        weight.k != Geometry::kInputRows) {
        throw std::invalid_argument("nvfp4 linear decode split: invalid exact problem");
    }

    const Nvfp4SplitOutputBf16<1> output{static_cast<__nv_bfloat16*>(out_hi.data),
                                         static_cast<__nv_bfloat16*>(out_lo.data),
                                         Geometry::kOutputRows};
    constexpr int kBlocks              = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    nvfp4_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor,
        Nvfp4IdentityEpilogue{}, output);
    CUDA_CHECK(cudaGetLastError());
}

template <class Geometry>
void launch_exact(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Schedule = typename Nvfp4LinearDecodeProductionSchedule<Geometry>::Type;
    if (x.ne[0] != Geometry::kInputRows || x.ne[1] != 1 || out.ne[0] != Geometry::kOutputRows ||
        out.ne[1] != 1 || weight.n != Geometry::kOutputRows || weight.k != Geometry::kInputRows) {
        throw std::invalid_argument("nvfp4 linear decode: invalid exact problem");
    }

    const Nvfp4ContiguousOutput output{static_cast<__nv_bfloat16*>(out.data),
                                       Geometry::kOutputRows};
    constexpr int kBlocks              = Geometry::kOutputRows / Schedule::kRowsPerCta;
    const float inverse_weight_divisor = 1.0F / weight.weight_scale_divisor;
    nvfp4_gemv_kernel<Geometry, Schedule><<<kBlocks, Schedule::kThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales), inverse_weight_divisor,
        Nvfp4IdentityEpilogue{}, output);
    CUDA_CHECK(cudaGetLastError());
}

}

void launch_nvfp4_decode_split(const Tensor& x, const Weight& weight, Tensor& out_hi,
                               Tensor& out_lo, cudaStream_t stream) {
    switch (resolve_nvfp4_problem(weight.n, weight.k)) {
    case Nvfp4Problem::Residual17408Local:
        launch_exact_split<Nvfp4Residual17408LocalGeometry>(x, weight, out_hi, out_lo, stream);
        return;
    default:
        throw std::invalid_argument(
            "nvfp4 decode split: problem not registered (§24 arms the TP2 down shard only)");
    }
}

void launch_nvfp4_decode(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    switch (resolve_nvfp4_problem(weight.n, weight.k)) {
    case Nvfp4Problem::AttnInput:
        launch_exact<Nvfp4AttnInputGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnInput:
        launch_exact<Nvfp4GdnInputGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnK:
        launch_exact<Nvfp4GdnKGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::ValueZ:
        launch_exact<Nvfp4ValueZGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnKLocal:
        launch_exact<Nvfp4GdnKLocalGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::ValueZLocal:
        launch_exact<Nvfp4ValueZLocalGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::MlpGateUp:
        launch_exact<Nvfp4MlpGateUpGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual6144:
        launch_exact<Nvfp4Residual6144Geometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual17408:
        launch_exact<Nvfp4Residual17408Geometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::AttnInputLocal:
        launch_exact<Nvfp4AttnInputLocalGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::GdnInputLocal:
        launch_exact<Nvfp4GdnInputLocalGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::MlpGateUpLocal:
        launch_exact<Nvfp4MlpGateUpLocalGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual6144Local:
        launch_exact<Nvfp4Residual6144LocalGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::Residual17408Local:
        launch_exact<Nvfp4Residual17408LocalGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::MtpInputProjection:
        launch_exact<Nvfp4MtpInputProjectionGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::MtpQPart:
        launch_exact<Nvfp4MtpQPartGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::MtpKvPart:
        launch_exact<Nvfp4MtpKvPartGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::OutputHead:
        launch_exact<Nvfp4OutputHeadGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::OutputHeadLocal:
        launch_exact<Nvfp4OutputHeadLocalGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::OutputHeadFull:
        launch_exact<Nvfp4OutputHeadFullGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::OutputHeadFullLocal:
        launch_exact<Nvfp4OutputHeadFullLocalGeometry>(x, weight, out, stream);
        return;
    case Nvfp4Problem::DraftHead:
        launch_exact<Nvfp4DraftHeadGeometry>(x, weight, out, stream);
        return;
    default:
        throw std::invalid_argument(
            "nvfp4 linear decode: unhandled Nvfp4Problem value (window-#7 silent-no-op class)");
    }
}

}
