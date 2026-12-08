#include "ops/linear_add/nvfp4/nvfp4_linear_add_plan.h"
#include "backend/hip/ops/mxfp4_fp8_gemm.cuh"
#include "backend/hip/ops/mxfp4_gemv.cuh"
#include "backend/hip/ops/mxfp4_shadow.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

void launch_gemv_residual(const Tensor& x, const Weight& weight, Tensor& residual,
                          GpuStream stream) {
    const float inv_divisor = weight.weight_scale_divisor != 0.0f
                                  ? (1.0f / weight.weight_scale_divisor)
                                  : 1.0f;
    const int T = static_cast<int>(x.ne[1]);
    const Mxfp4AddResidualEpilogue epilogue{
        static_cast<std::uint16_t*>(residual.data),
        weight.n,
    };
    {
        const int T = static_cast<int>(x.ne[1]);
        if (T <= 32) {
            if (const Mxfp4Shadow* sh = mxfp4_shadow_get(weight.qdata)) {
                const bool dec_ok = launch_mxfp4_mxfp4_decode(static_cast<const std::uint8_t*>(weight.qdata),
                                                              sh->ws_from_plane ? nullptr : sh->ws,
                                              sh->wref,
                                              sh->ws_from_plane ? static_cast<const std::uint8_t*>(weight.scales) : nullptr,
                                                              static_cast<const std::uint16_t*>(x.data),
                                                              weight.n, weight.k, T, epilogue, stream,
                                                              sh->ws_from_plane && sh->ws_per32);
                if (T == 8) {
                    static int nv_dbg = 0;
                    if (nv_dbg++ < 2) {
                        std::fprintf(stderr, "[NVFP4-VERIFY] T=8 dec_ok=%d\n", (int)dec_ok);
                    }
                }
                if (dec_ok) {
                    return;
                }
            } else {
                if (T == 8) {
                    static int nv_sh_dbg = 0;
                    if (nv_sh_dbg++ < 2) {
                        std::fprintf(stderr, "[NVFP4-VERIFY] T=8 NO SHADOW\n", T);
                    }
                }
            }
        }
    }
    launch_mxfp4_gemv(
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales),
        static_cast<const std::uint16_t*>(x.data),
        inv_divisor,
        weight.n, weight.k, T,
        epilogue, stream,
        mxfp4_shadow_per32(mxfp4_shadow_get(weight.qdata)));
}

bool try_w4a8_residual(const Tensor& x, const Weight& weight, Tensor& residual,
                       GpuStream stream) {
    const float inv_divisor = weight.weight_scale_divisor != 0.0f
                                  ? (1.0f / weight.weight_scale_divisor)
                                  : 1.0f;
    return launch_mxfp4_fp8_wmma_residual(
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales),
        static_cast<const std::uint16_t*>(x.data),
        inv_divisor,
        weight.n, weight.k, static_cast<int>(x.ne[1]),
        static_cast<std::uint16_t*>(residual.data),
        stream,
        mxfp4_shadow_per32(mxfp4_shadow_get(weight.qdata)));
}

}

std::size_t nvfp4_linear_add_workspace_capacity_bytes(std::int32_t ,
                                                      std::int32_t ,
                                                      LinearPolicy ,
                                                      std::int32_t ,
                                                      std::int32_t ) {
    return 0;
}

void nvfp4_linear_add_decode_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                                    GpuStream stream) {
    if (!try_w4a8_residual(x, weight, residual, stream)) {
        launch_gemv_residual(x, weight, residual, stream);
    }
}

void nvfp4_linear_add_small_t_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                                     GpuStream stream) {
    if (!try_w4a8_residual(x, weight, residual, stream)) {
        launch_gemv_residual(x, weight, residual, stream);
    }
}

void nvfp4_linear_add_w4a4_launch(const Tensor& x, const Weight& weight, Tensor& residual,
                                  Nvfp4W4a4Workspace, GpuStream stream) {
    if (!try_w4a8_residual(x, weight, residual, stream)) {
        launch_gemv_residual(x, weight, residual, stream);
    }
}

void nvfp4_linear_add_dispatch(const Tensor& x, const Weight& weight, Tensor& residual,
                               LinearPolicy policy, WorkspaceArena&, GpuStream stream) {
    const int T = static_cast<int>(x.ne[1]);
    if (policy == LinearPolicy::AllowA4 && try_w4a8_residual(x, weight, residual, stream)) {
        return;
    }
    if (T <= 32) {
        launch_gemv_residual(x, weight, residual, stream);
        return;
    }
    constexpr int kChunk = 6;
    for (int begin = 0; begin < T; begin += kChunk) {
        const int active = std::min(kChunk, T - begin);
        auto* in = static_cast<std::uint8_t*>(x.data) +
                   static_cast<std::int64_t>(begin) * weight.k * sizeof(std::uint16_t);
        auto* out = static_cast<std::uint8_t*>(residual.data) +
                    static_cast<std::int64_t>(begin) * weight.n * sizeof(std::uint16_t);
        Tensor x_chunk(in, DType::BF16, {weight.k, active});
        Tensor r_chunk(out, DType::BF16, {weight.n, active});
        launch_gemv_residual(x_chunk, weight, r_chunk, stream);
    }
}

}
