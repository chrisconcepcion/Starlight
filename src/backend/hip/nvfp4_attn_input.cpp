#include "ops/attn_input_proj/nvfp4/nvfp4_attn_input_plan.h"
#include "backend/hip/ops/mxfp4_fp8_gemm.cuh"
#include "backend/hip/ops/mxfp4_gemv.cuh"
#include "backend/hip/ops/mxfp4_shadow.h"
#include "starlight/ops/rmsnorm.h"

#include <cstdlib>
#include <stdexcept>

namespace starlight::ops::detail {
namespace {

void launch_gemv(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k,
                 Tensor& v, GpuStream stream) {
    const float inv_divisor = weight.weight_scale_divisor != 0.0f
                                  ? (1.0f / weight.weight_scale_divisor)
                                  : 1.0f;
    const Mxfp4AttnInputEpilogue epilogue{
        static_cast<std::uint16_t*>(q.data),
        static_cast<std::uint16_t*>(gate.data),
        static_cast<std::uint16_t*>(k.data),
        static_cast<std::uint16_t*>(v.data),
    };
    {{
        const int T = static_cast<int>(x.ne[1]);
        if (T <= 32) {{
            if (const Mxfp4Shadow* sh = mxfp4_shadow_get(weight.qdata)) {{
                if (launch_mxfp4_mxfp4_decode(static_cast<const std::uint8_t*>(weight.qdata),
                                              sh->ws_from_plane ? nullptr : sh->ws,
                                              sh->wref,
                                              sh->ws_from_plane ? static_cast<const std::uint8_t*>(weight.scales) : nullptr,
                                              static_cast<const std::uint16_t*>(x.data),
                                              weight.n, weight.k, T, epilogue, stream,
                                              sh->ws_from_plane && sh->ws_per32)) {{
                    return;
                }}
            }}
        }}
    }}
    launch_mxfp4_gemv(
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales),
        static_cast<const std::uint16_t*>(x.data),
        inv_divisor,
        weight.n, weight.k, static_cast<int>(x.ne[1]),
        epilogue, stream,
        mxfp4_shadow_per32(mxfp4_shadow_get(weight.qdata)));
}

bool try_w4a8(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate, Tensor& k, Tensor& v,
              GpuStream stream) {
    const float inv_divisor = weight.weight_scale_divisor != 0.0f
                                  ? (1.0f / weight.weight_scale_divisor)
                                  : 1.0f;
    return launch_mxfp4_fp8_wmma_attn(
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales),
        static_cast<const std::uint16_t*>(x.data),
        inv_divisor,
        weight.n, weight.k, static_cast<int>(x.ne[1]),
        static_cast<std::uint16_t*>(q.data),
        static_cast<std::uint16_t*>(gate.data),
        static_cast<std::uint16_t*>(k.data),
        static_cast<std::uint16_t*>(v.data),
        stream,
        mxfp4_shadow_per32(mxfp4_shadow_get(weight.qdata)));
}

}

std::size_t nvfp4_attn_input_workspace_capacity_bytes(LinearPolicy, std::int32_t,
                                                      std::int32_t) {
    return 0;
}

void nvfp4_attn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                    Tensor& k, Tensor& v, GpuStream stream) {
    launch_gemv(x, weight, q, gate, k, v, stream);
}

void nvfp4_attn_input_small_t_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                     Tensor& k, Tensor& v, GpuStream stream) {
    if (!try_w4a8(x, weight, q, gate, k, v, stream)) {
        launch_gemv(x, weight, q, gate, k, v, stream);
    }
}

void nvfp4_attn_input_w4a4_launch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                                  Tensor& k, Tensor& v, Nvfp4W4a4Workspace, GpuStream stream) {
    if (!try_w4a8(x, weight, q, gate, k, v, stream)) {
        launch_gemv(x, weight, q, gate, k, v, stream);
    }
}

void nvfp4_attn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& q, Tensor& gate,
                               Tensor& k, Tensor& v, LinearPolicy policy, WorkspaceArena*,
                               GpuStream stream) {
    if (policy == LinearPolicy::AllowA4 && mxfp4_w4a8_wanted(static_cast<int>(x.ne[1]))) {
        nvfp4_attn_input_w4a4_launch(x, weight, q, gate, k, v, {}, stream);
        return;
    }
    launch_gemv(x, weight, q, gate, k, v, stream);
}

}

namespace {

bool act_quant_fold_wanted(int k, int rows) {
    const char* v = std::getenv("STARLIGHT_HIP_ACTQUANT_FOLD");
    if (v != nullptr && v[0] == '0') { return false; }
    if (!starlight::ops::detail::mxfp4_decode_wanted()) { return false; }
    if (k != 5120 || rows < 1 || rows >= 32) { return false; }
    if ((v == nullptr || v[0] != '1') && starlight::ops::detail::mxfp4_shadow_map().empty()) {
        return false;
    }
    return true;
}

}

namespace starlight::ops {

void rmsnorm_fp8_fold(const Tensor& x, const Tensor& weight, float eps, bool unit_offset,
                      Tensor& out, GpuStream stream) {
    const int k = x.ne[0];
    const int rows = static_cast<int>(x.numel() / k);
    if (act_quant_fold_wanted(k, rows) && x.dtype == DType::BF16 && weight.dtype == DType::BF16 &&
        out.dtype == DType::BF16 && x.is_contiguous() && weight.is_contiguous() &&
        out.is_contiguous() && weight.numel() == k && x.numel() == out.numel()) {
        detail::mxfp4_rmsnorm_fp8_fold(static_cast<const std::uint16_t*>(x.data),
                                       static_cast<const std::uint16_t*>(weight.data),
                                       static_cast<std::uint16_t*>(out.data), k, rows, eps,
                                       unit_offset, stream);
        return;
    }
    rmsnorm(x, weight, eps, unit_offset, out, stream);
}

}
