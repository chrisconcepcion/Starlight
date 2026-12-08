#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_input_plan.h"
#include "ops/gdn_input_proj/nvfp4/nvfp4_gdn_snapshot_plan.h"
#include "ops/gdn_input_proj/gdn_projected_conv.h"
#include "backend/hip/ops/mxfp4_fp8_gemm.cuh"
#include "backend/hip/ops/mxfp4_shadow.h"
#include "backend/hip/ops/mxfp4_gemv.cuh"

#include <stdexcept>

namespace starlight::ops::detail {
namespace {

void launch_gemv(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, GpuStream stream) {
    const float inv_divisor = weight.weight_scale_divisor != 0.0f
                                  ? (1.0f / weight.weight_scale_divisor)
                                  : 1.0f;
    const Mxfp4GdnInputEpilogue epilogue{
        static_cast<std::uint16_t*>(qkv.data),
        static_cast<std::uint16_t*>(z.data),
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

bool try_w4a8(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z, GpuStream stream) {
    const float inv_divisor = weight.weight_scale_divisor != 0.0f
                                  ? (1.0f / weight.weight_scale_divisor)
                                  : 1.0f;
    return launch_mxfp4_fp8_wmma_gdn(
        static_cast<const std::uint8_t*>(weight.qdata),
        static_cast<const std::uint8_t*>(weight.scales),
        static_cast<const std::uint16_t*>(x.data),
        inv_divisor,
        weight.n, weight.k, static_cast<int>(x.ne[1]),
        static_cast<std::uint16_t*>(qkv.data),
        static_cast<std::uint16_t*>(z.data),
        stream,
        mxfp4_shadow_per32(mxfp4_shadow_get(weight.qdata)));
}

}

std::size_t nvfp4_gdn_input_workspace_capacity_bytes(LinearPolicy, std::int32_t,
                                                     std::int32_t) {
    return 0;
}

Nvfp4GdnConvPlan nvfp4_gdn_conv_resolve_plan(LinearPolicy, std::int32_t tokens,
                                             std::int32_t batch_size) {
    if (tokens <= 0 || batch_size <= 0 || batch_size > 8) {
        throw std::invalid_argument("HIP NVFP4 gdn conv: invalid B/T domain");
    }
    return {Nvfp4GdnConvScheduleId::Materialized};
}

std::size_t nvfp4_gdn_snapshot_workspace_capacity_bytes(LinearPolicy,
                                                        std::int32_t min_tokens,
                                                        std::int32_t max_tokens) {
    if (min_tokens <= 0 || max_tokens < min_tokens) {
        throw std::invalid_argument("HIP NVFP4 gdn snapshot workspace: invalid token interval");
    }
    return static_cast<std::size_t>(10240) * max_tokens * sizeof(std::uint16_t) + 256;
}

void nvfp4_gdn_input_decode_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                   GpuStream stream) {
    launch_gemv(x, weight, qkv, z, stream);
}

void nvfp4_gdn_input_small_t_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                    GpuStream stream) {
    if (!try_w4a8(x, weight, qkv, z, stream)) {
        launch_gemv(x, weight, qkv, z, stream);
    }
}

void nvfp4_gdn_input_w4a4_launch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                                 Nvfp4W4a4Workspace, GpuStream stream) {
    if (!try_w4a8(x, weight, qkv, z, stream)) {
        launch_gemv(x, weight, qkv, z, stream);
    }
}

void nvfp4_gdn_input_dispatch(const Tensor& x, const Weight& weight, Tensor& qkv, Tensor& z,
                              LinearPolicy policy, WorkspaceArena*, GpuStream stream) {
    if (policy == LinearPolicy::AllowA4 && mxfp4_w4a8_wanted(static_cast<int>(x.ne[1]))) {
        nvfp4_gdn_input_w4a4_launch(x, weight, qkv, z, {}, stream);
        return;
    }
    launch_gemv(x, weight, qkv, z, stream);
}

void nvfp4_gdn_snapshot_dispatch(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                 Tensor& conv_states, const Tensor& valid_columns,
                                 const Tensor& initial_slot, const Tensor& snapshot_base_slot,
                                 Tensor& query, Tensor& key, Tensor& value, Tensor& z,
                                 LinearPolicy policy, WorkspaceArena& workspace, GpuStream stream) {
    auto scope = workspace.scope();
    Tensor projected = workspace.alloc(DType::BF16, {10240, x.ne[1]});
    nvfp4_gdn_input_dispatch(x, weight, projected, z, policy, &workspace, stream);
    nvfp4_gdn_snapshot_post_launch(projected, conv_weight, conv_states, valid_columns,
                                   initial_slot, snapshot_base_slot, query, key, value, stream);
}

void nvfp4_gdn_record_small_t_launch(const Tensor& x, const Weight& weight, const Tensor& conv_weight,
                                     const Tensor& conv_states, const Tensor& valid_columns,
                                     const Tensor& initial_slot, Tensor& conv_record, Tensor& query,
                                     Tensor& key, Tensor& value, Tensor& z, GpuStream stream) {
    nvfp4_gdn_input_decode_launch(x, weight, conv_record, z, stream);
    nvfp4_gdn_record_post_launch(conv_record, conv_weight, conv_states, valid_columns,
                                 initial_slot, query, key, value, stream);
}

void nvfp4_gdn_snapshot_post_launch(const Tensor& projected, const Tensor& conv_weight,
                                    Tensor& conv_states, const Tensor& valid_columns,
                                    const Tensor& initial_slot, const Tensor& snapshot_base_slot,
                                    Tensor& query, Tensor& key, Tensor& value, GpuStream stream) {
    gdn_projected_conv_snapshot_launch(projected, conv_weight, conv_states, valid_columns,
                                       initial_slot, snapshot_base_slot, query, key, value, stream);
}

void nvfp4_gdn_record_post_launch(const Tensor& conv_record, const Tensor& conv_weight,
                                  const Tensor& conv_states, const Tensor& valid_columns,
                                  const Tensor& initial_slot, Tensor& query, Tensor& key,
                                  Tensor& value, GpuStream stream) {
    gdn_projected_conv_record_launch(conv_record, conv_weight, conv_states, valid_columns,
                                     initial_slot, query, key, value, stream);
}

}
