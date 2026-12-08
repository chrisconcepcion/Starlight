#include "targets/qwen3_6_27b/impl/variant.h"

#include <cmath>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "core/layout.h"
#include "core/multi_gpu/tp_kernel.h"
#include "core/route_print.h"
#include "targets/qwen3_6_27b/impl/route_labels.h"

#include "starlight/ops/attn_input_proj.h"
#include "starlight/ops/gdn_gating_proj.h"
#include "starlight/ops/gdn_input_proj.h"
#include "starlight/ops/linear.h"
#include "starlight/ops/linear_add.h"
#include "ops/linear/nvfp4/nvfp4_launch.h"
#include "ops/gdn_input_proj/q2/q2_gdn_input_kernels.h"

namespace starlight::ops::detail {
void launch_q2_mma_prefill_r64c16_store(const Tensor& x, const Weight& w, Tensor& out,
                                        cudaStream_t stream);
}
#include "starlight/ops/linear_pair.h"
#include "starlight/ops/linear_swiglu.h"
#include "starlight/ops/mtp_pack.h"
#include "starlight/ops/residual_add.h"
#include "starlight/ops/silu_mul.h"

#include <algorithm>
#include <stdexcept>

namespace starlight::targets::qwen3_6_27b::detail {
namespace {

std::vector<GraphExecutionProfile>
graph_profiles_through(std::uint32_t max_frontier,
                       const std::vector<std::uint32_t>& preferred_ends) {
    std::vector<GraphExecutionProfile> out;
    std::uint32_t begin = 0;
    for (const std::uint32_t preferred_end : preferred_ends) {
        if (begin > max_frontier) { break; }
        const std::uint32_t end = std::min(preferred_end, max_frontier);
        out.push_back({begin, end});
        if (end == max_frontier) { return out; }
        begin = end + 1;
    }
    if (begin <= max_frontier) { out.push_back({begin, max_frontier}); }
    return out;
}

void validate_token_interval(std::int32_t first, std::int32_t last) {
    if (first <= 0 || last < first) {
        throw std::invalid_argument("invalid target leaf token interval");
    }
}

constexpr ops::LinearPolicy kNvfp4TextPolicy = ops::LinearPolicy::AllowA4;
constexpr ops::LinearPolicy kFp8TextPolicy   = ops::LinearPolicy::AllowA8;

ops::LinearPolicy text_policy(const Weight& weight) {
    switch (weight.qtype) {
    case QType::NVFP4:
        return kNvfp4TextPolicy;
    case QType::FP8_E4M3FN_ROW_BF16S:
        return kFp8TextPolicy;
    default:
        return ops::LinearPolicy::A16Only;
    }
}

constexpr std::size_t kMinimumLeafWorkspaceBytes = 1;

std::size_t gdn_snapshot_workspace_bytes(const Tensor& hidden,
                                         const Variant::GdnProjectionWeights& weights) {
    const std::int32_t batch = hidden.ne[2];
    const std::int32_t width = hidden.ne[1];
    if (std::holds_alternative<SplitGdnInputProjectionPayload>(weights.input_projection)) {
        return std::max(kMinimumLeafWorkspaceBytes,
                        ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
                            TextConfig::key_dim, TextConfig::key_dim, TextConfig::value_dim, batch,
                            width, width));
    }
    const Weight& parent =
        std::get<FusedGdnInputProjectionPayload>(weights.input_projection).query_key_value_z;
    return std::max(
        kMinimumLeafWorkspaceBytes,
        ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
            parent.qtype, parent.n, parent.k, text_policy(parent), batch, width, width));
}

std::size_t gdn_record_workspace_bytes(const Tensor& hidden,
                                       const Variant::GdnProjectionWeights& weights) {
    const std::int32_t batch = hidden.ne[2];
    const std::int32_t width = hidden.ne[1];
    if (std::holds_alternative<SplitGdnInputProjectionPayload>(weights.input_projection)) {
        return std::max(kMinimumLeafWorkspaceBytes,
                        ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
                            TextConfig::key_dim, TextConfig::key_dim, TextConfig::value_dim, batch,
                            width, width));
    }
    const Weight& parent =
        std::get<FusedGdnInputProjectionPayload>(weights.input_projection).query_key_value_z;
    return std::max(
        kMinimumLeafWorkspaceBytes,
        ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
            parent.qtype, parent.n, parent.k, text_policy(parent), batch, width, width));
}

std::size_t post_mixer_workspace_bytes(QType gate_up_qtype, QType down_qtype,
                                       ops::LinearPolicy policy, std::int32_t first,
                                       std::int32_t last) {
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {TextConfig::intermediate, last});
    {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(ops::linear_swiglu_workspace_capacity_bytes(
            gate_up_qtype, 2 * TextConfig::intermediate, TextConfig::hidden, policy, first, last));
    }
    {
        auto scope = layout.scope();
        (void)layout.alloc_bytes(ops::linear_add_workspace_capacity_bytes(
            down_qtype, TextConfig::hidden, TextConfig::intermediate, policy, first, last));
    }
    return layout.peak_bytes(1);
}

}

std::vector<GraphExecutionProfile> Variant::ordinary_graph_profiles(std::uint32_t capacity) {
    return graph_profiles_through(capacity - 1, {127, 511, 2047, 4095, 8197, 16389, 32767});
}

std::vector<GraphExecutionProfile> Variant::mtp_graph_profiles(std::uint32_t capacity,
                                                               std::uint32_t draft_window) {
    if (draft_window == 0 || capacity == 0) { return {}; }
    if (const char* s = std::getenv("STARLIGHT_GRAPH_SINGLE_PROFILE");
        s != nullptr && s[0] == '1') {
        return graph_profiles_through(capacity - 1, {capacity - 1});
    }
    std::vector<std::uint32_t> ends;
    const auto add_shifted = [&](std::uint32_t visible_end, std::uint32_t offset) {
        if (visible_end >= offset) { ends.push_back(visible_end - offset); }
    };
    for (const std::uint32_t visible_end : {128U, 512U, 2048U, 4096U, 8198U, 16390U, 32768U}) {
        add_shifted(visible_end, 2 * draft_window);
    }
    if (draft_window == 3) {
        add_shifted(1029, draft_window + 1);
    } else if (draft_window == 4) {
        for (const std::uint32_t visible_end : {128U, 512U, 1029U}) {
            add_shifted(visible_end, draft_window + 1);
        }
    } else if (draft_window == 5) {
        for (const std::uint32_t visible_end : {128U, 160U, 2054U, 8198U}) {
            add_shifted(visible_end, draft_window + 1);
        }
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    return graph_profiles_through(capacity - 1, ends);
}

std::vector<GraphExecutionProfile> Variant::dflash_graph_profiles(std::uint32_t capacity,
                                                                  std::uint32_t draft_window,
                                                                  std::uint32_t batch_size) {
    (void)batch_size;
    if (draft_window == 0 || capacity == 0) { return {}; }
    if (const char* s = std::getenv("STARLIGHT_GRAPH_SINGLE_PROFILE");
        s != nullptr && s[0] == '1') {
        return graph_profiles_through(capacity - 1, {capacity - 1});
    }
    const std::uint32_t block = draft_window + 1;
    std::vector<std::uint32_t> ends;
    const auto add_shifted = [&](std::uint32_t visible_end, std::uint32_t offset) {
        if (visible_end >= offset) { ends.push_back(visible_end - offset); }
    };
    for (const std::uint32_t visible_end : {128U, 512U, 2048U, 4096U, 8198U, 16390U, 32768U}) {
        add_shifted(visible_end, block);
    }
    std::sort(ends.begin(), ends.end());
    ends.erase(std::unique(ends.begin(), ends.end()), ends.end());
    return graph_profiles_through(capacity - 1, ends);
}

void Variant::attention_projection(const Tensor& hidden,
                                   const FullAttentionProjectionWeights& weights, Tensor& query,
                                   Tensor& gate, Tensor& key, Tensor& value, qwen3_6::TextPhase,
                                   WorkspaceArena& workspace, cudaStream_t stream) {
    if (const auto* split = std::get_if<SplitAttentionProjectionPayload>(&weights)) {
        starlight::route_print_once(
            "attn_input_proj: ACCEPT route=single_split_pair fmt=%s/%s qk=%dx%d gv=%dx%d T=%d",
            qtype_label(split->query_key.qtype), qtype_label(split->gate_value.qtype),
            split->query_key.n, split->query_key.k, split->gate_value.n, split->gate_value.k,
            hidden.ne[1]);
        ops::attn_input_proj(hidden, split->query_key, split->gate_value, query, gate, key, value,
                             stream);
        return;
    }
    const Weight& fused = std::get<FusedAttentionProjectionPayload>(weights).query_key_gate_value;
    const auto fused_policy = text_policy(fused);
    starlight::route_print_once(
        "attn_input_proj: ACCEPT route=single_parent_fused fmt=%s policy=%s n=%d k=%d T=%d",
        qtype_label(fused.qtype), policy_label(fused_policy), fused.n, fused.k, hidden.ne[1]);
    ops::attn_input_proj(hidden, fused, query, gate, key, value, fused_policy, workspace,
                         stream);
}

void Variant::attention_projection_tp(const Tensor& hidden,
                                      const FullAttentionProjectionWeights& weights,
                                      Tensor& qkv_local, WorkspaceArena& workspace,
                                      cudaStream_t stream) {
    if (const auto* split = std::get_if<SplitAttentionProjectionPayload>(&weights)) {
        const int qk = split->query_key.n;
        const int gv = qkv_local.ne[0] - qk;
        const int T  = hidden.ne[1];
        const bool pack_arm = attn_pair_pack_arm(T);
        starlight::route_print_once(
            "attn_input_proj: ACCEPT route=tp_split arm=%s fmt=%s/%s qk=%dx%d gv=%dx%d T=%d",
            pack_arm ? "pack" : "strided", qtype_label(split->query_key.qtype),
            qtype_label(split->gate_value.qtype), qk, split->query_key.k, gv,
            split->gate_value.k, T);
        if (!pack_arm) {
            Tensor qk_out = qkv_local.slice(0, 0, qk);
            Tensor gv_out = qkv_local.slice(0, qk, gv);
            ops::detail::Xf8sPlanes rpl;
            multi_gpu::tp_gemv(hidden, split->query_key, qk_out, stream, &workspace, &rpl);
            multi_gpu::tp_gemv(hidden, split->gate_value, gv_out, stream, &workspace, &rpl);
        } else {
            auto scope = workspace.scope();
            Tensor qk_out = workspace.alloc(DType::BF16, {qk, T});
            Tensor gv_out = workspace.alloc(DType::BF16, {gv, T});
            ops::detail::Xf8sPlanes rpl;
            multi_gpu::tp_gemv(hidden, split->query_key, qk_out, stream, &workspace, &rpl);
            multi_gpu::tp_gemv(hidden, split->gate_value, gv_out, stream, &workspace, &rpl);
            multi_gpu::tp_pack_split_2(qk_out, gv_out, qkv_local, qk, gv, T, stream);
        }
        return;
    }
    const Weight& fused = std::get<FusedAttentionProjectionPayload>(weights).query_key_gate_value;
    starlight::route_print_once("attn_input_proj: ACCEPT route=tp_fused_gemv fmt=%s n=%d k=%d T=%d",
                             qtype_label(fused.qtype), fused.n, fused.k, hidden.ne[1]);
    multi_gpu::tp_gemv(hidden, fused, qkv_local, stream, &workspace);
}

void Variant::gdn_input_projection_tp(const Tensor& hidden, const GdnProjectionWeights& weights,
                                      Tensor& qkv_local, WorkspaceArena& workspace, cudaStream_t stream) {
    const auto* split = std::get_if<SplitGdnInputProjectionPayload>(&weights.input_projection);
    if (split == nullptr) {
        const Weight& fused =
            std::get<FusedGdnInputProjectionPayload>(weights.input_projection).query_key_value_z;
        starlight::route_print_once(
            "gdn_input_proj: ACCEPT route=tp_fused_gemv fmt=%s n=%d k=%d T=%d",
            qtype_label(fused.qtype), fused.n, fused.k, hidden.ne[1]);
        multi_gpu::tp_gemv(hidden, fused, qkv_local, stream, &workspace);
        return;
    }
    const int qk_rows = split->query_key.n;
    const int vz_rows = split->value_z.n;
    const int T       = hidden.ne[1];
    if (T == 1) {
        Tensor qk_out = qkv_local.slice(0, 0, qk_rows);
        Tensor vz_out = qkv_local.slice(0, qk_rows, vz_rows);
        multi_gpu::tp_gemv(hidden, split->query_key, qk_out, stream, &workspace);
        multi_gpu::tp_gemv(hidden, split->value_z, vz_out, stream, &workspace);
    } else {
        auto scope = workspace.scope();
        Tensor qk_out = workspace.alloc(DType::BF16, {qk_rows, T});
        Tensor vz_out = workspace.alloc(DType::BF16, {vz_rows, T});
        ops::detail::Xf8sPlanes rpl;
        multi_gpu::tp_gemv(hidden, split->query_key, qk_out, stream, &workspace, &rpl);
        multi_gpu::tp_gemv(hidden, split->value_z, vz_out, stream, &workspace, &rpl);
        multi_gpu::tp_pack_split_2(qk_out, vz_out, qkv_local, qk_rows, vz_rows, T, stream);
    }
}

void Variant::gdn_input_projection_tp_verify(const Tensor& hidden,
                                             const GdnProjectionWeights& weights, Tensor& qkv_local,
                                             Tensor& z_local, WorkspaceArena& workspace,
                                             cudaStream_t stream) {
    const auto* split = std::get_if<SplitGdnInputProjectionPayload>(&weights.input_projection);
    if (split == nullptr) {
        const Weight& fused =
            std::get<FusedGdnInputProjectionPayload>(weights.input_projection).query_key_value_z;
        const int qkv_rows = qkv_local.ne[0];
        const int z_rows   = z_local.ne[0];
        const int T        = hidden.ne[1];
        if (fused.n != qkv_rows + z_rows) {
            throw std::runtime_error(
                "gdn_input_projection_tp_verify: fused payload rows != qkv_local + z_local");
        }
        auto scope       = workspace.scope();
        Tensor fused_out = workspace.alloc(DType::BF16, {fused.n, T});
        starlight::route_print_once(
            "gdn_input_proj: ACCEPT route=tp_verify_fused fmt=%s n=%d k=%d T=%d qkv=%d z=%d",
            qtype_label(fused.qtype), fused.n, fused.k, T, qkv_rows, z_rows);
        multi_gpu::tp_gemv(hidden, fused, fused_out, stream, &workspace);
        multi_gpu::tp_unpack_gdn_qkvz(fused_out, qkv_local, z_local, qkv_rows, z_rows, T, stream);
        return;
    }
    if (split->value.n == 0) {
        throw std::runtime_error("gdn_input_projection_tp_verify requires tp_world > 1");
    }
    const int qk_rows = split->query_key.n;
    const int t = hidden.ne[1];
    const bool pack_arm =
        gdn_pair_pack_arm(t, split->query_key.qtype, split->value.qtype, split->z.qtype);
    const bool q2_qtypes =
        split->query_key.qtype == QType::Q2G64_F16S || split->value.qtype == QType::Q2G64_F16S;
    const bool mma_shapes =
        split->query_key.k == 5120 && t >= 4 &&
        starlight::ops::detail::q2_gdn_pair_family_nk(split->query_key.n, split->query_key.k) &&
        starlight::ops::detail::q2_gdn_pair_family_nk(split->value.n, split->value.k) &&
        starlight::ops::detail::q2_gdn_pair_family_nk(split->z.n, split->z.k);
    static const bool mma_arm_env = [] {
        const char* e = std::getenv("STARLIGHT_Q2_GDN_VERIFY_MMA");
        return e != nullptr && e[0] == '1';
    }();
    const bool mma_arm = mma_arm_env && q2_qtypes && mma_shapes;    starlight::route_print_once(
        "gdn_input_proj: ACCEPT route=tp_verify_split arm=%s fmt=%s qk=%dx%d v=%d z=%d t=%d",
        mma_arm ? "mma" : (pack_arm ? "pack" : "strided"), qtype_label(split->query_key.qtype),
        split->query_key.n, split->query_key.k, split->value.n, split->z.n, t);
    if (mma_arm) {
        auto scope    = workspace.scope();
        Tensor qk_out = workspace.alloc(DType::BF16, {qk_rows, t});
        Tensor v_out  = workspace.alloc(DType::BF16, {split->value.n, t});
        ops::detail::launch_q2_mma_prefill_r64c16_store(hidden, split->query_key, qk_out, stream);
        ops::detail::launch_q2_mma_prefill_r64c16_store(hidden, split->value, v_out, stream);
        multi_gpu::tp_pack_split_2(qk_out, v_out, qkv_local, qk_rows, split->value.n, t, stream);
        ops::detail::launch_q2_mma_prefill_r64c16_store(hidden, split->z, z_local, stream);
        return;
    }
    if (pack_arm) {
        auto scope    = workspace.scope();
        Tensor qk_out = workspace.alloc(DType::BF16, {qk_rows, t});
        Tensor v_out  = workspace.alloc(DType::BF16, {split->value.n, t});
        multi_gpu::tp_gemv(hidden, split->query_key, qk_out, stream, &workspace);
        multi_gpu::tp_gemv(hidden, split->value, v_out, stream, &workspace);
        multi_gpu::tp_pack_split_2(qk_out, v_out, qkv_local, qk_rows, split->value.n, t, stream);
        multi_gpu::tp_gemv(hidden, split->z, z_local, stream, &workspace);
        return;
    }
    Tensor qk_out = qkv_local.slice(0, 0, qk_rows);
    Tensor v_out  = qkv_local.slice(0, qk_rows, split->value.n);
    ops::detail::Xf8sPlanes rpl;
    multi_gpu::tp_gemv(hidden, split->query_key, qk_out, stream, &workspace, &rpl);
    multi_gpu::tp_gemv(hidden, split->value, v_out, stream, &workspace, &rpl);
    multi_gpu::tp_gemv(hidden, split->z, z_local, stream, &workspace, &rpl);
}

void Variant::attention_output_projection(const Tensor& attention, const Weight& weight,
                                          Tensor& residual, qwen3_6::TextPhase,
                                          WorkspaceArena& workspace, cudaStream_t stream) {
    ops::linear_add(attention, weight, residual, text_policy(weight), workspace, stream);
}

void Variant::mtp_attention_projection(const Tensor& hidden,
                                       const MtpAttentionProjectionWeights& weights, Tensor& query,
                                       Tensor& gate, Tensor& key, Tensor& value,
                                       WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope     = workspace.scope();
    const int cols = hidden.ne[1];
    Tensor packed  = workspace.alloc(DType::BF16, {TextConfig::mtp_attention_input_rows, cols});
    starlight::route_print_once("mtp_attn_input: ACCEPT route=packed_single fmt=%s n=%d k=%d cols=%d",
                             qtype_label(weights.packed.qtype), weights.packed.n,
                             weights.packed.k, cols);
    ops::linear(hidden, weights.packed, packed, stream);
    Tensor query_heads = query.view({TextConfig::head_dim, TextConfig::query_heads, cols});
    Tensor key_heads   = key.view({TextConfig::head_dim, TextConfig::kv_heads, cols});
    Tensor gate_heads  = gate.view({TextConfig::head_dim, TextConfig::query_heads, cols});
    Tensor value_heads = value.view({TextConfig::head_dim, TextConfig::kv_heads, cols});
    ops::mtp_split_attn_in(packed, query_heads, key_heads, gate_heads, value_heads, stream);
}

void Variant::mtp_kv_projection(const Tensor& hidden, const MtpAttentionProjectionWeights& weights,
                                Tensor& key, Tensor& value, WorkspaceArena&, cudaStream_t stream) {
    if (weights.key.n == 1024 && weights.value.n == 1024 && weights.key.qtype == QType::W8G32_F16S) {
        ops::linear_pair(hidden, weights.key, weights.value, key, value, stream);
    } else {
        ops::linear_prefill_a8(hidden, weights.key, key, stream);
        ops::linear_prefill_a8(hidden, weights.value, value, stream);
    }
}

void Variant::mtp_q_gate_projection(const Tensor& hidden,
                                    const MtpAttentionProjectionWeights& weights, Tensor& query,
                                    Tensor& gate, WorkspaceArena&, cudaStream_t stream) {
    ops::linear(hidden, weights.query, query, stream);
    ops::linear(hidden, weights.output_gate, gate, stream);
}

void Variant::gdn_input_projection(const Tensor& hidden, const GdnProjectionWeights& weights,
                                   Tensor& qkv, Tensor& output_gate, qwen3_6::TextPhase,
                                   WorkspaceArena& workspace, cudaStream_t stream) {
    Tensor output_gate_flat =
        output_gate.view({TextConfig::value_dim, static_cast<int>(hidden.ne[1])});
    if (const auto* split =
            std::get_if<SplitGdnInputProjectionPayload>(&weights.input_projection)) {
        ops::gdn_input_proj(hidden, split->query_key, split->value_z, qkv, output_gate_flat,
                            stream, &workspace);
        return;
    }
    const Weight& fused =
        std::get<FusedGdnInputProjectionPayload>(weights.input_projection).query_key_value_z;
    const auto fused_policy = text_policy(fused);
    starlight::route_print_once(
        "gdn_input_proj: ACCEPT route=single_parent_fused fmt=%s policy=%s n=%d k=%d T=%d",
        qtype_label(fused.qtype), policy_label(fused_policy), fused.n, fused.k, hidden.ne[1]);
    ops::gdn_input_proj(hidden, fused, qkv, output_gate_flat, fused_policy, workspace,
                        stream);
}

void Variant::gdn_input_projection_snapshot(
    const Tensor& hidden, const GdnProjectionWeights& weights, const Tensor& conv_weight,
    Tensor& conv_states, const Tensor& valid_columns, const Tensor& initial_slot,
    const Tensor& snapshot_base_slot, Tensor& query, Tensor& key, Tensor& value,
    Tensor& output_gate, qwen3_6::TextPhase, WorkspaceArena& workspace, cudaStream_t stream) {
    auto workspace_scope     = workspace.scope();
    const DeviceSpan storage = workspace.alloc_bytes(gdn_snapshot_workspace_bytes(hidden, weights));
    WorkspaceArena leaf_workspace(storage);
    Tensor output_gate_view = output_gate.view({TextConfig::value_dim, hidden.ne[1], hidden.ne[2]});
    if (const auto* split =
            std::get_if<SplitGdnInputProjectionPayload>(&weights.input_projection)) {
        ops::gdn_input_proj_conv_snapshot(hidden, split->query_key, split->value_z, conv_weight,
                                          conv_states, valid_columns, initial_slot,
                                          snapshot_base_slot, query, key, value, output_gate_view,
                                          leaf_workspace, stream);
        return;
    }
    const Weight& fused =
        std::get<FusedGdnInputProjectionPayload>(weights.input_projection).query_key_value_z;
    ops::gdn_input_proj_conv_snapshot(hidden, fused, conv_weight, conv_states, valid_columns,
                                      initial_slot, snapshot_base_slot, query, key, value,
                                      output_gate_view, text_policy(fused), leaf_workspace, stream);
}

void Variant::gdn_input_projection_record(const Tensor& hidden, const GdnProjectionWeights& weights,
                                          const Tensor& conv_weight, const Tensor& conv_states,
                                          const Tensor& valid_columns, const Tensor& initial_slots,
                                          Tensor& conv_record, Tensor& query, Tensor& key,
                                          Tensor& value, Tensor& output_gate, qwen3_6::TextPhase,
                                          WorkspaceArena& workspace, cudaStream_t stream) {
    auto workspace_scope     = workspace.scope();
    const DeviceSpan storage = workspace.alloc_bytes(gdn_record_workspace_bytes(hidden, weights));
    WorkspaceArena leaf_workspace(storage);
    Tensor output_gate_view = output_gate.view({TextConfig::value_dim, hidden.ne[1], hidden.ne[2]});
    if (const auto* split =
            std::get_if<SplitGdnInputProjectionPayload>(&weights.input_projection)) {
        ops::gdn_input_proj_conv_record(hidden, split->query_key, split->value_z, conv_weight,
                                        conv_states, valid_columns, initial_slots, conv_record,
                                        query, key, value, output_gate_view, leaf_workspace,
                                        stream);
        return;
    }
    const Weight& fused =
        std::get<FusedGdnInputProjectionPayload>(weights.input_projection).query_key_value_z;
    ops::gdn_input_proj_conv_record(hidden, fused, conv_weight, conv_states, valid_columns,
                                    initial_slots, conv_record, query, key, value, output_gate_view,
                                    text_policy(fused), leaf_workspace, stream);
}

void Variant::gdn_output_projection(const Tensor& hidden, const Weight& weight, Tensor& residual,
                                    qwen3_6::TextPhase, WorkspaceArena& workspace,
                                    cudaStream_t stream) {
    ops::linear_add(hidden, weight, residual, text_policy(weight), workspace, stream);
}

void Variant::gdn_norm_control_projection(const Tensor& residual, const Tensor& norm_weight,
                                          float eps, const GdnProjectionWeights& weights,
                                          Tensor& hidden, Tensor& g, Tensor& beta,
                                          WorkspaceArena& workspace, cudaStream_t stream) {
    if (const auto* split =
            std::get_if<SplitGdnControlProjectionPayload>(&weights.control_projection)) {
        ops::gdn_norm_gating_proj(residual, norm_weight, eps, split->a_projection,
                                  split->b_projection, weights.a_log, weights.dt_bias, workspace,
                                  hidden, g, beta, stream);
    } else {
        const Weight& fused =
            std::get<FusedGdnControlProjectionPayload>(weights.control_projection).a_b_projection;
        ops::gdn_norm_gating_proj(residual, norm_weight, eps, fused, weights.a_log, weights.dt_bias,
                                  workspace, hidden, g, beta, stream);
    }
}

void Variant::post_mixer(const Tensor& hidden, const PostMixerWeights& weights, Tensor& residual,
                         qwen3_6::TextPhase, WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope        = workspace.scope();
    const int intermediate_local = weights.gate_up.n / 2;
    Tensor activation            = workspace.alloc(DType::BF16, {intermediate_local, hidden.ne[1]});
    ops::linear_swiglu(hidden, weights.gate_up, activation, text_policy(weights.gate_up), workspace,
                       stream);
    ops::linear_add(activation, weights.down, residual, text_policy(weights.down), workspace,
                    stream);
}

void Variant::post_mixer_tp(const Tensor& hidden, const PostMixerWeights& weights, Tensor& partial,
                            WorkspaceArena& workspace, cudaStream_t stream,
                            Tensor* partial_lo) {
    auto scope = workspace.scope();
    const auto& gu = weights.gate_up;
    const auto& dn = weights.down;
    const int I_local = gu.n / 2;
    const int T = hidden.ne[1];
    Tensor activation = workspace.alloc(DType::BF16, {I_local, T});
    const bool split_ar = partial_lo != nullptr && dn.qtype == QType::NVFP4 && T <= 8;
    if (gu.qtype == QType::Q3G64_F16S) {
        ops::linear_swiglu(hidden, gu, activation, text_policy(gu), workspace, stream);
    } else {
        Tensor gate_up_buf = workspace.alloc(DType::BF16, {gu.n, T});
        multi_gpu::tp_gemv(hidden, gu, gate_up_buf, stream, &workspace);
        if (T > 1) {
            Tensor gate = gate_up_buf.slice(0, 0, I_local);
            Tensor up   = gate_up_buf.slice(0, I_local, I_local);
            ops::silu_mul(gate, up, activation, stream);
        } else {
            ops::silu_mul(gate_up_buf.slice(0, 0, I_local), gate_up_buf.slice(0, I_local, I_local),
                          activation, stream);
        }
    }
    if (split_ar) {
        if (T == 1) {
            ops::detail::launch_nvfp4_decode_split(activation, dn, partial, *partial_lo, stream);
        } else {
            ops::detail::launch_nvfp4_small_t_split(activation, dn, partial, *partial_lo, stream);
        }
    } else {
        if (partial_lo != nullptr) {
            if (cudaMemsetAsync(partial_lo->data, 0, partial_lo->bytes(), stream) != cudaSuccess) {
                throw std::runtime_error("post_mixer_tp: partial_lo memset failed");
            }
        }
        multi_gpu::tp_gemv(activation, dn, partial, stream, &workspace);
    }
}

void Variant::mtp_post_mixer(const Tensor& hidden, const MtpPostMixerWeights& weights,
                             Tensor& residual, WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope     = workspace.scope();
    const int cols = hidden.ne[1];
    Tensor gate_up = workspace.alloc(DType::BF16, {TextConfig::mtp_mlp_gate_up_rows, cols});
    ops::linear(hidden, weights.gate_up, gate_up, stream);
    Tensor activation = workspace.alloc(DType::BF16, {TextConfig::intermediate, cols});
    ops::silu_mul(gate_up.slice(0, 0, TextConfig::intermediate),
                  gate_up.slice(0, TextConfig::intermediate, TextConfig::intermediate), activation,
                  stream);
    Tensor delta = workspace.alloc(DType::BF16, {TextConfig::hidden, cols});
    ops::linear(activation, weights.down, delta, stream);
    ops::residual_add(delta, residual, stream);
}

void Variant::mtp_attention_projection_tp(const Tensor& hidden,
                                          const MtpAttentionProjectionWeights& weights,
                                          Tensor& qkv_local, WorkspaceArena& workspace,
                                          cudaStream_t stream) {
    starlight::route_print_once("mtp_attn_input: ACCEPT route=packed_tp fmt=%s n=%d k=%d T=%d",
                             qtype_label(weights.packed.qtype), weights.packed.n,
                             weights.packed.k, hidden.ne[1]);
    multi_gpu::tp_gemv(hidden, weights.packed, qkv_local, stream, &workspace);
}

void Variant::mtp_post_mixer_tp(const Tensor& hidden, const MtpPostMixerWeights& weights,
                                Tensor& partial, WorkspaceArena& workspace, cudaStream_t stream) {
    post_mixer_tp(hidden, weights, partial, workspace, stream);
}

std::size_t Variant::mtp_attention_projection_workspace_capacity_bytes(std::int32_t first,
                                                                       std::int32_t last) {
    validate_token_interval(first, last);
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {TextConfig::mtp_attention_input_rows, last});
    return layout.peak_bytes(1);
}

std::size_t Variant::mtp_kv_projection_workspace_capacity_bytes(std::int32_t first,
                                                                std::int32_t last) {
    validate_token_interval(first, last);
    return 0;
}

std::size_t Variant::mtp_q_gate_projection_workspace_capacity_bytes(std::int32_t first,
                                                                    std::int32_t last) {
    validate_token_interval(first, last);
    return 0;
}

std::size_t Variant::attention_projection_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                                   qwen3_6::TextPhase,
                                                                   std::int32_t first,
                                                                   std::int32_t last) {
    validate_token_interval(first, last);
    switch (weights_profile) {
    case WeightsProfile::Qwen36GroupwiseInt:
    case WeightsProfile::Qwen38GroupwiseInt:
        return 0;
    case WeightsProfile::Qwen36Nvfp4:
        return ops::attn_input_proj_workspace_capacity_bytes(
            QType::NVFP4, 14336, TextConfig::hidden, kNvfp4TextPolicy, first, last);
    case WeightsProfile::Qwen38Nvfp4:
        return ops::attn_input_proj_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16S, 14336, TextConfig::hidden, kFp8TextPolicy, first, last);
    }
    throw std::logic_error("invalid 27B weights profile");
}

std::size_t Variant::attention_output_projection_workspace_capacity_bytes(
    WeightsProfile weights_profile, qwen3_6::TextPhase, std::int32_t first, std::int32_t last) {
    validate_token_interval(first, last);
    switch (weights_profile) {
    case WeightsProfile::Qwen36GroupwiseInt:
    case WeightsProfile::Qwen38GroupwiseInt:
        return ops::linear_add_workspace_capacity_bytes(QType::Q5G64_F16S, TextConfig::hidden,
                                                        TextConfig::query_size,
                                                        ops::LinearPolicy::A16Only, first, last);
    case WeightsProfile::Qwen36Nvfp4:
        return ops::linear_add_workspace_capacity_bytes(QType::NVFP4, TextConfig::hidden,
                                                        TextConfig::query_size, kNvfp4TextPolicy,
                                                        first, last);
    case WeightsProfile::Qwen38Nvfp4:
        return ops::linear_add_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16S,
                                                        TextConfig::hidden, TextConfig::query_size,
                                                        kFp8TextPolicy, first, last);
    }
    throw std::logic_error("invalid 27B weights profile");
}

std::size_t Variant::gdn_input_projection_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                                   qwen3_6::TextPhase,
                                                                   std::int32_t first,
                                                                   std::int32_t last) {
    validate_token_interval(first, last);
    switch (weights_profile) {
    case WeightsProfile::Qwen36GroupwiseInt:
    case WeightsProfile::Qwen38GroupwiseInt:
        return 0;
    case WeightsProfile::Qwen36Nvfp4:
        return ops::gdn_input_proj_workspace_capacity_bytes(QType::NVFP4, 16384, TextConfig::hidden,
                                                            kNvfp4TextPolicy, first, last);
    case WeightsProfile::Qwen38Nvfp4:
        return ops::gdn_input_proj_workspace_capacity_bytes(
            QType::FP8_E4M3FN_ROW_BF16S, 16384, TextConfig::hidden, kFp8TextPolicy, first, last);
    }
    throw std::logic_error("invalid 27B weights profile");
}

std::size_t Variant::gdn_input_projection_snapshot_workspace_capacity_bytes(
    WeightsProfile weights_profile, qwen3_6::TextPhase, std::int32_t batch_size, std::int32_t first,
    std::int32_t last) {
    validate_token_interval(first, last);
    switch (weights_profile) {
    case WeightsProfile::Qwen36GroupwiseInt:
    case WeightsProfile::Qwen38GroupwiseInt:
        return std::max(kMinimumLeafWorkspaceBytes,
                        ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
                            TextConfig::key_dim, TextConfig::key_dim, TextConfig::value_dim,
                            batch_size, first, last));
    case WeightsProfile::Qwen36Nvfp4:
        return std::max(kMinimumLeafWorkspaceBytes,
                        ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
                            QType::NVFP4, 16384, TextConfig::hidden, kNvfp4TextPolicy, batch_size,
                            first, last));
    case WeightsProfile::Qwen38Nvfp4:
        return std::max(kMinimumLeafWorkspaceBytes,
                        ops::gdn_input_proj_conv_snapshot_workspace_capacity_bytes(
                            QType::FP8_E4M3FN_ROW_BF16S, 16384, TextConfig::hidden, kFp8TextPolicy,
                            batch_size, first, last));
    }
    throw std::logic_error("invalid 27B weights profile");
}

std::size_t Variant::gdn_input_projection_record_workspace_capacity_bytes(
    WeightsProfile weights_profile, qwen3_6::TextPhase, std::int32_t batch_size, std::int32_t first,
    std::int32_t last) {
    validate_token_interval(first, last);
    switch (weights_profile) {
    case WeightsProfile::Qwen36GroupwiseInt:
    case WeightsProfile::Qwen38GroupwiseInt:
        return std::max(kMinimumLeafWorkspaceBytes,
                        ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
                            TextConfig::key_dim, TextConfig::key_dim, TextConfig::value_dim,
                            batch_size, first, last));
    case WeightsProfile::Qwen36Nvfp4:
        return std::max(kMinimumLeafWorkspaceBytes,
                        ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
                            QType::NVFP4, 16384, TextConfig::hidden, kNvfp4TextPolicy, batch_size,
                            first, last));
    case WeightsProfile::Qwen38Nvfp4:
        return std::max(kMinimumLeafWorkspaceBytes,
                        ops::gdn_input_proj_conv_record_workspace_capacity_bytes(
                            QType::FP8_E4M3FN_ROW_BF16S, 16384, TextConfig::hidden, kFp8TextPolicy,
                            batch_size, first, last));
    }
    throw std::logic_error("invalid 27B weights profile");
}

std::size_t Variant::gdn_output_projection_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                                    qwen3_6::TextPhase,
                                                                    std::int32_t first,
                                                                    std::int32_t last) {
    validate_token_interval(first, last);
    switch (weights_profile) {
    case WeightsProfile::Qwen36GroupwiseInt:
    case WeightsProfile::Qwen38GroupwiseInt:
        return ops::linear_add_workspace_capacity_bytes(QType::Q5G64_F16S, TextConfig::hidden,
                                                        TextConfig::value_dim,
                                                        ops::LinearPolicy::A16Only, first, last);
    case WeightsProfile::Qwen36Nvfp4:
        return ops::linear_add_workspace_capacity_bytes(
            QType::NVFP4, TextConfig::hidden, TextConfig::value_dim, kNvfp4TextPolicy, first, last);
    case WeightsProfile::Qwen38Nvfp4:
        return ops::linear_add_workspace_capacity_bytes(QType::FP8_E4M3FN_ROW_BF16S,
                                                        TextConfig::hidden, TextConfig::value_dim,
                                                        kFp8TextPolicy, first, last);
    }
    throw std::logic_error("invalid 27B weights profile");
}

std::size_t Variant::gdn_norm_control_projection_workspace_capacity_bytes(std::int32_t first,
                                                                          std::int32_t last) {
    return ops::gdn_norm_gating_proj_workspace_capacity_bytes(TextConfig::gdn_value_heads,
                                                              TextConfig::hidden, first, last);
}

std::size_t Variant::post_mixer_workspace_capacity_bytes(WeightsProfile weights_profile,
                                                         qwen3_6::TextPhase, std::int32_t first,
                                                         std::int32_t last) {
    validate_token_interval(first, last);
    switch (weights_profile) {
    case WeightsProfile::Qwen36GroupwiseInt:
    case WeightsProfile::Qwen38GroupwiseInt:
        return post_mixer_workspace_bytes(QType::Q4G64_F16S, QType::Q5G64_F16S,
                                          ops::LinearPolicy::A16Only, first, last);
    case WeightsProfile::Qwen36Nvfp4:
        return post_mixer_workspace_bytes(QType::NVFP4, QType::NVFP4, kNvfp4TextPolicy, first,
                                          last);
    case WeightsProfile::Qwen38Nvfp4: {
        const std::size_t nvfp4 =
            post_mixer_workspace_bytes(QType::NVFP4, QType::NVFP4, kNvfp4TextPolicy, first, last);
        const std::size_t fp8 = post_mixer_workspace_bytes(
            QType::FP8_E4M3FN_ROW_BF16S, QType::FP8_E4M3FN_ROW_BF16S, kFp8TextPolicy, first, last);
        return std::max(nvfp4, fp8);
    }
    }
    throw std::invalid_argument("qwen3_6_27b: invalid weights profile");
}

std::size_t Variant::mtp_post_mixer_workspace_capacity_bytes(std::int32_t first,
                                                             std::int32_t last) {
    validate_token_interval(first, last);
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {TextConfig::mtp_mlp_gate_up_rows, last});
    (void)layout.alloc(DType::BF16, {TextConfig::intermediate, last});
    (void)layout.alloc(DType::BF16, {TextConfig::hidden, last});
    return layout.peak_bytes(1);
}

}
