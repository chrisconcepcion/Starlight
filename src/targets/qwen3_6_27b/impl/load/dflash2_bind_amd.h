#pragma once

#ifndef CUDA_CHECK
#define CUDA_CHECK STARLIGHT_GPU_CHECK
#endif
#include "core/arena.h"
#include "core/device.h"
#include "targets/qwen3_6_27b/impl/load/bindings.h"
#include "ops/dflash2/dflash2_block.cuh"
#include "ops/dflash2/dflash2_conv_layout.h"
#include "ops/linear/iq/iq_format.h"
#include "targets/qwen3_6_27b/impl/load/dflash2_sidecar.h"

#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <cstdio>
#include <string>

namespace starlight::targets::qwen3_6_27b::detail {

[[nodiscard]] inline void* dflash2_upload_row(DeviceArena& arena, const DFlash2Sidecar& sidecar,
                                              const std::string& name) {
    const auto span = sidecar.blob(name);
    auto dev        = arena.alloc_bytes(span.size(), 256);
    CUDA_CHECK(cudaMemcpy(dev.data, span.data(), span.size(), cudaMemcpyHostToDevice));
    return dev.data;
}

[[nodiscard]] inline Tensor dflash2_bind_conv_base(DFlash2Sidecar& sidecar, DeviceArena& arena,
                                                   const std::string& name) {
    constexpr int C = DFlash2Config::hidden;
    constexpr int K = DFlash2Config::conv_kernel_size;
    constexpr int S = starlight::ops::dflash2::kConvSides;
    const auto span = sidecar.blob(name);
    if (span.size() != static_cast<std::size_t>(C) * K * S * sizeof(__nv_bfloat16)) {
        throw std::runtime_error("DFlash2 bind: conv base '" + name + "' is " +
                                 std::to_string(span.size()) + " B, expected " +
                                 std::to_string(C * K * S * 2) + " B of bf16");
    }
    std::vector<std::uint16_t> dst(static_cast<std::size_t>(C) * K * S);
    starlight::ops::dflash2::dflash2_transpose_conv_base(
        reinterpret_cast<const std::uint16_t*>(span.data()), dst.data(), C, K, S);
    auto dev = arena.alloc_bytes(dst.size() * sizeof(std::uint16_t), 256);
    CUDA_CHECK(cudaMemcpy(dev.data, dst.data(), dst.size() * sizeof(std::uint16_t),
                          cudaMemcpyHostToDevice));
    Tensor t;
    t.data  = dev.data;
    t.dtype = DType::BF16;
    t.ne[0] = S; t.ne[1] = K; t.ne[2] = C; t.ne[3] = 1;
    t.nb[0] = sizeof(__nv_bfloat16);
    for (std::size_t i = 1; i < 4; ++i) { t.nb[i] = t.nb[i - 1] * t.ne[i - 1]; }
    return dflash2_require_bf16(t, name);
}

inline void bind_dflash2_modelview(DFlash2Sidecar& sidecar, RuntimeModelView& model,
                                   DeviceArena& arena) {
    using namespace starlight::targets::qwen3_6;
    if (model.dflash2.has_value()) {
        throw std::runtime_error("DFlash2 bind: model.dflash2 already emplaced");
    }
    if (!DFlash2Config::supported) {
        throw std::runtime_error("DFlash2 bind: target config says unsupported");
    }
    sidecar.require_vocab_space(model.vocab_domain.rows);
    auto& d2 = model.dflash2.emplace();

    d2.enc_output_norm = dflash2_require_bf16(
        sidecar.host_tensor("enc.output_norm.weight",
                            dflash2_upload_row(arena, sidecar, "enc.output_norm.weight")),
        "enc.output_norm.weight");
    d2.fc              = sidecar.host_weight("fc.weight", dflash2_upload_row(arena, sidecar, "fc.weight"));
    d2.output_norm     = dflash2_require_bf16(
        sidecar.host_tensor("output_norm.weight",
                            dflash2_upload_row(arena, sidecar, "output_norm.weight")),
        "output_norm.weight");
    d2.selector_hidden = sidecar.host_weight("selector_hidden.weight",
                                             dflash2_upload_row(arena, sidecar, "selector_hidden.weight"));
    d2.selector_predecessor =
        sidecar.host_weight("selector_predecessor.weight",
                            dflash2_upload_row(arena, sidecar, "selector_predecessor.weight"));
    d2.selector_successor = sidecar.host_weight("selector_successor.weight",
                                                dflash2_upload_row(arena, sidecar, "selector_successor.weight"));

    for (int blk = 0; blk < DFlash2Config::block_count; ++blk) {
        const std::string p = "blk." + std::to_string(blk) + ".";
        auto& b             = d2.blocks[static_cast<std::size_t>(blk)];
        auto w              = [&](const char* suffix) -> Weight {
            const std::string n = p + suffix;
            return sidecar.host_weight(n, dflash2_upload_row(arena, sidecar, n));
        };
        auto t = [&](const char* suffix) -> Tensor {
            const std::string n = p + suffix;
            return dflash2_require_bf16(sidecar.host_tensor(n, dflash2_upload_row(arena, sidecar, n)), n);
        };
        b.attn_norm      = t("attn_norm.weight");
        b.attn_q         = w("attn_q.weight");
        b.attn_k         = w("attn_k.weight");
        b.attn_v         = w("attn_v.weight");
        b.attn_output    = w("attn_output.weight");
        b.attn_q_norm    = t("attn_q_norm.weight");
        b.attn_k_norm    = t("attn_k_norm.weight");
        b.attn_conv_base = dflash2_bind_conv_base(sidecar, arena, p + "attn_conv_base");
        b.attn_conv_proj = w("attn_conv_proj.weight");
        b.ffn_norm       = t("ffn_norm.weight");
        b.ffn_gate       = w("ffn_gate.weight");
        b.ffn_up         = w("ffn_up.weight");
        b.ffn_down       = w("ffn_down.weight");
        b.ffn_conv_base  = dflash2_bind_conv_base(sidecar, arena, p + "ffn_conv_base");
        b.ffn_conv_proj  = w("ffn_conv_proj.weight");
    }

    if (sidecar.has_iq_rows()) { starlight::ops::detail::iq_prewarm(); }

    for (const auto& b : d2.blocks) {
        if (!b.attn_q.payload || !b.ffn_gate.payload || !b.attn_conv_proj.payload) {
            throw std::runtime_error("DFlash2 bind: block weight payload null");
        }
    }
    if (!d2.fc.payload || !d2.selector_hidden.payload) {
        throw std::runtime_error("DFlash2 bind: global weight payload null");
    }
    std::printf("dflash2 bound: %d blocks, fc n=%d k=%d, selector codebooks rank %d\n",
                DFlash2Config::block_count, d2.fc.n, d2.fc.k, DFlash2Config::selector_rank);
    std::fflush(stdout);
}

}
