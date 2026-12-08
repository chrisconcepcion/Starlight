#include "runtime/tp2/dflash2_context_append.cuh"
#include "runtime/tp2/tp2_staging_recipe.h"

#include <cstdlib>
#include <cstdio>

#include "core/device.h"
#include "starlight/ops/linear.h"
#include "starlight/ops/rmsnorm.h"
#include "starlight/ops/rope.h"
#include "core/tensor.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <stdexcept>

namespace starlight::runtime::tp2 {

namespace d2 = starlight::ops::dflash2;

void dflash2_context_append(const DFlash2ContextAppendInputs& in) {
    const char* pd = getenv("STARLIGHT_DFLASH2_POOLDUMP");
    const bool want_dump = pd != nullptr;
    static thread_local int dump_seq = 0;
    using namespace starlight;
    using D2Cfg = targets::qwen3_6_27b::detail::DFlash2Config;
    if (in.committed_cols <= 0 || in.lanes < 1 || in.lanes > d2::kDFlash2MaxLanes) {
        throw std::invalid_argument("dflash2_context_append: bad cols/lanes envelope");
    }
    if (in.committed_cols % in.lanes != 0) {
        throw std::invalid_argument("dflash2_context_append: committed_cols " +
                                    std::to_string(in.committed_cols) +
                                    " not divisible by lanes");
    }
    if (const int tl = in.committed_cols / in.lanes; tl < 1 || tl > d2::kDFlash2Window) {
        throw std::invalid_argument("dflash2_context_append: per-lane width " +
                                    std::to_string(tl) + " outside [1," +
                                    std::to_string(d2::kDFlash2Window) + "]");
    }
    if (in.fused.ne[0] != D2Cfg::hidden) {
        throw std::invalid_argument("dflash2_context_append: fused channel dim != hidden");
    }
    const int Tc = in.committed_cols;
    constexpr int kKVRows = D2Cfg::heads_kv * D2Cfg::head_dim;
    static_assert(kKVRows==kTp2DFlashKVRows && D2Cfg::block_count==kTp2DFlashBlocks,
                  "DFlash append and planner shape ABI must agree");

    if (in.counts_device == nullptr) {
        throw std::invalid_argument("dflash2_context_append: null counts_device");
    }

    WorkspaceArena& st = in.staging;
    const Tp2StageProfile append_staging_profile{.hook_columns=Tc};
    for (int l = 0; l < D2Cfg::block_count; ++l) {
        auto block_scope = st.scope();
        const auto& w = in.weights.blocks[static_cast<std::size_t>(l)];
        if (!w.attn_k.payload || !w.attn_v.payload || !w.attn_k_norm.data) {
            throw std::logic_error("dflash2_context_append: block " + std::to_string(l) +
                                   " k/v weights not bound");
        }
        Tensor k_raw = tp2_stage_tensor(st,Tp2StageBuffer::append_k,append_staging_profile);
        Tensor v_raw = tp2_stage_tensor(st,Tp2StageBuffer::append_v,append_staging_profile);
        ops::linear(in.fused, w.attn_k, k_raw, in.stream);
        ops::linear(in.fused, w.attn_v, v_raw, in.stream);

        Tensor kh = k_raw.view({D2Cfg::head_dim, D2Cfg::heads_kv, Tc});
        ops::rmsnorm(kh, w.attn_k_norm, D2Cfg::rms_eps, false, kh, in.stream);

        Tensor k_view = k_raw.view({D2Cfg::head_dim, D2Cfg::heads_kv, Tc});
        Tensor pos_view;
        pos_view.dtype = DType::I32;
        pos_view.ne[0] = Tc; pos_view.ne[1] = 1; pos_view.ne[2] = 1; pos_view.ne[3] = 1;
        pos_view.nb[0] = 4; pos_view.nb[1] = 4 * Tc; pos_view.nb[2] = pos_view.nb[1];
        pos_view.nb[3] = pos_view.nb[1];
        pos_view.data = const_cast<std::int32_t*>(in.positions);
        ops::rope(pos_view, D2Cfg::rope_rotary_dim, D2Cfg::rope_freq_base, k_view, in.stream);

        if (Tc % in.lanes != 0) {
            throw std::invalid_argument("dflash2_context_append: internal width drift");
        }
        const auto& pv = in.pools[static_cast<std::size_t>(l)];
        d2::launch_block_kv_append(
            reinterpret_cast<const __nv_bfloat16*>(k_raw.data),
            reinterpret_cast<const __nv_bfloat16*>(v_raw.data),
            reinterpret_cast<__nv_bfloat16*>(pv.k.data),
            reinterpret_cast<__nv_bfloat16*>(pv.v.data), in.positions,
            static_cast<const std::int32_t*>(in.counts_device), Tc / in.lanes, in.lanes,
            in.stream);

        if (want_dump && l == 0 && dump_seq < []{ const char* m = getenv("STARLIGHT_DFLASH2_POOLDUMP_MAX"); return m ? atoi(m) : 1000000; }()) {
            CUDA_CHECK(cudaStreamSynchronize(in.stream));
            const std::size_t one = static_cast<std::size_t>(D2Cfg::head_dim) *
                                    D2Cfg::heads_kv * D2Cfg::sliding_window * in.lanes;
            char name[256];
            std::snprintf(name, sizeof(name), "%s.r%d.blk0.k.%03d.bin", pd, in.rank, dump_seq);
            if (std::FILE* f = std::fopen(name, "wb")) {
                std::vector<std::uint16_t> kb(one);
                CUDA_CHECK(cudaMemcpy(kb.data(), pv.k.data, kb.size() * 2,
                                      cudaMemcpyDeviceToHost));
                std::fwrite(kb.data(), 2, kb.size(), f);
                std::fclose(f);
            }
            std::snprintf(name, sizeof(name), "%s.r%d.blk0.v.%03d.bin", pd, in.rank, dump_seq);
            if (std::FILE* f = std::fopen(name, "wb")) {
                std::vector<std::uint16_t> vb(one);
                CUDA_CHECK(cudaMemcpy(vb.data(), pv.v.data, vb.size() * 2,
                                      cudaMemcpyDeviceToHost));
                std::fwrite(vb.data(), 2, vb.size(), f);
                std::fclose(f);
            }
            ++dump_seq;
        }
    }
    if (want_dump) { CUDA_CHECK(cudaStreamSynchronize(in.stream)); }
}

}
