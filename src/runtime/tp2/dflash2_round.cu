#include "runtime/tp2/dflash2_round.h"
#include "runtime/tp2/tp2_staging_recipe.h"
#include "runtime/tp2/d2_xdump.h"

#include "core/cyclic_kv_cache.h"
#include "core/device.h"
#include "ops/dflash2/dflash2_conv_layout.h"
#include "starlight/ops/embedding.h"
#include "starlight/ops/kv_cache_append_prefix.h"
#include "starlight/ops/linear.h"
#include "starlight/ops/residual_add.h"
#include "starlight/ops/rmsnorm.h"
#include "starlight/ops/rope.h"
#include "starlight/ops/silu_mul.h"
#include "starlight/ops/speculative_round.h"

#include <cuda_bf16.h>
#include <filesystem>
#include <system_error>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace starlight::runtime::tp2 {

namespace {

using targets::qwen3_6_27b::detail::DFlash2Config;
namespace d2 = starlight::ops::dflash2;

constexpr int kHidden  = DFlash2Config::hidden;
constexpr int kBlocks  = DFlash2Config::block_count;
constexpr int kBlockP  = DFlash2Config::block_size;
constexpr int kConvK   = DFlash2Config::conv_kernel_size;
constexpr int kConvG   = DFlash2Config::conv_group_size;
constexpr int kGroups  = kHidden / kConvG;
constexpr int kConvRows = d2::kConvSides * kConvK * kGroups;
constexpr int kHQ       = DFlash2Config::heads_q;
constexpr int kHKV      = DFlash2Config::heads_kv;
constexpr int kHD       = DFlash2Config::head_dim;
constexpr int kQRows    = kHQ * kHD;
constexpr int kKVRows   = kHKV * kHD;
constexpr int kFFN      = DFlash2Config::ffn;
constexpr int kRank     = DFlash2Config::selector_rank;
constexpr int kTopK     = d2::kTopK;
static_assert(kBlockP==kTp2DFlashBlock && kBlocks==kTp2DFlashBlocks && kRank==kTp2SelectorRank && kKVRows==kTp2DFlashKVRows,
              "DFlash live and dry-run shape ABI must change together");
static_assert(kTopK == starlight::ops::kSpeculativeProposalWidth,
              "a stochastic proposal row is one lattice column's candidate list: DFlash2SelectResult::q_ids/q_probs rows and the accept op's "
              "SpeculativeProposal rows must have the same width, or every row after the first is misaligned (and the scheme silently inexact)");
constexpr int kRowUsed  = kTopK + kTopK * kTopK;
constexpr float kScale  = 0.08838834764831844055F;

[[noreturn]] void fail(const std::string& what) { throw std::invalid_argument("dflash2 round: " + what); }

template <class T>
[[nodiscard]] Tensor slice_col(const Tensor& src, int rows, int col, int out_rows) {
    if (!src.is_contiguous()) { fail("column slice on a non-contiguous tensor"); }
    if (src.ne[0] != rows) { fail("slice rows " + std::to_string(src.ne[0]) + " != " + std::to_string(rows)); }
    if (col < 0 || col >= src.ne[2] * src.ne[1]) { fail("slice column out of range"); }
    Tensor t;
    t.dtype = src.dtype;
    t.ne[0] = out_rows; t.ne[1] = 1; t.ne[2] = 1; t.ne[3] = 1;
    t.nb[0] = src.nb[0];
    t.nb[1] = src.nb[0] * out_rows;
    t.nb[2] = t.nb[1]; t.nb[3] = t.nb[1];
    t.data  = static_cast<std::byte*>(src.data) + static_cast<std::size_t>(col) * rows * sizeof(T);
    return t;
}

}

void dflash2_block_stack(const DFlash2BlockStackInputs& in, Tensor& out_final) {
    const int lanes = in.lanes;
    if (lanes < 1 || lanes > d2::kDFlash2MaxLanes) {
        fail("lanes " + std::to_string(lanes) + " outside [1," +
             std::to_string(d2::kDFlash2MaxLanes) + "] (§22.15(b))");
    }
    if (in.pools == nullptr) { fail("no drafter KV pool views"); }
    const int cols = kBlockP * lanes;

    Tensor block_in = in.staging.alloc(DType::BF16, {kHidden, cols});
    d2::launch_block_input_assemble(
        reinterpret_cast<const __nv_bfloat16*>(in.anchor_embedding.data),
        reinterpret_cast<const __nv_bfloat16*>(in.mask_embedding.data),
        reinterpret_cast<__nv_bfloat16*>(block_in.data), kHidden, lanes, kBlockP,
        in.stream);

    Tensor h = in.staging.alloc(DType::BF16, {kHidden, cols});
    Tensor proj = in.staging.alloc(DType::BF16, {kConvRows, cols});
    Tensor c_in = in.staging.alloc(DType::BF16, {kHidden, cols});
    Tensor qkv_q = in.staging.alloc(DType::BF16, {kQRows, cols});
    Tensor qkv_k = in.staging.alloc(DType::BF16, {kKVRows, cols});
    Tensor qkv_v = in.staging.alloc(DType::BF16, {kKVRows, cols});
    Tensor attn_out = in.staging.alloc(DType::BF16, {kQRows, cols});
    Tensor o = in.staging.alloc(DType::BF16, {kHidden, cols});
    Tensor c_out = in.staging.alloc(DType::BF16, {kHidden, cols});
    Tensor gate = in.staging.alloc(DType::BF16, {kFFN, cols});
    Tensor up = in.staging.alloc(DType::BF16, {kFFN, cols});
    Tensor act = in.staging.alloc(DType::BF16, {kFFN, cols});
    Tensor dn = in.staging.alloc(DType::BF16, {kHidden, cols});
    Tensor qn = in.staging.alloc(DType::BF16, {kHD, kHQ, cols});
    Tensor kn = in.staging.alloc(DType::BF16, {kHD, kHKV, cols});
    Tensor a = in.staging.alloc(DType::BF16, {kHD, kHQ, cols});

    Tensor pos_view;
    pos_view.dtype = DType::I32;
    pos_view.ne[0] = cols; pos_view.ne[1] = 1; pos_view.ne[2] = 1; pos_view.ne[3] = 1;
    pos_view.nb[0] = 4; pos_view.nb[1] = 4 * cols; pos_view.nb[2] = pos_view.nb[1];
    pos_view.nb[3] = pos_view.nb[1];
    pos_view.data = const_cast<std::int32_t*>(in.positions);

    Tensor x = block_in;

    for (int l = 0; l < kBlocks; ++l) {
        const auto& w = in.weights.blocks[static_cast<std::size_t>(l)];
        if (!w.attn_conv_base.data || !w.attn_q.payload || !w.ffn_down.payload) {
            fail("block " + std::to_string(l) + " weights not bound (2b-i did not run)");
        }

        static int b_trace = 0;
        const bool trace_b0 = (l == 0 && b_trace++ < 2);
        auto t_step = std::chrono::steady_clock::now();
        auto sync_time = [&](const char*) {};

        ops::rmsnorm(x, w.attn_norm, DFlash2Config::rms_eps, false, h, in.stream);
        sync_time("attn_norm");
        ops::linear(h, w.attn_conv_proj, proj, in.stream);
        sync_time("attn_conv_proj");
        auto* hp = reinterpret_cast<const __nv_bfloat16*>(h.data);
        auto* cp = reinterpret_cast<__nv_bfloat16*>(c_in.data);
        d2::launch_conv(hp, reinterpret_cast<const __nv_bfloat16*>(w.attn_conv_base.data),
                             reinterpret_cast<const __nv_bfloat16*>(proj.data), cp, kHidden, cols,
                             kGroups, kConvK, kConvG, 0, kBlockP, in.stream);
        sync_time("attn_conv_in");
        ops::linear(c_in, w.attn_q, qkv_q, in.stream);
        ops::linear(c_in, w.attn_k, qkv_k, in.stream);
        ops::linear(c_in, w.attn_v, qkv_v, in.stream);
        sync_time("attn_qkv");

        Tensor qh = qkv_q.view({kHD, kHQ, cols});
        Tensor kh = qkv_k.view({kHD, kHKV, cols});
        Tensor vh = qkv_v.view({kHD, kHKV, cols});
        ops::rmsnorm(qh, w.attn_q_norm, DFlash2Config::rms_eps, false, qn, in.stream);
        ops::rmsnorm(kh, w.attn_k_norm, DFlash2Config::rms_eps, false, kn, in.stream);

        ops::rope(pos_view, DFlash2Config::rope_rotary_dim, DFlash2Config::rope_freq_base, qn, kn,
                  in.stream);
        sync_time("attn_rope");

        const DFlash2PoolView& pv = in.pools[l];
        if (pv.capacity != d2::kDFlash2Window) {
            fail("pool " + std::to_string(l) + " capacity " + std::to_string(pv.capacity) +
                 " != the kernel's compile-time window " + std::to_string(d2::kDFlash2Window));
        }
        if (pv.num_kv_heads != kHKV || pv.head_dim != kHD) {
            fail("pool " + std::to_string(l) + " head geometry disagrees with the config");
        }
        std::int32_t* admit = nullptr;
        d2::launch_block_attention(
            reinterpret_cast<const __nv_bfloat16*>(qn.data),
            reinterpret_cast<const __nv_bfloat16*>(kn.data),
            reinterpret_cast<const __nv_bfloat16*>(vh.data),
            reinterpret_cast<const __nv_bfloat16*>(pv.k.data),
            reinterpret_cast<const __nv_bfloat16*>(pv.v.data), in.positions, in.hist_lo,
            in.hist_hi, kScale, reinterpret_cast<__nv_bfloat16*>(a.data), kBlockP, lanes,
            in.stream, admit);
        sync_time("block_attn");

        ops::linear(a.view({kQRows, cols}), w.attn_output, o, in.stream);
        sync_time("attn_out_linear");
        d2::launch_conv(reinterpret_cast<const __nv_bfloat16*>(o.data),
                             reinterpret_cast<const __nv_bfloat16*>(w.attn_conv_base.data),
                             reinterpret_cast<const __nv_bfloat16*>(proj.data),
                             reinterpret_cast<__nv_bfloat16*>(x.data), kHidden, cols, kGroups,
                             kConvK, kConvG, 1, kBlockP, in.stream,
                             reinterpret_cast<const __nv_bfloat16*>(x.data));
        sync_time("attn_conv_out");

        ops::rmsnorm(x, w.ffn_norm, DFlash2Config::rms_eps, false, h, in.stream);
        ops::linear(h, w.ffn_conv_proj, proj, in.stream);
        sync_time("ffn_conv_proj");
        d2::launch_conv(hp = reinterpret_cast<const __nv_bfloat16*>(h.data),
                             reinterpret_cast<const __nv_bfloat16*>(w.ffn_conv_base.data),
                             reinterpret_cast<const __nv_bfloat16*>(proj.data), cp, kHidden, cols,
                             kGroups, kConvK, kConvG, 0, kBlockP, in.stream);
        ops::linear(c_in, w.ffn_gate, gate, in.stream);
        ops::linear(c_in, w.ffn_up, up, in.stream);
        sync_time("ffn_gate_up");
        ops::silu_mul(gate, up, act, in.stream);
        ops::linear(act, w.ffn_down, dn, in.stream);
        sync_time("ffn_down");
        d2::launch_conv(reinterpret_cast<const __nv_bfloat16*>(dn.data),
                             reinterpret_cast<const __nv_bfloat16*>(w.ffn_conv_base.data),
                             reinterpret_cast<const __nv_bfloat16*>(proj.data),
                             reinterpret_cast<__nv_bfloat16*>(x.data), kHidden, cols, kGroups,
                             kConvK, kConvG, 1, kBlockP, in.stream,
                             reinterpret_cast<const __nv_bfloat16*>(x.data));
        sync_time("ffn_conv_out");
    }

    out_final = in.staging.alloc(DType::BF16, {kHidden, cols});
    ops::rmsnorm(x, in.weights.output_norm, DFlash2Config::rms_eps, false, out_final, in.stream);
}

namespace {
void dflash2_build_lattice(const DFlash2SelectInputs& in, int lanes, int cols,
                           Tensor& cand_ids, Tensor& gate, Tensor& scores) {
    if (lanes < 1 || lanes > d2::kDFlash2MaxLanes) { fail("lanes outside the envelope"); }
    if (in.max_drafts < 1 || in.max_drafts > kBlockP - 1) {
        fail("max_drafts " + std::to_string(in.max_drafts) + " outside [1," +
             std::to_string(kBlockP - 1) + "]");
    }
    if (in.direct_cand_ids.data == nullptr && in.logits.ne[0] < kTopK) {
        fail("logit domain smaller than top_k");
    }

    const Tp2StageProfile selector_profile{.selector_columns=cols};
    static_assert(kTopK == 16);
    Tensor unary;
    if (in.direct_cand_ids.data != nullptr && in.direct_unary.data != nullptr) {
        cand_ids = in.direct_cand_ids;
        unary    = in.direct_unary;
    } else {
        cand_ids = tp2_stage_tensor(in.staging,Tp2StageBuffer::selector_ids,selector_profile);
        unary    = tp2_stage_tensor(in.staging,Tp2StageBuffer::selector_unary,selector_profile);
        const int topk_v = static_cast<int>(in.logits.ne[0]);
        const std::size_t topk_ws_bytes = d2::top_candidates_workspace_capacity_bytes(topk_v, cols);
        void* topk_ws = tp2_selector_workspace(in.staging,topk_ws_bytes).data;
        d2::launch_top_candidates(reinterpret_cast<const __nv_bfloat16*>(in.logits.data),
                                       static_cast<std::int32_t*>(cand_ids.data),
                                       reinterpret_cast<__nv_bfloat16*>(unary.data),
                                       topk_v, cols, in.stream, topk_ws, topk_ws_bytes);
    }

    gate = tp2_stage_tensor(in.staging,Tp2StageBuffer::selector_gate,selector_profile);
    ops::linear(in.final_norm, in.weights.selector_hidden, gate, in.stream);

    scores = tp2_stage_tensor(in.staging,Tp2StageBuffer::selector_scores,selector_profile);

    Tensor next_rows = tp2_stage_tensor(in.staging,Tp2StageBuffer::selector_next,selector_profile);
    Tensor prev_rows = tp2_stage_tensor(in.staging,Tp2StageBuffer::selector_prev,selector_profile);
    Tensor prev_one = tp2_stage_tensor(in.staging,Tp2StageBuffer::selector_one,selector_profile);
    for (int col = 0; col < cols; ++col) {
        const int block = col / kBlockP;
        const int pos = col % kBlockP;
        if (pos == 0) { continue; }
        Tensor ids_c = slice_col<std::int32_t>(cand_ids, kTopK, col, kTopK);
        ops::embedding(ids_c, in.weights.selector_successor, next_rows, in.stream);
        if (pos == 1) {
            Tensor anchor_one;
            anchor_one.dtype = DType::I32;
            anchor_one.ne[0] = 1; anchor_one.ne[1] = 1; anchor_one.ne[2] = 1; anchor_one.ne[3] = 1;
            anchor_one.nb[0] = 4; anchor_one.nb[1] = 4; anchor_one.nb[2] = 4; anchor_one.nb[3] = 4;
            anchor_one.data = const_cast<std::int32_t*>(in.anchors) + block;
            ops::embedding(anchor_one, in.weights.selector_predecessor, prev_one, in.stream);
            d2::launch_edge_scores(
                reinterpret_cast<const __nv_bfloat16*>(next_rows.data),
                reinterpret_cast<const __nv_bfloat16*>(prev_one.data),
#if defined(__HIP__)
                reinterpret_cast<const __nv_bfloat16*>(static_cast<const std::uint8_t*>(gate.data) + col * kRank * 2),
                reinterpret_cast<const __nv_bfloat16*>(static_cast<const std::uint8_t*>(unary.data) + col * kTopK * 2),
                reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(scores.data) + col * kTopK * kTopK * 2), kTopK, 1,
#else
                reinterpret_cast<const __nv_bfloat16*>(gate.data + col * kRank * 2),
                reinterpret_cast<const __nv_bfloat16*>(unary.data + col * kTopK * 2),
                reinterpret_cast<__nv_bfloat16*>(scores.data + col * kTopK * kTopK * 2), kTopK, 1,
#endif
                kRank, in.stream);
            d2::launch_repeat_single_pred(
#if defined(__HIP__)
                reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(scores.data) + col * kTopK * kTopK * 2),
#else
                reinterpret_cast<__nv_bfloat16*>(scores.data + col * kTopK * kTopK * 2),
#endif
                static_cast<std::size_t>(kTopK) * kTopK, kTopK, in.stream);
        } else {
            Tensor prev_ids = slice_col<std::int32_t>(cand_ids, kTopK, col - 1, kTopK);
            ops::embedding(prev_ids, in.weights.selector_predecessor, prev_rows, in.stream);
            d2::launch_edge_scores(
                reinterpret_cast<const __nv_bfloat16*>(next_rows.data),
                reinterpret_cast<const __nv_bfloat16*>(prev_rows.data),
#if defined(__HIP__)
                reinterpret_cast<const __nv_bfloat16*>(static_cast<const std::uint8_t*>(gate.data) + col * kRank * 2),
                reinterpret_cast<const __nv_bfloat16*>(static_cast<const std::uint8_t*>(unary.data) + col * kTopK * 2),
                reinterpret_cast<__nv_bfloat16*>(static_cast<std::uint8_t*>(scores.data) + col * kTopK * kTopK * 2), kTopK,
#else
                reinterpret_cast<const __nv_bfloat16*>(gate.data + col * kRank * 2),
                reinterpret_cast<const __nv_bfloat16*>(unary.data + col * kTopK * 2),
                reinterpret_cast<__nv_bfloat16*>(scores.data + col * kTopK * kTopK * 2), kTopK,
#endif
                kTopK, kRank, in.stream);
        }
    }
}
}

bool dflash2_select_candidates(const DFlash2SelectInputs& in, DFlash2SelectResult& out) {
    const int lanes = in.lanes;
    const int cols = kBlockP * lanes;
    auto staging_scope = in.staging.scope();
    Tensor cand_ids, gate, scores;
    dflash2_build_lattice(in, lanes, cols, cand_ids, gate, scores);

    static thread_local int d2_sel_seq = 0;
    if (const char* sd = getenv("STARLIGHT_DFLASH2_SELDUMP"); sd != nullptr && d2_sel_seq++ == 0) {
        const std::size_t cols_ = static_cast<std::size_t>(cols);
        std::vector<std::uint16_t> gbuf(kRank * cols_), sbuf(kTopK * kTopK * cols_);
        CUDA_CHECK(cudaMemcpyAsync(gbuf.data(), gate.data, gbuf.size() * 2,
                                   cudaMemcpyDeviceToHost, in.stream));
        CUDA_CHECK(cudaMemcpyAsync(sbuf.data(), scores.data, sbuf.size() * 2,
                                   cudaMemcpyDeviceToHost, in.stream));
        CUDA_CHECK(cudaStreamSynchronize(in.stream));
        for (const auto& [tag, buf] : std::initializer_list<std::pair<const char*, std::vector<std::uint16_t>*>>{
                 {"gate", &gbuf}, {"scores", &sbuf}}) {
            const std::string fp = std::string(sd) + ".r" + std::to_string(in.rank) + "." + tag;
            if (std::FILE* f = std::fopen(fp.c_str(), "wb")) {
                std::fwrite(buf->data(), 2, buf->size(), f);
                std::fclose(f);
            }
        }
    }

    const std::size_t ids_bytes = static_cast<std::size_t>(kTopK) * cols * 4;
    const std::size_t sc_bytes = static_cast<std::size_t>(kTopK) * kTopK * cols * 2;

    struct PinnedWalkBufs {
        std::int32_t* ids = nullptr;
        std::int16_t* sc  = nullptr;
        std::size_t max_cols = 0;
        PinnedWalkBufs() = default;
        void ensure(std::size_t c) {
            if (c > max_cols) {
                if (ids) { CUDA_CHECK(cudaFreeHost(ids)); }
                if (sc)  { CUDA_CHECK(cudaFreeHost(sc)); }
                CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&ids),
                                         kTopK * c * sizeof(std::int32_t),
                                         cudaHostAllocDefault));
                CUDA_CHECK(cudaHostAlloc(reinterpret_cast<void**>(&sc),
                                         kTopK * kTopK * c * sizeof(std::int16_t),
                                         cudaHostAllocDefault));
                max_cols = c;
            }
        }
        ~PinnedWalkBufs() {
            if (ids) { cudaFreeHost(ids); }
            if (sc)  { cudaFreeHost(sc); }
        }
    };
    static thread_local PinnedWalkBufs s_pinned_walk;
    s_pinned_walk.ensure(static_cast<std::size_t>(cols));

    CUDA_CHECK(cudaMemcpyAsync(s_pinned_walk.ids, cand_ids.data, ids_bytes,
                               cudaMemcpyDeviceToHost, in.stream));
    CUDA_CHECK(cudaMemcpyAsync(s_pinned_walk.sc, scores.data, sc_bytes,
                               cudaMemcpyDeviceToHost, in.stream));
    CUDA_CHECK(cudaStreamSynchronize(in.stream));

    if (starlight::d2x::on()) {
        static thread_local int s_lat_seq = 0;
        const std::string tag = std::to_string(s_lat_seq++);
        starlight::d2x::write_bytes("lat_" + tag + "_ids.i32", s_pinned_walk.ids, ids_bytes);
        starlight::d2x::write_bytes("lat_" + tag + "_scores.bf16", s_pinned_walk.sc, sc_bytes);
    }

    out.drafts.assign(static_cast<std::size_t>(lanes) * in.max_drafts, 0);
    out.per_lane.assign(static_cast<std::size_t>(lanes), 0);
    out.candidate_ids.assign(s_pinned_walk.ids, s_pinned_walk.ids + kTopK * cols);

    const auto lane_sample = [&in](int b) -> DFlash2LaneSample {
        if (in.lane_samples != nullptr) { return in.lane_samples[b]; }
        return DFlash2LaneSample{in.sample_tau, in.sample_top_p, in.sample_seed, in.sample_pos_base, in.sample_round_key};
    };
    bool stochastic = false;
    for (int b = 0; b < lanes; ++b) { stochastic = stochastic || lane_sample(b).tau > 0.0f; }
    if (stochastic) {
        const std::size_t rows = static_cast<std::size_t>(lanes) * in.max_drafts * kTopK;
        out.q_ids.assign(rows, -1);
        out.q_probs.assign(rows, 0.0f);
    }
    for (int b = 0; b < lanes; ++b) {
        const DFlash2LaneSample sm = lane_sample(b);
        if (sm.tau > 0.0f) {
            float uniforms[kBlockP - 1];
            for (int step = 1; step < kBlockP; ++step) {
                uniforms[step - 1] = walk::host_uniform(sm.seed, sm.pos_base + step,
                                                        walk::kHostDraftPurpose,
                                                        sm.round_key);
            }
            const std::size_t row0 = static_cast<std::size_t>(b) * in.max_drafts;
            out.per_lane[static_cast<std::size_t>(b)] = walk::walk_lane_sampled(
                reinterpret_cast<const std::uint16_t*>(s_pinned_walk.sc), s_pinned_walk.ids,
                b * kBlockP, kBlockP - 1, kTopK, in.max_drafts, out.drafts.data() + row0,
                out.q_ids.data() + row0 * kTopK, out.q_probs.data() + row0 * kTopK, uniforms,
                sm.tau, sm.top_p, in.gamma, in.tau);
        } else {
            out.per_lane[static_cast<std::size_t>(b)] = walk::walk_lane(
                reinterpret_cast<const std::uint16_t*>(s_pinned_walk.sc), s_pinned_walk.ids,
                b * kBlockP, kBlockP - 1, kTopK, in.max_drafts,
                out.drafts.data() + static_cast<std::size_t>(b) * in.max_drafts,
                in.gamma, in.tau);
        }
    }

    if (const char* tr = getenv("STARLIGHT_DFLASH2_TRACE"); tr != nullptr) {
        std::string p(tr);
        if (p != "0" && p.find('/') == std::string::npos) {
            p = "results/dflash2_trace/" + p;
            std::error_code ec;
            std::filesystem::create_directories("results/dflash2_trace", ec);
        }
        for (int b = 0; b < lanes; ++b) {
            std::string f = p + ".lane" + std::to_string(b);
            if (std::FILE* g = std::fopen(f.c_str(), "w")) {
                for (int i = 1; i < kBlockP; ++i) {
                    const int col = b * kBlockP + i;
                    for (int c = 0; c < kTopK; ++c) {
                        std::fprintf(g, "pos=%d slot=%d id=%d\n", i, c,
                                     out.candidate_ids[static_cast<std::size_t>(col) * kTopK + c]);
                    }
                }
                std::fclose(g);
            }
        }
    }
    return true;
}

__global__ void dflash2_walk_kernel(const std::uint16_t* scores, const std::int32_t* ids,
                                    int block_p, int top_k, int max_drafts,
                                    std::int32_t* drafts, std::int32_t* per_lane,
                                    float gamma, float tau) {
    const int b = blockIdx.x;
    if (threadIdx.x == 0) {
        per_lane[b] = walk::walk_lane(scores, ids, b * block_p, block_p - 1, top_k,
                                      max_drafts,
                                      drafts + static_cast<std::size_t>(b) *
                                                   static_cast<std::size_t>(max_drafts),
                                      gamma, tau);
    }
}

constexpr int kD2LookupThreads = 256;

__global__ void dflash2_lookup_kernel(const std::int32_t* history,
                                      const DFlash2RoundParamsDev* params,
                                      walk::LookupTracker* tracker,
                                      std::int32_t* drafts, std::int32_t* per_lane) {
    const walk::LookupParams par   = params->lookup;
    const std::uint32_t length     = params->length;
    const std::uint32_t last_acc   = params->last_accepted;
    __shared__ int s_need;
    __shared__ int s_m[kD2LookupThreads];
    __shared__ std::uint32_t s_p[kD2LookupThreads];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        s_need = 0;
        if (length > par.min_dist + par.enter_match) {
            s_need = static_cast<int>(walk::lookup_need(par, *tracker, length, last_acc));
        } else {
            tracker->prev_used = 0;
        }
    }
    __syncthreads();
    if (s_need == 0) {
        if (tid == 0) {
            if (params->fallback_extent > 0 && per_lane[0] > params->fallback_extent) {
                per_lane[0] = params->fallback_extent;
            }
        }
        return;
    }

    int m = 0;
    std::uint32_t p = 0;
    const std::uint32_t max_p = length - (par.min_dist > 0 ? par.min_dist : 1);
    for (std::uint32_t cand = static_cast<std::uint32_t>(1 + tid); cand <= max_p;
         cand += kD2LookupThreads) {
        if (history[cand - 1] != history[length - 1]) { continue; }
        const int cm = walk::lookup_match_len(history, length, cand, par.max_match);
        if (cm >= s_need && walk::lookup_beats(cm, cand, m, p)) { m = cm; p = cand; }
    }
    s_m[tid] = m;
    s_p[tid] = p;
    __syncthreads();
    for (int stride = kD2LookupThreads / 2; stride > 0; stride >>= 1) {
        if (tid < stride &&
            walk::lookup_beats(s_m[tid + stride], s_p[tid + stride], s_m[tid], s_p[tid])) {
            s_m[tid] = s_m[tid + stride];
            s_p[tid] = s_p[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        const int clen = walk::lookup_resolve(history, length, par, *tracker,
                                              static_cast<std::uint32_t>(s_need), s_m[0],
                                              s_p[0], drafts);
        if (clen > 0) {
            per_lane[0] = clen;
        } else if (params->fallback_extent > 0 && per_lane[0] > params->fallback_extent) {
            per_lane[0] = params->fallback_extent;
        }
    }
}

__global__ void dflash2_extents_kernel(const DFlash2RoundParamsDev* params,
                                       const std::int32_t* per_lane,
                                       std::int32_t* extents,
                                       std::int32_t* valid_columns, int lanes) {
    const std::int32_t licensed = params->licensed;
    const std::int32_t fallback = params->fallback_extent;
    const int b = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (b < lanes) {
        std::int32_t e =
            per_lane[b] < licensed ? per_lane[b] : licensed;
        if (fallback > 0 && e > fallback && params->length == 0) {
            e = fallback;
        }
        extents[b]       = e;
        valid_columns[b] = e + 1;
    }
}

bool dflash2_select_device_round(const DFlash2SelectInputs& in, DFlash2DeviceSelect& out,
                                 std::int32_t* drafts_override) {
    const int lanes = in.lanes;
    const int cols = kBlockP * lanes;
    dflash2_build_lattice(in, lanes, cols, out.cand_ids, out.gate, out.scores);
    if (drafts_override != nullptr) {
        out.drafts = Tensor{};
    } else {
        out.drafts = in.staging.alloc(DType::I32, {static_cast<std::int32_t>(lanes) * in.max_drafts});
    }
    out.per_lane = in.staging.alloc(DType::I32, {static_cast<std::int32_t>(lanes)});
    std::int32_t* const drafts_ptr =
        drafts_override != nullptr ? drafts_override
                                   : static_cast<std::int32_t*>(out.drafts.data);
    dflash2_walk_kernel<<<lanes, 1, 0, in.stream>>>(
        reinterpret_cast<const std::uint16_t*>(out.scores.data),
        static_cast<const std::int32_t*>(out.cand_ids.data), kBlockP, kTopK, in.max_drafts,
        drafts_ptr, static_cast<std::int32_t*>(out.per_lane.data),
        in.gamma, in.tau);
    return true;
}

void launch_dflash2_lookup(const DFlash2LookupLaunch& in, cudaStream_t stream) {
    dflash2_lookup_kernel<<<1, kD2LookupThreads, 0, stream>>>(
        in.history, in.params, in.tracker, in.drafts, in.per_lane);
}

void launch_dflash2_extents(const DFlash2RoundParamsDev* params,
                            const std::int32_t* per_lane, std::int32_t* extents,
                            std::int32_t* valid_columns, int lanes, cudaStream_t stream) {
    dflash2_extents_kernel<<<(lanes + 63) / 64, 64, 0, stream>>>(params, per_lane, extents,
                                                                 valid_columns, lanes);
}

constexpr std::size_t kD2LookupCap = 65536;

struct DFlash2LookupRing {
    DeviceBuffer tokens{kD2LookupCap * sizeof(std::int32_t)};
    DeviceBuffer tracker{8};
    DeviceBuffer params{sizeof(DFlash2RoundParamsDev)};
    PinnedHostBuffer params_stage{sizeof(DFlash2RoundParamsDev)};
    DeviceBuffer chain_dev{sizeof(DFlash2ChainStaging)};
    PinnedHostBuffer chain_stage{sizeof(DFlash2ChainStaging)};
    std::size_t length = 0;
    std::size_t cap    = kD2LookupCap;
};

DFlash2LookupRing* dflash2_lookup_ring_acquire() {
    static DFlash2LookupRing ring;
    static const bool tracker_zeroed = [] {
        ring.tracker.fill(0);
        return true;
    }();
    (void)tracker_zeroed;
    return &ring;
}

void dflash2_lookup_ring_reset(DFlash2LookupRing* ring, cudaStream_t stream) {
    if (ring == nullptr) { return; }
    ring->length = 0;
    CUDA_CHECK(cudaMemsetAsync(ring->tracker.p, 0, sizeof(walk::LookupTracker), stream));
}

void dflash2_lookup_ring_mirror(DFlash2LookupRing* ring, const std::int32_t* host_tokens,
                                std::size_t length, cudaStream_t stream) {
    if (ring == nullptr || length == 0) { return; }
    if (length < ring->length) {
        ring->length = 0;
        CUDA_CHECK(cudaMemsetAsync(ring->tracker.p, 0, sizeof(walk::LookupTracker), stream));
    }
    if (length > ring->cap) {
        std::size_t next = ring->cap != 0 ? ring->cap : 4096;
        while (next < length) { next *= 2; }
        ring->tokens = DeviceBuffer{};
        ring->tokens = DeviceBuffer(next * sizeof(std::int32_t));
        ring->cap    = next;
        ring->length = 0;
        CUDA_CHECK(cudaMemsetAsync(ring->tracker.p, 0, sizeof(walk::LookupTracker), stream));
    }
    if (length > ring->length) {
        const std::size_t byte_off = ring->length * sizeof(std::int32_t);
        CUDA_CHECK(cudaMemcpyAsync(static_cast<std::uint8_t*>(ring->tokens.p) + byte_off,
                                   host_tokens + ring->length,
                                   (length - ring->length) * sizeof(std::int32_t),
                                   cudaMemcpyHostToDevice, stream));
        ring->length = length;
    }
}

walk::LookupTracker* dflash2_lookup_ring_tracker(DFlash2LookupRing* ring) {
    return ring != nullptr
               ? reinterpret_cast<walk::LookupTracker*>(
                     reinterpret_cast<std::uint8_t*>(ring->tracker.p))
               : nullptr;
}

const std::int32_t* dflash2_lookup_ring_device(DFlash2LookupRing* ring) {
    return ring != nullptr ? static_cast<const std::int32_t*>(ring->tokens.p) : nullptr;
}

void dflash2_lookup_ring_write_params(DFlash2LookupRing* ring,
                                      const DFlash2RoundParamsDev& params) {
    if (ring == nullptr) { return; }
    std::memcpy(ring->params_stage.data(), &params, sizeof(params));
}

void dflash2_lookup_ring_upload_params(DFlash2LookupRing* ring,
                                       cudaStream_t stream) {
    if (ring == nullptr) { return; }
    CUDA_CHECK(cudaMemcpyAsync(ring->params.p, ring->params_stage.data(),
                               sizeof(DFlash2RoundParamsDev), cudaMemcpyHostToDevice, stream));
}

void dflash2_lookup_ring_set_params(DFlash2LookupRing* ring,
                                    const DFlash2RoundParamsDev& params,
                                    cudaStream_t stream) {
    if (ring == nullptr) { return; }
    dflash2_lookup_ring_write_params(ring, params);
    dflash2_lookup_ring_upload_params(ring, stream);
}

const DFlash2RoundParamsDev* dflash2_lookup_ring_params(DFlash2LookupRing* ring) {
    return ring != nullptr
               ? static_cast<const DFlash2RoundParamsDev*>(ring->params.p)
               : nullptr;
}

void dflash2_lookup_ring_write_chain_staging(DFlash2LookupRing* ring,
                                             const DFlash2ChainStaging& values) {
    if (ring == nullptr) { return; }
    std::memcpy(ring->chain_stage.data(), &values, sizeof(values));
}

DFlash2ChainStaging* dflash2_lookup_ring_chain_staging(DFlash2LookupRing* ring) {
    return ring != nullptr ? static_cast<DFlash2ChainStaging*>(ring->chain_stage.data())
                           : nullptr;
}

void dflash2_lookup_ring_upload_chain_staging(DFlash2LookupRing* ring,
                                              cudaStream_t stream) {
    if (ring == nullptr) { return; }
    CUDA_CHECK(cudaMemcpyAsync(ring->chain_dev.p, ring->chain_stage.data(),
                               sizeof(DFlash2ChainStaging), cudaMemcpyHostToDevice,
                               stream));
}

const DFlash2ChainStaging* dflash2_lookup_ring_chain_device(DFlash2LookupRing* ring) {
    return ring != nullptr ? static_cast<const DFlash2ChainStaging*>(ring->chain_dev.p)
                           : nullptr;
}

}
