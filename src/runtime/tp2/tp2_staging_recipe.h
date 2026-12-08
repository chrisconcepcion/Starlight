#pragma once
#include "core/arena.h"
#include "core/layout.h"
#include "core/tensor.h"
#include <algorithm>
#include <cstddef>
#include <stdexcept>
namespace starlight::ops::dflash2 {
std::size_t top_candidates_workspace_capacity_bytes(int V, int C);
}
namespace starlight::runtime::tp2 {
inline constexpr int kTp2DFlashBlock=8, kTp2DFlashBlocks=5;
inline constexpr int kTp2SelectorRank=256, kTp2DFlashKVRows=1024;
struct Tp2StageProfile {
    int lanes=1, rows=0, proposal_rows=0, k=0, k_buf=0, width=1, capacity_width=1, world=2;
    bool vision=false, mtp=false;
    int hook_lanes=0, hook_columns=0;
    int selector_columns=0;
    std::size_t selector_workspace_bytes=0;
};
enum class Tp2StageBuffer {
    boot_ids,
    boot_cpos,
    boot_rpos,
    boot_kvr,
    boot_slt,
    boot_hidden,
    boot_logits,
    boot_full_logits,
    boot_token,
    boot_local_val,
    boot_local_tok,
    boot_anchor,
    boot_base_pos,
    boot_ar_pos,
    boot_extents,
    boot_lengths,
    boot_licensed_counts,
    boot_accepted,
    boot_valid_v,
    boot_kv_rows_v,
    boot_mtp_logits,
    boot_drafts1,
    boot_verify_ids,
    boot_verify_pos,
    boot_verify_rope,
    boot_verify_hidden,
    boot_verify_logits,
    boot_verify_logits_full,
    boot_target_tokens,
    boot_licensed,
    boot_alignment_ids,
    boot_alignment_hidden,
    boot_next_extents,
    boot_remaining_budgets,
    boot_updated_frontiers,
    boot_rope_deltas,
    boot_proposal_logits,
    boot_ar_positions,
    boot_ar_rope_positions,
    boot_ar_valid_columns,
    mb_vhid,
    mb_aligid,
    mb_vlog,
    mb_vfull,
    mb_vfull_ns,
    mb_prop,
    mb_seed_hid,
    mb_arh,
    mb_arnext,
    mb_arh2,
    mb_tgt,
    mb_tgt_rm,
    mb_drafts,
    mb_lic,
    mb_licc,
    mb_acc,
    mb_front,
    mb_remain,
    mb_alignids,
    mb_arpos,
    mb_arrope,
    mb_arvalid,
    mb_vwin,
    mb_rope0,
    mb_pos_c,
    mb_rope_c,
    mb_vc_c,
    mb_anch,
    mb_vcalign,
    mb_ar_ids_w,
    mb_ar_hid_w,
    mb_ar_out_w,
    mb_ar_pos_w,
    mb_ar_rope_w,
    mb_head_in,
    mb_head_out,
    mb_vids,
    mb_vpos,
    mb_vrope,
    mb_vrope_delta,
    mb_vvc,
    mb_d2vc,
    mb_kvr,
    mb_slt2,
    mb_ext,
    mb_basep,
    mb_len,
    mb_d0,
    mb_arout,
    ids_b,
    cpos_b,
    rpos_b,
    kvr_b,
    slt_b,
    hid_b,
    logits_b,
    tok_b,
    vc_b,
    mb_sfull,
    mb_scfg,
    mb_spos,
    mb_sout,
    mb_tokcnt,
    mb_pid,
    mb_pprob,
    d2_hid,
    d2_log,
    d2_tgt,
    d2_vids,
    d2_vpos,
    d2_vrope,
    d2_vvc,
    d2_win,
    d2_kvr,
    d2_slt2,
    d2h_fused,
    d2h_cnt,
    d2h_pos,
    selector_ids, selector_unary, selector_gate, selector_scores,
    selector_next, selector_prev, selector_one, append_k, append_v,
};
template<class Arena>
[[nodiscard]] Tensor tp2_stage_tensor(Arena& arena, Tp2StageBuffer slot, const Tp2StageProfile& s) {
    const int N=s.lanes, nv_l=s.rows, n_vocab=s.rows, n_prop_vocab=s.proposal_rows;
    const int k=s.k, k_buf=s.k_buf, T=s.width, Tcap=s.capacity_width, d2_T=T, d2_N=N;
    const int world=s.world, tp_w=world, steps=std::max(k_buf-1,1);
    const int hook_nw=s.hook_lanes, hook_cols=s.hook_columns;
    const int selector_cols=s.selector_columns;
    constexpr int selector_rank=kTp2SelectorRank;
    constexpr int append_rows=kTp2DFlashKVRows;
    switch(slot) {
    case Tp2StageBuffer::boot_ids: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_cpos: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_rpos: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_kvr: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_slt: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_hidden: return arena.alloc(DType::BF16, {5120, 1});
    case Tp2StageBuffer::boot_logits: return arena.alloc(DType::BF16, {n_vocab, 1});
    case Tp2StageBuffer::boot_full_logits: return arena.alloc(DType::BF16, {tp_w * n_vocab, 1});
    case Tp2StageBuffer::boot_token: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_local_val: return arena.alloc(DType::FP32, {std::max(k_buf + 1, 8), 1});
    case Tp2StageBuffer::boot_local_tok: return arena.alloc(DType::I32, {std::max(k_buf + 1, 8), 1});
    case Tp2StageBuffer::boot_anchor: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_base_pos: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_ar_pos: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_extents: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_lengths: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_licensed_counts: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_accepted: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_valid_v: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_kv_rows_v: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_mtp_logits: return arena.alloc(DType::BF16, {n_prop_vocab, 1});
    case Tp2StageBuffer::boot_drafts1: return arena.alloc(DType::I32, {k_buf, 1});
    case Tp2StageBuffer::boot_verify_ids: return arena.alloc(DType::I32, {k_buf + 1, 1});
    case Tp2StageBuffer::boot_verify_pos: return arena.alloc(DType::I32, {k_buf + 1, 1});
    case Tp2StageBuffer::boot_verify_rope: return arena.alloc(DType::I32, {k_buf + 1, 1});
    case Tp2StageBuffer::boot_verify_hidden: return arena.alloc(DType::BF16, {5120, k_buf + 1, 1});
    case Tp2StageBuffer::boot_verify_logits: return arena.alloc(DType::BF16, {n_vocab, k_buf + 1, 1});
    case Tp2StageBuffer::boot_verify_logits_full: return arena.alloc(DType::BF16, {tp_w * n_vocab, k_buf + 1, 1});
    case Tp2StageBuffer::boot_target_tokens: return arena.alloc(DType::I32, {k_buf + 1, 1});
    case Tp2StageBuffer::boot_licensed: return arena.alloc(DType::I32, {k_buf + 1, 1});
    case Tp2StageBuffer::boot_alignment_ids: return arena.alloc(DType::I32, {k_buf + 1, 1});
    case Tp2StageBuffer::boot_alignment_hidden: return arena.alloc(DType::BF16, {5120, k_buf + 1, 1});
    case Tp2StageBuffer::boot_next_extents: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_remaining_budgets: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_updated_frontiers: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_rope_deltas: return arena.alloc(DType::I32, {1, 1});
    case Tp2StageBuffer::boot_proposal_logits: return arena.alloc(DType::BF16, {n_prop_vocab, 1});
    case Tp2StageBuffer::boot_ar_positions: return arena.alloc(DType::I32, {1, steps});
    case Tp2StageBuffer::boot_ar_rope_positions: return arena.alloc(DType::I32, {1, steps});
    case Tp2StageBuffer::boot_ar_valid_columns: return arena.alloc(DType::I32, {1, steps});
    case Tp2StageBuffer::mb_vhid: return arena.alloc(DType::BF16, {5120, Tcap, N});
    case Tp2StageBuffer::mb_aligid: return arena.alloc(DType::BF16, {5120, T, N});
    case Tp2StageBuffer::mb_vlog: return arena.alloc(DType::BF16, {nv_l, Tcap, N});
    case Tp2StageBuffer::mb_vfull: return arena.alloc(DType::BF16, {world * nv_l, Tcap, N});
    case Tp2StageBuffer::mb_vfull_ns: return arena.alloc(DType::BF16, {world * nv_l, Tcap, N});
    case Tp2StageBuffer::mb_prop: if (!s.mtp) { return {}; } return arena.alloc(DType::BF16, {n_prop_vocab, N});
    case Tp2StageBuffer::mb_seed_hid: return arena.alloc(DType::BF16, {5120, N});
    case Tp2StageBuffer::mb_arh: return arena.alloc(DType::BF16, {5120, N});
    case Tp2StageBuffer::mb_arnext: return arena.alloc(DType::BF16, {5120, N});
    case Tp2StageBuffer::mb_arh2: return arena.alloc(DType::BF16, {5120, N});
    case Tp2StageBuffer::mb_tgt: return arena.alloc(DType::I32, {Tcap, N});
    case Tp2StageBuffer::mb_tgt_rm: return arena.alloc(DType::I32, {Tcap, N});
    case Tp2StageBuffer::mb_drafts: return arena.alloc(DType::I32, {Tcap - 1, N});
    case Tp2StageBuffer::mb_lic: return arena.alloc(DType::I32, {Tcap, N});
    case Tp2StageBuffer::mb_licc: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_acc: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_front: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_remain: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_alignids: return arena.alloc(DType::I32, {T, N});
    case Tp2StageBuffer::mb_arpos: return arena.alloc(DType::I32, {N, std::max(1, k - 1)});
    case Tp2StageBuffer::mb_arrope: return arena.alloc(DType::I32, {N, std::max(1, k - 1)});
    case Tp2StageBuffer::mb_arvalid: return arena.alloc(DType::I32, {N, std::max(1, k - 1)});
    case Tp2StageBuffer::mb_vwin: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_rope0: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_pos_c: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_rope_c: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_vc_c: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_anch: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_vcalign: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_ar_ids_w: return arena.alloc(DType::I32, {T, N});
    case Tp2StageBuffer::mb_ar_hid_w: return arena.alloc(DType::BF16, {5120, T, N});
    case Tp2StageBuffer::mb_ar_out_w: return arena.alloc(DType::BF16, {5120, T, N});
    case Tp2StageBuffer::mb_ar_pos_w: return arena.alloc(DType::I32, {T, N});
    case Tp2StageBuffer::mb_ar_rope_w: return arena.alloc(DType::I32, {T, N});
    case Tp2StageBuffer::mb_head_in: if (!s.mtp) { return {}; } return arena.alloc(DType::BF16, {5120, std::max(4, N)});
    case Tp2StageBuffer::mb_head_out: if (!s.mtp) { return {}; } return arena.alloc(DType::BF16, {n_prop_vocab, std::max(4, N)});
    case Tp2StageBuffer::mb_vids: return arena.alloc(DType::I32, {Tcap, N});
    case Tp2StageBuffer::mb_vpos: return arena.alloc(DType::I32, {Tcap, N});
    case Tp2StageBuffer::mb_vrope: if (!s.vision) { return {}; } return arena.alloc(DType::I32, {Tcap, N});
    case Tp2StageBuffer::mb_vrope_delta: if (!s.vision) { return {}; } return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_vvc: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_d2vc: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_kvr: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_slt2: return arena.alloc(DType::I32, {2 * N});
    case Tp2StageBuffer::mb_ext: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_basep: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_len: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_d0: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_arout: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::ids_b: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::cpos_b: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::rpos_b: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::kvr_b: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::slt_b: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::hid_b: return arena.alloc(DType::BF16, {5120, N});
    case Tp2StageBuffer::logits_b: return arena.alloc(DType::BF16, {nv_l, N});
    case Tp2StageBuffer::tok_b: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::vc_b: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_sfull: return arena.alloc(DType::BF16, {world * nv_l, N});
    case Tp2StageBuffer::mb_scfg: return arena.alloc(DType::I32, {N * 32});
    case Tp2StageBuffer::mb_spos: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_sout: return arena.alloc(DType::I32, {N});
    case Tp2StageBuffer::mb_tokcnt: return arena.alloc(DType::I32, {N * 248320});
    case Tp2StageBuffer::mb_pid: return arena.alloc(DType::I32, {16, Tcap - 1, N});
    case Tp2StageBuffer::mb_pprob: return arena.alloc(DType::FP32, {16, Tcap - 1, N});
    case Tp2StageBuffer::d2_hid: return arena.alloc(DType::BF16, {5120, d2_T, d2_N});
    case Tp2StageBuffer::d2_log: return arena.alloc(DType::BF16, {nv_l, d2_T, d2_N});
    case Tp2StageBuffer::d2_tgt: return arena.alloc(DType::I32, {d2_T, d2_N});
    case Tp2StageBuffer::d2_vids: return arena.alloc(DType::I32, {d2_T, d2_N});
    case Tp2StageBuffer::d2_vpos: return arena.alloc(DType::I32, {d2_T, d2_N});
    case Tp2StageBuffer::d2_vrope: if (!s.vision) { return {}; } return arena.alloc(DType::I32, {d2_T, d2_N});
    case Tp2StageBuffer::d2_vvc: return arena.alloc(DType::I32, {d2_N});
    case Tp2StageBuffer::d2_win: return arena.alloc(DType::I32, {d2_N});
    case Tp2StageBuffer::d2_kvr: return arena.alloc(DType::I32, {d2_N});
    case Tp2StageBuffer::d2_slt2: return arena.alloc(DType::I32, {2 * d2_N});
    case Tp2StageBuffer::d2h_fused: return arena.alloc(DType::BF16, {5120, hook_cols});
    case Tp2StageBuffer::d2h_cnt: return arena.alloc(DType::I32, {hook_nw});
    case Tp2StageBuffer::d2h_pos: return arena.alloc(DType::I32, {hook_cols});
    case Tp2StageBuffer::selector_ids: return arena.alloc(DType::I32, {16, selector_cols});
    case Tp2StageBuffer::selector_unary: return arena.alloc(DType::BF16, {16, selector_cols});
    case Tp2StageBuffer::selector_gate: return arena.alloc(DType::BF16, {selector_rank, selector_cols});
    case Tp2StageBuffer::selector_scores: return arena.alloc(DType::BF16, {16*16, selector_cols});
    case Tp2StageBuffer::selector_next: return arena.alloc(DType::BF16, {selector_rank,16});
    case Tp2StageBuffer::selector_prev: return arena.alloc(DType::BF16, {selector_rank,16});
    case Tp2StageBuffer::selector_one: return arena.alloc(DType::BF16, {selector_rank,1});
    case Tp2StageBuffer::append_k: return arena.alloc(DType::BF16, {append_rows,hook_cols});
    case Tp2StageBuffer::append_v: return arena.alloc(DType::BF16, {append_rows,hook_cols});
    }
    throw std::invalid_argument("unknown TP2 staging slot");
}
template<class Arena>
[[nodiscard]] DeviceSpan tp2_selector_workspace(Arena& arena, std::size_t bytes) {
    return bytes ? arena.alloc_bytes(bytes) : DeviceSpan{};
}
template<class Arena>
void alloc_tp2_dflash_staging_demand(Arena& arena, Tp2StageProfile s) {
    s.mtp=false;
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_ids, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_cpos, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_rpos, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_kvr, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_slt, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_hidden, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_logits, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_full_logits, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_token, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_local_val, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_local_tok, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_anchor, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_base_pos, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_ar_pos, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_extents, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_lengths, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_licensed_counts, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_accepted, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_valid_v, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_kv_rows_v, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_mtp_logits, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_drafts1, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_verify_ids, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_verify_pos, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_verify_rope, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_verify_hidden, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_verify_logits, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_verify_logits_full, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_target_tokens, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_licensed, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_alignment_ids, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_alignment_hidden, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_next_extents, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_remaining_budgets, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_updated_frontiers, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_rope_deltas, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_proposal_logits, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_ar_positions, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_ar_rope_positions, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::boot_ar_valid_columns, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vhid, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_aligid, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vlog, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vfull, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vfull_ns, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_prop, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_seed_hid, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_arh, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_arnext, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_arh2, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_tgt, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_tgt_rm, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_drafts, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_lic, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_licc, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_acc, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_front, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_remain, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_alignids, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_arpos, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_arrope, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_arvalid, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vwin, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_rope0, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_pos_c, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_rope_c, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vc_c, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_anch, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vcalign, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_ar_ids_w, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_ar_hid_w, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_ar_out_w, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_ar_pos_w, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_ar_rope_w, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_head_in, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_head_out, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vids, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vpos, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vrope, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vrope_delta, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_vvc, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_d2vc, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_kvr, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_slt2, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_ext, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_basep, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_len, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_d0, s);
    for (int i=0; i+1<s.k; ++i) { (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_arout, s); }
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::ids_b, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::cpos_b, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::rpos_b, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::kvr_b, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::slt_b, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::hid_b, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::logits_b, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::tok_b, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::vc_b, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_sfull, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_scfg, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_spos, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_sout, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_tokcnt, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_pid, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::mb_pprob, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2_hid, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2_log, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2_tgt, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2_vids, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2_vpos, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2_vrope, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2_vvc, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2_win, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2_kvr, s);
    (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2_slt2, s);
    { auto scope=arena.scope();
      s.selector_columns=kTp2DFlashBlock*s.lanes;
      (void)tp2_stage_tensor(arena,Tp2StageBuffer::selector_ids,s);
      (void)tp2_stage_tensor(arena,Tp2StageBuffer::selector_unary,s);
      (void)tp2_selector_workspace(arena,s.selector_workspace_bytes);
      (void)tp2_stage_tensor(arena,Tp2StageBuffer::selector_gate,s);
      (void)tp2_stage_tensor(arena,Tp2StageBuffer::selector_scores,s);
      (void)tp2_stage_tensor(arena,Tp2StageBuffer::selector_next,s);
      (void)tp2_stage_tensor(arena,Tp2StageBuffer::selector_prev,s);
      (void)tp2_stage_tensor(arena,Tp2StageBuffer::selector_one,s);
    }
    { auto scope=arena.scope();
      s.hook_lanes=s.lanes; s.hook_columns=s.capacity_width*s.lanes;
      (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2h_fused, s);
      (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2h_cnt, s);
      (void)tp2_stage_tensor(arena, Tp2StageBuffer::d2h_pos, s);
      for(int block=0;block<kTp2DFlashBlocks;++block) {
        auto block_scope=arena.scope();
        (void)tp2_stage_tensor(arena,Tp2StageBuffer::append_k,s);
        (void)tp2_stage_tensor(arena,Tp2StageBuffer::append_v,s);
      }
    }
}
[[nodiscard]] inline std::size_t tp2_dflash_staging_demand_bytes(const Tp2StageProfile& s) {
    WorkspaceLayoutBuilder dry;
    alloc_tp2_dflash_staging_demand(dry, s);
    return dry.peak_bytes(256);
}
}
