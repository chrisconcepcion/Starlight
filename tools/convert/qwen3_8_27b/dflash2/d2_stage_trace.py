#!/usr/bin/env python3
import sys

D2 = "/home/alice/ninfer/worktrees/"
REF = D2 + "/tools/convert/qwen3_8_27b/dflash2"
sys.path.insert(0, REF)
sys.path.insert(0, D2)

import torch

import d2_engine_oracle as o

HIDDEN, BS, LANES, BLOCKS = o.HIDDEN, o.BLOCK_SIZE, 2, o.BLOCKS


def eng(tag, tokens=16):
    f = o.read_bf16(f"/tmp/d2blk0.r0.{tag}")
    assert f.numel() % tokens == 0, f"{tag}: {f.numel()} not a multiple of {tokens}"
    return f.reshape(tokens, -1).t().contiguous()


def cmp(name, mine, eng_tag=None, eng_flat=None):
    e = eng_flat if eng_flat is not None else eng(eng_tag)
    m = mine.double()
    assert m.numel() == e.numel(), f"{name}: numel {m.numel()} vs {e.numel()}"
    m = m.reshape(e.shape)
    mf, ef = m.reshape(-1), e.double().reshape(-1)
    cos = torch.nn.functional.cosine_similarity(mf.unsqueeze(0), ef.unsqueeze(0)).item()
    mad = (mf - ef).abs().max().item()
    same = (mf.float().view(torch.int16) == ef.float().view(torch.int16)).float().mean().item()
    flag = "OK " if cos > 0.999 else "DIVERGED"
    print(f"  [{flag}] {name:14s} cos={cos:+.4f} max|d|={mad:.4f} biteq={same * 100:.2f}%")
    return cos


def load_blocks():
    only = set()
    for b in range(BLOCKS):
        p = f"blk.{b}."
        only |= {p + n for n in ("attn_norm.weight", "attn_q.weight", "attn_k.weight",
                                 "attn_v.weight", "attn_output.weight", "attn_q_norm.weight",
                                 "attn_k_norm.weight", "attn_conv_base",
                                 "attn_conv_proj.weight", "ffn_norm.weight", "ffn_gate.weight",
                                 "ffn_up.weight", "ffn_down.weight", "ffn_conv_base",
                                 "ffn_conv_proj.weight")}
    rows = o.rows_torch(o.MANIFEST, only)
    ws = []
    for b in range(BLOCKS):
        p = f"blk.{b}."
        n_groups = rows[p + "attn_conv_proj.weight"].shape[0] // (o.CONV_SIDES * o.CONV_KERNEL)
        cb = rows[p + "attn_conv_base"].view(o.CONV_SIDES, o.CONV_KERNEL, HIDDEN) \
                                     .permute(2, 1, 0).contiguous().double()
        fb = rows[p + "ffn_conv_base"].view(o.CONV_SIDES, o.CONV_KERNEL, HIDDEN) \
                                      .permute(2, 1, 0).contiguous().double()
        ws.append({
            "attn_norm": rows[p + "attn_norm.weight"][0].double(),
            "ffn_norm": rows[p + "ffn_norm.weight"][0].double(),
            "attn_q": rows[p + "attn_q.weight"].double(),
            "attn_k": rows[p + "attn_k.weight"].double(),
            "attn_v": rows[p + "attn_v.weight"].double(),
            "attn_output": rows[p + "attn_output.weight"].double(),
            "attn_q_norm": rows[p + "attn_q_norm.weight"][0].double(),
            "attn_k_norm": rows[p + "attn_k_norm.weight"][0].double(),
            "attn_conv_base": cb, "attn_conv_proj": rows[p + "attn_conv_proj.weight"].double(),
            "ffn_conv_base": fb, "ffn_conv_proj": rows[p + "ffn_conv_proj.weight"].double(),
            "ffn_gate": rows[p + "ffn_gate.weight"].double(),
            "ffn_up": rows[p + "ffn_up.weight"].double(),
            "ffn_down": rows[p + "ffn_down.weight"].double(),
            "hd": o.HEAD_DIM, "n_groups": n_groups,
            "group_size": HIDDEN // n_groups,
        })
    return ws


def block0_trace(w, x):
    import os
    pos0 = int(os.environ.get("STARLIGHT_DFLASH2_ROUND_POS", "95"))
    print(f"== block 0, stage by stage (positions [{pos0}..{pos0 + BS - 1}], "
          "dumps are from the LAST chain) ==")
    positions = [pos0 + j for j in range(BS)] * LANES
    cmp("x_in (assembly)", x, "x_in")
    h = o.rms_norm_cols(x, w["attn_norm"])
    cmp("h (rmsnorm)", h, "h")
    proj = w["attn_conv_proj"] @ h
    cmp("proj", proj, "proj")
    c_in = o.conv_side(h, w["attn_conv_base"], proj, side=0, group_size=w["group_size"])
    cmp("c_in (conv s0)", c_in, "c_in")
    q = o.per_head_norm(w["attn_q"] @ c_in, w["attn_q_norm"], w["hd"])
    k = o.per_head_norm(w["attn_k"] @ c_in, w["attn_k_norm"], w["hd"])
    q = o.rope_apply(q, positions, rot=min(o.ROPE_ROT, w["hd"]), head_dim=w["hd"])
    k = o.rope_apply(k, positions, rot=min(o.ROPE_ROT, w["hd"]), head_dim=w["hd"])
    cmp("qn (post rope)", q, "qn")
    cmp("kn (post rope)", k, "kn")
    v = w["attn_v"] @ c_in
    cmp("v", v, "v")
    a = o.sliding_window_attention(q, k, v, positions, (), heads_q=32, heads_kv=8,
                                   head_dim=w["hd"])
    cmp("a (attention)", a, "a")
    out = w["attn_output"] @ a
    cmp("o (attn_output)", out, "o")
    x_aa = x + o.conv_side(out, w["attn_conv_base"], proj, side=1, group_size=w["group_size"])
    cmp("x_after_attn", x_aa, "x_after_attn")
    h2 = o.rms_norm_cols(x_aa, w["ffn_norm"])
    proj2 = w["ffn_conv_proj"] @ h2
    c_in2 = o.conv_side(h2, w["ffn_conv_base"], proj2, side=0, group_size=w["group_size"])
    dn = w["ffn_down"] @ o.swiglu(w["ffn_gate"] @ c_in2, w["ffn_up"] @ c_in2)
    x_out = x_aa + o.conv_side(dn, w["ffn_conv_base"], proj2, side=1,
                               group_size=w["group_size"])
    cmp("x_out (block 0)", x_out, "x_out")
    return x_out


def main():
    ws = load_blocks()
    fused = o.read_bf16("/tmp/d2stage.r0.fused").reshape(-1, HIDDEN).T.contiguous()
    mask = o.read_bf16("/tmp/d2stage.r0.mask")
    T_engine = fused.shape[1] // LANES
    x = torch.zeros(HIDDEN, BS * LANES, dtype=torch.float64)
    for b in range(LANES):
        x[:, b * BS] = fused[:, b * T_engine].double()
        for j in range(1, BS):
            x[:, b * BS + j] = mask.double()

    x_out = block0_trace(ws[0], x)

    print("== bisection: engine's block-0 x_out through ORACLE blocks 1-4 ==")
    positions = [64 + j for j in range(BS)] * LANES
    xb = x_out
    pool = []
    for i, w in enumerate(ws[1:], start=1):
        xb, appended = o.one_block(xb, w, positions, pool)
        pool.extend(appended)
    final_bf = o.bf16_round(xb.float().cpu())
    engine_final = o.read_bf16("/tmp/d2stage.r0.final").reshape(-1, HIDDEN).T.contiguous()
    for b in range(LANES):
        mine = final_bf[:, b * BS:(b + 1) * BS].reshape(-1)
        ef = engine_final[:, b * BS:(b + 1) * BS].reshape(-1).float()
        cos = torch.nn.functional.cosine_similarity(
            mine.double().unsqueeze(0), ef.double().unsqueeze(0)).item()
        print(f"  final lane {b}: cos(oracle blocks1-4 from ENGINE x_out, engine)={cos:+.4f}")
        for j in range(BS):
            m = final_bf[:, b * BS + j]
            e = engine_final[:, b * BS + j].float()
            c = torch.nn.functional.cosine_similarity(
                m.double().unsqueeze(0), e.double().unsqueeze(0)).item()
            print(f"    col {j} (pos {64 + j}): cos={c:+.4f} |oracle|max {m.abs().max():.3f}"
                  f" |engine|max {e.abs().max():.3f}")


if __name__ == "__main__":
    main()
