#!/usr/bin/env python3
import sys

D2 = "/home/alice/ninfer/worktrees/"
REF = D2 + "/tools/convert/qwen3_8_27b/dflash2"
sys.path.insert(0, REF)
sys.path.insert(0, D2)

import torch

import d2_engine_oracle as o

H, BS, LANES = 5120, 8, 2


def main():
    blk = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    prefix = sys.argv[2] if len(sys.argv) > 2 else "/tmp/d2b1.r0."
    P = prefix
    def eng(tag):
        return o.read_bf16(P + tag).reshape(BS * LANES, -1).t().contiguous().double()
    names = ("attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
             "attn_output.weight", "attn_q_norm.weight", "attn_k_norm.weight",
             "attn_conv_base", "attn_conv_proj.weight", "ffn_norm.weight",
             "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight", "ffn_conv_base",
             "ffn_conv_proj.weight")
    rows = o.rows_torch(o.MANIFEST, {f"blk.{blk}.{n}" for n in names})
    p = f"blk.{blk}."
    cb = rows[p + "attn_conv_base"].view(2, 2, H).permute(2, 1, 0).contiguous().double()
    fb = rows[p + "ffn_conv_base"].view(2, 2, H).permute(2, 1, 0).contiguous().double()
    w = {"attn_norm": rows[p + "attn_norm.weight"][0].double(),
         "ffn_norm": rows[p + "ffn_norm.weight"][0].double(),
         "attn_q_norm": rows[p + "attn_q_norm.weight"][0].double(),
         "attn_k_norm": rows[p + "attn_k_norm.weight"][0].double(),
         "attn_conv_base": cb, "attn_conv_proj": rows[p + "attn_conv_proj.weight"].double(),
         "ffn_conv_base": fb, "ffn_conv_proj": rows[p + "ffn_conv_proj.weight"].double(),
         "attn_q": rows[p + "attn_q.weight"].double(),
         "attn_k": rows[p + "attn_k.weight"].double(),
         "attn_v": rows[p + "attn_v.weight"].double(),
         "attn_output": rows[p + "attn_output.weight"].double(),
         "ffn_gate": rows[p + "ffn_gate.weight"].double(),
         "ffn_up": rows[p + "ffn_up.weight"].double(),
         "ffn_down": rows[p + "ffn_down.weight"].double()}
    x_in = eng("x_in")
    POS = [64 + j for j in range(BS)] * LANES

    def cos(a, b):
        return torch.nn.functional.cosine_similarity(
            a.reshape(-1).unsqueeze(0), b.reshape(-1).unsqueeze(0)).item()

    def cmp(name, mine, tag):
        c = cos(mine, eng(tag))
        mark = "OK " if c > 0.999 else "DIVERGED"
        print(f"  [{mark}] {name:12s} cos = {c:+.6f}")
        return c

    print(f"== BLOCK {blk}, oracle(blk.{blk} weights) vs {P}* ==")
    cmp("x_in", x_in, "x_in")
    h = o.rms_norm_cols(x_in, w["attn_norm"]); cmp("h", h, "h")
    proj = w["attn_conv_proj"] @ h; cmp("proj", proj, "proj")
    c_in = o.conv_side(h, w["attn_conv_base"], proj, side=0,
                       group_size=16); cmp("c_in", c_in, "c_in")
    q = o.rope_apply(o.per_head_norm(w["attn_q"] @ c_in, w["attn_q_norm"], 128),
                     POS, rot=128, head_dim=128)
    k = o.rope_apply(o.per_head_norm(w["attn_k"] @ c_in, w["attn_k_norm"], 128),
                     POS, rot=128, head_dim=128)
    cmp("qn", q, "qn"); cmp("kn", k, "kn")
    v = w["attn_v"] @ c_in; cmp("v", v, "v")
    a = torch.zeros(32, 128, 16, dtype=torch.float64)
    Qg = q.view(32, 128, 16); Kg = k.view(8, 128, 16); Vg = v.view(8, 128, 16)
    scale = o.ATTN_SCALE
    for hh in range(32):
        kvh = hh // 4
        for b_ in range(LANES):
            S = scale * (Qg[hh][:, b_ * BS:(b_ + 1) * BS].T @
                         Kg[kvh][:, b_ * BS:(b_ + 1) * BS])
            a[hh][:, b_ * BS:(b_ + 1) * BS] = Vg[kvh][:, b_ * BS:(b_ + 1) * BS] @ \
                torch.softmax(S, dim=1).T
    a_flat = a.reshape(32 * 128, 16)
    cmp("a (attn)", a_flat, "a")
    out = w["attn_output"] @ a_flat; cmp("o", out, "o")
    x_aa = x_in + o.conv_side(out, w["attn_conv_base"], proj, side=1, group_size=16)
    cmp("x_after_attn", x_aa, "x_after_attn")
    h2 = o.rms_norm_cols(x_aa, w["ffn_norm"])
    proj2 = w["ffn_conv_proj"] @ h2
    c2 = o.conv_side(h2, w["ffn_conv_base"], proj2, side=0, group_size=16)
    dn = w["ffn_down"] @ o.swiglu(w["ffn_gate"] @ c2, w["ffn_up"] @ c2)
    x_out = x_aa + o.conv_side(dn, w["ffn_conv_base"], proj2, side=1, group_size=16)
    cmp("x_out", x_out, "x_out")


if __name__ == "__main__":
    main()
