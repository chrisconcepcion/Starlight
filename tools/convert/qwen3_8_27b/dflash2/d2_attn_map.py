#!/usr/bin/env python3
import sys

D2 = "/home/alice/ninfer/worktrees/"
REF = D2 + "/tools/convert/qwen3_8_27b/dflash2"
sys.path.insert(0, REF)
sys.path.insert(0, D2)

import numpy as np
import torch

import d2_engine_oracle as o

H, BS, LANES = 5120, 8, 2
P = "/tmp/d2cold_blk0.r0."


def eng(tag):
    return o.read_bf16(P + tag).reshape(BS * LANES, -1).t().contiguous().double()


def main():
    rows = o.rows_torch(o.MANIFEST, {f"blk.0.{n}" for n in
        ("attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
         "attn_q_norm.weight", "attn_k_norm.weight", "attn_conv_base",
         "attn_conv_proj.weight")})
    p = "blk.0."
    cb = rows[p + "attn_conv_base"].view(2, 2, H).permute(2, 1, 0).contiguous().double()
    w = {"attn_norm": rows[p + "attn_norm.weight"][0].double(),
         "attn_q_norm": rows[p + "attn_q_norm.weight"][0].double(),
         "attn_k_norm": rows[p + "attn_k_norm.weight"][0].double(),
         "attn_conv_base": cb,
         "attn_conv_proj": rows[p + "attn_conv_proj.weight"].double(),
         "attn_q": rows[p + "attn_q.weight"].double(),
         "attn_k": rows[p + "attn_k.weight"].double(),
         "attn_v": rows[p + "attn_v.weight"].double()}
    fused = o.read_bf16("/tmp/d2cold_stage.r0.fused").reshape(12, H).t().contiguous().double()
    mask = o.read_bf16("/tmp/d2cold_stage.r0.mask").double()
    x = torch.zeros(H, BS * LANES, dtype=torch.float64)
    for b_ in range(LANES):
        x[:, b_ * BS] = fused[:, b_ * 6]
        for j in range(1, BS):
            x[:, b_ * BS + j] = mask
    h = o.rms_norm_cols(x, w["attn_norm"])
    proj = w["attn_conv_proj"] @ h
    c_in = o.conv_side(h, w["attn_conv_base"], proj, side=0, group_size=16)
    POS = [64 + j for j in range(BS)] * LANES
    q = o.rope_apply(o.per_head_norm(w["attn_q"] @ c_in, w["attn_q_norm"], 128),
                     POS, rot=128, head_dim=128)
    k = o.rope_apply(o.per_head_norm(w["attn_k"] @ c_in, w["attn_k_norm"], 128),
                     POS, rot=128, head_dim=128)
    v = w["attn_v"] @ c_in
    e_a = eng("a")
    scale = o.ATTN_SCALE
    out = torch.zeros(32, 128, 16, dtype=torch.float64)
    Qg = q.view(32, 128, 16)
    Kg = k.view(8, 128, 16)
    Vg = v.view(8, 128, 16)
    for hh in range(32):
        kvh = hh // 4
        for b_ in range(LANES):
            S = scale * (Qg[hh][:, b_*BS:(b_+1)*BS].T @ Kg[kvh][:, b_*BS:(b_+1)*BS])
            out[hh][:, b_*BS:(b_+1)*BS] = Vg[kvh][:, b_*BS:(b_+1)*BS] @ \
                torch.softmax(S, dim=1).T
    C = torch.zeros(32, 16)
    R = torch.zeros(32, 16)
    E3 = e_a.view(32, 128, 16)
    for hh in range(32):
        for t in range(16):
            C[hh, t] = torch.nn.functional.cosine_similarity(
                E3[hh, :, t].unsqueeze(0), out[hh, :, t].unsqueeze(0)).item()
            R[hh, t] = (E3[hh, :, t] - out[hh, :, t]).norm() / out[hh, :, t].norm()
    np.set_printoptions(precision=2, suppress=True, linewidth=220)
    print("cos per (qhead, col):")
    print(C.numpy())
    print("\nrel residual per (qhead, col):")
    print(R.numpy())
    bad = R > 0.1
    print(f"\ncells residual>0.1: {int(bad.sum())}/512")
    print("bad by qhead:", {h_: int(R[h_].gt(0.1).sum()) for h_ in range(32)
                            if R[h_].gt(0.1).any()})
    print("bad by col:", {c: int(R[:, c].gt(0.1).sum()) for c in range(16)
                          if R[:, c].gt(0.1).any()})


if __name__ == "__main__":
    main()
