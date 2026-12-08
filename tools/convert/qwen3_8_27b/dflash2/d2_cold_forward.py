#!/usr/bin/env python3
import sys
D2 = "/home/alice/ninfer/worktrees/"
REF = D2 + "/tools/convert/qwen3_8_27b/dflash2"
sys.path.insert(0, REF); sys.path.insert(0, D2)
import torch
import d2_engine_oracle as o
H, BS, LANES = 5120, 8, 2

rows = o.rows_torch(o.MANIFEST, {f"blk.{b}.{n}" for b in range(5) for n in
    ("attn_norm.weight","attn_q.weight","attn_k.weight","attn_v.weight","attn_output.weight",
     "attn_q_norm.weight","attn_k_norm.weight","attn_conv_base","attn_conv_proj.weight",
     "ffn_norm.weight","ffn_gate.weight","ffn_up.weight","ffn_down.weight",
     "ffn_conv_base","ffn_conv_proj.weight")})
ws = []
for b in range(5):
    p = f"blk.{b}."
    n_groups = rows[p+"attn_conv_proj.weight"].shape[0] // 4
    cb = rows[p+"attn_conv_base"].view(2,2,H).permute(2,1,0).contiguous().double()
    fb = rows[p+"ffn_conv_base"].view(2,2,H).permute(2,1,0).contiguous().double()
    ws.append({"attn_norm": rows[p+"attn_norm.weight"][0].double(),
               "ffn_norm": rows[p+"ffn_norm.weight"][0].double(),
               "attn_q_norm": rows[p+"attn_q_norm.weight"][0].double(),
               "attn_k_norm": rows[p+"attn_k_norm.weight"][0].double(),
               "attn_conv_base": cb, "attn_conv_proj": rows[p+"attn_conv_proj.weight"].double(),
               "ffn_conv_base": fb, "ffn_conv_proj": rows[p+"ffn_conv_proj.weight"].double(),
               "attn_q": rows[p+"attn_q.weight"].double(), "attn_k": rows[p+"attn_k.weight"].double(),
               "attn_v": rows[p+"attn_v.weight"].double(),
               "attn_output": rows[p+"attn_output.weight"].double(),
               "ffn_gate": rows[p+"ffn_gate.weight"].double(),
               "ffn_up": rows[p+"ffn_up.weight"].double(),
               "ffn_down": rows[p+"ffn_down.weight"].double(),
               "hd": 128, "n_groups": n_groups, "group_size": H//n_groups})

fused = o.read_bf16("/tmp/d2cold_stage.r0.fused").reshape(12, H).t().contiguous().double()
mask = o.read_bf16("/tmp/d2cold_stage.r0.mask").double()
x = torch.zeros(H, BS*LANES, dtype=torch.float64)
for b_ in range(LANES):
    x[:, b_*BS] = fused[:, b_*6]
    for j in range(1, BS): x[:, b_*BS+j] = mask
POS = [64 + j for j in range(BS)] * LANES
pool = []
xx = x
for bi, w in enumerate(ws):
    h = o.rms_norm_cols(xx, w["attn_norm"])
    proj = w["attn_conv_proj"] @ h
    c_in = o.conv_side(h, w["attn_conv_base"], proj, side=0, group_size=w["group_size"])
    q = o.rope_apply(o.per_head_norm(w["attn_q"] @ c_in, w["attn_q_norm"], 128), POS, rot=128, head_dim=128)
    k = o.rope_apply(o.per_head_norm(w["attn_k"] @ c_in, w["attn_k_norm"], 128), POS, rot=128, head_dim=128)
    v = w["attn_v"] @ c_in
    a = torch.zeros(32, 128, 16, dtype=torch.float64)
    Qg = q.view(32, 128, 16); Kg = k.view(8, 128, 16); Vg = v.view(8, 128, 16)
    scale = o.ATTN_SCALE
    for hh in range(32):
        kvh = hh // 4
        for b_ in range(LANES):
            S = scale * (Qg[hh][:, b_*BS:(b_+1)*BS].T @ Kg[kvh][:, b_*BS:(b_+1)*BS])
            a[hh][:, b_*BS:(b_+1)*BS] = Vg[kvh][:, b_*BS:(b_+1)*BS] @ torch.softmax(S, dim=1).T
    a_flat = a.reshape(32*128, 16)
    out = w["attn_output"] @ a_flat
    x_aa = xx + o.conv_side(out, w["attn_conv_base"], proj, side=1, group_size=w["group_size"])
    h2 = o.rms_norm_cols(x_aa, w["ffn_norm"]); proj2 = w["ffn_conv_proj"] @ h2
    c2 = o.conv_side(h2, w["ffn_conv_base"], proj2, side=0, group_size=w["group_size"])
    dn = w["ffn_down"] @ o.swiglu(w["ffn_gate"] @ c2, w["ffn_up"] @ c2)
    xx = x_aa + o.conv_side(dn, w["ffn_conv_base"], proj2, side=1, group_size=w["group_size"])
    print(f"block {bi} done", flush=True)
eng_final = o.read_bf16("/tmp/d2cold_stage.r0.final").reshape(16, H).t().contiguous()
c = torch.nn.functional.cosine_similarity(xx.reshape(-1).unsqueeze(0),
                                          eng_final.reshape(-1).double().unsqueeze(0)).item()
percol = [torch.nn.functional.cosine_similarity(xx[:, t].unsqueeze(0),
          eng_final[:, t].double().unsqueeze(0)).item() for t in range(16)]
print(f"cold FINAL (per-lane attention): cos = {c:+.6f}")
print("per-col:", " ".join(f"{v:+.3f}" for v in percol))
torch.save(xx.float(), "/tmp/d2cold_oracle_final.pt")
print("saved /tmp/d2cold_oracle_final.pt")
