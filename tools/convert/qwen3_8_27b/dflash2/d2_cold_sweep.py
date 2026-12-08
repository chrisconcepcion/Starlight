#!/usr/bin/env python3
import argparse
import itertools
import sys

D2 = "/home/alice/ninfer/worktrees/"
REF = D2 + "/tools/convert/qwen3_8_27b/dflash2"
sys.path.insert(0, REF)
sys.path.insert(0, D2)

import numpy as np
import torch

import d2_engine_oracle as o

H, FR, BS, LANES = 5120, 25600, 8, 2


def bf16_bytes_to_f32(b):
    u16 = np.frombuffer(b, dtype="<u2")
    f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return torch.from_numpy(f32.copy())


def load_blocks(dtype=torch.float32):
    only = set()
    for b in range(o.BLOCKS):
        p = f"blk.{b}."
        only |= {p + n for n in ("attn_norm.weight", "attn_q.weight", "attn_k.weight",
                                 "attn_v.weight", "attn_output.weight", "attn_q_norm.weight",
                                 "attn_k_norm.weight", "attn_conv_base",
                                 "attn_conv_proj.weight", "ffn_norm.weight", "ffn_gate.weight",
                                 "ffn_up.weight", "ffn_down.weight", "ffn_conv_base",
                                 "ffn_conv_proj.weight")}
    rows = o.rows_torch(o.MANIFEST, only)
    ws = []
    for b in range(o.BLOCKS):
        p = f"blk.{b}."
        n_groups = rows[p + "attn_conv_proj.weight"].shape[0] // (o.CONV_SIDES * o.CONV_KERNEL)
        cb = rows[p + "attn_conv_base"].view(o.CONV_SIDES, o.CONV_KERNEL, H) \
                                     .permute(2, 1, 0).contiguous()
        fb = rows[p + "ffn_conv_base"].view(o.CONV_SIDES, o.CONV_KERNEL, H) \
                                      .permute(2, 1, 0).contiguous()
        ws.append({
            "attn_norm": rows[p + "attn_norm.weight"][0], "ffn_norm": rows[p + "ffn_norm.weight"][0],
            "attn_q": rows[p + "attn_q.weight"], "attn_k": rows[p + "attn_k.weight"],
            "attn_v": rows[p + "attn_v.weight"], "attn_output": rows[p + "attn_output.weight"],
            "attn_q_norm": rows[p + "attn_q_norm.weight"][0],
            "attn_k_norm": rows[p + "attn_k_norm.weight"][0],
            "attn_conv_base": cb, "attn_conv_proj": rows[p + "attn_conv_proj.weight"],
            "ffn_conv_base": fb, "ffn_conv_proj": rows[p + "ffn_conv_proj.weight"],
            "ffn_gate": rows[p + "ffn_gate.weight"], "ffn_up": rows[p + "ffn_up.weight"],
            "ffn_down": rows[p + "ffn_down.weight"],
            "hd": o.HEAD_DIM, "n_groups": n_groups, "group_size": H // n_groups,
        })
        for k, v in ws[-1].items():
            if torch.is_tensor(v):
                ws[-1][k] = v.to(dtype)
    return ws


def block_forward(x, w):
    h = o.rms_norm_cols(x, w["attn_norm"])
    proj = w["attn_conv_proj"] @ h
    c_in = o.conv_side(h, w["attn_conv_base"], proj, side=0, group_size=w["group_size"])
    q = o.rope_apply(o.per_head_norm(w["attn_q"] @ c_in, w["attn_q_norm"], w["hd"]),
                     POSITIONS, rot=128, head_dim=w["hd"])
    k = o.rope_apply(o.per_head_norm(w["attn_k"] @ c_in, w["attn_k_norm"], w["hd"]),
                     POSITIONS, rot=128, head_dim=w["hd"])
    v = w["attn_v"] @ c_in
    a = o.sliding_window_attention(q, k, v, POSITIONS, (), heads_q=32, heads_kv=8,
                                   head_dim=w["hd"])
    out = w["attn_output"] @ a
    x_aa = x + o.conv_side(out, w["attn_conv_base"], proj, side=1, group_size=w["group_size"])
    h2 = o.rms_norm_cols(x_aa, w["ffn_norm"])
    proj2 = w["ffn_conv_proj"] @ h2
    c_in2 = o.conv_side(h2, w["ffn_conv_base"], proj2, side=0, group_size=w["group_size"])
    dn = w["ffn_down"] @ o.swiglu(w["ffn_gate"] @ c_in2, w["ffn_up"] @ c_in2)
    return x_aa + o.conv_side(dn, w["ffn_conv_base"], proj2, side=1, group_size=w["group_size"])


POSITIONS = [64 + j for j in range(BS)] * LANES


def drafter_final(x, ws):
    pool = []
    for w in ws:
        x, appended = o.one_block(x, w, POSITIONS, pool)
        pool.extend(appended)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="both lanes fp64 for the winners")
    args = ap.parse_args()

    taps = bf16_bytes_to_f32(open("/tmp/d2cold.r0.taps", "rb").read()).reshape(12, FR).t()
    eng_fused = o.read_bf16("/tmp/d2cold_stage.r0.fused").reshape(12, H).t()
    eng_final = o.read_bf16("/tmp/d2cold_stage.r0.final").reshape(16, H).t()

    rows = o.rows_torch(o.MANIFEST, {"fc.weight", "enc.output_norm.weight"})
    fc = rows["fc.weight"].float()
    en = rows["enc.output_norm.weight"][0].float()

    mask = o.read_bf16("/tmp/d2cold_stage.r0.mask")
    ws = load_blocks(torch.float32)

    sys.path.insert(0, D2 + "/tools")
    from artifact.container import Artifact
    art = Artifact.open("/media/alice/models/qwen3_8_27b.ninfer")
    objs = {tobj.name: tobj for tobj in art.objects if hasattr(tobj, "shape")}
    dh_obj, ids_obj = objs["text/draft_head"], objs["text/draft_head_token_ids"]
    from artifact.layouts import dequantize_row_split
    with open("/media/alice/models/qwen3_8_27b.ninfer", "rb") as f:
        f.seek(dh_obj.offset)
        data = f.read(dh_obj.bytes)
    dh = dequantize_row_split(data, "Q4G64_F16S", tuple(dh_obj.shape), "cpu",
                              dtype=torch.float32).reshape(tuple(dh_obj.shape)).contiguous()
    with open("/media/alice/models/qwen3_8_27b.ninfer", "rb") as f:
        f.seek(ids_obj.offset)
        ids = torch.from_numpy(np.frombuffer(f.read(ids_obj.bytes), dtype="<i4").copy())
    print(f"draft head: {tuple(dh.shape)}, ids {tuple(ids.shape)} (dtype {dh.dtype})")

    def d1_of(fused_col0):
        logits = dh @ fused_col0
        return int(ids[int(logits.argmax())])

    x = torch.zeros(H, BS * LANES, dtype=torch.float32)
    for b in range(LANES):
        x[:, b * BS] = eng_fused[:, b * 6].float()
        for j in range(1, BS):
            x[:, b * BS + j] = mask.float()
    fin = drafter_final(x.double(), [{k: v.double() if torch.is_tensor(v) else v
                                      for k, v in w.items()} for w in ws]).float()
    for lane in range(2):
        want = 220 if lane == 0 else 11
        got = d1_of(fin[:, lane * BS].float())
        c = torch.nn.functional.cosine_similarity(
            fin[:, lane * BS].double().unsqueeze(0),
            eng_final[:, lane * BS].double().unsqueeze(0)).item()
        print(f"replication lane {lane}: d1 = {got} (engine {want}), "
              f"final-vs-engine cos = {c:+.4f}")

    LIC = (197, 1047)
    results = []
    for pi, perm in enumerate(itertools.permutations(range(5))):
        idx = torch.cat([torch.arange(pi[i] * H, (pi[i] + 1) * H) for i in range(5)])
        taps_p = taps[idx, :].contiguous()
        fused_p = o.rms_norm_cols(fc @ taps_p.double(), en.double()).float()
        xp = torch.zeros(H, BS * LANES, dtype=torch.float32)
        for b in range(LANES):
            xp[:, b * BS] = fused_p[:, b * 6]
            for j in range(1, BS):
                xp[:, b * BS + j] = mask.float()
        finp = drafter_final(xp.double(), [{k: v.double() if torch.is_tensor(v) else v
                                           for k, v in w.items()} for w in ws]).float()
        d = [d1_of(finp[:, l * BS].float()) for l in range(LANES)]
        hit = (d[0] == LIC[0], d[1] == LIC[1])
        results.append((perm, d, hit))
        if any(hit):
            print(f"PERM {perm}: d1 = {d}  lic = {LIC}  hit = {hit}  <<< CANDIDATE")
    print("\nsummary: candidates that hit either lane:")
    for perm, d, hit in results:
        if any(hit):
            print(f"  {perm}: d1={d} hit={hit}")
    if not any(any(h) for _, _, h in results):
        print("  NONE of the 120 permutations matches the target argmax on either lane.")


if __name__ == "__main__":
    main()
