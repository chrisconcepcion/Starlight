#!/usr/bin/env python3
import json
import math
import os
import struct
import sys

import numpy as np
import torch

D2 = "/home/alice/ninfer/worktrees/"
REF = D2 + "/tools/convert/qwen3_8_27b/dflash2"
REPO = D2
MANIFEST = "/home/alice/models/dflash2_w8g32.sidecar.json"

sys.path.insert(0, REF)
sys.path.insert(0, REPO)
import block_graph_ref as bgr
import block_ref as br
from tools.artifact.layouts import dequantize_row_split

HIDDEN, FFN, HEADS_Q, HEADS_KV, HEAD_DIM = 5120, 17408, 32, 8, 128
BLOCKS, BLOCK_SIZE, CONV_KERNEL, CONV_SIDES, CONV_GROUP = 5, 8, 2, 2, 16
ROPE_ROT, ROPE_BASE, RMS_EPS = 128, 1.0e7, 1.0e-6
SLIDING = 2048
ATTN_SCALE = 1.0 / math.sqrt(HEAD_DIM)
MASK_TOKEN = 248070
TOP_K, RANK = 16, 256

torch.set_grad_enabled(False)


def rows_torch(manifest_path, only):
    with open(manifest_path) as f:
        manifest = json.load(f)
    with open(manifest_path[:-len(".json")] + ".bin", "rb") as f:
        blob = f.read()
    out = {}
    for entry in manifest["tensors"]:
        name = entry["name"]
        if name not in only:
            continue
        n, k = bgr.row_geometry(entry)
        data = blob[entry["offset"]:entry["offset"] + entry["bytes"]]
        enc = entry["encoding"]
        if enc == "f16":
            t = torch.frombuffer(bytearray(data), dtype=torch.float16).reshape(n, k)
            out[name] = t.float()
        elif enc == "bf16":
            u = np.frombuffer(data, dtype="<u2").astype(np.uint32)
            f32 = (u << np.uint32(16)).view(np.float32)
            out[name] = torch.from_numpy(f32.copy()).reshape(n, k)
        else:
            fmt = {"w8g32_f16s": "W8G32_F16S", "q4g64_f16s": "Q4G64_F16S"}.get(enc, enc)
            t = dequantize_row_split(data, fmt, (n, k), "cpu", dtype=torch.float32)
            out[name] = t.reshape(n, k).contiguous()
    missing = only - set(out)
    if missing:
        raise KeyError(f"sidecar rows missing: {sorted(missing)}")
    return out


def read_bf16(path):
    u = np.fromfile(path, dtype="<u2").astype(np.uint32)
    f32 = ((u) << np.uint32(16)).view(np.float32)
    return torch.from_numpy(f32.copy())


def bf16_round(t):
    x = t.float().clone()
    bits = x.view(torch.int32)
    lsb = (bits >> 16) & 1
    bits = bits + 0x7FFF + lsb
    return (bits & ~0xFFFF).view(torch.float32)


def fnv_hash_bf16(t):
    b = bf16_round(t).view(torch.int16).numpy().astype("<u2")
    h = 1469598103934665603
    for v in b:
        h ^= int(v)
        h = (h * 1099511628211) & 0xFFFFFFFFFFFFFFFF
    return h


def rms_norm_cols(x, w, eps=RMS_EPS):
    ms = (x * x).mean(dim=0, keepdim=True)
    return x / torch.sqrt(ms + eps) * w.unsqueeze(1)


def per_head_norm(x, w, head_dim=HEAD_DIM, eps=RMS_EPS):
    c = x.shape[0]
    xh = x.view(c // head_dim, head_dim, -1)
    ms = (xh * xh).mean(dim=1, keepdim=True)
    return (xh / torch.sqrt(ms + eps) * w.view(1, -1, 1)).view(c, -1)


def conv_side(x, base, proj, side, group_size=CONV_GROUP, kernel=CONV_KERNEL,
              block_size=BLOCK_SIZE):
    C, T = x.shape
    G = C // group_size
    out = torch.zeros_like(x)
    for tok in range(T):
        b, p = divmod(tok, block_size)
        for k in range(kernel):
            if p - k < 0:
                continue
            delta = proj[side * (kernel * G) + k * G + (torch.arange(C) // group_size), tok]
            w = base[:, k, side] + delta
            out[:, tok] += w * x[:, b * block_size + (p - k)]
    return out


def rope_apply(x, positions, rot=ROPE_ROT, base=ROPE_BASE, head_dim=HEAD_DIM):
    C, T = x.shape
    half = rot // 2
    inv = base ** (-2.0 * torch.arange(half, dtype=torch.float64) / rot)
    out = x.clone().to(torch.float64)
    pos = torch.tensor(positions, dtype=torch.float64)
    theta = pos.unsqueeze(0) * inv.unsqueeze(1)
    cos_t, sin_t = theta.cos(), theta.sin()
    for h in range(C // head_dim):
        ia = torch.arange(h * head_dim, h * head_dim + half)
        ib = ia + half
        xa, xb = out[ia, :], out[ib, :]
        out[ia, :] = xa * cos_t - xb * sin_t
        out[ib, :] = xb * cos_t + xa * sin_t
    return out.to(x.dtype)


def sliding_window_attention(q, k, v, q_positions, kv_history=(),
                             window=SLIDING, scale=ATTN_SCALE,
                             heads_q=HEADS_Q, heads_kv=HEADS_KV, head_dim=HEAD_DIM):
    group = heads_q // heads_kv
    T = q.shape[1]
    block_first = min(q_positions)
    hist = [(e[0], torch.as_tensor(e[1]).double(), torch.as_tensor(e[2]).double())
            for e in kv_history]
    out = torch.zeros_like(q)
    for h in range(heads_q):
        kv = h // group
        qh = q[h * head_dim:(h + 1) * head_dim, :]
        kh = k[kv * head_dim:(kv + 1) * head_dim, :]
        vh = v[kv * head_dim:(kv + 1) * head_dim, :]
        in_block = scale * (qh.T @ kh)
        cols, krows, vrows = [], [], []
        for t in range(T):
            pos = q_positions[t]
            scores = [in_block[t, tt].item() for tt in range(T)]
            src_k, src_v = [], []
            for entry in hist:
                hpos, hk, hv = entry
                if hpos >= block_first or pos - hpos >= window:
                    continue
                scores.append(scale * float(qh[:, t] @ hk[kv]))
                src_k.append(hv[kv])
            s = torch.tensor(scores, dtype=torch.float64)
            wgt = torch.softmax(s, dim=0)
            vals = torch.stack([vh[:, tt] for tt in range(T)] + src_k, dim=0).to(torch.float64)
            out[h * head_dim:(h + 1) * head_dim, t] = (wgt @ vals).to(q.dtype)
    return out


def swiglu(gate, up):
    g = gate.clone()
    g[g <= -50.0] = 0.0
    return (g / (1.0 + torch.exp(-g.clamp(min=-50)))) * up


def one_block(x, w, positions, kv_history=()):
    hd = w["hd"]
    hq = w["attn_q"].shape[0] // hd
    hkv = w["attn_k"].shape[0] // hd
    G = x.shape[0] // w["n_groups"]

    h = rms_norm_cols(x, w["attn_norm"])
    proj = w["attn_conv_proj"] @ h
    c_in = conv_side(h, w["attn_conv_base"], proj, side=0, group_size=w["group_size"])
    q = rope_apply(per_head_norm(w["attn_q"] @ c_in, w["attn_q_norm"], hd),
                   positions, rot=min(ROPE_ROT, hd), head_dim=hd)
    k = rope_apply(per_head_norm(w["attn_k"] @ c_in, w["attn_k_norm"], hd),
                   positions, rot=min(ROPE_ROT, hd), head_dim=hd)
    v = w["attn_v"] @ c_in
    a = sliding_window_attention(q, k, v, positions, kv_history,
                                 heads_q=hq, heads_kv=hkv, head_dim=hd)
    o = w["attn_output"] @ a
    x = x + conv_side(o, w["attn_conv_base"], proj, side=1, group_size=w["group_size"])

    h2 = rms_norm_cols(x, w["ffn_norm"])
    proj2 = w["ffn_conv_proj"] @ h2
    c_in2 = conv_side(h2, w["ffn_conv_base"], proj2, side=0, group_size=w["group_size"])
    gate = w["ffn_gate"] @ c_in2
    up = w["ffn_up"] @ c_in2
    dn = w["ffn_down"] @ swiglu(gate, up)
    x = x + conv_side(dn, w["ffn_conv_base"], proj2, side=1, group_size=w["group_size"])

    T = len(positions)
    appended = []
    for t in range(T):
        ks = k.view(hkv, hd, -1)[:, :, t]
        vs = v.view(hkv, hd, -1)[:, :, t]
        appended.append((positions[t], ks.clone(), vs.clone()))
    return x, appended


def drafter_forward(x, weights, positions, kv_history=()):
    pool = list(kv_history)
    for w in weights:
        x, appended = one_block(x, w, positions, pool)
        pool.extend(appended)
    return x, pool


def to_stream(t):
    return [[float(t[c, t_]) for t_ in range(t.shape[1])] for c in range(t.shape[0])]


def validate_tiny():
    hc, hq, hkv, hd = 32, 4, 2, 8
    w = bgr._tiny_block(hc, hq, hkv, hd)
    T = bgr.BLOCK_SIZE * 2
    torch.manual_seed(0)
    x_t = torch.randn(hc, T, dtype=torch.float64)
    x = to_stream(x_t)
    pos = [10 + j for j in range(bgr.BLOCK_SIZE)] + [50 + j for j in range(bgr.BLOCK_SIZE)]
    hist = [(3, [[0.1 * (d + hv) for d in range(hd)] for hv in range(hkv)],
             [[0.2 * (d + hv + 1) for d in range(hd)] for hv in range(hkv)])]
    ref_out, ref_app = bgr.one_block(x, w, pos, hist)
    wt = {
        "attn_norm": torch.tensor(w.attn_norm, dtype=torch.float64),
        "ffn_norm": torch.tensor(w.ffn_norm, dtype=torch.float64),
        "attn_q": torch.tensor(w.attn_q, dtype=torch.float64),
        "attn_k": torch.tensor(w.attn_k, dtype=torch.float64),
        "attn_v": torch.tensor(w.attn_v, dtype=torch.float64),
        "attn_output": torch.tensor(w.attn_output, dtype=torch.float64),
        "attn_q_norm": torch.tensor(w.attn_q_norm, dtype=torch.float64),
        "attn_k_norm": torch.tensor(w.attn_k_norm, dtype=torch.float64),
        "attn_conv_base": torch.tensor(w.attn_conv_base, dtype=torch.float64),
        "attn_conv_proj": torch.tensor(w.attn_conv_proj, dtype=torch.float64),
        "ffn_conv_base": torch.tensor(w.ffn_conv_base, dtype=torch.float64),
        "ffn_conv_proj": torch.tensor(w.ffn_conv_proj, dtype=torch.float64),
        "ffn_gate": torch.tensor(w.ffn_gate, dtype=torch.float64),
        "ffn_up": torch.tensor(w.ffn_up, dtype=torch.float64),
        "ffn_down": torch.tensor(w.ffn_down, dtype=torch.float64),
        "hd": hd,
        "n_groups": hc // 4,
        "group_size": hc // (len(w.attn_conv_proj) // (bgr.CONV_SIDES * bgr.CONV_KERNEL)),
    }
    my_out, my_app = one_block(x_t, wt, pos, hist)
    d = (x_t.new_tensor(ref_out) - my_out).abs().max().item()
    scale = x_t.abs().max().item()
    print(f"[validate] one_block tiny: max|ref-port| = {d:.3e} (stream scale {scale:.3f})")
    assert d < 1e-8 * max(1.0, scale), "PORT DIVERGES from the reference"
    for (rp, rk, rv), (mp, mk, mv) in zip(ref_app, my_app):
        assert rp == mp
        dd = max((x_t.new_tensor(rk) - mk).abs().max().item(),
                 (x_t.new_tensor(rv) - mv).abs().max().item())
        assert dd < 1e-8 * max(1.0, scale)
    print("[validate] appended KV parity OK")


def main():
    validate_tiny()

    lanes = 2
    fused = read_bf16("/tmp/d2stage.r0.fused").reshape(-1, HIDDEN).T.contiguous()
    mask = read_bf16("/tmp/d2stage.r0.mask")
    engine_final = read_bf16("/tmp/d2stage.r0.final").reshape(-1, HIDDEN).T.contiguous()

    T_engine = fused.shape[1] // lanes
    x = torch.zeros(HIDDEN, BLOCK_SIZE * lanes, dtype=torch.float64)
    for b in range(lanes):
        x[:, b * BLOCK_SIZE] = fused[:, b * T_engine].double()
        for j in range(1, BLOCK_SIZE):
            x[:, b * BLOCK_SIZE + j] = mask.double()
    import os as _os
    _pos0 = int(_os.environ.get("STARLIGHT_DFLASH2_ROUND_POS", "64"))
    print(f"[oracle] assuming block positions [{_pos0}..{_pos0 + BLOCK_SIZE - 1}] "
          f"(STARLIGHT_DFLASH2_ROUND_POS; dumps are from the LAST chain, §22.58)")
    positions = [_pos0 + j for j in range(BLOCK_SIZE)] * lanes

    only = set()
    for b in range(BLOCKS):
        p = f"blk.{b}."
        only |= {p + n for n in ("attn_norm.weight", "attn_q.weight", "attn_k.weight",
                                 "attn_v.weight", "attn_output.weight", "attn_q_norm.weight",
                                 "attn_k_norm.weight", "attn_conv_base",
                                 "attn_conv_proj.weight", "ffn_norm.weight", "ffn_gate.weight",
                                 "ffn_up.weight", "ffn_down.weight", "ffn_conv_base",
                                 "ffn_conv_proj.weight")}
    rows = rows_torch(MANIFEST, only)

    weights = []
    for b in range(BLOCKS):
        p = f"blk.{b}."
        n_groups = rows[p + "attn_conv_proj.weight"].shape[0] // (CONV_SIDES * CONV_KERNEL)
        cb = rows[p + "attn_conv_base.weight"] if p + "attn_conv_base.weight" in rows \
            else rows[p + "attn_conv_base"]
        cb = cb.view(CONV_SIDES, CONV_KERNEL, HIDDEN).permute(2, 1, 0).contiguous().double()
        fb = rows[p + "ffn_conv_base.weight"] if p + "ffn_conv_base.weight" in rows \
            else rows[p + "ffn_conv_base"]
        fb = fb.view(CONV_SIDES, CONV_KERNEL, HIDDEN).permute(2, 1, 0).contiguous().double()
        weights.append({
            "attn_norm": rows[p + "attn_norm.weight"][0].double(),
            "ffn_norm": rows[p + "ffn_norm.weight"][0].double(),
            "attn_q": rows[p + "attn_q.weight"].double(),
            "attn_k": rows[p + "attn_k.weight"].double(),
            "attn_v": rows[p + "attn_v.weight"].double(),
            "attn_output": rows[p + "attn_output.weight"].double(),
            "attn_q_norm": rows[p + "attn_q_norm.weight"][0].double(),
            "attn_k_norm": rows[p + "attn_k_norm.weight"][0].double(),
            "attn_conv_base": cb,
            "attn_conv_proj": rows[p + "attn_conv_proj.weight"].double(),
            "ffn_conv_base": fb,
            "ffn_conv_proj": rows[p + "ffn_conv_proj.weight"].double(),
            "ffn_gate": rows[p + "ffn_gate.weight"].double(),
            "ffn_up": rows[p + "ffn_up.weight"].double(),
            "ffn_down": rows[p + "ffn_down.weight"].double(),
            "hd": HEAD_DIM,
            "n_groups": n_groups,
            "group_size": HIDDEN // n_groups,
        })
        print(f"loaded block {b}")

    final, _ = drafter_forward(x, weights, positions, kv_history=())

    final_bf = bf16_round(final.float().cpu())
    for b in range(lanes):
        mine = final_bf[:, b * BLOCK_SIZE:(b + 1) * BLOCK_SIZE].reshape(-1)
        eng = engine_final[:, b * BLOCK_SIZE:(b + 1) * BLOCK_SIZE].reshape(-1).float()
        a, e = mine.float(), eng
        cos = torch.nn.functional.cosine_similarity(
            a.double().unsqueeze(0), e.double().unsqueeze(0)).item()
        mad = (a - e).abs().max().item()
        rel = mad / max(1e-9, e.abs().max().item())
        same = (a.view(torch.int16) == e.view(torch.int16)).float().mean().item()
        h_mine = fnv_hash_bf16(mine)
        print(f"lane {b}: cosine={cos:.6f} max|d|={mad:.3e} (rel {rel:.3e}) "
              f"bf16-bit-equal={same*100:.2f}% engine_hash_vs_oracle="
              f"{'MATCH' if False else hex(h_mine)}")
    print("engine reference hashes: final lane0 = 0x90400224e2693bb8 (from the run log)")


if __name__ == "__main__":
    main()
