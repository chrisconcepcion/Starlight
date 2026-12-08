from __future__ import annotations

import math
import os
import struct
import sys
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import block_ref as br

HIDDEN        = 5120
BLOCKS        = 5
BLOCK_SIZE    = 8
CONV_KERNEL   = 2
CONV_GROUP    = 16
CONV_SIDES    = 2
HEADS_Q       = 32
HEADS_KV      = 8
HEAD_DIM      = 128
GQA_GROUP     = HEADS_Q // HEADS_KV
SLIDING       = 2048
ROPE_SECTIONS = (64, 0, 0, 0)
ROPE_ROT      = 2 * ROPE_SECTIONS[0]
ROPE_BASE     = 1.0e7
RMS_EPS       = 1.0e-6
FFN           = 17408
TOP_K         = 16
SELECTOR_RANK = 256
MASK_TOKEN    = 248070
FEATURE_ROWS  = 5 * HIDDEN
ATTN_SCALE    = 1.0 / math.sqrt(HEAD_DIM)

Stream  = List[List[float]]
Matrix  = List[List[float]]
Base3   = List[List[List[float]]]
KVEntry = Tuple[int, List[List[float]], List[List[float]]]


def linear(x: Stream, w: Matrix) -> Stream:
    if not w:
        return []
    k_dim = len(x)
    for row in w:
        if len(row) != k_dim:
            raise ValueError(f"linear: weight row width {len(row)} != x channels {k_dim}")
    t_count = len(x[0]) if x else 0
    return [[sum(w[n][k] * x[k][t] for k in range(k_dim)) for t in range(t_count)]
            for n in range(len(w))]


def add_residual(a: Stream, b: Stream) -> Stream:
    if len(a) != len(b):
        raise ValueError("add_residual: channel count mismatch")
    return [[a[c][t] + b[c][t] for t in range(len(a[c]))] for c in range(len(a))]


def rms_norm_stream(x: Stream, w: Sequence[float], eps: float = RMS_EPS) -> Stream:
    c_dim = len(x)
    if c_dim and len(w) != c_dim:
        raise ValueError(f"rms_norm: weight width {len(w)} != channels {c_dim}")
    t_count = len(x[0]) if x else 0
    out: Stream = [[] for _ in range(c_dim)]
    for t in range(t_count):
        col = br.rms_norm([x[c][t] for c in range(c_dim)], list(w), eps)
        for c in range(c_dim):
            out[c].append(col[c])
    return out


def per_head_norm(x: Stream, w: Sequence[float], head_dim: int = HEAD_DIM,
                  eps: float = RMS_EPS) -> Stream:
    if len(w) != head_dim:
        raise ValueError(f"per_head_norm: weight width {len(w)} != head_dim {head_dim}")
    if len(x) % head_dim:
        raise ValueError(f"per_head_norm: channels {len(x)} not a multiple of {head_dim}")
    t_count = len(x[0]) if x else 0
    out: Stream = [[0.0] * t_count for _ in range(len(x))]
    for start in range(0, len(x), head_dim):
        for t in range(t_count):
            col = br.rms_norm([x[start + d][t] for d in range(head_dim)], list(w), eps)
            for d in range(head_dim):
                out[start + d][t] = col[d]
    return out


def conv_side(x: Stream, base: Base3, proj: Stream, side: int,
              group_size: int = CONV_GROUP, kernel: int = CONV_KERNEL,
              block_size: int = BLOCK_SIZE) -> Stream:
    c_dim = len(x)
    if c_dim % group_size:
        raise ValueError(f"conv: channels {c_dim} not divisible by group_size {group_size}")
    n_groups = c_dim // group_size
    rows_per_side = kernel * n_groups
    if len(proj) < (side + 1) * rows_per_side:
        raise ValueError(
            f"conv: proj has {len(proj)} rows, side {side} needs "
            f"{(side + 1) * rows_per_side} (r = side*(K*n_groups) + k*n_groups + g)")
    ordered: List[List[float]] = []
    for s in range(CONV_SIDES):
        for k in range(kernel):
            for g in range(n_groups):
                ordered.append(proj[s * rows_per_side + k * n_groups + g])
    base_c = [[[base[c][k][s] for s in range(CONV_SIDES)] for k in range(kernel)]
              for c in range(c_dim)]
    return br.grouped_dynamic_depthwise_conv(x, base_c, ordered, group_size, kernel,
                                             side, block_size)


def rope_apply(x: Stream, positions: Sequence[int], rot: int = ROPE_ROT,
               base: float = ROPE_BASE, head_dim: int = HEAD_DIM) -> Stream:
    if rot <= 0 or rot % 2 or rot > head_dim:
        raise ValueError(f"rope: unusable rotary width {rot} for head_dim {head_dim}")
    if len(x) % head_dim:
        raise ValueError(f"rope: channels {len(x)} not a multiple of {head_dim}")
    t_count = len(x[0]) if x else 0
    if len(positions) != t_count:
        raise ValueError("rope: positions/columns mismatch")
    half = rot // 2
    inv = [base ** (-2.0 * i / rot) for i in range(half)]
    out = [list(col) for col in x]
    for head in range(len(x) // head_dim):
        for t in range(t_count):
            p = float(positions[t])
            for i in range(half):
                ia = head * head_dim + i
                ib = ia + half
                theta = p * inv[i]
                cos_t, sin_t = math.cos(theta), math.sin(theta)
                xa, xb = out[ia][t], out[ib][t]
                out[ia][t] = xa * cos_t - xb * sin_t
                out[ib][t] = xb * cos_t + xa * sin_t
    return out


def sliding_window_attention(q: Stream, k: Stream, v: Stream,
                             q_positions: Sequence[int],
                             kv_history: Sequence[KVEntry] = (),
                             window: int = SLIDING, scale: float = ATTN_SCALE,
                             heads_q: int = HEADS_Q, heads_kv: int = HEADS_KV,
                             head_dim: int = HEAD_DIM) -> Stream:
    if heads_q % heads_kv:
        raise ValueError("attention: heads_q must be a multiple of heads_kv")
    group = heads_q // heads_kv
    t_count = len(q[0]) if q else 0
    if len(q) != heads_q * head_dim:
        raise ValueError(f"attention: q channel count {len(q)} != {heads_q*head_dim}")
    if len(k) != heads_kv * head_dim or len(v) != heads_kv * head_dim:
        raise ValueError(f"attention: k/v channel count != {heads_kv*head_dim}")
    block_first = min(q_positions) if q_positions else 0
    out: Stream = [[0.0] * t_count for _ in range(heads_q * head_dim)]
    for h in range(heads_q):
        kv = h // group
        qrow = [q[h * head_dim + d] for d in range(head_dim)]
        krow = [k[kv * head_dim + d] for d in range(head_dim)]
        vrow = [v[kv * head_dim + d] for d in range(head_dim)]
        for t in range(t_count):
            pos = q_positions[t]
            scores: List[float] = []
            origin: List[Tuple[Optional[int], int]] = []
            qv = [qrow[d][t] for d in range(head_dim)]
            for tt in range(t_count):
                scores.append(scale * sum(qv[d] * krow[d][tt] for d in range(head_dim)))
                origin.append((None, tt))
            for hi, entry in enumerate(kv_history):
                hpos, hk, _hv = entry
                if hpos >= block_first or pos - hpos >= window:
                    continue
                scores.append(scale * sum(qv[d] * hk[kv][d] for d in range(head_dim)))
                origin.append((hi, 0))
            if not scores:
                continue
            mx = max(scores)
            exps = [math.exp(s - mx) for s in scores]
            denom = sum(exps)
            for d in range(head_dim):
                acc = 0.0
                for wgt, (hi, tt) in zip(exps, origin):
                    acc += wgt * (vrow[d][tt] if hi is None else kv_history[hi][2][kv][d])
                out[h * head_dim + d][t] = acc / denom
    return out


def swiglu(gate: Stream, up: Stream) -> Stream:
    if len(gate) != len(up):
        raise ValueError("swiglu: channel mismatch")
    out: Stream = []
    for c in range(len(gate)):
        row = []
        for g, u in zip(gate[c], up[c]):
            row.append((g / (1.0 + math.exp(-g))) * u if g > -50.0 else 0.0)
        out.append(row)
    return out


def v_passthrough(v: Stream) -> Stream:
    return v


class BlockWeights:

    def __init__(self) -> None:
        self.attn_norm: List[float] = []
        self.attn_q: Matrix = []
        self.attn_k: Matrix = []
        self.attn_v: Matrix = []
        self.attn_output: Matrix = []
        self.attn_q_norm: List[float] = []
        self.attn_k_norm: List[float] = []
        self.attn_conv_base: Base3 = []
        self.attn_conv_proj: Matrix = []
        self.ffn_norm: List[float] = []
        self.ffn_gate: Matrix = []
        self.ffn_up: Matrix = []
        self.ffn_down: Matrix = []
        self.ffn_conv_base: Base3 = []
        self.ffn_conv_proj: Matrix = []


def c_dim_group_probe(x: Stream, w: "BlockWeights") -> List[int]:
    rows = len(w.attn_conv_proj)
    n_groups = rows // (CONV_SIDES * CONV_KERNEL)
    if n_groups <= 0 or len(x) % n_groups:
        raise ValueError(f"one_block: conv_proj rows {rows} does not divide "
                         f"channels {len(x)} into whole groups")
    return [len(x) // n_groups]


def one_block(x: Stream, w: BlockWeights, positions: Sequence[int],
              kv_history: Sequence[KVEntry] = ()) -> Tuple[Stream, List[KVEntry]]:
    head_dim = len(w.attn_q_norm)
    heads_q = len(w.attn_q) // head_dim
    heads_kv = len(w.attn_k) // head_dim
    group_size = c_dim_group_probe(x, w)[0]

    h = rms_norm_stream(x, w.attn_norm)
    proj = linear(h, w.attn_conv_proj)
    c_in = conv_side(h, w.attn_conv_base, proj, side=0, group_size=group_size)
    q = rope_apply(per_head_norm(linear(c_in, w.attn_q), w.attn_q_norm,
                                 head_dim=head_dim), positions,
                   rot=min(ROPE_ROT, head_dim), head_dim=head_dim)
    k = rope_apply(per_head_norm(linear(c_in, w.attn_k), w.attn_k_norm,
                                 head_dim=head_dim), positions,
                   rot=min(ROPE_ROT, head_dim), head_dim=head_dim)
    v = v_passthrough(linear(c_in, w.attn_v))
    a = sliding_window_attention(q, k, v, positions, kv_history,
                                 heads_q=heads_q, heads_kv=heads_kv, head_dim=head_dim)
    o = linear(a, w.attn_output)
    x = add_residual(x, conv_side(o, w.attn_conv_base, proj, side=1,
                                  group_size=group_size))

    h2 = rms_norm_stream(x, w.ffn_norm)
    proj2 = linear(h2, w.ffn_conv_proj)
    c_in2 = conv_side(h2, w.ffn_conv_base, proj2, side=0, group_size=group_size)
    gate = linear(c_in2, w.ffn_gate)
    up = linear(c_in2, w.ffn_up)
    dn = linear(swiglu(gate, up), w.ffn_down)
    x = add_residual(x, conv_side(dn, w.ffn_conv_base, proj2, side=1,
                                  group_size=group_size))

    t_count = len(positions)
    appended: List[KVEntry] = []
    for t in range(t_count):
        ks = [[k[hv * head_dim + d][t] for d in range(head_dim)] for hv in range(heads_kv)]
        vs = [[v[hv * head_dim + d][t] for d in range(head_dim)] for hv in range(heads_kv)]
        appended.append((positions[t], ks, vs))
    return x, appended


def assemble_block_input(anchor_embedding: Sequence[Sequence[float]],
                         mask_embedding: Sequence[float], lanes: int,
                         block: int = BLOCK_SIZE) -> Stream:
    if lanes < 1:
        raise ValueError("assemble: lanes must be positive")
    if len(anchor_embedding) != lanes:
        raise ValueError(f"assemble: {len(anchor_embedding)} anchor rows for {lanes} lanes")
    c_dim = len(mask_embedding)
    if c_dim <= 0:
        raise ValueError("assemble: mask embedding is empty")
    for b in range(lanes):
        if len(anchor_embedding[b]) != c_dim:
            raise ValueError(f"assemble: lane {b} anchor embedding has "
                             f"{len(anchor_embedding[b])} channels, mask has {c_dim}")
    out: Stream = [[0.0] * (block * lanes) for _ in range(c_dim)]
    for b in range(lanes):
        base = b * block
        for d in range(c_dim):
            out[d][base] = anchor_embedding[b][d]
            for j in range(1, block):
                out[d][base + j] = mask_embedding[d]
    return out


def drafter_forward(fused: Stream, blocks: Sequence[BlockWeights],
                    positions: Sequence[int],
                    kv_history: Sequence[KVEntry] = ()) -> Tuple[Stream, List[KVEntry]]:
    pool = list(kv_history)
    x = fused
    for blk in blocks:
        x, appended = one_block(x, blk, positions, pool)
        pool.extend(appended)
    return x, pool


def sidecar_bin_path(manifest_path: str) -> str:
    if manifest_path.endswith(".json"):
        return manifest_path[:-len(".json")] + ".bin"
    raise ValueError(f"cannot derive the sidecar bin path from '{manifest_path}'")


def row_geometry(entry: dict) -> Tuple[int, int]:
    if "shape" in entry:
        return int(entry["shape"][0]), int(entry["shape"][1])
    ne = [int(d) for d in entry["ne"]]
    if not ne:
        raise ValueError("sidecar row has an empty ne")
    k = ne[0]
    n = 1
    for d in ne[1:]:
        n *= d
    return n, k


def load_sidecar_rows(manifest_path: str, only: Optional[Sequence[str]] = None
                      ) -> Dict[str, Matrix]:
    import json

    with open(manifest_path) as f:
        manifest = json.load(f)
    with open(sidecar_bin_path(manifest_path), "rb") as f:
        blob = f.read()

    want = set(only) if only else None
    rows: Dict[str, Matrix] = {}
    for entry in manifest["tensors"]:
        name = entry["name"]
        if want is not None and name not in want:
            continue
        enc = entry["encoding"]
        n, k = row_geometry(entry)
        off, nbytes = int(entry["offset"]), int(entry["bytes"])
        if off + nbytes > len(blob):
            raise ValueError(f"sidecar row '{name}': span {off}+{nbytes} exceeds "
                             f"the {len(blob)}-byte blob")
        data = blob[off:off + nbytes]
        if enc == "f16":
            if nbytes != n * k * 2:
                raise ValueError(f"sidecar row '{name}': f16 bytes {nbytes} != "
                                 f"n*k*2 ({n}x{k})")
            flat = struct.unpack(f"<{n * k}e", data)
            rows[name] = [list(flat[i * k:(i + 1) * k]) for i in range(n)]
        elif enc == "bf16":
            if nbytes != n * k * 2:
                raise ValueError(f"sidecar row '{name}': bf16 bytes {nbytes} != "
                                 f"n*k*2 ({n}x{k})")
            words = struct.unpack(f"<{n * k}H", data)
            flat = [struct.unpack("<f", struct.pack("<I", w << 16))[0] for w in words]
            rows[name] = [list(flat[i * k:(i + 1) * k]) for i in range(n)]
        elif enc in ("w8g32_f16s", "q4g64_f16s"):
            rows[name] = _dequant_row_split(data, enc, n, k)
        else:
            raise ValueError(
                f"sidecar row '{name}': encoding '{enc}' has no reference "
                f"dequantizer. Add one deliberately — guessing an encoding model is "
                f"how §22.12's biased-nibble container passed its own roundtrip.")
        if want is not None and len(rows) == len(want):
            break
    if want is not None:
        missing = want - set(rows)
        if missing:
            raise ValueError(f"sidecar has no row named {sorted(missing)}")
    return rows


def _dequant_row_split(data: bytes, enc: str, n: int, k: int) -> Matrix:
    import torch

    repo_root = os.path.abspath(os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from tools.artifact.layouts import dequantize_row_split

    t = dequantize_row_split(data, enc, (n, k), "cpu", dtype=torch.float32)
    return [[float(x) for x in row] for row in t.reshape(n, k).tolist()]


def _conv_base(rows: Sequence[Sequence[float]], c_dim: int = HIDDEN,
               kernel: int = CONV_KERNEL, sides: int = CONV_SIDES) -> Base3:
    if len(rows) == kernel * sides and rows and len(rows[0]) == c_dim:
        return [[[rows[k + s * kernel][c] for s in range(sides)]
                 for k in range(kernel)] for c in range(c_dim)]
    if len(rows) == c_dim and rows and len(rows[0]) == kernel * sides:
        return [[[rows[c][k * sides + s] for s in range(sides)]
                 for k in range(kernel)] for c in range(c_dim)]
    raise ValueError(
        f"conv base: cannot interpret rows={len(rows)} x cols="
        f"{len(rows[0]) if rows else 0} as either C-fastest ({kernel*sides} x {c_dim}) "
        f"or kernel-order ({c_dim} x {kernel*sides}); see §22.21")


def load_drafter(manifest_path: str) -> dict:
    rows = load_sidecar_rows(manifest_path)
    blocks = []
    for b in range(BLOCKS):
        p = f"blk.{b}."
        w = BlockWeights()
        w.attn_norm = rows[p + "attn_norm.weight"][0]
        w.attn_q = rows[p + "attn_q.weight"]
        w.attn_k = rows[p + "attn_k.weight"]
        w.attn_v = rows[p + "attn_v.weight"]
        w.attn_output = rows[p + "attn_output.weight"]
        w.attn_q_norm = rows[p + "attn_q_norm.weight"][0]
        w.attn_k_norm = rows[p + "attn_k_norm.weight"][0]
        w.attn_conv_base = _conv_base(rows[p + "attn_conv_base"],
                                       c_dim=len(rows[p + "attn_norm.weight"][0]))
        w.attn_conv_proj = rows[p + "attn_conv_proj.weight"]
        w.ffn_norm = rows[p + "ffn_norm.weight"][0]
        w.ffn_gate = rows[p + "ffn_gate.weight"]
        w.ffn_up = rows[p + "ffn_up.weight"]
        w.ffn_down = rows[p + "ffn_down.weight"]
        w.ffn_conv_base = _conv_base(rows[p + "ffn_conv_base"],
                                     c_dim=len(rows[p + "ffn_norm.weight"][0]))
        w.ffn_conv_proj = rows[p + "ffn_conv_proj.weight"]
        blocks.append(w)
    return {"blocks": blocks,
            "fc": rows["fc.weight"],
            "enc_output_norm": rows["enc.output_norm.weight"][0],
            "output_norm": rows["output_norm.weight"][0],
            "selector_hidden": rows["selector_hidden.weight"],
            "selector_predecessor": rows["selector_predecessor.weight"],
            "selector_successor": rows["selector_successor.weight"]}


def _zeros(c: int, t: int) -> Stream:
    return [[0.0] * t for _ in range(c)]


def _tiny_block(hc: int, heads_q: int, heads_kv: int, hd: int) -> BlockWeights:
    n_groups = hc // 4
    rows = CONV_SIDES * CONV_KERNEL * n_groups
    w = BlockWeights()
    w.attn_norm = [1.0 + 0.01 * i for i in range(hc)]
    w.ffn_norm = [1.0 - 0.01 * i for i in range(hc)]
    w.attn_q = [[0.02 * ((n + 1) * (k + 1) % 7) - 0.03 for k in range(hc)]
                for n in range(heads_q * hd)]
    w.attn_k = [[0.02 * ((n + 2) * (k + 3) % 5) - 0.02 for k in range(hc)]
                for n in range(heads_kv * hd)]
    w.attn_v = [[0.01 * ((n + 1) * (k + 2) % 11) for k in range(hc)]
                for n in range(heads_kv * hd)]
    w.attn_output = [[0.01 * ((n + 3) * (k + 1) % 9) - 0.02 for k in range(heads_q * hd)]
                     for n in range(hc)]
    w.attn_q_norm = [1.0] * hd
    w.attn_k_norm = [1.0] * hd
    w.attn_conv_base = [[[(1.0 + 0.1 * (c % 3)), (0.2 - 0.1 * (k % 2))]
                         for k in range(CONV_KERNEL)] for c in range(hc)]
    w.ffn_conv_base = [[[(0.5 + 0.1 * (c % 4)), (0.3 + 0.1 * (k % 3))]
                        for k in range(CONV_KERNEL)] for c in range(hc)]
    w.attn_conv_proj = [[0.01 * ((r + 1) * (k + 2) % 13) - 0.02 for k in range(hc)]
                        for r in range(rows)]
    w.ffn_conv_proj = [[0.01 * ((r + 2) * (k + 1) % 7) - 0.01 for k in range(hc)]
                       for r in range(rows)]
    w.ffn_gate = [[0.02 * ((n + 1) * (k + 1) % 6) - 0.01 for k in range(hc)]
                  for n in range(hc)]
    w.ffn_up = [[0.02 * ((n + 2) * (k + 3) % 5) for k in range(hc)] for n in range(hc)]
    w.ffn_down = [[0.01 * ((n + 1) * (k + 2) % 9) - 0.005 for k in range(hc)]
                  for n in range(hc)]
    return w


def _self_check() -> int:
    fails = 0

    def check(ok: bool, what: str) -> None:
        nonlocal fails
        print(("PASS  " if ok else "FAIL  ") + what)
        if not ok:
            fails += 1

    def raises(fn, *a) -> bool:
        try:
            fn(*a)
            return False
        except ValueError:
            return True

    t_count = BLOCK_SIZE
    x = [[math.sin(0.1 * c + tt) for tt in range(t_count)] for c in range(HIDDEN)]
    base = [[[(1.0 + (c % 5)), (0.5 - (c % 3) * 0.1)] for _ in range(CONV_KERNEL)]
            for c in range(HIDDEN)]
    proj_rows = CONV_SIDES * CONV_KERNEL * (HIDDEN // CONV_GROUP)
    proj = [[0.01 * ((r + tt) % 7) + 0.001 for tt in range(t_count)]
            for r in range(proj_rows)]

    y0 = conv_side(x, base, proj, side=0)
    p = 5
    x2 = [list(col) for col in x]
    for c in range(HIDDEN):
        x2[c][p] += 3.0
    y1 = conv_side(x2, base, proj, side=0)
    check(all(abs(y0[c][tt] - y1[c][tt]) < 1e-12 for c in range(HIDDEN) for tt in range(p)),
          f"conv: perturbing position {p} leaves every earlier position unchanged")
    check(any(abs(y0[c][p] - y1[c][p]) > 1e-9 for c in range(HIDDEN)),
          "conv: the perturbed position itself DOES change (non-vacuous)")

    s0, s1 = conv_side(x, base, proj, 0), conv_side(x, base, proj, 1)
    check(any(abs(s0[c][tt] - s1[c][tt]) > 1e-9 for c in range(HIDDEN)
              for tt in range(t_count)), "conv: side 0 != side 1 ([I2])")

    rot_half = ROPE_ROT // 2
    for probe_dim, probe_pos in ((0, 3), (5, 17), (rot_half - 1, 1)):
        oh = [[0.0] for _ in range(HEAD_DIM)]
        oh[probe_dim][0] = 1.0
        rr = rope_apply(oh, [probe_pos])
        partner = probe_dim + rot_half if probe_dim < rot_half else probe_dim - rot_half
        ang = probe_pos * (ROPE_BASE ** (-2.0 * min(probe_dim, partner) / ROPE_ROT))
        check(abs(rr[probe_dim][0] - math.cos(ang)) < 1e-12 and
              abs(rr[partner][0] - math.sin(ang)) < 1e-12 and
              all(abs(rr[d][0]) < 1e-15 for d in range(HEAD_DIM)
                  if d not in (probe_dim, partner)),
              f"rope: one-hot dim {probe_dim} @pos {probe_pos} rotates into dim {partner} "
              f"(SPLIT-HALF, cos/sin exact, no leakage)")
    eng_lattice = (
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01, 4.69758881670649164e-01,
    3.65174127254837722e-01, 2.83873596475875456e-01, 2.20673406908458991e-01, 1.71543789634287902e-01,
    1.33352143216332403e-01, 1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02, 2.28757320031839559e-02,
    1.77827941003892293e-02, 1.38237222735789964e-02, 1.07460782832131743e-02, 8.35362546957826163e-03,
    6.49381631576211298e-03, 5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03, 1.11397385999480246e-03,
    8.65964323360065387e-04, 6.73170382414498242e-04, 5.23299114681494734e-04, 4.06794432108304740e-04,
    3.16227766016837939e-04, 2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05, 5.42469093701132573e-05,
    4.21696503428582224e-05, 3.27812115139345850e-05, 2.54829674797934641e-05, 1.98095677855033870e-05,
    1.53992652605949185e-05, 1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06, 2.64164832038609264e-06,
    2.05352502645714607e-06, 1.59633854428794220e-06, 1.24093776075171953e-06, 9.64661619911199141e-07,
    7.49894209332455848e-07, 5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07, 1.28639694493697462e-07,
    )
    check(all(abs(ROPE_BASE ** (-2.0 * i / ROPE_ROT) - v) == 0.0
              for i, v in enumerate(eng_lattice)),
          "rope: inv_freq lattice == engine kDflashRopeInvFrequency, all 64 entries "
          "bit-exactly (rot=128, base=1e7)")
    check(sum(1 for i, v in enumerate(eng_lattice)
              if abs(ROPE_BASE ** (-2.0 * i / 64.0) - v) == 0.0) == 1,
          "rope: the retired rot=64 lattice matches only i=0 (this check is not vacuous)")
    r_in = [[float(d), float(d) + 0.5] for d in range(HEAD_DIM)]
    r_out = rope_apply(r_in, [3, 7])
    check(all(abs(r_out[d][0] - r_in[d][0]) > 1e-9 for d in range(HEAD_DIM)),
          f"rope: every one of the {HEAD_DIM} head dims moves (rot == head_dim, no tail)")
    check(any(abs(r_out[d][1] - r_in[d][1]) > 1e-9 for d in range(HEAD_DIM)),
          "rope: the second column DOES change too (non-vacuous)")
    pr = rope_apply([[float(d)] for d in range(8)], [5], rot=4, head_dim=8)
    check(all(abs(pr[d][0] - float(d)) < 1e-15 for d in range(4, 8)) and
          any(abs(pr[d][0] - float(d)) > 1e-9 for d in range(4)),
          "rope: rot < head_dim leaves the tail alone AND rotates the head "
          "(partial path still covered, non-vacuous)")

    anchors2 = [[float(11 + d) for d in range(4)], [float(22 + d) for d in range(4)]]
    maskrow = [7.0, 70.0, 700.0, 7000.0]
    asm = assemble_block_input(anchors2, maskrow, lanes=2)
    check(len(asm[0]) == BLOCK_SIZE * 2,
          f"assemble: {BLOCK_SIZE * 2} columns for 2 lanes (the conv's T%{BLOCK_SIZE}==0 holds)")
    check(asm[0][0] == anchors2[0][0] and asm[0][BLOCK_SIZE] == anchors2[1][0],
          "assemble: each lane's column 0 is ITS OWN anchor token's embedding (per-lane)")
    check(asm[0][0] != asm[0][BLOCK_SIZE],
          "assemble: the two lanes' column 0 DIFFER (non-vacuous: a lane-blind build fails)")
    check(all(asm[d][j] == maskrow[d] for d in range(4)
              for b in range(2) for j in range(b * BLOCK_SIZE + 1, (b + 1) * BLOCK_SIZE)),
          "assemble: columns 1..7 are the mask embedding for every lane (MASK_TOKEN now used)")
    check(raises(lambda: assemble_block_input([[1.0, 2.0]], maskrow, lanes=2)),
          "assemble: an anchor-row count != lanes REFUSES (per-lane gather contract)")
    check(raises(lambda: assemble_block_input(anchors2, [1.0, 2.0], lanes=2)),
          "assemble: a mask row of the wrong channel count refuses")
    check(asm[0][0] == 11.0 and asm[3][BLOCK_SIZE] == 25.0,
          "assemble: slot 0 carries the pending token's EMBEDDING row (z-lab §4)")

    hd, hq, hk_ = 4, 2, 1
    q = _zeros(hq * hd, 2)
    k = _zeros(hk_ * hd, 2)
    v = _zeros(hk_ * hd, 2)
    q[0][0] = 1.0
    k[0][1] = 20.0
    v[0][1] = 7.0
    a = sliding_window_attention(q, k, v, [0, 1], heads_q=hq, heads_kv=hk_,
                                 head_dim=hd, scale=1.0)
    check(abs(a[0][0] - 7.0) < 1e-6,
          "attention: query 0 attends to key 1 (NON-causal within the block, [I7])")
    check(abs(a[hd][0] - 3.5) < 1e-6,
          "attention: a zero query head averages its kv head's values (GQA routing, non-vacuous)")

    def hist(pos: int) -> KVEntry:
        return (pos, [[20.0] + [0.0] * (hd - 1) for _ in range(hk_)],
                [[9.0] + [0.0] * (hd - 1) for _ in range(hk_)])

    q1 = [[1.0 if d == 0 else 0.0] for d in range(hq * hd)]
    k1 = _zeros(hk_ * hd, 1)
    v1 = _zeros(hk_ * hd, 1)
    near = sliding_window_attention(q1, k1, v1, [SLIDING - 1], [hist(0)],
                                    heads_q=hq, heads_kv=hk_, head_dim=hd, scale=1.0)
    far = sliding_window_attention(q1, k1, v1, [SLIDING], [hist(0)],
                                   heads_q=hq, heads_kv=hk_, head_dim=hd, scale=1.0)
    check(abs(near[0][0] - 9.0) < 1e-6, "attention: in-window history read (query 2047, key 0)")
    dup = sliding_window_attention(q1, k1, v1, [10], [hist(10)],
                                   heads_q=hq, heads_kv=hk_, head_dim=hd, scale=1.0)
    nod = sliding_window_attention(q1, k1, v1, [10], [],
                                   heads_q=hq, heads_kv=hk_, head_dim=hd, scale=1.0)
    check(all(abs(dup[d][0] - nod[d][0]) < 1e-12 for d in range(hq * hd)),
          "attention: a history entry at/after the block's first position is NOT "
          "double-counted (C2 guard; the kernel applies the same bound)")
    check(abs(far[0][0]) < 1e-12, "attention: out-of-window history dropped (query 2048, key 0)")

    lin = linear([[1.0, 2.0], [3.0, 4.0]], [[1.0, 0.0], [0.0, 1.0], [2.0, 2.0]])
    check(lin == [[1.0, 2.0], [3.0, 4.0], [8.0, 12.0]],
          "linear: matches a hand-computed case (row 2 = 2*x0 + 2*x1)")
    sw = swiglu([[0.0], [2.0]], [[3.0], [1.0]])
    check(abs(sw[0][0]) < 1e-15 and abs(sw[1][0] - (2.0 / (1.0 + math.exp(-2.0)))) < 1e-12,
          "swiglu: silu(0)*3 == 0 and silu(2)*1 matches the hand value")
    rn = rms_norm_stream([[3.0], [4.0]], [1.0, 1.0], eps=0.0)
    check(abs(rn[0][0] - 3.0 / math.sqrt(12.5)) < 1e-12
          and abs(rn[1][0] - 4.0 / math.sqrt(12.5)) < 1e-12,
          "rms_norm: [3,4] -> /sqrt(mean sq), NOT /L2 (the §9.3 distinction)")

    hc, thd, tq = 8, 4, 2
    w = _tiny_block(hc, 2, 1, thd)
    w.ffn_gate = w.ffn_gate[:hc]
    w.ffn_up = w.ffn_up[:hc]
    w.ffn_down = w.ffn_down[:hc]
    xin = [[math.sin(0.3 * c + 0.1 * t) for t in range(BLOCK_SIZE)] for c in range(hc)]
    pos = list(range(100, 100 + BLOCK_SIZE))
    o1, kv1 = one_block([list(r) for r in xin], w, pos)
    o2, kv2 = one_block([list(r) for r in xin], w, pos)
    check(o1 == o2 and kv1 == kv2,
          "one_block: deterministic (same input twice -> identical output and KV)")
    check(len(kv1) == BLOCK_SIZE and len(kv1[0][1]) == 1 and len(kv1[0][1][0]) == thd,
          "one_block: emits one KV entry per position, per kv head, head_dim wide")
    check(any(abs(o1[c][t] - xin[c][t]) > 1e-9 for c in range(hc) for t in range(BLOCK_SIZE)),
          "one_block: the block actually CHANGES the stream (not a vacuous pass-through)")
    x5, pool5 = drafter_forward([list(r) for r in xin], [w] * BLOCKS, pos)
    check(len(pool5) == BLOCK_SIZE * BLOCKS,
          f"drafter_forward: {BLOCKS} blocks each append {BLOCK_SIZE} entries "
          f"({len(pool5)} == {BLOCK_SIZE * BLOCKS})")
    check(all(pool5[i][0] == pool5[i + BLOCK_SIZE][0] for i in range(BLOCK_SIZE)),
          "drafter_forward: appended positions are the round's positions, block after block")

    C, K, S = 3, CONV_KERNEL, CONV_SIDES
    semantic = [[[100 * c + 10 * k + s for s in range(S)] for k in range(K)]
                for c in range(C)]
    container_flat = [semantic[c][k][s] for k in range(K) for s in range(S)
                      for c in range(C)]
    kernel_flat = [semantic[c][k][s] for c in range(C) for k in range(K)
                   for s in range(S)]
    container_rows = [[semantic[c][k][s] for c in range(C)]
                      for s in range(S) for k in range(K)]
    kernel_rows = [[semantic[c][k][s] for k in range(K) for s in range(S)]
                   for c in range(C)]
    check(_conv_base(container_rows, c_dim=C) == semantic
          and _conv_base(kernel_rows, c_dim=C) == semantic,
          "[I8] _conv_base recovers the semantic [c][k][side] from BOTH byte orders")
    check(container_flat != kernel_flat,
          "[I8] the two byte orders really are DIFFERENT for an asymmetric base, so a "
          "test built on this vector fails under the wrong reading")
    first_diff = next(i for i in range(len(container_flat))
                      if container_flat[i] != kernel_flat[i])
    check(container_flat[first_diff] != kernel_flat[first_diff],
          f"[I8] first divergence at flat index {first_diff} "
          f"(container={container_flat[first_diff]} vs kernel={kernel_flat[first_diff]}) "
          f"— non-vacuous")

    print("\n" + ("BLOCK_GRAPH_REF: ALL SELF-CHECKS PASS" if fails == 0
                  else f"BLOCK_GRAPH_REF: {fails} FAILURE(S)"))
    return 1 if fails else 0


def _feed_check(manifest_path: str, names: Sequence[str]) -> int:
    from gguf import GGUFReader, quants as gq
    import numpy as np

    with open(manifest_path) as f:
        import json
        manifest = json.load(f)
    src = manifest["source_gguf"]["path"]
    if not os.path.exists(src):
        print(f"FAIL  source gguf '{src}' not present; feed check cannot run")
        return 1
    reader = GGUFReader(src)
    ref = {t.name: t for t in reader.tensors}
    mine = load_sidecar_rows(manifest_path, only=list(names))

    fails = 0
    for name in names:
        if name not in ref:
            print(f"FAIL  '{name}' is not in the source gguf")
            fails += 1
            continue
        t = ref[name]
        want = np.asarray(gq.dequantize(t.data, t.tensor_type)
                          if t.tensor_type not in (0, 1, 2) else t.data,
                          dtype=np.float64)
        got = np.asarray(mine[name], dtype=np.float64)
        g = got.reshape(-1)
        w = want.reshape(-1)
        if g.size != w.size:
            print(f"FAIL  '{name}': {g.size} elements != source {w.size}")
            fails += 1
            continue
        scale = max(1e-12, float(np.max(np.abs(w))))
        err = float(np.max(np.abs(g - w))) / scale
        ok = err < 8e-3
        print(("PASS  " if ok else "FAIL  ") +
              f"'{name}': {g.size} elements, max rel err {err:.2e} vs gguf-py")
        if not ok:
            fails += 1
    print("\n" + ("FEED CHECK: ALL PASS" if fails == 0 else f"FEED CHECK: {fails} FAILURE(S)"))
    return 1 if fails else 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--feedcheck":
        target = sys.argv[2] if len(sys.argv) > 2 else ""
        picks = sys.argv[3:] or ["selector_hidden.weight", "blk.0.attn_conv_base"]
        raise SystemExit(_feed_check(target, picks))
    sys.exit(_self_check())
