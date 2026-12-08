from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from tools.convert.qwen3_8_27b.dflash2 import block_ref as br

failures = 0


def check(ok: bool, what: str) -> None:
    global failures
    print(f"  {'ok' if ok else 'FAIL'}: {what}")
    if not ok:
        failures += 1


def main() -> int:
    C, GS, G, K, SIDES, P, NB = 4, 2, 2, 2, 2, 3, 1
    T = P * NB

    base = [[[float((c * K + k) * SIDES + s + 1) for s in range(SIDES)]
             for k in range(K)] for c in range(C)]
    proj = [[0.0] * T for _ in range(G * K * SIDES)]
    for s in range(SIDES):
        for k in range(K):
            for g in range(G):
                r = s * (K * G) + k * G + g
                for tok in range(T):
                    proj[r][tok] = float((s + 1) * 10 + (k + 1) * 3 + g + tok)
    x = [[float(c * T + tok + 1) for tok in range(T)] for c in range(C)]

    print("[Test 1] conv: hand-computed side 0, single block")
    out = br.grouped_dynamic_depthwise_conv(x, base, proj, GS, K, side=0, block_size=P)
    ok = True
    for tok in range(T):
        b, p = divmod(tok, P)
        for c in range(C):
            g = c // GS
            acc = 0.0
            for k in range(K):
                if p - k >= 0:
                    w = base[c][k][0] + proj[0 * (K * G) + k * G + g][tok]
                    acc += w * x[c][b * P + p - k]
            if abs(out[c][tok] - acc) > 1e-6:
                ok = False
    check(ok, "side-0 conv matches explicit independent recomputation")

    w00 = base[0][0][0] + proj[0 * 4 + 0 * 2 + 0][0]
    expect = w00 * x[0][0]
    check(abs(out[0][0] - expect) < 1e-6, f"conv[0][0] == {expect} (hand: w={w00} x={x[0][0]})")

    print("[Test 2] conv: sides are independent + within-block causality")
    out0 = br.grouped_dynamic_depthwise_conv(x, base, proj, GS, K, side=0, block_size=P)
    out1 = br.grouped_dynamic_depthwise_conv(x, base, proj, GS, K, side=1, block_size=P)
    check(any(abs(a - b) > 1e-9 for ra, rb in zip(out0, out1) for a, b in zip(ra, rb)),
          "side 0 != side 1 (side view selects disjoint coeff/base slabs)")
    T2 = P * 2
    x2 = [[float(c * T2 + t + 1) for t in range(T2)] for c in range(C)]
    proj2 = [[float(r) + 0.25 * t for t in range(T2)] for r in range(G * K * SIDES)]
    out2 = br.grouped_dynamic_depthwise_conv(x2, base, proj2, GS, K, side=0, block_size=P)
    b1p0 = out2[0][P]
    w = base[0][0][0] + proj2[0][P]
    check(abs(b1p0 - w * x2[0][P]) < 1e-6, "block boundary resets the kernel (no cross-block taps)")

    print("[Test 3] rms_norm")
    v = [3.0, 4.0]
    n = br.rms_norm(v, [1.0, 1.0], 0.0)
    rms = math.sqrt((9.0 + 16.0) / 2.0)
    check(abs(n[0] - 3.0 / rms) < 1e-6 and abs(n[1] - 4.0 / rms) < 1e-6,
          f"rms_norm = x/sqrt(mean(x^2)): {n} (rms={rms:.4f})")

    print("[Test 4] selector lattice: layout + edge math (V=6, R=2, top_k=2, P=4)")
    V, R, TK, P4, NB4 = 6, 2, 2, 4, 1
    n_embd = TK + TK * TK
    logits = [[float((v * 7 + tok) % V) - 2.0 for tok in range(P4)] for v in range(V)]
    t_embd = [[0.3, -0.1, 0.5, 0.2], [0.1, 0.7, -0.2, 0.4]]
    sel_hidden = [[0.5, -0.25], [1.0, 0.5]]
    prev = [[float(v) + 0.1, float(v) - 0.1] for v in range(V)]
    nxt = [[float(v) - 0.2, -float(v) + 0.3] for v in range(V)]
    anchors = [4]
    lat = br.build_selector_lattice(logits, t_embd, sel_hidden, prev, nxt,
                                    TK, P4, anchors, n_embd)
    col = [(logits[v][1], v) for v in range(V)]
    col.sort(key=lambda t: (-t[0], t[1]))
    exp_c1 = [v for _, v in col[:2]]
    row1 = lat.rows[1]
    check([int(row1[0]), int(row1[1])] == exp_c1,
          f"pos-1 candidate ids are top-2 logits: {exp_c1}")
    gate = [sum(sel_hidden[c][r] * t_embd[c][1] for c in range(2)) for r in range(2)]
    pure_trans = sum(nxt[exp_c1[0]][r] * prev[anchors[0]][r] * gate[r] for r in range(2))
    check(abs(row1[2] - (pure_trans + logits[exp_c1[0]][1])) < 1e-6,
          "pos-1 score = transition + unary")
    check(abs(row1[2] - pure_trans) > 1e-3, "unary actually contributes to the packed score")
    check(abs(row1[4] - row1[2]) < 1e-6 and abs(row1[5] - row1[3]) < 1e-6,
          "n_pred=1: singleton anchor block REPEATED across pred slots")
    e0 = sum(nxt[exp_c1[0]][r] * prev[anchors[0]][r] * gate[r] for r in range(2)) + logits[exp_c1[0]][1]
    check(abs(row1[2] - e0) < 1e-6, f"edge(anchor->cand0) hand value {e0}")
    row2 = lat.rows[2]
    col2 = [(logits[v][2], v) for v in range(V)]
    col2.sort(key=lambda t: (-t[0], t[1]))
    exp_c2 = [v for _, v in col2[:2]]
    gate2 = [sum(sel_hidden[c][r] * t_embd[c][2] for c in range(2)) for r in range(2)]
    e11 = sum(nxt[exp_c2[0]][r] * prev[exp_c1[1]][r] * gate2[r] for r in range(2)) + logits[exp_c2[0]][2]
    check(abs(row2[TK + 1 * TK + 0] - e11) < 1e-6,
          "pos-2 pred-SLOT-1 score = edge(cand_pos1[1] -> cand_pos2[0]) + unary @gate(tok=2)")

    print("[Test 5] walk: greedy chain + p_min + n_min")
    toks = br.walk_lattice(lat, n_min=0, p_min=0.0)
    s1 = row1[TK:TK + TK]
    b1 = s1.index(max(s1))
    t1 = int(row1[b1])
    row2_ = lat.rows[2]
    s2 = row2_[TK + b1 * TK: TK + (b1 + 1) * TK]
    b2 = s2.index(max(s2))
    t2 = int(row2_[b2])
    row3_ = lat.rows[3]
    s3 = row3_[TK + b2 * TK: TK + (b2 + 1) * TK]
    b3 = s3.index(max(s3))
    t3 = int(row3_[b3])
    check(toks == [t1, t2, t3], f"walk chain == independent greedy {toks} vs {[t1, t2, t3]}")
    lat_nmin = lat
    check(br.walk_lattice(lat_nmin, n_min=4, p_min=0.0) == [],
          "n_min discard: fewer than n_min drafted -> empty draft")
    toks_pmin = br.walk_lattice(lat, n_min=0, p_min=1e9)
    check(toks_pmin == [], "p_min=inf stops at position 1 (confidence gate)")

    print("[Test 6] determinism: identical inputs -> identical outputs")
    lat2 = br.build_selector_lattice(logits, t_embd, sel_hidden, prev, nxt, TK, P4, anchors, n_embd)
    out2b = br.grouped_dynamic_depthwise_conv(x, base, proj, GS, K, side=0, block_size=P)
    check(lat2.rows == lat.rows and out2b == out0, "reference is deterministic")

    print(f"{'ALL PASS' if failures == 0 else f'FAILURES: {failures}'}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
