from __future__ import annotations

import math
from dataclasses import dataclass


def rms_norm(x: list[float], w: list[float], eps: float) -> list[float]:
    n = len(x)
    ss = sum(v * v for v in x) / n
    inv = 1.0 / math.sqrt(ss + eps)
    return [x[i] * inv * w[i] for i in range(n)]


def grouped_dynamic_depthwise_conv(
    x: list[list[float]],
    base: list[list[list[float]]],
    proj_out: list[list[float]],
    group_size: int,
    kernel: int,
    side: int,
    block_size: int,
) -> list[list[float]]:
    C = len(x)
    T = len(x[0])
    n_groups = C // group_size
    assert n_groups * group_size == C, "hidden must divide into groups"
    assert T % block_size == 0, "tokens must tile whole blocks"
    assert len(proj_out) == n_groups * kernel * 2

    out = [[0.0] * T for _ in range(C)]
    P = block_size
    for tok in range(T):
        b, p = divmod(tok, P)
        for c in range(C):
            g = c // group_size
            acc = 0.0
            for k in range(kernel):
                if p - k < 0:
                    continue
                delta = proj_out[side * (kernel * n_groups) + k * n_groups + g][tok]
                w = base[c][k][side] + delta
                acc += w * x[c][b * P + (p - k)]
            out[c][tok] = acc
    return out


@dataclass
class Lattice:
    rows: list[list[float]]
    top_k: int
    block_size: int
    n_blocks: int
    n_embd: int


def build_selector_lattice(
    logits: list[list[float]],
    t_embd: list[list[float]],
    selector_hidden: list[list[float]],
    selector_prev: list[list[float]],
    selector_next: list[list[float]],
    top_k: int,
    block_size: int,
    anchor_ids: list[int],
    n_embd: int,
) -> Lattice:
    V = len(logits)
    C = len(t_embd)
    R = len(selector_hidden[0])
    T = len(logits[0])
    n_blocks = len(anchor_ids)
    assert T == n_blocks * block_size, "tokens must tile whole blocks"
    assert len(selector_prev) == V and len(selector_next) == V
    assert len(selector_hidden) == C
    row_used = top_k + top_k * top_k
    assert row_used <= n_embd, "lattice row must fit n_embd"

    gate = [[sum(selector_hidden[c][r] * t_embd[c][tok] for c in range(C))
             for tok in range(T)] for r in range(R)]

    cands: list[list[int]] = []
    unaries: list[list[float]] = []
    for tok in range(T):
        col = [(logits[v][tok], v) for v in range(V)]
        col.sort(key=lambda t: (-t[0], t[1]))
        ids = [v for _, v in col[:top_k]]
        cands.append(ids)
        unaries.append([logits[v][tok] for v in ids])

    def edge_score(pred_id: int, cand_id: int, tok: int) -> float:
        s = 0.0
        for r in range(R):
            s += selector_next[cand_id][r] * selector_prev[pred_id][r] * gate[r][tok]
        return s + logits[cand_id][tok]

    def score_run(beg_pos: int, n_pos: int, pred_ids: list[int]) -> None:
        for j in range(n_pos):
            pos = beg_pos + j
            for b in range(n_blocks):
                tok = b * block_size + pos
                cand_ids = cands[tok]
                if n_pos == 1 and len(pred_ids) == n_blocks:
                    preds = [pred_ids[b]]
                else:
                    preds = cands[b * block_size + pos - 1]
                row = rows[b * block_size + pos]
                for i, cid in enumerate(cand_ids):
                    row[i] = float(cid)
                per_pred = []
                for pred in preds:
                    per_pred.append([edge_score(pred, cand, tok) for cand in cand_ids])
                base_off = top_k
                if len(per_pred) == 1:
                    for pi in range(top_k):
                        for i, s in enumerate(per_pred[0]):
                            row[base_off + pi * top_k + i] = s
                else:
                    for pi, row_scores in enumerate(per_pred):
                        for i, s in enumerate(row_scores):
                            row[base_off + pi * top_k + i] = s

    rows: list[list[float]] = []
    for _ in range(n_blocks * block_size):
        rows.append([0.0] * n_embd)
    if block_size > 1:
        score_run(1, 1, list(anchor_ids))
    if block_size > 2:
        score_run(2, block_size - 2, [])
    return Lattice(rows=rows, top_k=top_k, block_size=block_size,
                   n_blocks=n_blocks, n_embd=n_embd)


def walk_lattice(
    lattice: Lattice,
    block: int = 0,
    n_min: int = 0,
    p_min: float = 0.0,
) -> list[int]:
    tk, P = lattice.top_k, lattice.block_size
    result: list[int] = []
    predecessor = 0
    for i in range(1, P):
        row = lattice.rows[block * lattice.block_size + i]
        base = tk + predecessor * tk
        scores = row[base:base + tk]
        best = 0
        for k in range(1, tk):
            if scores[k] > scores[best]:
                best = k
        if p_min > 0.0:
            smax = scores[best]
            ssum = sum(math.exp(s - smax) for s in scores)
            if 1.0 / ssum < p_min:
                break
        predecessor = best
        result.append(int(row[best]))
    if len(result) < n_min:
        return []
    return result
