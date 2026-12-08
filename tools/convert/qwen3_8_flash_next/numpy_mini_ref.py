#!/usr/bin/env python3
import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA = os.path.normpath(os.path.join(HERE, "..", "..", "..", "tests", "data", "flash_next_tiny"))


class Data:
    def __init__(self, root):
        self.root = root
        self.m = json.load(open(os.path.join(root, "manifest.json")))
        c = self.m["config"]
        self.c = c
        self.D = c["hidden_size"]
        self.HC = c["hc_count"]
        self.eps = c["rms_norm_eps"]
        self.layer_types = self.m["layer_types"]
        self.eos = self.m["eos_token_id"]

    def _load(self, rel):
        meta = self.m["files"][rel]
        dt = {"float32": np.float32, "int64": np.int64, "int32": np.int32, "uint8": np.uint8}[meta["dtype"]]
        a = np.fromfile(os.path.join(self.root, rel), dtype=dt).reshape(meta["shape"])
        return a.astype(np.float64) if dt == np.float32 else a

    def w(self, name):
        for ext in (".f32", ".i64"):
            if "weights/" + name + ext in self.m["files"]:
                return self._load("weights/" + name + ext)
        raise KeyError(name)

    def g(self, name):
        for ext in (".f32", ".i64", ".i32", ".u8"):
            if "golden/" + name + ext in self.m["files"]:
                return self._load("golden/" + name + ext)
        raise KeyError(name)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def rmsnorm(x, w, eps, group=None, sab=()):
    if group:
        x = x.reshape(*x.shape[:-1], -1, group)
    y = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps)
    if group:
        y = y.reshape(*y.shape[:-2], -1)
    return y * (w if "raw_norm_weight" in sab else 1.0 + w)


def hc(d, x, p, combine=True, sab=()):
    T = x.shape[0]
    n = rmsnorm(x, d.w(p + ".hc_norm.weight"), d.eps, group=d.D, sab=sab)
    a = silu(n @ d.w(p + ".input_mix_weight_down.weight").T / d.HC)
    g = sigmoid(a @ d.w(p + ".input_mix_weight_up.weight").T)
    mixed = (g.reshape(T, d.HC, d.D) * n.reshape(T, d.HC, d.D)).mean(axis=1)
    if not combine:
        return mixed
    inj = 2.0 * sigmoid(n @ d.w(p + ".block_inject_weight.weight").T / d.HC)
    if "inject_without_2x" in sab:
        inj = inj / 2.0
    return mixed, x, inj


def moe(d, h, p, sab=()):
    c = d.c
    K, I = c["num_experts_per_tok"], c["moe_intermediate_size"]
    logits = h @ d.w(p + ".mlp.gate.weight").T
    probs = softmax(logits)
    idx = np.argsort(-probs, axis=-1, kind="stable")[:, :K]
    wt = np.take_along_axis(probs, idx, axis=-1)
    if "no_topk_renorm" not in sab:
        wt = wt / wt.sum(-1, keepdims=True)
    gu, dn = d.w(p + ".mlp.experts.gate_up_proj"), d.w(p + ".mlp.experts.down_proj")
    out = np.zeros_like(h)
    for t in range(h.shape[0]):
        for k in range(K):
            e = idx[t, k]
            f = gu[e] @ h[t]
            gate, up = (f[I:], f[:I]) if "swap_gate_up" in sab else (f[:I], f[I:])
            out[t] += wt[t, k] * (dn[e] @ (silu(gate) * up))
    sh = d.w(p + ".mlp.shared_expert.down_proj.weight") @ (
        silu(d.w(p + ".mlp.shared_expert.gate_proj.weight") @ h.T) * (d.w(p + ".mlp.shared_expert.up_proj.weight") @ h.T))
    sg = sigmoid(h @ d.w(p + ".mlp.shared_expert_gate.weight").T)
    out += (sh.T if "no_shared_gate" in sab else sg * sh.T)
    return out, idx


def ple_ids(d, tokens, sab=()):
    c = d.c
    ng, hp = c["ngram_size"], c["heads_per_ngram"]
    mult = [int(v) for v in d.w("model.layers.%d.ple.ple_embedding.layer_multipliers" % d.ple_layer)]
    sizes = [int(v) for v in d.w("model.layers.%d.ple.ple_embedding.ngram_heads_vocab_sizes" % d.ple_layer)]
    offs = [int(v) for v in d.w("model.layers.%d.ple.ple_embedding.ngram_heads_offsets" % d.ple_layer)]
    hist = [d.eos] * (ng - 1) + [int(t) for t in tokens]
    n = len(hist)
    prev_eos, last = [], -1
    for p_ in range(n):
        prev_eos.append(last)
        if hist[p_] == d.eos:
            last = p_

    def shifted(s):
        out = []
        for p_ in range(n):
            seg_start = prev_eos[p_] + 1
            ok = (p_ - seg_start >= s) and (p_ - s >= 0)
            if "no_eos_reset" in sab:
                ok = p_ - s >= 0
            out.append(hist[p_ - s] if (s == 0 or ok) else d.eos)
        return out

    sh = [shifted(s) for s in range(ng)]
    ids = np.zeros((len(tokens), (ng - 1) * hp), np.int64)
    for t in range(len(tokens)):
        p_ = t + ng - 1
        for g_ in range(2, ng + 1):
            mixed = sh[0][p_] * mult[0]
            for q in range(1, g_):
                mixed ^= sh[q][p_] * mult[q]
            for j in range(hp):
                hh = (g_ - 2) * hp + j
                ids[t, hh] = mixed % sizes[hh] + offs[hh]
    return ids


def ple(d, x, ids, sab=()):
    c = d.c
    T, D, HC = x.shape[0], d.D, d.HC
    p = "model.layers.%d.ple" % d.ple_layer
    emb = d.w(p + ".ple_embedding.ngram_embedding.weight")[ids].reshape(T, -1)
    key = rmsnorm(emb @ d.w(p + ".key_proj.weight").T, d.w(p + ".norm_key.weight"), d.eps, group=D, sab=sab).reshape(T, HC, D)
    val = emb @ d.w(p + ".value_proj.weight").T
    q = rmsnorm(x, d.w(p + ".norm_query.weight"), d.eps, group=D, sab=sab).reshape(T, HC, D)
    gate = (key * q).sum(-1, keepdims=True) / math.sqrt(D)
    gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
    gv = sigmoid(gate) * val[:, None, :]
    gvn = rmsnorm(gv.reshape(T, HC * D), d.w(p + ".norm_conv.weight"), d.eps, group=D, sab=sab)
    cw = d.w(p + ".conv1d.weight")[:, 0, :]
    K = cw.shape[1]
    dil = 1 if "undilated_conv" in sab else c["ngram_size"]
    conv = np.zeros_like(gvn)
    for k in range(K):
        sh = (K - 1 - k) * dil
        if sh < T:
            conv[sh:] += cw[:, k][None, :] * gvn[: T - sh]
    out = gv.reshape(T, HC * D) + (0.0 if "no_conv" in sab else silu(conv))
    return out


def rope_cos_sin(d, positions, rotary_dim):
    theta = d.c["rope_parameters"]["rope_theta"]
    inv = 1.0 / (theta ** (np.arange(0, rotary_dim, 2) / rotary_dim))
    f = np.asarray(positions, np.float64)[:, None] * inv[None, :]
    return np.concatenate([np.cos(f), np.cos(f)], -1), np.concatenate([np.sin(f), np.sin(f)], -1)


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], -1)


def apply_rope(x, cos, sin):
    rd = cos.shape[-1]
    xr, xp = x[..., :rd], x[..., rd:]
    return np.concatenate([xr * cos + rotate_half(xr) * sin, xp], -1)


def indexer_mask(d, h, layer, sab=()):
    c = d.c
    T = h.shape[0]
    nh, hd, ratio = c["indexer_n_heads"], c["indexer_head_dim"], c["indexer_compress_ratio"]
    topk = c["indexer_budget"] // ratio
    rd = int(c["head_dim"] * c["rope_parameters"]["partial_rotary_factor"])
    p = "model.layers.%d.self_attn.indexer" % layer
    qk = h @ d.w(p + ".index_qk_proj.weight").T
    q = qk[:, : nh * hd].reshape(T, nh, hd)
    k = qk[:, nh * hd:].reshape(T, hd)
    q = rmsnorm(q, d.w(p + ".q_layernorm.weight"), d.eps)
    cos, sin = rope_cos_sin(d, np.arange(T), rd)
    q = apply_rope(q, cos[:, None, :], sin[:, None, :])
    mask = np.zeros((T, T), bool)
    gap = np.inf
    for t in range(T):
        vis = np.arange(t + 1)
        nb = (t + 1) // ratio
        sel_tokens = np.array([], int)
        if nb > 0:
            groups = vis[: nb * ratio].reshape(nb, ratio)
            raw = k[groups]
            if "norm_before_pool" in sab:
                raw = np.stack([rmsnorm(raw[:, i], d.w(p + ".k_layernorm.weight"), d.eps) for i in range(ratio)], 1)
                pooled = raw.mean(1)
            else:
                pooled = rmsnorm(raw.mean(1), d.w(p + ".k_layernorm.weight"), d.eps)
            start = groups[:, -1] if "rope_at_group_end" in sab else groups[:, 0]
            kb = apply_rope(pooled, cos[start], sin[start])
            sc = np.maximum(np.einsum("hd,bd->hb", q[t], kb), 0.0).sum(0) / math.sqrt(hd)
            order = np.argsort(-sc, kind="stable")
            m = min(topk, nb)
            sel = order[:m]
            if nb > m:
                gap = min(gap, sc[order[m - 1]] - sc[order[m]])
            sel_tokens = groups[sel].flatten()
        tail = np.array([], int) if "no_tail" in sab else vis[nb * ratio:]
        mask[t, np.concatenate([sel_tokens, tail]).astype(int)] = True
    return mask, gap


def qsa_attention(d, h, mask, layer, sab=()):
    c = d.c
    T = h.shape[0]
    H, KV, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    rd = int(hd * c["rope_parameters"]["partial_rotary_factor"])
    p = "model.layers.%d.self_attn" % layer
    qg = (h @ d.w(p + ".q_proj.weight").T).reshape(T, H, 2 * hd)
    query, gate = qg[..., :hd], qg[..., hd:].reshape(T, H * hd)
    query = rmsnorm(query, d.w(p + ".q_norm.weight"), d.eps)
    key = rmsnorm((h @ d.w(p + ".k_proj.weight").T).reshape(T, KV, hd), d.w(p + ".k_norm.weight"), d.eps)
    val = (h @ d.w(p + ".v_proj.weight").T).reshape(T, KV, hd)
    cos, sin = rope_cos_sin(d, np.arange(T), rd)
    query, key = apply_rope(query, cos[:, None, :], sin[:, None, :]), apply_rope(key, cos[:, None, :], sin[:, None, :])
    causal = np.tril(np.ones((T, T), bool))
    allowed = causal if "ignore_index_mask" in sab else (causal & mask)
    out = np.zeros((T, H, hd))
    for hh in range(H):
        kv = hh // (H // KV)
        s = query[:, hh, :] @ key[:, kv, :].T / math.sqrt(hd)
        s = np.where(allowed, s, -np.inf)
        out[:, hh, :] = softmax(s) @ val[:, kv, :]
    o = out.reshape(T, H * hd)
    if "no_output_gate" not in sab:
        o = o * sigmoid(gate)
    return o @ d.w(p + ".o_proj.weight").T


def rel(a, b):
    return float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12))


def run_checks(d, sab=()):
    res = []
    n_layers = len(d.layer_types)
    ids = d.g("input_ids")[0]
    T = len(ids)
    d.ple_layer = next(i for i in range(n_layers) if "weights/model.layers.%d.ple.key_proj.weight.f32" % i in d.m["files"])
    emb = d.w("model.embed_tokens.weight")[ids]
    res.append(("embed", rel(emb, d.g("embed")[0])))
    res.append(("L0.in = embedding in 4 streams", rel(np.tile(emb, (1, d.HC)), d.g("L0.in")[0])))
    for i in range(n_layers):
        pre = "model.layers.%d" % i
        x_in = d.g("L%d.in" % i)[0]
        if i == d.ple_layer:
            gid = ple_ids(d, ids, sab)
            res.append(("L%d PLE ngram ids (exact)" % i, float(np.abs(gid - d.g("L%d.ple_ngram_ids" % i)[0]).max())))
            pl = ple(d, x_in, d.g("L%d.ple_ngram_ids" % i)[0], sab)
            res.append(("L%d PLE output" % i, rel(pl, d.g("L%d.ple" % i)[0])))
            x_in = x_in + d.g("L%d.ple" % i)[0]
        mixed, hyper_in, inj = hc(d, x_in, pre + ".attn_hyper_connection", sab=sab)
        res.append(("L%d attn HC mixed" % i, rel(mixed, d.g("L%d.attn_hc.0" % i)[0])))
        res.append(("L%d attn HC injection" % i, rel(inj, d.g("L%d.attn_hc.2" % i)[0])))
        if d.layer_types[i] == "qwen_sparse_attention":
            h = d.g("L%d.attn_hc.0" % i)[0]
            mask, gap = indexer_mask(d, h, i, sab)
            golden_mask = d.g("L%d.index_mask" % i)[0, 0].astype(bool)
            res.append(("L%d indexer selection (mismatching entries)" % i, float((mask != golden_mask).sum())))
            res.append(("L%d QSA attention output" % i, rel(qsa_attention(d, h, golden_mask, i, sab), d.g("L%d.mixer" % i)[0])))
            d.boundary_gap = gap
        y = d.g("L%d.mixer" % i)[0]
        x_mid = x_in + 0.0
        x_mid = (x_in.reshape(T, d.HC, d.D) + y[:, None, :] * d.g("L%d.attn_hc.2" % i)[0][:, :, None]).reshape(T, -1)
        res.append(("L%d x after mixer = streams + y*inj" % i, rel(x_mid, d.g("L%d.mlp_hc.1" % i)[0])))
        mixed2, _, inj2 = hc(d, d.g("L%d.mlp_hc.1" % i)[0], pre + ".mlp_hyper_connection", sab=sab)
        res.append(("L%d mlp HC mixed" % i, rel(mixed2, d.g("L%d.mlp_hc.0" % i)[0])))
        out, idx = moe(d, d.g("L%d.mlp_hc.0" % i)[0], pre, sab)
        res.append(("L%d MoE output" % i, rel(out, d.g("L%d.moe" % i)[0])))
        res.append(("L%d MoE chosen experts (mismatches)" % i, float((np.sort(idx, 1) != np.sort(d.g("L%d.router.2" % i), 1)).sum())))
        x_out = (d.g("L%d.mlp_hc.1" % i)[0].reshape(T, d.HC, d.D)
                 + d.g("L%d.moe" % i)[0][:, None, :] * d.g("L%d.mlp_hc.2" % i)[0][:, :, None]).reshape(T, -1)
        res.append(("L%d out = streams + moe*inj" % i, rel(x_out, d.g("L%d.out" % i)[0])))
    fm = hc(d, d.g("L%d.out" % (n_layers - 1))[0], "model.hyper_connection_mixer", combine=False, sab=sab)
    res.append(("final HC mix", rel(fm, d.g("final_mix")[0])))
    res.append(("logits = final_mix @ lm_head^T (no extra norm)", rel(d.g("final_mix")[0] @ d.w("lm_head.weight").T, d.g("logits")[0])))
    return res


RED_LEGS = [
    ("raw_norm_weight", "attn HC mixed"),
    ("inject_without_2x", "attn HC injection"),
    ("swap_gate_up", "MoE output"),
    ("no_topk_renorm", "MoE output"),
    ("no_shared_gate", "MoE output"),
    ("no_eos_reset", "PLE ngram ids"),
    ("undilated_conv", "PLE output"),
    ("no_conv", "PLE output"),
    ("norm_before_pool", "indexer selection"),
    ("rope_at_group_end", "indexer selection"),
    ("no_tail", "indexer selection"),
    ("ignore_index_mask", "QSA attention output"),
    ("no_output_gate", "QSA attention output"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DEFAULT_DATA)
    ap.add_argument("--tol", type=float, default=5e-5)
    ap.add_argument("--no-red", action="store_true")
    a = ap.parse_args()
    d = Data(a.data)
    bad = 0
    res = run_checks(d)
    w = max(len(n) for n, _ in res)
    for n, e in res:
        ok = e <= a.tol
        bad += not ok
        print("  %-*s %10.3g  %s" % (w, n, e, "OK" if ok else "FAIL"))
    print("indexer: smallest selected/unselected block-score gap over all queries = %.4g (a decisive selection)" % d.boundary_gap)
    if d.boundary_gap < 1e-4:
        print("FAIL: the golden selection is knife-edge (gap < 1e-4); regenerate with another seed")
        bad += 1
    if not a.no_red:
        for tag, key in RED_LEGS:
            r = run_checks(d, (tag,))
            failed = [n for n, e in r if key in n and e > a.tol]
            status = "RED (detected)" if failed else "NOT DETECTED"
            bad += not failed
            print("  RED leg %-18s -> %-22s %s" % (tag, status, ("[%s: %.3g]" % (failed[0], dict(r)[failed[0]])) if failed else ""))
    print("RESULT:", "FAIL (%d)" % bad if bad else "PASS (%d checks%s)" % (len(res), "" if a.no_red else ", %d RED legs" % len(RED_LEGS)))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
